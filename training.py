# STUDENT's UCO: 000000

# Description:
# This file should be used for performing training of a network
# Usage: python training.py <dataset_path>

import dataclasses
import json
import random
from argparse import ArgumentParser
from pathlib import Path

import albumentations as A
import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision
from albumentations.pytorch import ToTensorV2
from dataset import NUM_CLASSES, SampleDataset, vessel_channels
from evaluation import mean_dice
from losses import SegmentationLoss
from network import DResUnet
from results import CV_RESULTS
from torch import Tensor, nn
from torch.optim import Optimizer
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset, get_worker_info
from torch.utils.tensorboard import SummaryWriter
from torchview import draw_graph
from tqdm import tqdm

SEED = 42  # decoder initialisation, order of images, augmentation


@dataclasses.dataclass
class TrainingConfig:
    encoder: str = "resnet34"  # any torchvision ResNet: resnet18, resnet34, resnet50, ...
    image_size: int = 512  # images are resized to image_size x image_size, RAVIR has 768
    channels: str = "gray"  # network input: "gray" (3x the same) or "clahe_tophat" (original, CLAHE, black top-hat)
    batch_size: int = 2  # 8 GB of GPU memory: 2 for 512, 1 for 768
    accumulation_steps: int = 1  # the weights are updated after this many batches (batch 1 + 4 steps = like batch 4)
    epochs: int = 800
    patience: int = 40  # early stopping: epochs without improvement of val loss
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    # loss = cross-entropy + dice_weight * Dice loss + cldice_weight * clDice loss, see losses.py
    dice_weight: float = 1.0
    cldice_weight: float = 0.2


# against overfitting: smooth deformation of the vessels (like algo/ffd_augment.py, but new in every epoch), small
# rotation and changes of scale, changes of brightness, uneven illumination, blur, noise
AUGMENT = [
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.Affine(rotate=(-30, 30), scale=(0.95, 1.05), shear=(-8, 8), border_mode=cv2.BORDER_REFLECT, p=0.9),
    # shift of every pixel has std = alpha / (2 * sigma * sqrt(pi)), here 6 px, and changes smoothly over ~sigma px
    A.ElasticTransform(alpha=850, sigma=40, border_mode=cv2.BORDER_REFLECT, p=0.7),
    A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.25, p=0.7),
    A.RandomGamma(gamma_limit=(80, 125), p=0.5),
    A.Illumination(intensity_range=(0.02, 0.12), p=0.4),
    A.GaussianBlur(sigma_limit=(0.3, 0.5), p=0.2),
    A.GaussNoise(std_range=(0.01, 0.06), p=0.3),
]
# last steps for training, validation and inference, see TrainingConfig.channels
TO_INPUT = {
    # ImageNet statistics as the encoder was pretrained with
    "gray": [A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)), ToTensorV2()],
    # statistics of the RAVIR training images, the top-hat has very small values
    "clahe_tophat": [A.Lambda(image=vessel_channels, p=1),
                     A.Normalize(mean=(0.42, 0.46, 0.08), std=(0.15, 0.17, 0.075)), ToTensorV2()],
}


def train_transform(config: TrainingConfig) -> A.Compose:
    """Augmentation first, so CLAHE and top-hat are computed from the augmented image."""
    return A.Compose([*AUGMENT, *TO_INPUT[config.channels]])


def val_transform(config: TrainingConfig) -> A.Compose:
    return A.Compose(TO_INPUT[config.channels])


def load_config(folder: Path) -> TrainingConfig:
    """Config of the experiment in `folder`, saved there by cv.py (not the current one in this file)."""
    config = json.loads((folder / CV_RESULTS).read_text())["config"]
    unknown = set(config) - {field.name for field in dataclasses.fields(TrainingConfig)}
    if unknown:
        raise SystemExit(f"{folder} was trained with the code before its simplification (settings {sorted(unknown)}), "
                         "use the version from commit 6e44b48 for it")
    return TrainingConfig(**config)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def seed_worker(_worker_id: int) -> None:
    """Workers are started again every epoch as copies of the main process, including the random state of
    albumentations, so without this every epoch would repeat the same augmentations. torch.initial_seed() is
    different in every epoch and follows from set_seed()."""
    dataset = get_worker_info().dataset
    dataset = dataset.dataset if isinstance(dataset, Subset) else dataset
    dataset.transform.set_random_seed(torch.initial_seed() % 2**32)


def make_loader(dataset: SampleDataset | Subset, config: TrainingConfig, shuffle: bool) -> DataLoader:
    return DataLoader(dataset, batch_size=config.batch_size, shuffle=shuffle, num_workers=1, worker_init_fn=seed_worker)


def make_network(config: TrainingConfig, pretrained: bool = True) -> nn.Module:
    """The network of this config; pretrained=False when trained weights are loaded into it afterwards."""
    return DResUnet(getattr(torchvision.models, config.encoder), pretrained=pretrained, out_channels=NUM_CLASSES)


def build_model(config: TrainingConfig, device: torch.device) -> tuple[nn.Module, Optimizer, nn.Module]:
    """New network (pretrained encoder, random decoder) with its optimizer and loss."""
    net = make_network(config).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    return net, optimizer, SegmentationLoss(config.dice_weight, config.cldice_weight)


class BestModel_Callback:
    def __init__(self, model_path='best_model.pt'):
        
        self.best_valid_loss = float('inf')
        self.model_path = model_path
        
    def __call__(self, model, valid_loss):
        
        if valid_loss < self.best_valid_loss:
            
            print(f"Saving model {self.model_path} with validation {valid_loss}")
            self.best_valid_loss = valid_loss
            torch.save(model.state_dict(), self.model_path)


class EarlyStopping_Callback:
    def __init__(self,
                 patience=10,
                 best_valid_loss=float('inf')):
        
        self.best_valid_loss = best_valid_loss
        self.patience = patience
        self.increasing_steps = 0
        
    def __call__(self, valid_loss):

        if valid_loss < self.best_valid_loss:
            self.best_valid_loss = valid_loss
            self.increasing_steps = 0
        else:
            self.increasing_steps += 1

        return self.increasing_steps >= self.patience

# sample function for model architecture visualization
# draw_graph function saves an additional file: Graphviz DOT graph file, it's not necessary to delete it
def draw_network_architecture(net: nn.Module, input_sample: Tensor) -> None:
    # saves visualization of model architecture to the model_architecture.png
    draw_graph(
        net,
        input_sample,
        graph_dir="TB",
        save_graph=True,
        filename="model_architecture",
        expand_nested=True,
    )


# sample function for losses visualization
def plot_learning_curves(
    train_losses: list[float], validation_losses: list[float], path: str | Path = "learning_curves.png"
) -> None:
    plt.figure(figsize=(10, 5))
    plt.title("Train and Evaluation Losses During Training")
    plt.plot(train_losses, label="train_loss")
    plt.plot(validation_losses, label="validation_loss")
    plt.xlabel("epochs")
    plt.ylabel("Loss")
    plt.legend()
    plt.savefig(path)
    plt.close()

def train(net, loader, loss_func, optimizer, device, accumulation_steps) -> float:
    """One epoch of training; returns the mean loss over all images."""
    net.train()
    total_loss = 0.0
    for i, (images, masks) in enumerate(tqdm(loader, leave=False), start=1):
        loss = loss_func(net(images.to(device)), masks.to(device))
        (loss / accumulation_steps).backward()  # adds to the gradients of the previous batches
        if i % accumulation_steps == 0 or i == len(loader):  # the last group of the epoch may be shorter
            optimizer.step()
            optimizer.zero_grad()
        total_loss += loss.item() * len(images)
    return total_loss / len(loader.dataset)


@torch.no_grad()
def validate(net, loader, loss_func, device) -> tuple[float, float]:
    """Mean loss and mean artery / vein Dice over the validation set, without updating the weights."""
    net.eval()
    total_loss, total_dice = 0.0, 0.0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        out = net(images)
        total_loss += loss_func(out, masks).item() * len(images)
        total_dice += mean_dice(out.argmax(dim=1), masks) * len(images)
    return total_loss / len(loader.dataset), total_dice / len(loader.dataset)


# sample function for training
def fit(
    net: nn.Module,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    loss: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    config: TrainingConfig,
    model_path: str | Path = "best_model.pt",
    writer: SummaryWriter | None = None,  # TensorBoard: losses and val Dice per epoch
) -> tuple[list[float], list[float]]:
    train_losses: list[float] = []
    val_losses: list[float] = []

    best_model = BestModel_Callback(model_path=model_path)
    early_stopping = EarlyStopping_Callback(patience=config.patience)

    for epoch in range(config.epochs):
        train_loss = train(net, train_dataloader, loss, optimizer, device, config.accumulation_steps)
        val_loss, val_dice = validate(net, val_dataloader, loss, device)

        # graph variables
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        if writer is not None:
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/val", val_loss, epoch)
            writer.add_scalar("dice/val", val_dice, epoch)

        # print training info
        print(f"Epoch {epoch}, train loss: {train_loss:.5f}, val loss: {val_loss:.5f}, val dice: {val_dice:.4f}")

        best_model(net, val_loss)
        if early_stopping(val_loss):
            print("Early stopping triggered!")
            break

    print("Training finished!")
    return train_losses, val_losses


# declaration for this function should not be changed
def training(dataset_path: Path) -> None:
    """Performs training on the given dataset.

    Args:
        dataset_path: Path to the dataset.

    Saves:
        - model.pt (trained model)
        - learning_curves.png (learning curves generated during training)
        - model_architecture.png (a scheme of model's architecture)
    """
    device = get_device()
    print("Computing with {}!".format(device))

    config = TrainingConfig()
    set_seed()

    # two dataset objects over the same files (one augmenting, one not), split with the same indices
    train_full = SampleDataset(dataset_path, config.image_size, train_transform(config))
    val_full = SampleDataset(dataset_path, config.image_size, val_transform(config))
    train_idx, val_idx = train_test_split(list(range(len(train_full))), test_size=0.2, random_state=42)
    train_dataloader = make_loader(Subset(train_full, train_idx), config, shuffle=True)
    val_dataloader = make_loader(Subset(val_full, val_idx), config, shuffle=False)

    # network, optimizer (AdamW) and loss (cross-entropy + Dice + clDice), see build_model()
    net, optimizer, loss = build_model(config, device)
    draw_network_architecture(net, torch.zeros((1, 3, config.image_size, config.image_size), device=device))

    # train the network
    train_losses, val_losses = fit(net, train_dataloader, val_dataloader, loss, optimizer, device, config)

    # save the trained model and plot the losses, feel free to create your own functions
    torch.save(net.state_dict(), "model.pt")
    plot_learning_curves(train_losses, val_losses)


# #### code below should not be changed ############################################################################


def main() -> None:
    parser = ArgumentParser(description="Training script.")
    parser.add_argument("dataset_path", type=Path, help="Path to the dataset")
    args = parser.parse_args()
    training(args.dataset_path)


if __name__ == "__main__":
    main()
