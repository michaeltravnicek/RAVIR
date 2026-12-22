# STUDENT's UCO: 000000

# Description:
# This file should be used for performing training of a network
# Usage: python training.py <dataset_path>

import dataclasses
from argparse import ArgumentParser
from pathlib import Path

import albumentations as A
import cv2
import matplotlib.pyplot as plt
import torch
import torchvision
from albumentations.pytorch import ToTensorV2
from dataset import NUM_CLASSES, SampleDataset
from inference import class_dice
from losses import SegmentationLoss
from network import DResUnet
from torch import Tensor, nn
from torch.optim import Optimizer
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from torchview import draw_graph
from tqdm import tqdm

@dataclasses.dataclass
class TrainingConfig:
    batch_size: int = 4
    epochs: int = 300
    num_workers: int = 1
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    patience: int = 3  # early stopping: epochs without improvement of val loss
    image_size: tuple[int, int] = (256, 256)  # (width, height)
    # loss = cross-entropy + dice_weight * Dice loss + cldice_weight * clDice loss (both 0 = plain cross-entropy)
    dice_weight: float = 0.0
    cldice_weight: float = 0.0
    skeleton_iterations: int = 10  # >= radius of the thickest vessel in px at image_size
    # network, see DResUnet in network.py (these defaults = the original architecture)
    encoder: str = "resnet50"  # any torchvision ResNet: resnet18, resnet34, resnet50, ...
    upsample: str = "transpose"  # "transpose" or "bilinear"


# ImageNet statistics, because the ResNet encoder was pretrained on ImageNet
NORMALIZE = [
    A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ToTensorV2(),
]
TRANSFORMS_TRAIN = A.Compose([
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.Affine(rotate=(-30, 30), scale=(0.95, 1.05), border_mode=cv2.BORDER_REFLECT, p=0.7),
    A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.02, p=0.5),
    A.GaussNoise(std_range=(0.01, 0.05), p=0.1),
    *NORMALIZE,
])
TRANSFORMS_VAL = A.Compose(NORMALIZE)  # validation: no augmentation


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(config: TrainingConfig, device: torch.device) -> tuple[nn.Module, Optimizer, nn.Module]:
    """New network (pretrained encoder, random decoder) with its optimizer and loss."""
    net = DResUnet(getattr(torchvision.models, config.encoder), out_channels=NUM_CLASSES,
                   upsample=config.upsample).to(device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    loss = SegmentationLoss(config.dice_weight, config.cldice_weight, config.skeleton_iterations)
    return net, optimizer, loss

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

def loss_batch(model, loss_func, xb, yb, device, opt=None):
    xb, yb = xb.to(device), yb.to(device)
    out = model(xb)
    loss = loss_func(out, yb)
    if opt is not None:
        opt.zero_grad()
        loss.backward()
        opt.step()
    # the most probable class of every pixel; Dice = mean of vein and artery Dice (the RAVIR challenge metric)
    pred = out.argmax(dim=1)
    accuracy = (pred == yb).float().mean().item()
    dice = sum(class_dice(pred, yb, c) for c in range(1, NUM_CLASSES)) / (NUM_CLASSES - 1)
    return loss.item(), len(xb), accuracy, dice


def train(model, train_dl, loss_func, device, opt):
    """One epoch of training; returns the mean loss over all images."""
    model.train()
    total_loss, total_size = 0.0, 0
    for xb, yb in tqdm(train_dl, leave=False):
        b_loss, b_size, _, _ = loss_batch(model, loss_func, xb, yb, device, opt)
        total_loss += b_loss * b_size
        total_size += b_size
    return total_loss / total_size


def validate(model, valid_dl, loss_func, device):
    """Mean loss, pixel accuracy and Dice over the validation set, without updating the weights."""
    model.eval()
    total_loss, total_acc, total_dice, total_size = 0.0, 0.0, 0.0, 0
    with torch.no_grad():
        for xb, yb in valid_dl:
            b_loss, b_size, b_acc, b_dice = loss_batch(model, loss_func, xb, yb, device)
            total_loss += b_loss * b_size
            total_acc += b_acc * b_size
            total_dice += b_dice * b_size
            total_size += b_size
    return total_loss / total_size, total_acc / total_size, total_dice / total_size


# sample function for training
def fit(
    net: nn.Module,
    batch_size: int,
    epochs: int,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    loss: nn.Module,
    optimizer: Optimizer,
    device: torch.device,
    model_path: str | Path = "best_model.pt",
    patience: int = 3,
    writer: SummaryWriter | None = None,  # TensorBoard: losses and val Dice per epoch
) -> tuple[list[float], list[float]]:
    train_losses: list[float] = []
    val_losses: list[float] = []

    best_model = BestModel_Callback(model_path=model_path)
    early_stopping = EarlyStopping_Callback(patience=patience)

    for epoch in range(epochs):
        train_loss = train(net, train_dataloader, loss, device, optimizer)
        val_loss, val_acc, val_dice = validate(net, val_dataloader, loss, device)

        # graph variables
        train_losses.append(train_loss)
        val_losses.append(val_loss)
        if writer is not None:
            writer.add_scalar("loss/train", train_loss, epoch)
            writer.add_scalar("loss/val", val_loss, epoch)
            writer.add_scalar("dice/val", val_dice, epoch)

        # print training info
        print(
            "Epoch {}, train loss: {:.5f}, val loss: {:.5f}, val acc: {:.4f}, val dice: {:.4f}".format(
                epoch, train_loss, val_loss, val_acc, val_dice
            )
        )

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

    # two dataset objects over the same files (one augmenting, one not), split with the same indices
    train_full = SampleDataset(dataset_path, size=config.image_size, transform=TRANSFORMS_TRAIN)
    val_full = SampleDataset(dataset_path, size=config.image_size, transform=TRANSFORMS_VAL)
    train_idx, val_idx = train_test_split(
        list(range(len(train_full))), test_size=0.2, stratify=None, random_state=42
    )
    train_dataset, val_dataset = Subset(train_full, train_idx), Subset(val_full, val_idx)
    train_dataloader = DataLoader(
        train_dataset, batch_size=config.batch_size, shuffle=True, num_workers=config.num_workers
    )
    val_dataloader = DataLoader(
        val_dataset, batch_size=config.batch_size, shuffle=False, num_workers=config.num_workers
    )

    # network, optimizer (AdamW) and loss (cross-entropy + optional Dice / clDice), see build_model()
    net, optimizer, loss = build_model(config, device)
    input_sample = torch.zeros((1, 3, config.image_size[1], config.image_size[0]), device=device)
    draw_network_architecture(net, input_sample)

    # train the network
    train_losses, val_losses = fit(
        net, config.batch_size, config.epochs, train_dataloader, val_dataloader, loss, optimizer, device,
        patience=config.patience,
    )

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
