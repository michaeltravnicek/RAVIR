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
from algo.ffd_augment import ffd_field
from dataset import NUM_CLASSES, SampleDataset, vessel_channels
from evaluation import mean_dice
from losses import SKELETON_ITERATIONS, SegmentationLoss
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
    # any torchvision ResNet, or a whole other network: "sloctolyzer" from slo_network.py, "morph_unet" and "conv_unet"
    # from morph_network.py, "tree_net" and "pixel_net" from tree_network.py
    encoder: str = "resnet34"
    image_size: int = 512  # images are resized to image_size x image_size, RAVIR has 768
    crop_size: int = 0  # training on random crops crop_size x crop_size of these images, 0 = on whole images
    crops_per_image: int = 1  # only with crop_size: random crops of every image in one epoch
    thin_crops: float = 0.0  # only with crop_size: share of the crops which are chosen where thin vessels are
    channels: str = "gray"  # network input: "gray" (3x the same) or "clahe_tophat" (original, CLAHE, black top-hat)
    augment: bool = True  # False = training on the original images only, for the baseline
    channel_dropout: float = 0.0  # only for clahe_tophat: share of training images with one random channel switched off

    batch_size: int = 2  # limited by GPU memory, the gradients are accumulated over accumulation_steps batches
    accumulation_steps: int = 1  # the weights are updated after this many batches
    
    epochs: int = 800
    patience: int = 40  # early stopping: epochs without improvement of val loss
    freeze_epochs: int = 0  # the pretrained encoder does not learn in the first epochs, only the new decoder
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    # loss = cross-entropy + dice_weight * Dice loss + cldice_weight * clDice loss, see losses.py
    dice_weight: float = 1.0
    cldice_weight: float = 0.2


class FFD(A.DualTransform):
    """Free-form deformation from algo/ffd_augment.py, but a new random one in every epoch: 6 x 6 control points are
    shifted randomly and the image between them is stretched smoothly. `max_disp` = range of the standard deviation of
    the shift in pixels of the original 768 x 768 image, 8-12 as in train_ffd/."""

    def __init__(self, max_disp: tuple[float, float] = (8, 12), p: float = 0.5):
        super().__init__(p=p)
        self.max_disp = max_disp

    def get_params_dependent_on_data(self, params, data):
        h, w = params["shape"][:2]
        max_disp = self.py_random.uniform(*self.max_disp) * h / 768
        dy, dx = ffd_field((h, w), max_disp=max_disp, rng=self.random_generator)
        y, x = np.mgrid[0:h, 0:w].astype(np.float32)
        return {"map_x": x + dx, "map_y": y + dy}

    def apply(self, img, map_x, map_y, **params):
        return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    def apply_to_mask(self, mask, map_x, map_y, **params):
        return cv2.remap(mask, map_x, map_y, cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)


class ThinVesselCrop(A.DualTransform):
    """Random crop, but mostly where thin vessels (up to 5 px in the original 768 x 768 image) are: with the
    probability `share` it takes 10 random places and chooses the one with the most of them. It needs crops up to about
    half of the image, larger ones contain nearly the same amount of thin vessels everywhere."""

    def __init__(self, size: int, share: float):
        super().__init__(p=1)
        self.size, self.share = size, share

    @staticmethod
    def thin_vessels(mask: np.ndarray) -> np.ndarray:
        """1 = pixel of a vessel which disappears after an opening by a circle wider than a thin vessel. The rest is
        enlarged a little, otherwise also the rough edges of thick vessels would remain."""
        vessels, width = (mask > 0).astype(np.uint8), round(6 * len(mask) / 768)
        circle = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
        thick = cv2.dilate(cv2.morphologyEx(vessels, cv2.MORPH_OPEN, circle), circle)
        return vessels * (1 - thick)

    def get_params_dependent_on_data(self, params, data):
        h, w = params["shape"][:2]
        n = 10 if self.py_random.random() < self.share else 1
        places = [(self.py_random.randint(0, h - self.size), self.py_random.randint(0, w - self.size))
                  for _ in range(n)]
        if n == 1:
            return {"place": places[0]}
        total = cv2.integral(self.thin_vessels(data["mask"]))  # number of thin pixels in any rectangle at once
        s = self.size
        counts = [int(total[y + s, x + s]) - int(total[y, x + s]) - int(total[y + s, x]) + int(total[y, x])
                  for y, x in places]
        return {"place": places[int(np.argmax(counts))]}

    def apply(self, img, place, **params):
        y, x = place
        return img[y:y + self.size, x:x + self.size]


# against overfitting, new random values for every image in every epoch: small rotation and changes of scale, smooth
# deformation of the vessels, changes of brightness and contrast, uneven illumination, noise
AUGMENT = [
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.Affine(rotate=(-15, 15), scale=(0.95, 1.05), shear=(-8, 8), border_mode=cv2.BORDER_REFLECT, p=0.9),
    # weak: measured shift of the pixels has std 1.4 px (FFD 5.6 px), it grows with alpha and changes over ~sigma px
    A.ElasticTransform(alpha=850, sigma=40, border_mode=cv2.BORDER_REFLECT, p=0.7),
    FFD(max_disp=(8, 12), p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.15, contrast_limit=0.25, p=0.7),
    A.Illumination(intensity_range=(0.02, 0.12), p=0.4),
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
    """Augmentation first, so CLAHE and top-hat are computed from the augmented image. Channel dropout is after the
    normalisation, where 0 = average value of the channel; it teaches the network not to rely on one channel only.
    The crop is last: CLAHE and top-hat depend on the image size, so they need the whole image as in validation."""
    *prepare, to_tensor = TO_INPUT[config.channels]
    channel_dropout = A.ChannelDropout(channel_drop_range=(1, 1), fill=0, p=config.channel_dropout)
    crop = [A.RandomCrop(config.crop_size, config.crop_size)] if config.crop_size else []
    if config.thin_crops:
        crop = [ThinVesselCrop(config.crop_size, config.thin_crops)]
    return A.Compose([*(AUGMENT if config.augment else []), *prepare, channel_dropout, *crop, to_tensor])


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
    different in every epoch and follows from set_seed().

    All augmentations share one generator. Not set_random_seed(): it gives each of them its own generator with the same
    seed, so they all draw the same numbers, e.g. the horizontal and vertical flip would always come together."""
    dataset = get_worker_info().dataset
    while isinstance(dataset, Subset):
        dataset = dataset.dataset
    seed = torch.initial_seed() % 2**32
    dataset.transform.set_random_state(np.random.default_rng(seed), random.Random(seed))


def make_loader(dataset: SampleDataset | Subset, config: TrainingConfig, shuffle: bool) -> DataLoader:
    """`shuffle` = training data. With crop_size every image is there crops_per_image times, each time with another
    augmentation and crop; validation is on whole images, which are much larger than the crops, so one by one."""
    batch_size, workers = config.batch_size, 1
    if config.crop_size and shuffle:
        dataset, workers = Subset(dataset, list(range(len(dataset))) * config.crops_per_image), 4
    elif config.crop_size:
        batch_size = 1
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers, worker_init_fn=seed_worker)


def make_network(config: TrainingConfig, pretrained: bool = True) -> nn.Module:
    """The network of this config; pretrained=False when trained weights are loaded into it afterwards."""
    if config.encoder == "sloctolyzer":
        from slo_network import SLOUnet  # only here, the other experiments do not need its library
        return SLOUnet(pretrained=pretrained)
    if config.encoder in ("morph_unet", "conv_unet"):
        from morph_network import MorphUNet
        return MorphUNet(morphological=config.encoder == "morph_unet")
    if config.encoder in ("tree_net", "pixel_net"):
        from tree_network import TreeNet
        return TreeNet(use_tree=config.encoder == "tree_net")
    return DResUnet(getattr(torchvision.models, config.encoder), pretrained=pretrained, out_channels=NUM_CLASSES)


def build_model(config: TrainingConfig, device: torch.device) -> tuple[nn.Module, Optimizer, nn.Module]:
    """New network (pretrained encoder, random decoder) with its optimizer and loss."""
    net = make_network(config).to(device)
    parameters = net.parameters()
    if config.encoder == "morph_unet":
        from morph_network import parameter_groups
        parameters = parameter_groups(net, config.learning_rate)
    optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=config.weight_decay)
    iterations = max(SKELETON_ITERATIONS, round(SKELETON_ITERATIONS * config.image_size / 768))  # enlarged images
    return net, optimizer, SegmentationLoss(config.dice_weight, config.cldice_weight, iterations)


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
        net.freeze_encoder(epoch < config.freeze_epochs)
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
