"""Oxford-IIIT Pet: training / validation split and official test partition."""

from collections import namedtuple

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from torchvision.datasets import OxfordIIITPet

from training.common import IMAGE_SIZE

DATA_DIR = "data"
VAL_FRACTION = 0.2
# The split is the same in every run (otherwise the validation accuracies of
# different runs would not be comparable)
SPLIT_SEED = 42

Data = namedtuple("Data", ["train_set", "val_set", "test_set", "classes"])


def get_transform() -> transforms.Compose:
    """Resize + scale to [0, 1]. The normalization is the first layer of the model."""
    return transforms.Compose(
        [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)), transforms.ToTensor()]
    )


def load_data(data_dir: str = DATA_DIR) -> Data:
    """Download (once) and split the dataset.

    The official `trainval` partition is split into training (80%) and validation
    (20%). The official `test` partition is kept apart: it is only used once, to
    evaluate the selected model.
    """
    transform = get_transform()
    trainval = OxfordIIITPet(
        root=data_dir,
        split="trainval",
        target_types="category",
        transform=transform,
        download=True,
    )
    test_set = OxfordIIITPet(
        root=data_dir,
        split="test",
        target_types="category",
        transform=transform,
        download=True,
    )
    num_val = int(len(trainval) * VAL_FRACTION)
    train_set, val_set = random_split(
        trainval,
        [len(trainval) - num_val, num_val],
        generator=torch.Generator().manual_seed(SPLIT_SEED),
    )
    return Data(train_set, val_set, test_set, list(trainval.classes))


def make_loaders(data: Data, batch_size: int, seed: int, num_workers: int = 0):
    """Data loaders of the training (shuffled with a seed) and validation sets."""
    train_loader = DataLoader(
        data.train_set,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )
    val_loader = DataLoader(
        data.val_set,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=num_workers > 0,
    )
    return train_loader, val_loader
