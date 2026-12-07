"""Oxford-IIIT Pet dataset preparation with stratified train/val split."""

from pathlib import Path

from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 224


def get_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    """Return training (augmented) and evaluation (deterministic) transforms."""
    train_tf = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.15, contrast=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return train_tf, eval_tf


def create_dataloaders(
    data_dir: str | Path = "data",
    batch_size: int = 32,
    val_ratio: float = 0.2,
    seed: int = 42,
    num_workers: int = 2,
) -> tuple[DataLoader, DataLoader, DataLoader, list[str]]:
    """Prepare train, validation, and held-out test DataLoaders."""
    root = Path(data_dir)
    train_tf, eval_tf = get_transforms()

    trainval_aug = datasets.OxfordIIITPet(
        root=root,
        split="trainval",
        target_types="category",
        download=True,
        transform=train_tf,
    )
    trainval_clean = datasets.OxfordIIITPet(
        root=root,
        split="trainval",
        target_types="category",
        download=False,
        transform=eval_tf,
    )
    test_ds = datasets.OxfordIIITPet(
        root=root,
        split="test",
        target_types="category",
        download=True,
        transform=eval_tf,
    )

    indices = list(range(len(trainval_aug)))
    labels = list(trainval_aug._labels)
    train_idx, val_idx = train_test_split(
        indices,
        test_size=val_ratio,
        random_state=seed,
        stratify=labels,
    )

    train_subset = Subset(trainval_aug, train_idx)
    val_subset = Subset(trainval_clean, val_idx)

    train_loader = DataLoader(
        train_subset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader, list(trainval_aug.classes)
