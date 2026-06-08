from pathlib import Path
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms


def get_mnist_loaders(
    data_dir: str = "./data",
    batch_size: int = 128,
    val_split: float = 0.0,
    num_workers: int = 0,
    download: bool = True,
) -> tuple:
    transform = transforms.Compose([transforms.ToTensor()])
    train_dataset = datasets.MNIST(
        root=data_dir, train=True, transform=transform, download=download
    )
    test_dataset = datasets.MNIST(
        root=data_dir, train=False, transform=transform, download=download
    )
    val_loader = None
    if val_split > 0.0:
        n_val = int(len(train_dataset) * val_split)
        n_train = len(train_dataset) - n_val
        train_dataset, val_dataset = random_split(
            train_dataset,
            [n_train, n_val],
            generator=torch.Generator().manual_seed(42),
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    return train_loader, val_loader, test_loader


def dataset_stats(loader: DataLoader) -> dict:
    return {
        "n_samples": len(loader.dataset),
        "n_batches": len(loader),
        "batch_size": loader.batch_size,
    }