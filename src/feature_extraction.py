"""Image preprocessing for the intact/damaged ResNet18 classifier."""
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

CLASS_NAMES = ("intact", "damaged")
IMAGE_SIZE = 224
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_transforms(training: bool = False):
    """Training augmentation matches the successful Kaggle experiment."""
    if training:
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.2, contrast=0.2, saturation=0.15, hue=0.03
            ),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class PackageDataset(Dataset):
    """Dataset from file paths and integer labels (0=intact, 1=damaged)."""
    def __init__(self, filepaths, labels=None, transform=None):
        self.filepaths = [str(p) for p in filepaths]
        self.labels = None if labels is None else [int(y) for y in labels]
        self.transform = transform or build_transforms(training=False)

    def __len__(self):
        return len(self.filepaths)

    def __getitem__(self, idx):
        with Image.open(self.filepaths[idx]) as image:
            image = image.convert("RGB")
            image = self.transform(image)
        if self.labels is None:
            return image
        return image, self.labels[idx]
