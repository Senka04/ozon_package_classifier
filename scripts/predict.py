"""Classify one image or all images in a directory."""
import argparse
from pathlib import Path
import sys

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.feature_extraction import build_transforms, IMAGE_EXTENSIONS
from src.model import load_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path, help="Image file or directory")
    parser.add_argument("--model", type=Path, default=ROOT / "models/best_model.pth")
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(f"Checkpoint not found: {args.model}")
    paths = (
        [args.image] if args.image.is_file()
        else sorted(p for p in args.image.rglob("*")
                    if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
    )
    if not paths:
        parser.error(f"No images found: {args.image}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, class_names = load_checkpoint(args.model, device)
    transform = build_transforms(training=False)

    with torch.inference_mode():
        for path in paths:
            with Image.open(path) as image:
                tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
            probabilities = model(tensor).softmax(1)[0]
            index = probabilities.argmax().item()
            print(f"{path}: {class_names[index]} ({probabilities[index].item():.1%})")


if __name__ == "__main__":
    main()
