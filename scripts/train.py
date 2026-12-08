"""Train ResNet18 classifier using the best currently tested configuration."""
import argparse
import random
from pathlib import Path
import sys

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix
from torch import nn
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_processing import load_and_clean_data, split_dataset
from src.feature_extraction import CLASS_NAMES, PackageDataset, build_transforms
from src.model import build_model, run_epoch, save_checkpoint


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=ROOT / "data/raw")
    parser.add_argument("--output", type=Path, default=ROOT / "models/best_model.pth")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    df = load_and_clean_data(args.data)
    X_train, X_val, X_test, y_train, y_val, y_test = split_dataset(df, args.seed)

    def loader(x, y, training, shuffle):
        dataset = PackageDataset(
            x.tolist(), y.tolist(), transform=build_transforms(training=training)
        )
        return DataLoader(
            dataset, batch_size=args.batch_size, shuffle=shuffle,
            num_workers=0, pin_memory=(device.type == "cuda")
        )

    train_loader = loader(X_train, y_train, True, True)
    val_loader = loader(X_val, y_val, False, False)
    test_loader = loader(X_test, y_test, False, False)

    model = build_model(pretrained=True).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    best_val_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = run_epoch(
            model, train_loader, criterion, device, optimizer
        )
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device)
        print(
            f"Epoch {epoch:02d}/{args.epochs} | "
            f"train loss {train_loss:.4f}, acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f}, acc {val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            stale_epochs = 0
            save_checkpoint(model, args.output, epoch=epoch, val_loss=val_loss)
            print(f"  -> saved best model: {args.output}")
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"Early stopping at epoch {epoch}; best epoch {best_epoch}")
                break

    checkpoint = torch.load(args.output, map_location=device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    y_true, y_pred = [], []
    with torch.inference_mode():
        for images, labels in test_loader:
            predictions = model(images.to(device)).argmax(1).cpu().tolist()
            y_pred.extend(predictions)
            y_true.extend(labels.tolist())

    print(f"Best checkpoint epoch: {checkpoint.get('epoch')}")
    print("Test report:")
    print(classification_report(
        y_true, y_pred, labels=[0, 1], target_names=CLASS_NAMES, zero_division=0
    ))
    print("Confusion matrix:")
    print(confusion_matrix(y_true, y_pred, labels=[0, 1]))


if __name__ == "__main__":
    main()
