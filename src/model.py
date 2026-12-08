"""ResNet18 architecture and checkpoint helpers."""
from pathlib import Path
import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from .feature_extraction import CLASS_NAMES


def build_model(pretrained: bool = False):
    """ResNet18 with the Dropout(0.3) head used in the best experiment."""
    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(in_features, len(CLASS_NAMES)),
    )
    return model


def save_checkpoint(model, path, epoch=None, val_loss=None):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save({
        "state_dict": state,
        "class_names": list(CLASS_NAMES),
        "architecture": "resnet18_dropout03",
        "epoch": epoch,
        "val_loss": val_loss,
    }, path)


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device)
    class_names = checkpoint.get("class_names", list(CLASS_NAMES))
    model = build_model(pretrained=False)
    state = checkpoint.get("state_dict", checkpoint.get("model_state_dict", checkpoint))
    model.load_state_dict(state)
    model.to(device).eval()
    return model, class_names


def run_epoch(model, loader, criterion, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = correct = count = 0
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            count += labels.size(0)
    return loss_sum / max(count, 1), correct / max(count, 1)
