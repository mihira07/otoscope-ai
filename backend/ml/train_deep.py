
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import datasets, transforms, models

CLASSES = [
    "Acute Otitis Media",
    "Cerumen Impaction",
    "Chronic Otitis Media",
    "Myringosclerosis",
    "Normal",
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class EarDataset(Dataset):
    def __init__(self, root, transform):
        self.base = datasets.ImageFolder(root)
        self.transform = transform

        missing = set(CLASSES) - set(self.base.classes)
        if missing:
            raise ValueError(f"Missing class folders: {missing}")

        self.class_to_idx = self.base.class_to_idx
        self.samples = self.base.samples

        self.mapping = {
            self.class_to_idx[name]: i for i, name in enumerate(CLASSES)
        }

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, original_label = self.samples[idx]
        image = self.base.loader(path)
        image = self.transform(image)
        return image, self.mapping[original_label]


def build_model(name, pretrained=True):
    if name == "cnn":
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
        return model

    if name == "vit":
        weights = models.ViT_B_16_Weights.DEFAULT if pretrained else None
        model = models.vit_b_16(weights=weights)
        model.heads.head = nn.Linear(
            model.heads.head.in_features, len(CLASSES)
        )
        return model

    raise ValueError(f"Unknown model: {name}")


def evaluate(model, loader, criterion):
    model.eval()
    loss_total = 0
    correct = 0
    total = 0
    all_y, all_pred = [], []

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            output = model(x)
            loss_total += criterion(output, y).item() * y.size(0)
            pred = output.argmax(1)
            correct += (pred == y).sum().item()
            total += y.size(0)
            all_y.extend(y.cpu().tolist())
            all_pred.extend(pred.cpu().tolist())

    accuracy = correct / max(total, 1)
    return accuracy, all_y, all_pred


def train_one(name, train_loader, val_loader, test_loader,
              out_dir, epochs):
    model = build_model(name).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1e-4, weight_decay=1e-4
    )

    best_accuracy = 0.0
    best_path = os.path.join(out_dir, f"best_{name}.pt")

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for x, y in train_loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad()
            output = model(x)
            loss = criterion(output, y)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * y.size(0)
            correct += (output.argmax(1) == y).sum().item()
            total += y.size(0)

        val_acc, _, _ = evaluate(model, val_loader, criterion)

        print(
            f"{name.upper()} Epoch {epoch + 1}/{epochs} "
            f"Loss={running_loss / max(total, 1):.4f} "
            f"TrainAcc={correct / max(total, 1):.4f} "
            f"ValAcc={val_acc:.4f}"
        )

        if val_acc > best_accuracy:
            best_accuracy = val_acc
            torch.save(model.state_dict(), best_path)

    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    test_acc, y_true, y_pred = evaluate(model, test_loader, criterion)

    print(f"{name.upper()} Held-out test accuracy: {test_acc:.4f}")

    model.eval()
    dummy = torch.randn(1, 3, 224, 224, device=DEVICE)
    onnx_path = os.path.join(out_dir, f"model_{name}.onnx")

    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={
            "input": {0: "batch"},
            "logits": {0: "batch"},
        },
        opset_version=17,
    )

    return {
        "model": name,
        "heldout_accuracy": test_acc,
        "classes": CLASSES,
        "test_labels": y_true,
        "test_predictions": y_pred,
        "device": str(DEVICE),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument(
        "--samples-per-epoch", type=int, default=5000
    )
    parser.add_argument(
        "--models", nargs="+", choices=["cnn", "vit"],
        default=["cnn", "vit"]
    )
    parser.add_argument("--out", default="models")
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    root = Path(args.data)
    if not root.exists():
        raise FileNotFoundError(f"Dataset folder not found: {root}")

    train_transform = transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(
            brightness=0.15, contrast=0.15, saturation=0.1
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        ),
    ])

    eval_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            [0.485, 0.456, 0.406],
            [0.229, 0.224, 0.225]
        ),
    ])

    # Expected folders: train, val, test
    train_data = EarDataset(root / "train", train_transform)
    val_data = EarDataset(root / "val", eval_transform)
    test_data = EarDataset(root / "test", eval_transform)

    counts = np.bincount(
        [label for _, label in train_data], minlength=len(CLASSES)
    )
    weights = 1.0 / np.maximum(counts, 1)
    sample_weights = [
        weights[label] for _, label in train_data
    ]

    sampler = WeightedRandomSampler(
        sample_weights,
        num_samples=args.samples_per_epoch,
        replacement=True
    )

    train_loader = DataLoader(
        train_data, batch_size=args.batch,
        sampler=sampler, num_workers=0
    )
    val_loader = DataLoader(
        val_data, batch_size=args.batch,
        shuffle=False, num_workers=0
    )
    test_loader = DataLoader(
        test_data, batch_size=args.batch,
        shuffle=False, num_workers=0
    )

    os.makedirs(args.out, exist_ok=True)
    results = []

    print("Training device:", DEVICE)
    print("Unique training images:", len(train_data))
    print("Training presentations per epoch:", args.samples_per_epoch)

    for name in args.models:
        result = train_one(
            name, train_loader, val_loader, test_loader,
            args.out, args.epochs
        )
        results.append(result)

    with open(
        os.path.join(args.out, "metrics_deep.json"), "w"
    ) as f:
        json.dump(results, f, indent=2)

    print("Training completed. Models and metrics saved.")


if __name__ == "__main__":
    main()
