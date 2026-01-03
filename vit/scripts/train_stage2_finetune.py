import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from tqdm import tqdm
import pandas as pd

from aptos_vit.scripts.dataset import AptosDataset
from aptos_vit.scripts.model import create_vit_model
from aptos_vit.scripts.metrics import quadratic_weighted_kappa


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    df = pd.read_csv("aptos_vit/data/train_folds.csv")
    train_df = df[df["fold"] != 0].reset_index(drop=True)
    val_df = df[df["fold"] == 0].reset_index(drop=True)

    train_df.to_csv("aptos_vit/data/train_fold0.csv", index=False)
    val_df.to_csv("aptos_vit/data/val_fold0.csv", index=False)

    train_dataset = AptosDataset(
        "aptos_vit/data/train_fold0.csv",
        "aptos_vit/data/train_images",
        train=True
    )
    val_dataset = AptosDataset(
        "aptos_vit/data/val_fold0.csv",
        "aptos_vit/data/train_images",
        train=False
    )

    train_loader = DataLoader(
        train_dataset, batch_size=16, shuffle=True,
        num_workers=4, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=16, shuffle=False,
        num_workers=4, pin_memory=True
    )

    model = create_vit_model(num_classes=5, pretrained=True)
    model.load_state_dict(
        torch.load("aptos_vit/checkpoints/vit_stage1_best.pth", map_location="cpu")
    )

    # 🔒 Freeze everything
    for param in model.parameters():
        param.requires_grad = False

    # 🔓 Unfreeze last 2 transformer blocks
    for block in model.blocks[-2:]:
        for param in block.parameters():
            param.requires_grad = True

    # 🔓 Classifier head
    for param in model.head.parameters():
        param.requires_grad = True

    model.to(device)

    optimizer = AdamW(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=1e-5, weight_decay=1e-4
    )
    criterion = nn.CrossEntropyLoss()

    best_qwk = 0.0

    for epoch in range(5):
        # -------- TRAIN --------
        model.train()
        train_loss, correct, total = 0.0, 0, 0

        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1} [Train]"):
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            preds = outputs.argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

        train_loss /= len(train_loader)
        train_acc = correct / total

        # -------- VALIDATE --------
        model.eval()
        val_loss, correct, total = 0.0, 0, 0
        all_preds, all_labels = [], []

        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc=f"Epoch {epoch+1} [Val]"):
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item()
                preds = outputs.argmax(1)

                correct += (preds == labels).sum().item()
                total += labels.size(0)

                all_preds.extend(preds.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())

        val_loss /= len(val_loader)
        val_acc = correct / total
        qwk = quadratic_weighted_kappa(all_labels, all_preds)

        print(
            f"Epoch {epoch+1} | "
            f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
            f"QWK: {qwk:.4f}"
        )

        if qwk > best_qwk:
            best_qwk = qwk
            torch.save(
                model.state_dict(),
                "aptos_vit/checkpoints/vit_stage2_best.pth"
            )
            print(f"🔥 New Best QWK: {best_qwk:.4f} — model saved")

    print("Stage-2 fine-tuning completed")


if __name__ == "__main__":
    train()

