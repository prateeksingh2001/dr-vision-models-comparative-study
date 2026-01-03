import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import Adam
from tqdm import tqdm

from aptos_vit.scripts.dataset import AptosDataset
from aptos_vit.scripts.model import create_vit_model


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = AptosDataset(
        csv_path="aptos_vit/data/train.csv",
        img_dir="aptos_vit/data/train_images",
        train=True
    )

    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )

    model = create_vit_model(num_classes=5, pretrained=True)

    # 🔒 Freeze backbone
    for param in model.parameters():
        param.requires_grad = False

    # 🔥 Unfreeze classifier head
    for param in model.head.parameters():
        param.requires_grad = True

    model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.head.parameters(), lr=3e-4)

    model.train()
    for epoch in range(1):  # 1 epoch for sanity test
        running_loss = 0.0

        for images, labels in tqdm(loader, desc=f"Epoch {epoch+1}"):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        avg_loss = running_loss / len(loader)
        print(f"Epoch {epoch+1} - Avg Loss: {avg_loss:.4f}")

    torch.save(model.state_dict(), "aptos_vit/checkpoints/vit_stage1.pth")
    print("Stage-1 checkpoint saved")


if __name__ == "__main__":
    train()

