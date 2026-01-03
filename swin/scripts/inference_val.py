import sys
import os
import torch
import pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm

# allow importing from ../scripts
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scripts.dataset import AptosDataset
from scripts.model import create_swin_model


def main():
    device = torch.device("cpu")  # CPU inference (stable & sufficient)

    # ---------- DATA ----------
    val_csv = "aptos_swin/data/val_split.csv"
    img_dir = "aptos_swin/data/train_images"

    val_df = pd.read_csv(val_csv)

    val_dataset = AptosDataset(
        csv_path=val_csv,
        img_dir=img_dir,
        train=False
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=4
    )

    # ---------- MODEL ----------
    model = create_swin_model(num_classes=5, pretrained=False)
    model.load_state_dict(
        torch.load(
            "aptos_swin/checkpoints/swin_stage2_best.pth",
            map_location="cpu",
            weights_only=True
        )
    )

    model.to(device)
    model.eval()

    # ---------- INFERENCE ----------
    rows = []
    idx = 0

    with torch.no_grad():
        for images, labels in tqdm(val_loader, desc="Swin validation"):
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(1).cpu().numpy()

            for i in range(len(preds)):
                rows.append({
                    "id_code": val_df.iloc[idx]["id_code"],
                    "true_label": int(labels[i]),
                    "pred_label": int(preds[i])
                })
                idx += 1

    # ---------- SAVE ----------
    out_path = "aptos_swin/outputs/swin_val_predictions.csv"
    pd.DataFrame(rows).to_csv(out_path, index=False)

    print("✅ Swin validation predictions saved:", out_path)


if __name__ == "__main__":
    main()

