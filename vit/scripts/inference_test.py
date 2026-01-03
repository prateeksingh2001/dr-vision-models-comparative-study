import os
import torch
import pandas as pd
from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image
from torchvision import transforms

from aptos_vit.scripts.model import create_vit_model


class AptosTestDataset(torch.utils.data.Dataset):
    def __init__(self, csv_path, img_dir):
        self.df = pd.read_csv(csv_path)
        self.img_dir = img_dir

        self.transforms = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        img_id = self.df.iloc[idx]["id_code"]
        img_path = os.path.join(self.img_dir, img_id + ".png")
        image = Image.open(img_path).convert("RGB")
        image = self.transforms(image)
        return image, img_id


def run_inference():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_dataset = AptosTestDataset(
        csv_path="aptos_vit/data/test.csv",
        img_dir="aptos_vit/data/test_images"
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=16,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )

    model = create_vit_model(num_classes=5, pretrained=False)

    state_dict = torch.load(
        "aptos_vit/checkpoints/vit_stage2_best.pth",
        map_location="cpu",
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    predictions = []

    with torch.no_grad():
        for images, img_ids in tqdm(test_loader, desc="Running inference"):
            images = images.to(device)
            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()

            for img_id, pred in zip(img_ids, preds):
                predictions.append({
                    "id_code": img_id,
                    "diagnosis": int(pred)
                })

    pred_df = pd.DataFrame(predictions)
    pred_df.to_csv("aptos_vit/outputs/test_predictions.csv", index=False)

    print("✅ Inference completed")
    print("Saved to aptos_vit/outputs/test_predictions.csv")


if __name__ == "__main__":
    run_inference()

