import pandas as pd
from sklearn.model_selection import StratifiedKFold


def create_split(csv_path, out_dir, n_splits=5):
    df = pd.read_csv(csv_path)

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    df["fold"] = -1

    for fold, (_, val_idx) in enumerate(skf.split(df, df["diagnosis"])):
        df.loc[val_idx, "fold"] = fold

    df.to_csv(f"{out_dir}/train_folds.csv", index=False)
    print("train_folds.csv created")


if __name__ == "__main__":
    create_split(
        csv_path="aptos_vit/data/train.csv",
        out_dir="aptos_vit/data"
    )

