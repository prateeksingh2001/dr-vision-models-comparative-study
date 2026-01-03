import pandas as pd

def main():
    df = pd.read_csv("aptos_vit/data/train.csv")

    # same split as training (80/20, fixed seed)
    train_df = df.sample(frac=0.8, random_state=42)
    val_df = df.drop(train_df.index)

    train_df.to_csv("aptos_vit/data/train_split.csv", index=False)
    val_df.to_csv("aptos_vit/data/val_split.csv", index=False)

    print("✅ train_split.csv and val_split.csv created")
    print("Train size:", len(train_df))
    print("Val size:", len(val_df))

if __name__ == "__main__":
    main()

