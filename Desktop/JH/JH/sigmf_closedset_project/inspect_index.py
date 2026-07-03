import os
import pandas as pd
from config import OUT_DIR


def main():
    inv_path = os.path.join(OUT_DIR, "file_inventory.csv")
    idx_path = os.path.join(OUT_DIR, "dataset_index.csv")

    if os.path.exists(inv_path):
        inv = pd.read_csv(inv_path)
        print("\n===== file_inventory 基本信息 =====")
        print("文件数:", len(inv))
        print("16类数:", inv["label_16"].nunique())
        print("14类数:", inv["label_14"].nunique())
        print(inv[["filename", "label_16", "class_16_name", "label_14", "class_14_name", "effective_start", "effective_end"]].to_string(index=False))
    else:
        print("没有找到 file_inventory.csv")

    if os.path.exists(idx_path):
        idx = pd.read_csv(idx_path)
        print("\n===== dataset_index 基本信息 =====")
        print("样本数:", len(idx))
        print(idx.groupby(["split", "label_16", "class_16_name"]).size().reset_index(name="count").to_string(index=False))
    else:
        print("没有找到 dataset_index.csv")


if __name__ == "__main__":
    main()
