import os
import json
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix
from sklearn.manifold import TSNE

from config import (
    OUT_DIR,
    NUM_CLASSES_16,
    BATCH_SIZE,
    NUM_WORKERS,
    CLASS16_NAMES,
    CLASS14_NAMES,
    CLASS16_TO_14,
    RANDOM_SEED,
)
from iq_dataset import SigMFIQDataset
from model import IQCNN1D


def set_chinese_font():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Arial Unicode MS", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def map_16_to_14(labels16):
    labels16 = np.asarray(labels16)
    mapper = np.array([CLASS16_TO_14[i] for i in range(16)], dtype=np.int64)
    return mapper[labels16]


def plot_confusion(cm, class_names, out_path, title, normalize=True):
    set_chinese_font()

    cm = cm.astype(np.float64)
    if normalize:
        row_sum = cm.sum(axis=1, keepdims=True) + 1e-12
        show = cm / row_sum
    else:
        show = cm

    plt.figure(figsize=(14, 12))

    # 深蓝-浅蓝配色
    im = plt.imshow(
        show,
        interpolation="nearest",
        aspect="auto",
        cmap="Blues",
        vmin=0,
        vmax=1 if normalize else show.max()
    )

    plt.title(title, fontsize=18, fontweight="bold")

    cbar = plt.colorbar(im, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=12)

    tick_marks = np.arange(len(class_names))

    plt.xticks(
        tick_marks,
        class_names,
        rotation=60,
        ha="right",
        fontsize=12
    )
    plt.yticks(
        tick_marks,
        class_names,
        fontsize=12
    )

    def format_cell_value(value):
        """
        混淆矩阵数字显示规则：
        1.00 -> 1
        0.00 -> 0
        其他 -> 保留两位小数
        """
        if not normalize:
            return str(int(value))

        rounded = round(float(value), 2)

        if rounded == 1.00:
            return "1"
        elif rounded == 0.00:
            return "0"
        else:
            return f"{rounded:.2f}"

    # 数字颜色：深蓝格子用白字，浅蓝格子用黑字
    for i in range(show.shape[0]):
        for j in range(show.shape[1]):
            value = show[i, j]
            text = format_cell_value(value)

            plt.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                fontsize=20,
                fontweight="bold",
                color="white" if value >= 0.55 else "black"
            )

    plt.ylabel("True Label", fontsize=14, fontweight="bold")
    plt.xlabel("Pred Label", fontsize=14, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def per_class_accuracy(y_true, y_pred, class_names):
    rows = []
    for i, name in enumerate(class_names):
        mask = (y_true == i)
        total = int(mask.sum())
        correct = int((y_pred[mask] == i).sum()) if total > 0 else 0
        acc = correct / total if total > 0 else 0.0
        rows.append({
            "label": i,
            "class_name": name,
            "total": total,
            "correct": correct,
            "accuracy": acc,
        })
    return pd.DataFrame(rows)


@torch.no_grad()
def collect_outputs(model, loader, device):
    model.eval()

    all_logits = []
    all_features = []
    all_y16 = []
    all_y14 = []

    for batch in tqdm(loader, desc="测试集推理"):
        x = batch["x"].to(device, non_blocking=True)
        y16 = batch["label_16"].cpu().numpy()
        y14 = batch["label_14"].cpu().numpy()

        logits, feat = model(x, return_feature=True)

        all_logits.append(logits.cpu().numpy())
        all_features.append(feat.cpu().numpy())
        all_y16.append(y16)
        all_y14.append(y14)

    logits = np.concatenate(all_logits, axis=0)
    features = np.concatenate(all_features, axis=0)
    y16 = np.concatenate(all_y16, axis=0)
    y14 = np.concatenate(all_y14, axis=0)

    pred16 = np.argmax(logits, axis=1)
    pred14 = map_16_to_14(pred16)

    return logits, features, y16, y14, pred16, pred14

def plot_tsne(features, labels, class_names, out_path, title, max_points=3000):
    set_chinese_font()

    n = features.shape[0]
    rng = np.random.default_rng(RANDOM_SEED)

    if n > max_points:
        idx = rng.choice(n, size=max_points, replace=False)
        features = features[idx]
        labels = labels[idx]

    print(f"开始计算 t-SNE: {title}, 样本数={features.shape[0]}")

    tsne = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate="auto",
        init="pca",
        random_state=RANDOM_SEED,
    )
    emb = tsne.fit_transform(features)

    # 手动设置颜色，避免超过10类后颜色重复
    color_list = [
        "#1f77b4",  # 蓝
        "#ff7f0e",  # 橙
        "#2ca02c",  # 绿
        "#d62728",  # 红
        "#9467bd",  # 紫
        "#8c564b",  # 棕
        "#e377c2",  # 粉
        "#7f7f7f",  # 灰
        "#bcbd22",  # 黄绿
        "#17becf",  # 青
        "#003f5c",  # 深蓝
        "#ffa600",  # 金黄
        "#665191",  # 深紫
        "#a05195",  # 紫红
        "#f95d6a",  # 珊瑚红
        "#2f4b7c",  # 靛蓝
        "#00a087",  # 青绿
        "#e64b35",  # 暗红
        "#4dbbd5",  # 浅蓝
        "#3c5488",  # 蓝灰
    ]

    plt.figure(figsize=(11, 8))

    unique_labels = np.unique(labels)

    for idx, c in enumerate(unique_labels):
        mask = labels == c
        color = color_list[int(c) % len(color_list)]

        plt.scatter(
            emb[mask, 0],
            emb[mask, 1],
            s=14,
            alpha=0.75,
            color=color,
            label=class_names[int(c)],
            edgecolors="none"
        )

    plt.title(title, fontsize=18, fontweight="bold")
    plt.xlabel("t-SNE Dimension 1", fontsize=14, fontweight="bold")
    plt.ylabel("t-SNE Dimension 2", fontsize=14, fontweight="bold")

    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)

    plt.legend(
        markerscale=2,
        fontsize=10,
        bbox_to_anchor=(1.03, 1),
        loc="upper left",
        frameon=True
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()


def main():
    index_csv = os.path.join(OUT_DIR, "dataset_index.csv")
    model_path = os.path.join(OUT_DIR, "best_model.pth")

    if not os.path.exists(index_csv):
        raise FileNotFoundError(f"没有找到 {index_csv}，请先运行 build_dataset_index.py")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"没有找到 {model_path}，请先运行 train.py")

    device = get_device()
    print("使用设备:", device)

    test_set = SigMFIQDataset(index_csv, split="test", normalize=True)
    test_loader = DataLoader(
        test_set,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    model = IQCNN1D(num_classes=NUM_CLASSES_16).to(device)

    ckpt = torch.load(model_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    logits, features, y16, y14, pred16, pred14 = collect_outputs(model, test_loader, device)

    acc16 = float(np.mean(pred16 == y16))
    acc14 = float(np.mean(pred14 == y14))

    print(f"\n16类测试准确率: {acc16:.6f}")
    print(f"14类最终准确率: {acc14:.6f}")

    cm16 = confusion_matrix(y16, pred16, labels=list(range(16)))
    cm14 = confusion_matrix(y14, pred14, labels=list(range(14)))

    plot_confusion(
        cm16,
        CLASS16_NAMES,
        os.path.join(OUT_DIR, "confusion_matrix_16.png"),
        title=f"16类混淆矩阵 Acc={acc16:.4f}",
        normalize=True,
    )

    plot_confusion(
        cm14,
        CLASS14_NAMES,
        os.path.join(OUT_DIR, "confusion_matrix_14.png"),
        title=f"14类最终混淆矩阵 Acc={acc14:.4f}",
        normalize=True,
    )

    pc16 = per_class_accuracy(y16, pred16, CLASS16_NAMES)
    pc14 = per_class_accuracy(y14, pred14, CLASS14_NAMES)

    pc16.to_csv(os.path.join(OUT_DIR, "per_class_accuracy_16.csv"), index=False, encoding="utf-8-sig")
    pc14.to_csv(os.path.join(OUT_DIR, "per_class_accuracy_14.csv"), index=False, encoding="utf-8-sig")

    # 保存原始预测结果，方便后续分析
    pred_df = pd.DataFrame({
        "true_16": y16,
        "pred_16": pred16,
        "true_14": y14,
        "pred_14": pred14,
    })
    pred_df.to_csv(os.path.join(OUT_DIR, "test_predictions.csv"), index=False, encoding="utf-8-sig")

    metrics = {
        "acc16": acc16,
        "acc14": acc14,
        "test_samples": int(len(y16)),
        "best_epoch": int(ckpt.get("epoch", -1)),
        "best_val_acc_16": float(ckpt.get("val_acc_16", -1.0)),
    }

    with open(os.path.join(OUT_DIR, "eval_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4, ensure_ascii=False)

    print("\n开始绘制 t-SNE 特征分布图")
    plot_tsne(
        features,
        y16,
        CLASS16_NAMES,
        os.path.join(OUT_DIR, "tsne_16.png"),
        title="测试集特征分布图-16类",
        max_points=3000,
    )
    plot_tsne(
        features,
        y14,
        CLASS14_NAMES,
        os.path.join(OUT_DIR, "tsne_14.png"),
        title="测试集特征分布图-14类",
        max_points=3000,
    )

    print("\n评估完成，结果已保存到:", OUT_DIR)


if __name__ == "__main__":
    main()
