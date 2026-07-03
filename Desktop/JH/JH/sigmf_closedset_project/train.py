import os
import json
import pandas as pd
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import matplotlib.pyplot as plt

from config import (
    OUT_DIR,
    NUM_CLASSES_16,
    BATCH_SIZE,
    EPOCHS,
    LR,
    WEIGHT_DECAY,
    NUM_WORKERS,
    USE_AMP,
    EARLY_STOP_PATIENCE,
    EARLY_STOP_MIN_DELTA,
    ensure_out_dir,
)
from iq_dataset import SigMFIQDataset
from model import IQCNN1D


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def accuracy(logits, labels):
    pred = torch.argmax(logits, dim=1)
    return (pred == labels).float().mean().item()


def run_one_epoch(model, loader, criterion, optimizer, scaler, device, train=True):
    if train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_correct = 0
    total_n = 0

    pbar = tqdm(loader, desc="train" if train else "eval", leave=False)

    for batch in pbar:
        x = batch["x"].to(device, non_blocking=True)
        y = batch["label_16"].to(device, non_blocking=True)

        if train:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(train):
            use_amp_now = USE_AMP and (device.type == "cuda")
            with torch.cuda.amp.autocast(enabled=use_amp_now):
                logits = model(x)
                loss = criterion(logits, y)

            if train:
                if use_amp_now:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

        bs = x.size(0)
        total_loss += loss.item() * bs
        total_correct += (torch.argmax(logits, dim=1) == y).sum().item()
        total_n += bs

        pbar.set_postfix(loss=total_loss / total_n, acc=total_correct / total_n)

    return total_loss / total_n, total_correct / total_n


def plot_train_curve(log_df, out_path):
    plt.figure(figsize=(8, 5))
    plt.plot(log_df["epoch"], log_df["train_loss"], label="train_loss")
    plt.plot(log_df["epoch"], log_df["val_loss"], label="val_loss")
    plt.xlabel("epoch")
    plt.ylabel("loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()

    acc_path = out_path.replace(".png", "_acc.png")
    plt.figure(figsize=(8, 5))
    plt.plot(log_df["epoch"], log_df["train_acc_16"], label="train_acc_16")
    plt.plot(log_df["epoch"], log_df["val_acc_16"], label="val_acc_16")
    plt.xlabel("epoch")
    plt.ylabel("accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(acc_path, dpi=300)
    plt.close()


def main():
    ensure_out_dir()

    index_csv = os.path.join(OUT_DIR, "dataset_index.csv")
    if not os.path.exists(index_csv):
        raise FileNotFoundError(f"没有找到 {index_csv}，请先运行 build_dataset_index.py")

    device = get_device()
    print("使用设备:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))

    train_set = SigMFIQDataset(index_csv, split="train", normalize=True)
    val_set = SigMFIQDataset(index_csv, split="val", normalize=True)

    train_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )
    val_loader = DataLoader(
        val_set,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    model = IQCNN1D(num_classes=NUM_CLASSES_16).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.cuda.amp.GradScaler(enabled=(USE_AMP and device.type == "cuda"))

    best_val_acc = -1.0
    epochs_no_improve = 0
    logs = []

    best_model_path = os.path.join(OUT_DIR, "best_model.pth")
    last_model_path = os.path.join(OUT_DIR, "last_model.pth")

    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}")

        train_loss, train_acc = run_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device, train=True
        )
        val_loss, val_acc = run_one_epoch(
            model, val_loader, criterion, optimizer=None, scaler=None, device=device, train=False
        )

        scheduler.step()

        row = {
            "epoch": epoch,
            "lr": scheduler.get_last_lr()[0],
            "train_loss": train_loss,
            "train_acc_16": train_acc,
            "val_loss": val_loss,
            "val_acc_16": val_acc,
        }
        logs.append(row)

        print(
            f"train_loss={train_loss:.6f}, train_acc_16={train_acc:.4f}, "
            f"val_loss={val_loss:.6f}, val_acc_16={val_acc:.4f}"
        )

        torch.save({
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "val_acc_16": val_acc,
            "config": {
                "num_classes": NUM_CLASSES_16,
            }
        }, last_model_path)

        improved = val_acc > best_val_acc + EARLY_STOP_MIN_DELTA

        if improved:
            best_val_acc = val_acc
            epochs_no_improve = 0

            torch.save({
                "epoch": epoch,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "val_acc_16": val_acc,
                "config": {
                    "num_classes": NUM_CLASSES_16,
                }
            }, best_model_path)

            print(f"保存最佳模型: {best_model_path}, best_val_acc_16={best_val_acc:.4f}")
        else:
            epochs_no_improve += 1
            print(
                f"验证集准确率未明显提升：{epochs_no_improve}/{EARLY_STOP_PATIENCE} "
                f"(当前 val_acc_16={val_acc:.4f}, 最佳={best_val_acc:.4f})"
            )

        if epochs_no_improve >= EARLY_STOP_PATIENCE:
            print(
                f"\n触发早停：连续 {EARLY_STOP_PATIENCE} 轮验证集准确率没有明显提升。"
            )
            break

        log_df = pd.DataFrame(logs)
        log_path = os.path.join(OUT_DIR, "train_log.csv")
        log_df.to_csv(log_path, index=False, encoding="utf-8-sig")
        plot_train_curve(log_df, os.path.join(OUT_DIR, "train_curve_loss.png"))

    print("\n训练完成")
    print("最佳验证集16类准确率:", best_val_acc)
    print("最佳模型:", best_model_path)


if __name__ == "__main__":
    main()
