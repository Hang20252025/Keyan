import os
import pandas as pd
import numpy as np
from tqdm import tqdm

from config import (
    OUT_DIR,
    WINDOW_SIZE,
    TRAIN_RATIO,
    VAL_RATIO,
    TEST_RATIO,
    SPLIT_GAP,
    SAMPLES_PER_CLASS,
    RANDOM_SEED,
    ensure_out_dir,
)


def split_effective_range(effective_start, effective_end, window_size, split_gap):
    """
    对每个文件的有效区间按时间顺序划分：
    train: 前70%
    val: 中间15%
    test: 最后15%

    并在 split 边界留 gap，降低相邻窗口泄漏风险。
    """
    effective_start = int(effective_start)
    effective_end = int(effective_end)
    total = effective_end - effective_start

    train_end = effective_start + int(total * TRAIN_RATIO)
    val_end = effective_start + int(total * (TRAIN_RATIO + VAL_RATIO))

    intervals = {
        "train": (effective_start, train_end - split_gap),
        "val": (train_end + split_gap, val_end - split_gap),
        "test": (val_end + split_gap, effective_end),
    }

    checked = {}
    for split, (s, e) in intervals.items():
        s = int(max(s, effective_start))
        e = int(min(e, effective_end))
        if e - s <= window_size:
            raise ValueError(f"{split} 区间太短: start={s}, end={e}, window={window_size}")
        checked[split] = (s, e)

    return checked


def distribute_quota(total, n_files):
    base = total // n_files
    rem = total % n_files
    return [base + (1 if i < rem else 0) for i in range(n_files)]


def sample_starts(rng, low, high, n, window_size):
    """
    在 [low, high-window_size] 范围内随机抽 n 个起点。
    """
    max_start = int(high - window_size)
    low = int(low)

    if max_start <= low:
        raise ValueError(f"可抽样区间无效: low={low}, high={high}, window={window_size}")

    # 区间很大，直接随机整数；用 unique 避免完全重复
    starts = set()
    attempts = 0
    while len(starts) < n:
        need = n - len(starts)
        candidates = rng.integers(low=low, high=max_start + 1, size=need * 2)
        starts.update(int(x) for x in candidates)
        attempts += 1

        if attempts > 20:
            # 极小概率兜底
            while len(starts) < n:
                starts.add(int(rng.integers(low=low, high=max_start + 1)))

    return list(starts)[:n]


def main():
    ensure_out_dir()

    inv_path = os.path.join(OUT_DIR, "file_inventory.csv")
    if not os.path.exists(inv_path):
        raise FileNotFoundError(f"没有找到 {inv_path}，请先运行 build_file_inventory.py")

    inv = pd.read_csv(inv_path)
    rng = np.random.default_rng(RANDOM_SEED)

    rows = []
    sample_id = 0

    for label_16, cls_df in tqdm(inv.groupby("label_16"), desc="按类别均衡抽样"):
        cls_df = cls_df.sort_values("filename").reset_index(drop=True)
        class_16_name = cls_df.loc[0, "class_16_name"]
        label_14 = int(cls_df.loc[0, "label_14"])
        class_14_name = cls_df.loc[0, "class_14_name"]

        n_files = len(cls_df)

        for split, n_per_class in SAMPLES_PER_CLASS.items():
            quotas = distribute_quota(n_per_class, n_files)

            for file_idx, quota in enumerate(quotas):
                r = cls_df.iloc[file_idx]

                intervals = split_effective_range(
                    effective_start=int(r["effective_start"]),
                    effective_end=int(r["effective_end"]),
                    window_size=WINDOW_SIZE,
                    split_gap=SPLIT_GAP,
                )

                low, high = intervals[split]
                starts = sample_starts(
                    rng=rng,
                    low=low,
                    high=high,
                    n=quota,
                    window_size=WINDOW_SIZE,
                )

                for st in starts:
                    rows.append({
                        "sample_id": sample_id,
                        "split": split,
                        "data_path": r["data_path"],
                        "filename": r["filename"],
                        "start": int(st),
                        "window_size": WINDOW_SIZE,

                        "label_16": int(label_16),
                        "label_14": label_14,
                        "class_16_name": class_16_name,
                        "class_14_name": class_14_name,

                        "center_freq_mhz": float(r["center_freq_mhz"]),
                        "bandwidth_mhz": float(r["bandwidth_mhz"]),
                        "station": r["station"],
                        "relay": "" if pd.isna(r["relay"]) else r["relay"],
                        "site": r["site"],
                    })
                    sample_id += 1

    index_df = pd.DataFrame(rows)
    index_df = index_df.sample(frac=1.0, random_state=RANDOM_SEED).reset_index(drop=True)

    out_path = os.path.join(OUT_DIR, "dataset_index.csv")
    index_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"\n已保存样本索引: {out_path}")

    summary = (
        index_df.groupby(["split", "label_16", "class_16_name", "label_14", "class_14_name"])
        .agg(sample_count=("sample_id", "count"), file_count=("filename", "nunique"))
        .reset_index()
        .sort_values(["split", "label_16"])
    )
    summary_path = os.path.join(OUT_DIR, "dataset_summary.csv")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"已保存样本统计: {summary_path}")

    print("\n样本统计：")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
