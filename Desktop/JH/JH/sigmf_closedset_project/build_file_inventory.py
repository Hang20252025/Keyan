import os
import glob
import pandas as pd
from tqdm import tqdm

from config import (
    DATA_DIR,
    OUT_DIR,
    CLASS16_TO_LABEL,
    CLASS16_TO_CLASS14_NAME,
    CLASS14_TO_LABEL,
    ensure_out_dir,
    DATA_TYPE,
    SAMPLE_RATE,
    DETECT_WINDOW_SIZE,
    DETECT_PROBE_STEP,
    DETECT_MAX_SEARCH_RATIO,
    DETECT_NONZERO_THRESHOLD,
    DETECT_RMS_THRESHOLD,
    DETECT_GUARD_SAMPLES,
)
from sigmf_utils import (
    load_meta,
    get_datatype,
    get_sample_rate,
    get_sample_count,
    parse_sigmf_filename,
    detect_effective_start,
    detect_effective_end,
)


def main():
    ensure_out_dir()

    data_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.sigmf-data")))
    print(f"找到 .sigmf-data 文件数量: {len(data_files)}")

    if len(data_files) == 0:
        raise FileNotFoundError(f"没有找到 .sigmf-data 文件，请检查 DATA_DIR: {DATA_DIR}")

    rows = []

    for data_path in tqdm(data_files, desc="扫描文件并检测有效区间"):
        meta_path = data_path.replace(".sigmf-data", ".sigmf-meta")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"缺少对应 meta 文件: {meta_path}")

        meta = load_meta(meta_path)
        datatype = get_datatype(meta)
        sample_rate = get_sample_rate(meta)
        sample_count = get_sample_count(data_path, meta)

        if datatype != DATA_TYPE:
            raise ValueError(f"数据格式不是 {DATA_TYPE}: {data_path}, 当前={datatype}")

        if sample_rate != SAMPLE_RATE:
            print(f"[警告] 采样率与配置不一致: {data_path}, meta={sample_rate}, config={SAMPLE_RATE}")

        info = parse_sigmf_filename(os.path.basename(data_path))
        class16_name = info["class16_name"]

        if class16_name not in CLASS16_TO_LABEL:
            raise ValueError(
                f"文件解析出的类别不在16类标签表中: {class16_name}\n"
                f"文件: {data_path}"
            )

        class14_name = CLASS16_TO_CLASS14_NAME[class16_name]
        label_16 = CLASS16_TO_LABEL[class16_name]
        label_14 = CLASS14_TO_LABEL[class14_name]

        effective_start, start_info = detect_effective_start(
            data_path=data_path,
            sample_count=sample_count,
            window_size=DETECT_WINDOW_SIZE,
            probe_step=DETECT_PROBE_STEP,
            max_search_ratio=DETECT_MAX_SEARCH_RATIO,
            nonzero_threshold=DETECT_NONZERO_THRESHOLD,
            rms_threshold=DETECT_RMS_THRESHOLD,
            guard_samples=DETECT_GUARD_SAMPLES,
        )

        effective_end, end_info = detect_effective_end(
            data_path=data_path,
            sample_count=sample_count,
            window_size=DETECT_WINDOW_SIZE,
            probe_step=DETECT_PROBE_STEP,
            max_search_ratio=DETECT_MAX_SEARCH_RATIO,
            nonzero_threshold=DETECT_NONZERO_THRESHOLD,
            rms_threshold=DETECT_RMS_THRESHOLD,
            guard_samples=DETECT_GUARD_SAMPLES,
        )

        if effective_end <= effective_start:
            raise ValueError(f"有效区间异常: {data_path}, start={effective_start}, end={effective_end}")

        rows.append({
            "filename": os.path.basename(data_path),
            "data_path": data_path,
            "meta_path": meta_path,

            "station": info["station"],
            "relay": info["relay"],
            "group": info["group"],
            "site": info["site"],
            "center_freq_mhz": info["center_freq_mhz"],
            "bandwidth_mhz": info["bandwidth_mhz"],

            "datatype": datatype,
            "sample_rate": sample_rate,
            "sample_count": sample_count,
            "file_size_bytes": os.path.getsize(data_path),

            "effective_start": effective_start,
            "effective_end": effective_end,
            "effective_count": effective_end - effective_start,

            "start_detected_pos": start_info["detected_pos"],
            "start_nonzero_ratio": start_info["nonzero_ratio"],
            "start_rms": start_info["rms"],
            "start_fallback": start_info["fallback"],

            "end_detected_pos": end_info["detected_pos"],
            "end_nonzero_ratio": end_info["nonzero_ratio"],
            "end_rms": end_info["rms"],
            "end_fallback": end_info["fallback"],

            "label_16": label_16,
            "label_14": label_14,
            "class_16_name": class16_name,
            "class_14_name": class14_name,
        })

    inv = pd.DataFrame(rows)
    inv_path = os.path.join(OUT_DIR, "file_inventory.csv")
    inv.to_csv(inv_path, index=False, encoding="utf-8-sig")
    print(f"\n已保存文件清单: {inv_path}")

    summary = (
        inv.groupby(["label_16", "class_16_name", "label_14", "class_14_name"])
        .agg(
            file_count=("filename", "count"),
            total_sample_count=("sample_count", "sum"),
            total_effective_count=("effective_count", "sum"),
            min_effective_start=("effective_start", "min"),
            max_effective_end=("effective_end", "max"),
        )
        .reset_index()
        .sort_values("label_16")
    )

    summary_path = os.path.join(OUT_DIR, "class_summary.csv")
    summary.to_csv(summary_path, index=False, encoding="utf-8-sig")
    print(f"已保存类别统计: {summary_path}")

    print("\n类别统计：")
    print(summary[["label_16", "class_16_name", "label_14", "class_14_name", "file_count"]].to_string(index=False))

    if inv["label_16"].nunique() != 16:
        print("\n[警告] 当前扫描到的16类数量不是16，请检查文件是否齐全或标签解析是否正确。")
    else:
        print("\n16类均已扫描到。")


if __name__ == "__main__":
    main()
