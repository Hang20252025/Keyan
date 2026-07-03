import os
import re
import json
import numpy as np


def load_meta(meta_path):
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def infer_sample_count_from_file_size(data_path):
    """
    ci16_le: 一个复数IQ点 = I(int16) + Q(int16) = 4 bytes
    """
    file_size = os.path.getsize(data_path)
    return file_size // 4


def get_sample_count(data_path, meta):
    annotations = meta.get("annotations", [])
    if annotations and "core:sample_count" in annotations[0]:
        return int(annotations[0]["core:sample_count"])
    return int(infer_sample_count_from_file_size(data_path))


def get_sample_rate(meta):
    return int(meta.get("global", {}).get("core:sample_rate", -1))


def get_datatype(meta):
    return meta.get("global", {}).get("core:datatype", "")


def parse_sigmf_filename(filename):
    """
    支持：
    station1 - A站 - 4110.180000MHz - 3.600000MHz.sigmf-data
    station2_转发器1 - A站 - 3948.220000MHz - 0.050000MHz.sigmf-data

    返回：
    group: station1 / station2_转发器1 / station2_转发器2
    site: A站
    center_freq_mhz: float
    bandwidth_mhz: float
    class16_name: station1-A站 / station2_转发器1-A站
    """
    base = os.path.basename(filename)
    base = base.replace(".sigmf-data", "").replace(".sigmf-meta", "")

    parts = [p.strip() for p in base.split(" - ")]
    if len(parts) != 4:
        raise ValueError(f"文件名格式无法解析: {filename}")

    group = parts[0]
    site = parts[1]

    freq_match = re.search(r"([0-9.]+)\s*MHz", parts[2])
    bw_match = re.search(r"([0-9.]+)\s*MHz", parts[3])

    if freq_match is None or bw_match is None:
        raise ValueError(f"频率或带宽无法解析: {filename}")

    center_freq_mhz = float(freq_match.group(1))
    bandwidth_mhz = float(bw_match.group(1))

    class16_name = f"{group}-{site}"

    if group.startswith("station2_"):
        relay = group.replace("station2_", "")
        station = "station2"
    else:
        relay = ""
        station = group

    return {
        "station": station,
        "relay": relay,
        "group": group,
        "site": site,
        "center_freq_mhz": center_freq_mhz,
        "bandwidth_mhz": bandwidth_mhz,
        "class16_name": class16_name,
    }


def read_iq_window_ci16(data_path, start_complex, window_size):
    """
    从 ci16_le 格式文件读取一个窗口。

    ci16_le 含义：
    complex int16 little-endian
    文件布局：
    I1, Q1, I2, Q2, ...
    """
    start_complex = int(start_complex)
    window_size = int(window_size)

    raw = np.memmap(data_path, dtype="<i2", mode="r")
    start_raw = start_complex * 2
    end_raw = start_raw + window_size * 2

    if start_raw < 0 or end_raw > raw.shape[0]:
        raise IndexError(
            f"读取越界: {data_path}, start={start_complex}, window={window_size}, raw_len={raw.shape[0]}"
        )

    chunk = raw[start_raw:end_raw].astype(np.float32)
    i_data = chunk[0::2]
    q_data = chunk[1::2]

    iq = i_data + 1j * q_data
    iq = iq / 32768.0

    return iq.astype(np.complex64)


def window_is_valid(iq, nonzero_threshold=0.95, rms_threshold=1e-4):
    abs_iq = np.abs(iq)
    nonzero_ratio = float(np.mean(abs_iq > 1e-8))
    rms = float(np.sqrt(np.mean(abs_iq ** 2)))
    ok = (nonzero_ratio >= nonzero_threshold) and (rms >= rms_threshold)
    return ok, nonzero_ratio, rms


def detect_effective_start(
    data_path,
    sample_count,
    window_size=4096,
    probe_step=500_000,
    max_search_ratio=0.20,
    nonzero_threshold=0.95,
    rms_threshold=1e-4,
    guard_samples=100_000,
):
    max_search_pos = int(sample_count * max_search_ratio)
    max_search_pos = max(window_size, max_search_pos)

    last_info = None

    for pos in range(0, max_search_pos, probe_step):
        if pos + window_size >= sample_count:
            break

        iq = read_iq_window_ci16(data_path, pos, window_size)
        ok, nonzero_ratio, rms = window_is_valid(
            iq,
            nonzero_threshold=nonzero_threshold,
            rms_threshold=rms_threshold,
        )
        last_info = (pos, nonzero_ratio, rms)

        if ok:
            effective_start = pos + guard_samples
            effective_start = min(effective_start, sample_count - window_size)
            return int(effective_start), {
                "detected_pos": int(pos),
                "nonzero_ratio": nonzero_ratio,
                "rms": rms,
                "fallback": False,
            }

    fallback_start = int(sample_count * 0.10)
    return fallback_start, {
        "detected_pos": -1 if last_info is None else int(last_info[0]),
        "nonzero_ratio": 0.0 if last_info is None else float(last_info[1]),
        "rms": 0.0 if last_info is None else float(last_info[2]),
        "fallback": True,
    }


def detect_effective_end(
    data_path,
    sample_count,
    window_size=4096,
    probe_step=500_000,
    max_search_ratio=0.20,
    nonzero_threshold=0.95,
    rms_threshold=1e-4,
    guard_samples=100_000,
):
    min_search_pos = int(sample_count * (1.0 - max_search_ratio))
    min_search_pos = max(0, min_search_pos)

    start_pos = sample_count - window_size
    last_info = None

    for pos in range(start_pos, min_search_pos, -probe_step):
        if pos < 0 or pos + window_size >= sample_count:
            continue

        iq = read_iq_window_ci16(data_path, pos, window_size)
        ok, nonzero_ratio, rms = window_is_valid(
            iq,
            nonzero_threshold=nonzero_threshold,
            rms_threshold=rms_threshold,
        )
        last_info = (pos, nonzero_ratio, rms)

        if ok:
            effective_end = pos + window_size - guard_samples
            effective_end = max(effective_end, window_size)
            effective_end = min(effective_end, sample_count)
            return int(effective_end), {
                "detected_pos": int(pos),
                "nonzero_ratio": nonzero_ratio,
                "rms": rms,
                "fallback": False,
            }

    fallback_end = int(sample_count * 0.90)
    return fallback_end, {
        "detected_pos": -1 if last_info is None else int(last_info[0]),
        "nonzero_ratio": 0.0 if last_info is None else float(last_info[1]),
        "rms": 0.0 if last_info is None else float(last_info[2]),
        "fallback": True,
    }


def normalize_iq_window(iq):
    """
    每个样本单独归一化，避免模型只依赖幅度大小。
    """
    iq = iq.astype(np.complex64)
    iq = iq - np.mean(iq)
    rms = np.sqrt(np.mean(np.abs(iq) ** 2)) + 1e-8
    iq = iq / rms
    return iq.astype(np.complex64)


def iq_to_two_channels(iq):
    """
    复数IQ -> [2, L]
    channel 0: I
    channel 1: Q
    """
    x = np.stack([iq.real, iq.imag], axis=0)
    return x.astype(np.float32)
