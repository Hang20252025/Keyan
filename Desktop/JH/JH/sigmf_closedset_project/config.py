import os

# =============================
# 路径配置：按你的电脑修改这里
# =============================
DATA_DIR = r"C:\Users\Lenovo\Desktop\JH\JH\filtered_output_signals"
OUT_DIR = r"C:\Users\Lenovo\Desktop\JH\JH\closedset_outputs"

# =============================
# 数据配置
# =============================
WINDOW_SIZE = 4096
DATA_TYPE = "ci16_le"
SAMPLE_RATE = 50_000_000

# 自动检测有效信号区间
DETECT_WINDOW_SIZE = 4096
DETECT_PROBE_STEP = 500_000          # 每隔多少个复数IQ点检测一次
DETECT_MAX_SEARCH_RATIO = 0.20       # 最多从前/后搜索20%
DETECT_NONZERO_THRESHOLD = 0.95
DETECT_RMS_THRESHOLD = 1e-4
DETECT_GUARD_SAMPLES = 100_000       # 检测到有效信号后，额外留保护距离

# 划分比例
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# split 之间留一点间隔，进一步降低相邻窗口泄漏风险
SPLIT_GAP = WINDOW_SIZE * 10

# 第一版先跑通流程，后面可以改大
SAMPLES_PER_CLASS = {
    "train": 1000,
    "val": 200,
    "test": 200,
}

RANDOM_SEED = 2026

# =============================
# 训练配置
# =============================
NUM_CLASSES_16 = 16
BATCH_SIZE = 128
EPOCHS = 80
LR = 1e-3
WEIGHT_DECAY = 1e-4
NUM_WORKERS = 0       # Windows + PyCharm 建议先用0，稳定后可改成2/4
USE_AMP = True        # 有GPU时使用混合精度
SAVE_BEST_BY = "val_acc_16"

# =============================
# 早停配置
# =============================
EARLY_STOP_PATIENCE = 10
EARLY_STOP_MIN_DELTA = 1e-4

# =============================
# 标签配置
# 训练：16类
# 最终统计：14类
# =============================
CLASS16_NAMES = [
    "station1-A站",
    "station1-B站",
    "station1-C站",
    "station1-D站",
    "station1-E站",

    "station2_转发器1-A站",
    "station2_转发器1-B站",
    "station2_转发器1-C站",
    "station2_转发器1-D站",
    "station2_转发器1-E站",

    "station2_转发器2-A站",
    "station2_转发器2-B站",
    "station2_转发器2-F站",
    "station2_转发器2-G站",
    "station2_转发器2-H站",
    "station2_转发器2-I站",
]

CLASS14_NAMES = [
    "station1-A站",
    "station1-B站",
    "station1-C站",
    "station1-D站",
    "station1-E站",

    "station2-A站",
    "station2-B站",
    "station2-C站",
    "station2-D站",
    "station2-E站",
    "station2-F站",
    "station2-G站",
    "station2-H站",
    "station2-I站",
]

# 16类名称 -> 14类名称
CLASS16_TO_CLASS14_NAME = {
    "station1-A站": "station1-A站",
    "station1-B站": "station1-B站",
    "station1-C站": "station1-C站",
    "station1-D站": "station1-D站",
    "station1-E站": "station1-E站",

    "station2_转发器1-A站": "station2-A站",
    "station2_转发器2-A站": "station2-A站",

    "station2_转发器1-B站": "station2-B站",
    "station2_转发器2-B站": "station2-B站",

    "station2_转发器1-C站": "station2-C站",
    "station2_转发器1-D站": "station2-D站",
    "station2_转发器1-E站": "station2-E站",

    "station2_转发器2-F站": "station2-F站",
    "station2_转发器2-G站": "station2-G站",
    "station2_转发器2-H站": "station2-H站",
    "station2_转发器2-I站": "station2-I站",
}

CLASS16_TO_LABEL = {name: i for i, name in enumerate(CLASS16_NAMES)}
CLASS14_TO_LABEL = {name: i for i, name in enumerate(CLASS14_NAMES)}

CLASS16_TO_14 = {
    CLASS16_TO_LABEL[name16]: CLASS14_TO_LABEL[name14]
    for name16, name14 in CLASS16_TO_CLASS14_NAME.items()
}

def ensure_out_dir():
    os.makedirs(OUT_DIR, exist_ok=True)
