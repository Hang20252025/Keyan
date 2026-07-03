# SigMF 闭集识别 Baseline 工程

## 功能

这套代码完成：

1. 扫描滤波后的 `.sigmf-data` / `.sigmf-meta`
2. 自动解析文件名，建立 16 类训练标签和 14 类最终输出标签
3. 自动检测每个文件的有效信号起止位置，跳过前后无信号片段
4. 生成 `file_inventory.csv`
5. 按有效时间段划分 train / val / test
6. 均衡抽样生成 `dataset_index.csv`
7. 使用 1D-CNN 训练 16 分类闭集识别模型
8. 测试时输出：
   - 16 类 Accuracy
   - 16 类混淆矩阵
   - 16 类每类识别率
   - 14 类 Accuracy
   - 14 类混淆矩阵
   - 14 类每类识别率
   - t-SNE 特征分布图

## 目录结构

把这些 `.py` 文件放到你的工程目录，例如：

```text
C:\Users\DELL\Desktop\JH\sigmf_closedset_project
```

然后把 `config.py` 里面的路径改成你的真实路径。

## 运行顺序

### 1. 安装依赖

```bash
conda activate torch_env
pip install numpy pandas matplotlib scikit-learn tqdm
```

PyTorch 你已经装好了，不需要重复装。

### 2. 修改 config.py

重点修改：

```python
DATA_DIR = r"C:\Users\DELL\Desktop\JH\filtered_output_signals"
OUT_DIR = r"C:\Users\DELL\Desktop\JH\closedset_outputs"
```

### 3. 生成文件清单

```bash
python build_file_inventory.py
```

输出：

```text
closedset_outputs/file_inventory.csv
closedset_outputs/class_summary.csv
```

先打开这两个 CSV 检查标签是否正确。

### 4. 生成样本索引

```bash
python build_dataset_index.py
```

输出：

```text
closedset_outputs/dataset_index.csv
closedset_outputs/dataset_summary.csv
```

### 5. 训练模型

```bash
python train.py
```

输出：

```text
closedset_outputs/best_model.pth
closedset_outputs/train_log.csv
closedset_outputs/train_curve.png
```

### 6. 测试评估

```bash
python evaluate.py
```

输出：

```text
closedset_outputs/eval_metrics.json
closedset_outputs/confusion_matrix_16.png
closedset_outputs/confusion_matrix_14.png
closedset_outputs/per_class_accuracy_16.csv
closedset_outputs/per_class_accuracy_14.csv
closedset_outputs/tsne_16.png
closedset_outputs/tsne_14.png
```
