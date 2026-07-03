import pandas as pd
import torch
from torch.utils.data import Dataset

from sigmf_utils import read_iq_window_ci16, normalize_iq_window, iq_to_two_channels


class SigMFIQDataset(Dataset):
    def __init__(self, index_csv, split, normalize=True):
        self.df = pd.read_csv(index_csv)
        self.df = self.df[self.df["split"] == split].reset_index(drop=True)

        if len(self.df) == 0:
            raise ValueError(f"{index_csv} 中没有 split={split} 的样本")

        self.split = split
        self.normalize = normalize

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]

        data_path = r["data_path"]
        start = int(r["start"])
        window_size = int(r["window_size"])

        iq = read_iq_window_ci16(data_path, start, window_size)

        if self.normalize:
            iq = normalize_iq_window(iq)

        x = iq_to_two_channels(iq)

        y16 = int(r["label_16"])
        y14 = int(r["label_14"])

        return {
            "x": torch.from_numpy(x),                 # [2, L]
            "label_16": torch.tensor(y16).long(),
            "label_14": torch.tensor(y14).long(),
        }
