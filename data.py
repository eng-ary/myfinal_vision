"""Dataset: one folder per pair with before.jpg, after_aligned.jpg, mask.png."""
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from model import IMAGE_SIZE

LABEL_TO_ID = {"No Change": 0, "Added": 1, "Removed": 2}

to_tensor = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_split(splits_csv, split):
    df = pd.read_csv(splits_csv)
    return df[df["split"] == split].reset_index(drop=True)


def load_pair(data_dir, pair_id, label):
    """Return before (uint8 RGB), after (uint8 RGB) and target (0/1/2), all 256x256."""
    folder = Path(data_dir) / str(pair_id)
    size = (IMAGE_SIZE, IMAGE_SIZE)
    before = Image.open(folder / "before.jpg").convert("RGB").resize(size, Image.Resampling.BILINEAR)
    after = Image.open(folder / "after_aligned.jpg").convert("RGB").resize(size, Image.Resampling.BILINEAR)
    mask = Image.open(folder / "mask.png").convert("L").resize(size, Image.Resampling.NEAREST)
    # The mask file is black/white. The class comes from the pair label.
    target = np.where(np.asarray(mask) > 0, LABEL_TO_ID[label], 0).astype(np.int64)
    return np.asarray(before), np.asarray(after), target


class ChangeDataset(Dataset):
    def __init__(self, frame, data_dir, augment=False, swap=False):
        self.frame, self.data_dir = frame.reset_index(drop=True), data_dir
        self.augment, self.swap = augment, swap

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, i):
        row = self.frame.iloc[i]
        before, after, target = load_pair(self.data_dir, row["pair_id"], row["label"])
        before, after = to_tensor(before.copy()), to_tensor(after.copy())
        target = torch.from_numpy(target)

        if self.augment:  # the same flip for both photos and the mask
            if random.random() < 0.5:
                before, after, target = before.flip(2), after.flip(2), target.flip(1)
            if random.random() < 0.5:
                before, after, target = before.flip(1), after.flip(1), target.flip(0)

        if self.swap and random.random() < 0.5:  # swap time: Added <-> Removed
            before, after = after, before
            target = torch.where(target == 1, 2, torch.where(target == 2, 1, target))

        return before, after, target
