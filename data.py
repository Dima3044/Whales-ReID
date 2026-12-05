import os
import glob
from torch.utils.data import Dataset
from PIL import Image


class WhaleReIDDataset(Dataset):
    def __init__(self, img_dir, transform=None, relabel=True):
        self.img_paths = sorted(glob.glob(os.path.join(img_dir, '*.jpg')))
        self.transform = transform

        pids = {int(os.path.basename(p).split('_')[0]) for p in self.img_paths}
        self.pid2label = (
            {pid: i for i, pid in enumerate(sorted(pids))}
            if relabel else {pid: pid for pid in pids}
        )

        self.labels, self.video_ids = [], []
        for p in self.img_paths:
            parts = os.path.basename(p).split('_')
            pid, cam = int(parts[0]), int(parts[1][1:])
            self.labels.append(self.pid2label[pid])
            self.video_ids.append(f"{pid}_c{cam}")

        self.targets = self.labels

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, idx):
        img = Image.open(self.img_paths[idx]).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img, self.labels[idx], self.video_ids[idx]
