"""真上のカメラ画像から穴の中心 (x, y) を当てる小さな CNN。"""
import numpy as np
import torch
import torch.nn as nn

from .scene import NOMINAL_HOLE

SCALE = 0.03   # 出力は (位置 - だいたいの位置) / 3 cm


class HoleNet(nn.Module):
    def __init__(self):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 16), block(16, 32), block(32, 64), block(64, 64))  # 128 → 8
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 8 * 8, 128), nn.ReLU(), nn.Linear(128, 2))

    def forward(self, x):
        return self.head(self.features(x))


def to_tensor(imgs: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255.0


def xy_to_target(xy):
    return (np.asarray(xy) - NOMINAL_HOLE) / SCALE


def target_to_xy(t):
    return np.asarray(t) * SCALE + NOMINAL_HOLE


class HoleEstimator:
    def __init__(self, path="models/holenet.pt"):
        self.net = HoleNet()
        self.net.load_state_dict(torch.load(path, map_location="cpu"))
        self.net.eval()

    @torch.no_grad()
    def __call__(self, img: np.ndarray) -> np.ndarray:
        return target_to_xy(self.net(to_tensor(img[None]))[0].numpy())
