"""真上のカメラ画像から、穴の中心・棒の中心・棒の向きを同時に当てる CNN。

出力 6 つ: 穴 (x, y)、棒 (x, y)、棒の向き θ を cos 4θ, sin 4θ で表したもの
（四角い棒は 90° 回すと同じ形なので、4θ にすると向きが一意に決まる）。
"""
import numpy as np
import torch
import torch.nn as nn

from .scene_grasp import NOMINAL_HOLE, NOMINAL_PEG

SCALE = 0.03
IMG = 160


class SceneNet(nn.Module):
    def __init__(self):
        super().__init__()

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.features = nn.Sequential(block(3, 16), block(16, 32), block(32, 64), block(64, 64))  # 160 → 10
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 10 * 10, 192), nn.ReLU(), nn.Linear(192, 6))

    def forward(self, x):
        return self.head(self.features(x))


def to_tensor(imgs: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255.0


def encode(hole_xy, peg_xy, yaw):
    hole_xy, peg_xy, yaw = np.atleast_2d(hole_xy), np.atleast_2d(peg_xy), np.atleast_1d(yaw)
    return np.concatenate([(hole_xy - NOMINAL_HOLE) / SCALE, (peg_xy - NOMINAL_PEG) / SCALE,
                           np.cos(4 * yaw)[:, None], np.sin(4 * yaw)[:, None]], axis=1).astype(np.float32)


def decode(y):
    y = np.atleast_2d(y)
    return dict(hole_xy=y[:, 0:2] * SCALE + NOMINAL_HOLE, peg_xy=y[:, 2:4] * SCALE + NOMINAL_PEG,
                peg_yaw=np.arctan2(y[:, 5], y[:, 4]) / 4)


class SceneEstimator:
    def __init__(self, path="models/scenenet.pt"):
        self.net = SceneNet()
        self.net.load_state_dict(torch.load(path, map_location="cpu"))
        self.net.eval()

    @torch.no_grad()
    def __call__(self, imgs: np.ndarray) -> dict:
        out = torch.cat([self.net(to_tensor(imgs[i:i + 256])) for i in range(0, len(imgs), 256)]).numpy()
        return decode(out)
