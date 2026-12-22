"""穴の位置を当てる CNN を学習する。CPU で数分。"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from peglab.vision import HoleNet, target_to_xy, to_tensor, xy_to_target  # noqa: E402

torch.manual_seed(0)
tr, va, te = (np.load(f"data/{s}.npz") for s in ("train", "val", "test"))
Xtr, Ytr = to_tensor(tr["imgs"]), torch.tensor(xy_to_target(tr["xy"]), dtype=torch.float32)
Xva, Xte = to_tensor(va["imgs"]), to_tensor(te["imgs"])

dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("device", dev)
net = HoleNet().to(dev)
opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
EPOCHS = int(os.environ.get("EPOCHS", 25))
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=EPOCHS * (len(Xtr) // 64 + 1))


def err_mm(X, xy):
    net.eval()
    with torch.no_grad():
        p = torch.cat([net(X[i:i + 256].to(dev)).cpu() for i in range(0, len(X), 256)]).numpy()
    e = np.linalg.norm(target_to_xy(p) - xy, axis=1) * 1000
    return e


best = 1e9
os.makedirs("models", exist_ok=True)
for ep in range(EPOCHS):
    net.train()
    perm = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), 64):
        idx = perm[i:i + 64]
        x = Xtr[idx].to(dev)
        # 明るさとコントラストを少し変える（照明の違いに強くする）
        x = (x * torch.empty(len(x), 1, 1, 1, device=dev).uniform_(0.8, 1.2) + torch.empty(len(x), 1, 1, 1, device=dev).uniform_(-0.08, 0.08)).clamp(0, 1)
        loss = F.smooth_l1_loss(net(x), Ytr[idx].to(dev), beta=0.05)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    e = err_mm(Xva, va["xy"])
    print(f"epoch {ep + 1:2d}  val 誤差 平均 {e.mean():.2f} mm  95% {np.percentile(e, 95):.2f} mm", flush=True)
    if e.mean() < best:
        best = e.mean()
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, "models/holenet.pt")

net.load_state_dict(torch.load("models/holenet.pt", map_location=dev))
e = err_mm(Xte, te["xy"])
print(f"test 誤差 平均 {e.mean():.2f} mm  中央 {np.median(e):.2f} mm  95% {np.percentile(e, 95):.2f} mm  最大 {e.max():.2f} mm")
