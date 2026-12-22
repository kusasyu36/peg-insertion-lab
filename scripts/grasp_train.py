"""穴・棒の位置と棒の向きを当てる CNN を学習する。Mac の GPU で 10 分ほど。"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from peglab.vision_grasp import SceneNet, decode, encode, to_tensor  # noqa: E402

torch.manual_seed(0)
tr, va, te = (np.load(f"data/{s}.npz") for s in ("g_train", "g_val", "g_test"))


def targets(c):
    return encode(c[:, 0:2], c[:, 2:4], c[:, 4])


Xtr, Ytr = to_tensor(tr["imgs"]), torch.tensor(targets(tr["cfgs"]))
dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print("device", dev, flush=True)
net = SceneNet().to(dev)
EPOCHS = int(os.environ.get("EPOCHS", 30))
opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=EPOCHS * (len(Xtr) // 64 + 1))


def errors(split):
    net.eval()
    X = to_tensor(split["imgs"])
    with torch.no_grad():
        p = torch.cat([net(X[i:i + 256].to(dev)).cpu() for i in range(0, len(X), 256)]).numpy()
    e = decode(p)
    c = split["cfgs"]
    eh = np.linalg.norm(e["hole_xy"] - c[:, 0:2], axis=1) * 1000
    ep = np.linalg.norm(e["peg_xy"] - c[:, 2:4], axis=1) * 1000
    ey = np.degrees(np.abs((e["peg_yaw"] - c[:, 4] + np.pi / 4) % (np.pi / 2) - np.pi / 4))
    return eh, ep, ey


best = 1e9
os.makedirs("models", exist_ok=True)
for ep in range(EPOCHS):
    net.train()
    perm = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), 64):
        idx = perm[i:i + 64]
        x = Xtr[idx].to(dev)
        x = (x * torch.empty(len(x), 1, 1, 1, device=dev).uniform_(0.8, 1.2)
             + torch.empty(len(x), 1, 1, 1, device=dev).uniform_(-0.08, 0.08)).clamp(0, 1)
        loss = F.smooth_l1_loss(net(x), Ytr[idx].to(dev), beta=0.05)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    eh, epg, ey = errors(va)
    score = eh.mean() + epg.mean() + ey.mean()
    print(f"epoch {ep + 1:2d}  穴 {eh.mean():.2f} mm  棒 {epg.mean():.2f} mm  向き {ey.mean():.2f}°", flush=True)
    if score < best:
        best = score
        torch.save({k: v.cpu() for k, v in net.state_dict().items()}, "models/scenenet.pt")

net.load_state_dict(torch.load("models/scenenet.pt", map_location=dev))
for name in ("g_test", "g_test_shift"):
    eh, epg, ey = errors(np.load(f"data/{name}.npz"))
    print(f"{name}: 穴 平均 {eh.mean():.2f} / 95% {np.percentile(eh, 95):.2f} mm、棒 平均 {epg.mean():.2f} mm、向き 平均 {ey.mean():.2f}° / 最大 {ey.max():.2f}°")
