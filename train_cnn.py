"""只用开发录像从零训练。作者 杨林。"""
from collections import Counter
from pathlib import Path
import hashlib
import json
import math
import numpy as np
import torch
import torch.nn.functional as F
from rps_hl.recognizers.tiny_cnn import network, background, features, WEIGHTS
from rps_hl.types import ALL_LABELS
from rps_hl.video_io import load_session, validate_session_integrity

SEED = 20261231
EPOCHS = 32


def clips():
    items, labels, split, ids = [], [], [], []
    for i in (1, 2):
        folder, = Path("recordings").glob(f"s{i}_开发_*")
        session = load_session(folder)
        if session.meta["purpose"] != "开发" or session.meta["manifest_session_index"] != i-1:
            raise ValueError("禁止使用非开发场次训练")
        frames = session.read_all_frames()
        validate_session_integrity(session, len(frames))
        bg = background(frames[slice(*session.get_calibration_slice())])
        seen = Counter()
        for t in session.meta["trials"]:
            if not t["valid"]:
                continue
            label = t["label"]
            # Sample the middle of each hold uniformly, one weight per trial.
            lo, hi = t["hold_start_frame"], t["retract_start_frame"]
            indices = lo + (np.linspace(.15, .85, 8)*(hi-lo-1)).round().astype(int)
            items.append(np.stack([features(frames[j], bg) for j in indices]))
            labels.append(ALL_LABELS.index(label))
            split.append(seen[label] == 0)
            seen[label] += 1
            ids.append([folder.name, t["trial_idx"], label, split[-1]])
        if seen != Counter({k: 2 for k in ALL_LABELS}):
            raise ValueError("开发场次需包含每种动作各两段")
        del frames
    return torch.from_numpy(np.stack(items)), torch.tensor(labels), torch.tensor(split), ids


def augment(x):
    n = len(x)
    theta = (torch.rand(n)-.5)*.45
    scale = .78 + .48*torch.rand(n)
    c, s = theta.cos()*scale, theta.sin()*scale
    flip = torch.where(torch.rand(n) < .5, -1., 1.)
    shift = (torch.rand(2, n)-.5)*.32
    a = torch.stack([flip*c, -s, shift[0], flip*s, c, shift[1]], 1).reshape(n,2,3)
    x = F.grid_sample(x, F.affine_grid(a, x.shape, align_corners=False),
                      padding_mode="border", align_corners=False)
    return x*(.6+.8*torch.rand(n,3,1,1)) + .10*torch.randn(n,3,1,1) + .035*torch.randn_like(x)


def fit(x, y, valid=None, epochs=EPOCHS):
    torch.manual_seed(SEED)
    net = network()
    opt = torch.optim.AdamW(net.parameters(), lr=.002)
    history = []
    for e in range(epochs):
        net.train()
        losses = []
        for _ in range(6):
            ix = torch.arange(len(y)).repeat_interleave(24//len(y))
            batch = augment(x[ix, torch.randint(x.shape[1], (len(ix),))])
            opt.zero_grad()
            loss = F.cross_entropy(net(batch), y[ix], label_smoothing=.03)
            loss.backward()
            opt.step()
            losses.append(loss.item())
        row = dict(epoch=e+1, loss=float(np.mean(losses)))
        if valid is not None:
            vx, vy = valid
            net.eval()
            with torch.no_grad():
                logits = net(vx.flatten(0,1)).reshape(len(vy),vx.shape[1],-1).mean(1)
                row.update(val_loss=F.cross_entropy(logits, vy).item(),
                           val_correct=int((logits.argmax(1)==vy).sum()))
        if not all(math.isfinite(v) for v in row.values()):
            raise RuntimeError(row)
        history.append(row)
        if (e+1)%8==0:
            print(row, flush=True)
    return net, history


if __name__ == "__main__":
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    x,y,train,ids = clips()
    print("开发输入",x.shape,"训练/验证片段",int(train.sum()),int((~train).sum()),flush=True)
    _, sweep = fit(x[train], y[train], (x[~train], y[~train]))
    best = min(sweep, key=lambda r:r["val_loss"])
    print("按验证损失选轮次", best, flush=True)
    net, history = fit(x,y,epochs=best["epoch"])
    WEIGHTS.parent.mkdir(exist_ok=True)
    torch.save(dict(state=net.state_dict(), labels=ALL_LABELS), WEIGHTS)
    info = dict(author="杨林", seed=SEED, torch=str(torch.__version__), clips=ids,
                parameters=sum(p.numel() for p in net.parameters()), bytes=WEIGHTS.stat().st_size,
                sha256=hashlib.sha256(WEIGHTS.read_bytes()).hexdigest(),
                selection=best, validation=sweep, refit=history)
    WEIGHTS.with_suffix(".json").write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding="utf8")
    print({k:info[k] for k in ("parameters","bytes","sha256")})
