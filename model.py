"""LSTM model with two heads: direction classification (down/flat/up)
and expected forward return regression."""
import numpy as np
import torch
import torch.nn as nn

from config import HIDDEN_SIZE, NUM_LAYERS, DROPOUT


class TrendLSTM(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.norm = nn.BatchNorm1d(n_features)
        self.lstm = nn.LSTM(n_features, HIDDEN_SIZE, NUM_LAYERS,
                            batch_first=True, dropout=DROPOUT)
        self.head_dir = nn.Sequential(
            nn.Linear(HIDDEN_SIZE, 32), nn.ReLU(), nn.Dropout(DROPOUT),
            nn.Linear(32, 3))
        self.head_ret = nn.Sequential(
            nn.Linear(HIDDEN_SIZE, 32), nn.ReLU(),
            nn.Linear(32, 1))

    def forward(self, x):                     # x: [B, T, F]
        b, t, f = x.shape
        x = self.norm(x.reshape(-1, f)).reshape(b, t, f)
        out, _ = self.lstm(x)
        h = out[:, -1]
        return self.head_dir(h), self.head_ret(h).squeeze(-1)


def train_model(X, y, fwd, epochs, lr, batch_size, device="cpu", init_state=None,
                sample_weights=None, verbose=True):
    """Walk-forward friendly trainer. Returns (model, val_metrics)."""
    n = len(X)
    split = int(n * 0.85)
    Xt, yt, ft = X[:split], y[:split], fwd[:split]
    Xv, yv, fv = X[split:], y[split:], fwd[split:]

    model = TrendLSTM(X.shape[-1]).to(device)
    if init_state is not None:
        model.load_state_dict(init_state)
    # class balancing
    counts = np.bincount(yt, minlength=3).astype(np.float32)
    w = torch.tensor((counts.sum() / np.maximum(counts, 1)), dtype=torch.float32)
    ce = nn.CrossEntropyLoss(weight=w.to(device))
    mse = nn.MSELoss()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)

    Xt_ = torch.tensor(Xt, device=device)
    yt_ = torch.tensor(yt, dtype=torch.long, device=device)
    ft_ = torch.tensor(ft, device=device)
    sw = None if sample_weights is None else torch.tensor(
        sample_weights[:split], dtype=torch.float32, device=device)

    best, best_acc = None, -1
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xt_))
        for i in range(0, len(perm), batch_size):
            idx = perm[i:i + batch_size]
            logits, ret = model(Xt_[idx])
            if sw is not None:
                loss_dir = (nn.functional.cross_entropy(
                    logits, yt_[idx], weight=w.to(device), reduction="none") * sw[idx]).mean()
            else:
                loss_dir = ce(logits, yt_[idx])
            loss = loss_dir + 10.0 * mse(ret, ft_[idx])
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()
        acc, _, _ = evaluate(model, Xv, yv, fv, device)
        if acc > best_acc:
            best_acc, best = acc, {k: v.clone() for k, v in model.state_dict().items()}
        if verbose and (ep + 1) % 10 == 0:
            print(f"    epoch {ep+1}/{epochs} val_acc={acc:.3f}")
    model.load_state_dict(best)
    acc, conf_acc, hit = evaluate(model, Xv, yv, fv, device)
    return model, {"val_acc": round(acc, 4), "confident_acc": round(conf_acc, 4),
                   "directional_hit": round(hit, 4), "val_n": len(Xv)}


@torch.no_grad()
def evaluate(model, X, y, fwd, device="cpu"):
    """Returns (accuracy, accuracy@confidence>0.5, directional hit-rate on nonflat)."""
    model.eval()
    logits, ret = model(torch.tensor(X, device=device))
    p = torch.softmax(logits, -1).cpu().numpy()
    pred = p.argmax(-1)
    acc = float((pred == y).mean()) if len(y) else 0.0
    conf = p.max(-1) > 0.5
    conf_acc = float((pred[conf] == y[conf]).mean()) if conf.any() else 0.0
    nz = pred != 1
    hit = float(((pred[nz] == 2) == (fwd[nz] > 0)).mean()) if nz.any() else 0.0
    return acc, conf_acc, hit


@torch.no_grad()
def predict_one(model, window, device="cpu"):
    """window: [T, F] -> (probs[3], expected_return)."""
    model.eval()
    x = torch.tensor(window[None], device=device, dtype=torch.float32)
    logits, ret = model(x)
    return torch.softmax(logits, -1)[0].cpu().numpy(), float(ret[0])


def saliency(model, window, device="cpu"):
    """Gradient x input attribution per feature (summed over time, last 10 bars
    weighted double). Returns dict feature_index -> signed importance."""
    model.eval()
    x = torch.tensor(window[None], device=device, dtype=torch.float32, requires_grad=True)
    logits, _ = model(x)
    p = torch.softmax(logits, -1)[0]
    score = p[2] - p[0]                    # bullishness
    score.backward()
    g = (x.grad[0] * x[0]).detach().cpu().numpy()   # [T, F]
    g[-10:] *= 2.0
    return g.sum(axis=0)                   # [F] signed contribution to bullishness
