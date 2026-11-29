"""Shared maths for the Streamlit port of "Inside the Dengue Forecast".

Every number here is computed the same way as in the web lab, so the two agree:
same calm area-week rows, same 2014-2017 training split, same gradient-descent
fit (20,000 steps, eta 0.5), same tie-aware average precision, and the same seeded
(mulberry32, seed 42) paired week bootstrap.
"""
from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent


@dataclass
class Lab:
    areas: list
    weeks: list
    N: np.ndarray          # 35 x T case-location counts
    H: np.ndarray          # 35 x T hotspot flags (3+)
    A: np.ndarray          # 35 x 35 adjacency
    deg: np.ndarray
    label_xy: dict
    geojson: dict
    rows: np.ndarray       # columns: t, i, c, k, y, year
    tr: np.ndarray         # bool mask, training rows 2014-2017
    va: np.ndarray         # bool mask, validation rows 2018-2019
    mu: np.ndarray
    sd: np.ndarray
    cells: list            # 21 boxes: dict(c, k, z, n, pos)
    W: np.ndarray          # (w1, w2, b)


def load() -> Lab:
    core = json.loads((DATA / "dengue_core.json").read_text())
    geo = json.loads((DATA / "planning_areas_2019.geojson").read_text())
    areas = core["areas"]
    n = len(areas)
    N = np.array(core["N"], dtype=int)
    H = (N >= 3).astype(int)
    A = np.zeros((n, n), dtype=int)
    for i, j in core["edges"]:
        A[i, j] = A[j, i] = 1
    weeks = [dt.date.fromisoformat(w) for w in core["weeks"]]
    T = len(weeks)

    rows = []
    for t in range(T - 1):
        if (weeks[t + 1] - weeks[t]).days != 7:
            continue
        hn = A @ H[:, t]
        for i in range(n):
            if H[i, t]:
                continue
            rows.append((t, i, N[i, t], hn[i], H[i, t + 1], weeks[t + 1].year))
    R = np.array(rows, dtype=float)
    yr = R[:, 5]
    tr = (yr >= 2014) & (yr <= 2017)
    va = (yr >= 2018) & (yr <= 2019)
    X = np.c_[np.log1p(R[tr, 2]), R[tr, 3]]
    mu = X.mean(0)
    sd = X.std(0)

    cells = []
    for c in range(3):
        for k in range(7):
            m = tr & (R[:, 2] == c) & (R[:, 3] == k)
            cells.append(dict(c=c, k=k, z=zf(c, k, mu, sd), n=int(m.sum()), pos=int(R[m, 4].sum())))

    lab = Lab(areas, weeks, N, H, A, A.sum(1), core["label_xy"], geo, R, tr, va, mu, sd, cells, np.zeros(3))
    w = np.zeros(3)
    for _ in range(20000):
        w = w - 0.5 * grad_at(lab, w[0], w[1], w[2])
    lab.W = w
    return lab


def zf(c, k, mu, sd):
    return np.array([(np.log1p(c) - mu[0]) / sd[0], (k - mu[1]) / sd[1]])


def sig(z):
    return 1.0 / (1.0 + np.exp(-z))


def _cell_arrays(lab: Lab):
    z = np.array([q["z"] for q in lab.cells if q["n"]])
    n = np.array([q["n"] for q in lab.cells if q["n"]], dtype=float)
    pos = np.array([q["pos"] for q in lab.cells if q["n"]], dtype=float)
    return z, n, pos


def ntr(lab: Lab) -> int:
    return int(lab.tr.sum())


def loss_at(lab: Lab, w1, w2, b, l2=0.0):
    z, n, pos = _cell_arrays(lab)
    p = sig(np.multiply.outer(np.asarray(w1, float), z[:, 0]) + np.multiply.outer(np.asarray(w2, float), z[:, 1]) + b)
    L = -(pos * np.log(p) + (n - pos) * np.log(1 - p)).sum(-1) / ntr(lab)
    return L + l2 / 2 * (np.asarray(w1) ** 2 + np.asarray(w2) ** 2)


def grad_at(lab: Lab, w1, w2, b, l2=0.0):
    z, n, pos = _cell_arrays(lab)
    p = sig(w1 * z[:, 0] + w2 * z[:, 1] + b)
    e = n * p - pos
    N_ = ntr(lab)
    return np.array([(e * z[:, 0]).sum() / N_ + l2 * w1, (e * z[:, 1]).sum() / N_ + l2 * w2, e.sum() / N_])


def descend(lab: Lab, start, eta, l2, steps):
    w = np.array(start, float)
    path = [w.copy()]
    hist = [float(loss_at(lab, w[0], w[1], lab.W[2], l2))]
    for _ in range(steps):
        g = grad_at(lab, w[0], w[1], lab.W[2], l2)
        w = np.clip(w - eta * g[:2], -50, 50)
        path.append(w.copy())
        hist.append(float(loss_at(lab, w[0], w[1], lab.W[2], l2)))
    return np.array(path), np.array(hist)


def _sym_eig(M):
    vals, vecs = np.linalg.eigh(M)
    o = np.argsort(-vals)
    return vals[o], vecs[:, o]


def pca(lab: Lab):
    z, n, _ = _cell_arrays(lab)
    C = (z * n[:, None]).T @ z / ntr(lab)
    vals, vecs = _sym_eig(C)
    return dict(r=C[0, 1] / np.sqrt(C[0, 0] * C[1, 1]), vals=vals, vecs=vecs,
                sigma=np.sqrt(vals * ntr(lab)), bound=vals[0] / 4, safe_eta=8 / vals[0])


def hessian(lab: Lab, w1, w2, b):
    z, n, _ = _cell_arrays(lab)
    p = sig(w1 * z[:, 0] + w2 * z[:, 1] + b)
    wt = n * p * (1 - p)
    Hm = (z * wt[:, None]).T @ z / ntr(lab)
    vals, vecs = _sym_eig(Hm)
    return dict(vals=vals, vecs=vecs, mean_s=wt.sum() / ntr(lab))


def hessian3(lab: Lab):
    z, n, _ = _cell_arrays(lab)
    p = sig(z @ lab.W[:2] + lab.W[2])
    wt = n * p * (1 - p)
    Z3 = np.c_[z, np.ones(len(z))]
    return np.sort(np.linalg.eigvalsh((Z3 * wt[:, None]).T @ Z3 / ntr(lab)))


# ---------- validation scoring ----------
def score_model(lab: Lab, R):
    z = np.c_[(np.log1p(R[:, 2]) - lab.mu[0]) / lab.sd[0], (R[:, 3] - lab.mu[1]) / lab.sd[1]]
    return z @ lab.W[:2]


def ap(y, s):
    """Tie-aware average precision, identical to the lab's JS (ties form one step)."""
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    o = np.argsort(-s, kind="stable")
    y, s = y[o], s[o]
    tp = np.cumsum(y)
    fp = np.cumsum(1 - y)
    ends = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]
    tp, fp = tp[ends], fp[ends]
    pos = y.sum()
    if pos == 0:
        return float("nan"), np.zeros((0, 2))
    Rc = tp / pos
    Pr = tp / (tp + fp)
    return float(np.sum(np.diff(np.r_[0, Rc]) * Pr)), np.c_[Rc, Pr]


def five_alerts(lab: Lab, k=5):
    """Five alerts a week on 2018-19 validation; ties broken alphabetically."""
    R = lab.rows
    sM = score_model(lab, R)
    sB = R[:, 2]
    out = {}
    for name, s in (("model", sM), ("rule", sB)):
        tp = al = 0
        for t in np.unique(R[lab.va, 0]):
            idx = np.flatnonzero(lab.va & (R[:, 0] == t))
            pick = sorted(idx, key=lambda j: (-s[j], R[j, 1]))[:k]
            al += len(pick)
            tp += int(R[pick, 4].sum())
        out[name] = (tp, al)
    out["positives"] = int(R[lab.va, 4].sum())
    return out


class Mulberry32:
    """Same generator as the lab's JS, so seed 42 gives the same resamples."""
    M = 0xFFFFFFFF

    def __init__(self, seed=42):
        self.s = seed & self.M

    def __call__(self):
        M = self.M
        self.s = (self.s + 0x6D2B79F5) & M
        s = self.s
        t = ((s ^ (s >> 15)) * (1 | s)) & M
        t = (((t + (((t ^ (t >> 7)) * (61 | t)) & M)) & M) ^ t) & M
        return ((t ^ (t >> 14)) & M) / 4294967296


def bootstrap(lab: Lab, B=1000, seed=42):
    R = lab.rows
    va = np.flatnonzero(lab.va)
    weeks = sorted(set(R[va, 0].astype(int)))
    sM_all = score_model(lab, R)
    pre = []
    for t in weeks:
        idx = va[R[va, 0] == t]
        pre.append((R[idx, 4], sM_all[idx], R[idx, 2]))
    rng = Mulberry32(seed)
    out = []
    while len(out) < B:
        pick = [pre[int(rng() * len(pre))] for _ in range(len(pre))]
        y = np.concatenate([p[0] for p in pick])
        if not y.any():
            continue
        m = np.concatenate([p[1] for p in pick])
        b = np.concatenate([p[2] for p in pick])
        out.append(ap(y, m)[0] - ap(y, b)[0])
    return np.array(out)


def quantile(a, p):
    s = np.sort(a)
    i = (len(s) - 1) * p
    lo = int(np.floor(i))
    hi = min(lo + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (i - lo)


def abbr(name: str) -> str:
    parts = name.split(" ")
    return "".join(p[0] for p in parts) if len(parts) > 1 else name[:3]


def title(name: str) -> str:
    return name.title()
