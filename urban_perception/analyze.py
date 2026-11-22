"""Rank labels by how much predicted brain signal they drive.

Three label formats are read from data/labels, per video.

<video>_shares.csv  from the video-scene-labeling skill. One row per frame with the
                    share of view of each class in percent (frame, time_s, classes...).
<video>_labels.csv  from the same skill. One row per region per frame. Used when there
                    is no shares file, by summing share_pct per class and frame.
<video>.csv         hand-written intervals with columns start,end,label in seconds.
"""
from pathlib import Path

import numpy as np
import pandas as pd

TR = 1.0  # TRIBE v2 outputs one prediction per second
RIDGE = 0.1  # shrinkage. Shares of view sum to 100, so plain least squares is unstable.
NOT_CLASSES = {"frame", "time_s", "Unclassified"}


def label_matrix(labels, times, names):
    """Intervals -> (T, L) matrix. 1 where a label interval overlaps a time step."""
    X = np.zeros((len(times), len(names)))
    for j, name in enumerate(names):
        for row in labels[labels.label == name].itertuples():
            X[(times + TR > row.start) & (times < row.end), j] = 1
    return X


def shares_matrix(shares, times, names):
    """Shares per frame -> (T, L) mean share of view per second, in percent.

    Seconds with no labelled frame are NaN and get left out of the fit.
    """
    if "time_s" in shares:
        sec = shares["time_s"].to_numpy(float)
    else:  # short-clip export has frame numbers only. Assume it spans the whole video.
        sec = shares["frame"].to_numpy(float) * (times.max() + TR) / (shares["frame"].max() + 1)
    idx = np.searchsorted(times, sec, side="right") - 1
    ok = (idx >= 0) & (sec < times[idx.clip(0)] + TR)
    values = shares.reindex(columns=names, fill_value=0.0).to_numpy(float)
    per_second = pd.DataFrame(values[ok]).groupby(idx[ok]).mean()
    X = np.full((len(times), len(names)), np.nan)
    X[per_second.index] = per_second.to_numpy()
    return X


def read_labels(stem, labels_dir):
    """Find the labels of one video. Skill outputs are preferred over hand-written ones."""
    d = Path(labels_dir)
    if (d / f"{stem}_shares.csv").exists():
        return pd.read_csv(d / f"{stem}_shares.csv")
    if (d / f"{stem}_labels.csv").exists():  # one row per region, summed to shares per frame
        regions = pd.read_csv(
            d / f"{stem}_labels.csv", usecols=["frame", "time_s", "class", "share_pct"]
        )
        return regions.pivot_table(
            index=["frame", "time_s"], columns="class", values="share_pct",
            aggfunc="sum", fill_value=0.0,
        ).reset_index()
    if (d / f"{stem}.csv").exists():
        return pd.read_csv(d / f"{stem}.csv")


def load(preds_dir="outputs/preds", labels_dir="data/labels"):
    """Load every video that has both predictions and labels.

    Returns X (seconds, labels) in percent, centred per video, Y z-scored signal,
    label names and the mean percent of each label.
    """
    pairs = []
    for npz in sorted(Path(preds_dir).glob("*.npz")):
        lab = read_labels(npz.stem, labels_dir)
        if lab is not None:
            pairs.append((np.load(npz), lab))
    if not pairs:
        raise FileNotFoundError("No video has both predictions and labels.")
    is_intervals = lambda lab: "label" in lab.columns
    names = sorted(set().union(*(
        set(lab.label) if is_intervals(lab) else set(lab.columns) - NOT_CLASSES
        for _, lab in pairs
    )))

    X, Y, raw = [], [], []
    for data, lab in pairs:
        times = data["times"]
        if is_intervals(lab):
            x = label_matrix(lab, times, names) * 100  # percent of the second on screen
        else:
            x = shares_matrix(lab, times, names)
        keep = ~np.isnan(x).any(1)
        x, y = x[keep], data["preds"][keep].astype(np.float64)
        y = (y - y.mean(0)) / (y.std(0) + 1e-8)  # z-score per vertex, per video
        raw.append(x)
        X.append(x - x.mean(0))  # centring per video acts as a per-video intercept
        Y.append(y)
    X, Y, raw = np.vstack(X), np.vstack(Y), np.vstack(raw)

    varies = X.std(0) > 1e-9
    if not varies.all():
        print("Dropped, never changes:", [n for n, v in zip(names, varies) if not v])
    names = [n for n, v in zip(names, varies) if v]
    return X[:, varies], Y, names, raw[:, varies].mean(0)


def rank(X, Y, names, mean_pct=None, n_perm=200, seed=0):
    """Joint ridge model of all labels. Returns ranking table and betas (L, V).

    Each label is scaled to unit variance, so a beta is the change in signal (in SD)
    for a one SD increase of that label, with the other labels held constant.
    """
    X = (X - X.mean(0)) / X.std(0)
    A = np.linalg.inv(X.T @ X + RIDGE * len(X) * np.eye(X.shape[1]))
    betas = A @ (X.T @ Y)
    strength = np.abs(betas).mean(1)

    # Null by circular time shift, which keeps the autocorrelation of the labels.
    rng = np.random.default_rng(seed)
    null = np.empty((n_perm, len(names)))
    for i in range(n_perm):
        shift = rng.integers(10, max(11, len(X) - 10))
        null[i] = np.abs(A @ (np.roll(X, shift, 0).T @ Y)).mean(1)
    p = (1 + (null >= strength).sum(0)) / (1 + n_perm)

    table = pd.DataFrame(
        {
            "label": names,
            "mean_pct": np.nan if mean_pct is None else np.round(mean_pct, 2),
            "strength": strength,  # mean |beta| over cortex
            "net": betas.mean(1),  # sign shows net activation or suppression
            "p_value": p,
        }
    ).sort_values("strength", ascending=False, ignore_index=True)
    return table, betas


def run(preds_dir="outputs/preds", labels_dir="data/labels", out_dir="outputs"):
    X, Y, names, mean_pct = load(preds_dir, labels_dir)
    print(f"{len(X)} seconds, {len(names)} labels, {Y.shape[1]} vertices")
    table, betas = rank(X, Y, names, mean_pct)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "label_ranking.csv", index=False)
    np.savez_compressed(out_dir / "betas.npz", betas=betas.astype(np.float32), labels=names)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 0.4 * len(table) + 1))
    ax.barh(table.label[::-1], table.strength[::-1], color="#333")
    ax.set_xlabel("Mean |beta| over cortex (SD of signal per SD of label)")
    fig.tight_layout()
    fig.savefig(out_dir / "label_ranking.png", dpi=150)
    print(table.to_string(index=False))
    return table
