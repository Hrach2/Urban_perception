"""Synthetic checks. Run with: python -m pytest tests"""
import numpy as np
import pandas as pd

from urban_perception.analyze import label_matrix, rank, shares_matrix


def test_intervals_strong_label_ranks_first():
    rng = np.random.default_rng(0)
    T, V = 300, 500
    times = np.arange(T, dtype=float)
    labels = pd.DataFrame(
        {
            "start": [20, 120, 220, 60, 160, 90],
            "end": [40, 140, 240, 80, 180, 110],
            "label": ["greenery"] * 3 + ["traffic"] * 2 + ["blank_wall"],
        }
    )
    names = sorted(labels.label.unique())
    X = label_matrix(labels, times, names)
    assert X[:, names.index("greenery")].sum() == 60

    Y = rng.normal(size=(T, V))
    Y[:, :200] += 2.0 * X[:, [names.index("greenery")]]
    Y[:, :200] += 0.5 * X[:, [names.index("traffic")]]

    table, betas = rank(X, Y - Y.mean(0), names, n_perm=100)
    assert betas.shape == (3, V)
    assert list(table.label) == ["greenery", "traffic", "blank_wall"]
    assert table.p_value[0] < 0.05
    assert table.p_value[2] > 0.05


def test_shares_from_labeling_skill():
    """Per-frame shares of view that sum to 100, as the video-scene-labeling skill writes."""
    rng = np.random.default_rng(1)
    T, V, fps = 200, 400, 15
    times = np.arange(T, dtype=float)
    frames = np.arange(T * fps)
    slow = lambda: np.convolve(rng.normal(size=len(frames)), np.ones(150) / 150, "same")
    green, cars = 20 + 60 * slow(), 10 + 30 * slow()
    shares = pd.DataFrame(
        {
            "frame": frames,
            "time_s": frames / fps,
            "Tree leaves": green,
            "Cars": cars,
            "Building facade": 95 - green - cars,
            "Unclassified": 5.0,
        }
    )
    names = ["Building facade", "Cars", "Tree leaves"]
    X = shares_matrix(shares, times, names)
    assert X.shape == (T, 3) and not np.isnan(X).any()
    assert np.isclose(X[3, 2], green[45:60].mean())
    # Without time_s the frames are spread over the video length. Same result.
    assert np.allclose(X, shares_matrix(shares.drop(columns="time_s"), times, names))
    # Frames covering only the first half leave the rest NaN.
    assert np.isnan(shares_matrix(shares[shares.time_s < 100], times, names)[100:]).all()

    Y = rng.normal(size=(T, V))
    Y[:, :150] += 0.3 * (X[:, [2]] - X[:, [2]].mean())
    table, _ = rank(X, Y - Y.mean(0), names, n_perm=100)
    assert table.label[0] == "Tree leaves"
    assert table.p_value[0] < 0.05
