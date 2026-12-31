"""M4 Quarterly, two years ahead."""
import numpy as np
from scipy.special import ndtri
import base


_Z = ndtri(np.arange(1, 10) / 10.0)[:, None]


def _adjust(y, q):
    # Compare complete years so that a seasonal peak is not read as growth.
    scale = np.mean(np.abs(y[4:] - y[:-4]))
    spread = np.mean(q[8] - q[0])
    if scale <= 0 or spread <= 0:
        return q
    level = y[-4:].mean()
    rise = (level - y[-8:-4].mean()) / scale
    slope = (q[4, 4:].mean() - q[4, :4].mean()) / 4

    # Shrink the extrapolated slope toward modest growth. After a sharp
    # rise, preserve a projected reversal instead of lifting the forecast.
    target = min(0.01 * level, scale / 6)
    delta = target - slope
    if delta > 0:
        delta *= np.clip(2 - rise, 0, 1)

    # A narrow band relative to historical annual changes suggests that
    # more of those changes are predictable. Limit both corrections jointly.
    confidence = np.clip(1 - spread / (4 * scale), -1, 1)
    drift = 0.4 * delta + confidence * scale / 16
    h = np.arange(1, 9)
    shift = np.clip(drift, -spread / 32, spread / 32) * h

    # Half of the original quantile shape, half a smooth diffusion band.
    sigma = np.mean(q[7] - q[1]) / (2 * _Z[7, 0])
    smooth = q[4] + sigma * np.sqrt(h / 4) * _Z
    return np.maximum(0, (q + smooth) / 2 + shift)


def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        x = np.asarray(y, dtype=float)
        if H != 8 or m != 4 or len(x) < 8 or not np.all(x > 0):
            return q
        out = _adjust(x, q)
        if out.shape == (9, H) and np.isfinite(out).all():
            return np.sort(out, axis=0)
    except Exception:
        pass
    return q
