import numpy as np
from scipy.special import ndtri
import base


def _spread(values):
    lo, hi = np.percentile(values, [16, 84])
    return (hi - lo) / 2


def _forecast(y, H, m, name):
    # Work with upward pulses in both channels. Keep the original time grid.
    n = len(y)
    sign = 1 if name.endswith('0') else -1
    x = sign * np.asarray(y, float)
    good = np.isfinite(x) & (x != 0)
    if m != 360 or good.sum() < 2 * m:
        raise ValueError("Need repeated hourly cycles")
    if not good.all():
        x = np.interp(np.arange(n), np.flatnonzero(good), x[good])

    # Match a 15-minute trapezoid to the typical normalized hour. The last
    # complete block ends at the forecast origin, even for truncated histories.
    minute = m // 60
    ramp = 5 * minute
    radius = 3 * ramp // 2
    half_top = ramp // 2
    core = 2 * minute
    lag = np.arange(-radius, radius + 1)
    blocks = x[-(n // m) * m:].reshape(-1, m)
    blocks = blocks - np.median(blocks, axis=1, keepdims=True)
    height = np.percentile(blocks, 96, axis=1, keepdims=True)
    if np.any(height <= 0):
        raise ValueError("Flat hourly block")
    shape = np.median(blocks / height, axis=0)
    window = np.minimum(ramp, radius - abs(lag))
    center = np.convolve(np.pad(shape, radius, mode='wrap'), window, 'valid').argmax()
    phase = (np.arange(-n, H) - center + m // 2) % m - m // 2

    # A jump in the plateau marks a new regime. Include a partial plateau
    # once at least one minute of its core has already been observed.
    peaks = np.flatnonzero(phase[:n] == -core) + core
    peaks = peaks[(peaks >= radius) & (peaks <= n + core - minute)]
    tops = np.array([np.median(x[i-core:i+core+1]) for i in peaks])
    amplitude = np.median(tops) - np.median(x)
    change = np.flatnonzero(abs(np.diff(tops)) > .12 * amplitude)
    cut = peaks[change[-1] + 1] - 2 * ramp if change.size else 0
    current = peaks >= cut
    r = phase[cut:n]
    idle = x[cut:][abs(r) > radius]
    level = np.median(idle)
    high = np.median(tops[current])
    scale = max(_spread(idle), 2 * np.median(abs(np.diff(x))))
    if scale <= 0 or high <= level:
        raise ValueError("No measurable pulse")

    # In dim1 the trough and background move together. Borrow the old
    # depth while the new regime has few background observations.
    if cut and sign < 0:
        old_idle = x[:cut][abs(phase[:cut]) > radius]
        depth = np.median(tops[~current]) - np.median(old_idle)
        level += (high - depth - level) * m / (m + len(idle))

    # Rescale the historical shape for phases that have not recurred yet.
    ref = shape[(center + lag) % m] - np.median(shape)
    ref = level + ref * (high - level) / np.median(ref[abs(lag) <= core])
    inds = peaks[current, None] + lag
    events = np.where(inds < n, x[np.minimum(inds, n - 1)], np.nan)
    profile = np.nanmedian(np.vstack([events, ref]), axis=0)
    if len(events) > 1:
        profile += np.nanmean(np.clip(events - profile, -2*scale, 2*scale), axis=0)

    # Smooth each ramp separately to preserve both corners of the plateau.
    grid = np.full(m, level)
    plateau = abs(lag) < half_top
    for mask, degree in [(lag <= -half_top, 3), (plateau, 1), (lag >= half_top, 3)]:
        z = lag[mask]
        fit = np.polyval(np.polyfit(z, profile[mask], degree), z)
        grid[z] = .75 * fit + .25 * profile[mask]

    err = x[cut:] - grid[r]
    width = np.full(m, scale)
    for part in (lag[plateau], lag[~plateau]):
        width[part] = max(scale, _spread(err[np.isin(r, part)]))

    # A sustained large displacement in dim1 can precede the next trough.
    recent = 3 * minute
    if sign < 0 and abs(np.median(idle[-recent:]) - level) > 4 * scale:
        offset = np.median(err[-recent:])
        grid += offset
        err -= offset

    # Short-lived deviations fade within about ten minutes. Allow extra
    # uncertainty for sparse cycles, especially during the pulse.
    f = phase[n:]
    weight = np.maximum(0, 1 - np.arange(1, H+1) / 55)
    shift = np.mean(np.clip(err[-minute:] / width[r[-minute:]], -2, 2))
    mu = grid[f] + weight * width[f] * shift
    inflation = 1 + (1 + 2 * (abs(f) <= radius)) / len(events)
    sd = width[f] * np.sqrt((1 - .65 * weight**2) * inflation)
    return sign * mu + ndtri(np.arange(1, 10) / 10)[:, None] * sd


def predict(y, H, m, freq, start, name):
    try:
        with np.errstate(divide='raise', invalid='raise', over='raise'):
            q = _forecast(y, H, m, name)
        if q.shape == (9, H) and np.isfinite(q).all() and (np.diff(q, axis=0) >= 0).all():
            return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
