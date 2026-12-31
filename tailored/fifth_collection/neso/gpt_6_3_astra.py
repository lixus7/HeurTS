"""Half-hourly NESO regional carbon intensity, indexed in UTC."""
import numpy as np
import base

_Q = np.arange(1, 10) / 10
_DAY = 48


def _quantiles(values, weights):
    """One weighted empirical distribution per row of weights."""
    order = np.argsort(values)
    w = weights[:, order]
    p = (np.cumsum(w, axis=1) - .5 * w) / w.sum(axis=1, keepdims=True)
    z = values[order]
    return np.array([np.interp(_Q, row, z) for row in p]).T


def _by_slot(values, dist, weight, bandwidth):
    w = np.exp(-.5 * (dist / bandwidth) ** 2) * weight
    w = .6 * w / w.sum(1, keepdims=True) + .4 * weight / weight.sum()
    return _quantiles(values, w)


def _sparse(y, H, dist, slot, weight):
    # Retain the atom at zero. Pool nearby times and all hours because
    # even several weeks can contain very few non-zero episodes.
    q = _by_slot(y, dist, weight, 4)[:, slot]
    # For the first hours, condition on the state at the origin.
    if y[-1] == 0:
        match = (y == 0).astype(float)
    else:
        match = (y > 0) * np.exp(-.5 * (np.log1p(y) - np.log1p(y[-1])) ** 2)
    for h in range(1, min(H, 24) + 1):
        w = match[:-h] * weight[h:]
        if w.sum() < 4:
            break
        short = _quantiles(y[h:], w[None, :])[:, 0]
        q[:, h-1] += (1 - h / 24) * (short - q[:, h-1])
    return np.rint(q)


def _profile(x, local, dist, weight, start, name):
    # Solar production tracks UTC, demand tracks London wall time.
    # Estimate the midday depression against morning, evening and night.
    n = len(x)
    slot = local % _DAY
    sun = base._A._sunlight(start, 1800, np.arange(len(local)) - n, 53, -2)
    daily = x.reshape(-1, _DAY).mean(axis=0)
    peak = .5 * (daily[12:16].mean() + daily[33:38].mean())
    depth = max(0., .6 * peak + .4 * daily[:9].mean() - daily[21:27].mean())
    noon = sun[:n].reshape(-1, _DAY)[:, 23:25].mean()
    solar = .8 * depth * sun / max(noon, .05)
    z = x + solar[:n]

    kernel = np.exp(-.5 * (dist / 1.6) ** 2) * weight
    avg = kernel @ z / kernel.sum(1)
    weekend = ((local // _DAY + start.weekday()) % 7 >= 5).astype(float)
    gap = np.zeros(_DAY)
    for flag in (0, 1):
        w = kernel * (weekend[:n] == flag)
        gap += (2 * flag - 1) * (w @ z) / w.sum(1)

    # A few windy days can dominate the sample weekend contrast.
    # Shrink toward a smaller load, particularly during morning pickup.
    hour = np.arange(_DAY) / 2
    prior = -z.std() * (.25 + .5 * np.exp(-.5 * ((hour - 8) / 3) ** 2))
    gap = .4 * gap + .6 * prior

    # Use the source calendar's holiday weights and log scale factors.
    scale = np.ones(len(local) - n)
    future = weekend[n:]
    for date, (like, effect) in base.CARD.get(name, {}).get('days', {}).items():
        day = (date - start.date()).days
        mask = local[n:] // _DAY == day
        future[mask] += (1 - future[mask]) * sum(like[5:])
        scale[mask] = np.exp(effect)
    return avg[slot] + (weekend - 2/7) * gap[slot] - solar, scale


def _overnight(x, steps):
    # Use observed changes from near midnight instead of extrapolating
    # a daytime error distribution back into the night.
    i = np.arange(len(x) - steps)
    i = i[np.abs((i + 1 + 24) % _DAY - 24) <= 3]
    d = ((x[i] - x[-1]) / max(x.std(), 1e-6)) ** 2
    w = np.exp(-.35 * (d - d.min()))
    return np.array([x[-1] + _quantiles(x[i+h] - x[i], w[None, :])[:, 0]
                     for h in range(1, steps+1)]).T


def _forecast(y, H, start, name):
    n = len(y)
    t = np.arange(-n, H)
    off = base._A._offsets(start, 1800, -n, H, 'UTC', 'Europe/London')
    local = t + (off / 1800).astype(int)
    slot = local % _DAY
    dist = (np.arange(_DAY)[:, None] - slot[:n] + 24) % _DAY - 24
    weight = np.exp2(t[:n] / (_DAY * 14))
    if (y[-28 * _DAY:] == 0).mean() > .6:
        return _sparse(y, H, dist, slot[n:], weight), None

    # Allow more room for new highs when the upper tail is diffuse.
    # The inverse transform reduces the spread near either endpoint.
    top = y.max()
    cap = top + max(2 * (top - np.quantile(y, .95)), .1 * y.std(), 2.)
    x = np.arcsin((2 * y - cap) / (cap + 8))
    profile, scale = _profile(x, local, dist, weight, start, name)
    e = x - profile[:n]
    noise = _by_slot(e, dist, weight, 2.8)[:, slot[n:]]
    # Persistence decays on a 16-hour timescale. Restore the full
    # historical residual spread as the current weather loses relevance.
    h = np.arange(1, H + 1)
    rho = np.exp(-h / 32)
    last = .7 * e[-1] + .3 * e[-4:].mean()
    pred = profile[n:] + last * rho + noise * np.sqrt(1 - rho ** 2)
    steps = min(30, H)
    overnight = _overnight(x, steps)
    blend = np.clip((30 - h[:steps]) / 18, 0, 1)
    pred[:, :steps] += blend * (overnight - pred[:, :steps])
    pred = (cap + (cap + 8) * np.sin(np.clip(pred, -np.pi/2, np.pi/2))) / 2
    return np.clip(pred * scale, 0, cap), cap


def predict(y, H, m, freq, start, name):
    try:
        a = np.asarray(y, float)
        n = len(a) // _DAY * _DAY
        good = np.flatnonzero(np.isfinite(a))
        if n < 7 * _DAY or len(good) < .9 * len(a) or good[-1] < len(a) - 3:
            raise ValueError("Insufficient recent data")
        z = np.interp(np.arange(len(a)-n, len(a)), good, a[good])
        q, cap = _forecast(z, H, start, name)
        if q.shape != (9, H) or not np.isfinite(q).all():
            raise ValueError("Invalid forecast")
    except Exception:
        return base.base(y, H, m, freq, start, name)
    if cap is not None:
        b = base.base(y, H, m, freq, start, name)
        q = .65 * q + .35 * np.minimum(b, cap)
    return np.sort(np.maximum(q, 0), axis=0)
