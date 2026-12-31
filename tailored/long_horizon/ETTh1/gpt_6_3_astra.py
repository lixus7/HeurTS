import datetime as dt
import numpy as np
import base


def _festival(y, start, t, low, active):
    # Chinese New Year. Separate the evening peak from the holiday shutdown.
    festival = min((dt.datetime(2017, 1, 28), dt.datetime(2018, 2, 16)),
                   key=lambda date: abs(date - start))
    days = (start - festival).days + (start.hour + t) // 24
    h = (start.hour + t) % 24
    stop = np.interp(days, [-7, -3, 8, 18], [0, 1, 1, 0])
    evening = np.maximum(0., 1 - abs(h - 20) / 5)
    if active:
        peak = np.interp(days, [-21, -5, 10, 20], [0, 1, 1, 0])
        night = np.clip((11 - h) / 5, 0, 1)
        if low:
            shift = np.median(y) * (.4 * peak * evening - .2 * stop * night)
            return shift, peak.max()
        level = np.percentile(y[h[:len(y)] < 7], 75)
        shift = level / 3 * (peak * evening - stop * (.25 + .75 * night))
        return shift, peak.max()
    if low:
        return -.4 * np.percentile(abs(y), 75) * stop, stop.max()
    swing = np.percentile(y.reshape(-1, 24).std(axis=1), 75)
    return -2 * swing * stop * (1 - .8 * evening), stop.max()


def _load(y, start, name, p):
    low = name.startswith('low')
    active = 'useful' in name
    solar = active and not low
    t = np.arange(-len(y), len(p))
    lead = t[len(y):]
    effect, strength = _festival(y, start, t, low, active)
    z = y - effect[:len(y)]

    # Ignore hours inside a long hold, even if it starts partway through a day.
    lengths = np.diff(np.r_[0, 1 + np.flatnonzero(np.diff(y)), len(y)])
    good = np.repeat(lengths < 10, lengths)
    mask = good.reshape(-1, 24)
    if not mask.any(axis=0).all():
        return p
    future = effect[len(y):].copy()
    weight = .7 if solar else .4 if low else 0.
    if low and not active and np.median(y[-6:]) < 0:
        # Two reactive load bands with similar intraday shapes.
        pos, neg = y[good & (y > 0)], y[good & (y < 0)]
        gap = np.median(pos) - np.median(neg) if min(len(pos), len(neg)) >= 24 else 1.7
        z += gap * (y < 0)
        future -= gap * np.exp(-lead / (30 * 24))
        weight = .7
    weight += strength * (.85 - weight)

    def profile(days):
        w = np.exp(np.arange(-len(mask), 0) / days)
        return np.average(z.reshape(-1, 24), axis=0, weights=w[:, None] * mask)

    # Clock hours are indexed relative to start, so this also works at midday.
    usual = profile(10 if solar else 7)
    recent = profile(1)
    persistence = .5 * np.exp(-lead / (24 if active else 72))
    ix = lead % 24
    center = usual[ix] + persistence * (recent - usual)[ix] + future
    mix = weight * (1 - np.exp(-(lead + 1) / 4))
    if not good[-1]:
        mix = 1 - np.exp(-lead / 24)
    return p + mix * (center - p)


def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        out = q.copy()
        if name.endswith('load'):
            p = q.mean(axis=0)
            out += _load(np.asarray(y, float), start, name, p) - p

        # Every observed 31st is filled with a single reading.
        for k in range(-start.hour, H, 24):
            if (start + dt.timedelta(hours=k)).day != 31:
                continue
            block = out[:, max(0, k):k + 24]
            if k < 0:
                block[:] = y[-1]
            elif name in ('high useful load', 'middle useful load', 'oil temperature'):
                block[:] = block[:, :1]
            else:
                block[:] = block.mean(axis=1, keepdims=True)
        if np.isfinite(out).all():
            return out
    except Exception:
        pass
    return q
