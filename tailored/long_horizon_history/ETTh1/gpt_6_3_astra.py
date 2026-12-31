import datetime as dt
import numpy as np
import base

D = 24
YEAR = 365
CNY = dt.datetime(2017, 1, 28), dt.datetime(2018, 2, 16)
R = 14
_cache = {}


def _valid(y):
    runs = np.diff(np.r_[0, 1 + np.flatnonzero(np.diff(y)), len(y)])
    return np.repeat(runs < 10, runs)


def _history(past, name):
    saved = _cache[past['key']]
    if name not in saved:
        y = past['series'][name].astype(float)
        days = y.reshape(-1, D)
        ok = _valid(y).reshape(days.shape).all(1)
        if 'useful' in name:
            # Triangular windows centred on last year's calendar days.
            kernel = R + 1 - abs(np.arange(-R, R + 1))
            count = np.convolve(ok, kernel)

            def smooth(v):
                return np.stack([np.convolve(x * ok, kernel) for x in v.T], 1) / count.clip(1)[:, None]

            mean = smooth(days)
            sd = np.sqrt(np.maximum(smooth(days**2) - mean**2, 0))
            saved[name] = past['first'][name], mean, sd, count
        else:
            med = np.median(days[ok], axis=1)
            pos, neg = med[med > 0], med[med < 0]
            gap = np.median(pos) - np.median(neg) if neg.size and pos.size else 0.
            saved[name] = gap, y[-30 * D:] < 0
    return saved[name]


def _annual(x, start, name, past, lead, low, sigma):
    first, curve, sd, count = _history(past, name)
    day, h = divmod(start.hour + lead, D)
    distance = abs((start - CNY[1]).days + day)
    shift = (CNY[1] - CNY[0]).days - YEAR
    offset = np.rint(shift * np.clip(2 - distance / 30, 0, 1)).astype(int)
    i = (start - first).days + day - YEAR - offset + R
    j = i.clip(0, len(curve) - 1)
    w = np.minimum(1., count[j] / (R**2 / 2)) * (i == j)
    if low:
        s = sd[j, h]
        w *= np.minimum(1, 2 * sigma[lead % D] / np.where(s > 0, s, np.inf))
    else:
        w *= np.clip((abs(h - 12) - 4) / 3, 0, 1)
    return x + .7 * w * (curve[j, h] - x) * (1 - np.exp(-lead / (4 * D)))


def _holiday(y, start, t, low, active):
    festival = min(CNY, key=lambda d: abs(d - start))
    day, h = divmod(start.hour + t, D)
    d = (start - festival).days + day
    stop = np.interp(d, [-10, -4, 7, 20], [0, 1, 1, 0])
    evening = np.maximum(0, 1 - abs(h - 20) / 5)
    night = np.clip((10 - h) / 4, 0, 1)
    if active:
        peak = np.interp(d, [-20, -5, 10, 20], [0, 1, 1, 0])
        if low:
            shift = np.median(y) * (.5 * peak * evening - .25 * stop * night)
        else:
            level = np.quantile(y[h[:len(y)] < 7], .75)
            shift = level * (.5 * peak * evening - .4 * stop * (.25 + .75 * night))
        return shift, peak.max()
    if low:
        amp = .4 * np.quantile(abs(y), .75)
        return -amp * stop * (1 - .5 * evening), stop.max()
    swing = np.quantile(y.reshape(-1, D).std(1), .75)
    return -swing * stop * (2 + night - 2 * evening), stop.max()


def _solar(start, lead, profile):
    h = (start.hour + lead) % D
    angle = np.cos((h - 12) * np.pi / 12)
    now = start.timetuple().tm_yday

    def light(day):
        return np.maximum(0, angle - .25 * np.cos((day + 10) * 2 * np.pi / YEAR))

    return .7 * np.ptp(profile) * (light(now - 10) - light(now + lead / D))


def _load(y, start, name, p, past):
    low = name.startswith('low')
    active = 'useful' in name
    solar = active and not low
    t = np.arange(-len(y), len(p))
    lead = t[len(y):]
    ix = lead % D
    good = _valid(y)
    mask = good.reshape(-1, D)
    if not mask.any(0).all():
        return p
    effect, strength = _holiday(y, start, t, low, active)
    z = y - effect[:len(y)]
    future = effect[len(y):].copy()

    # Switching on the low side also shifts the high-side reactive load.
    if not active and not name.startswith('middle'):
        gap, band = _history(past, 'low useless load')
        if low:
            v = y[good]
            pos, neg = v[v > 0], v[v < 0]
            if min(pos.size, neg.size) >= D:
                gap = np.median(pos) - np.median(neg)
            band = y < 0
            on = np.median(v[-5:]) < 0
        else:
            # The companion meter is only available through midnight.
            on = band[-5:].mean() > .5
            band = np.r_[band[start.hour:], np.repeat(on, start.hour)]
        z += gap * band
        if on:
            # A switch usually persists for days. Fade faster after a long run.
            decay = 20 * D * min(1, 1.5 - band[good].mean())
            future -= gap * np.exp(-(lead / decay)**1.5)

    w = np.exp(t[:len(y):D, None] / (D * (10 if solar else 7)))
    rows = z.reshape(mask.shape)
    usual = np.average(rows, axis=0, weights=w * mask)
    if active:
        sigma = None
        if low:
            # Occasional overnight spikes pull the mean above the typical load.
            values = np.where(mask, rows, np.nan)
            med = np.nanmedian(values, axis=0)
            sigma = np.nanstd(values, axis=0)
            night = (np.arange(D) + start.hour) % D < 8
            spikes = night & (sigma > np.median(sigma[~night]))
            usual += .25 * spikes * np.minimum(0, med - usual)
        recent = np.average(rows, axis=0, weights=mask * np.exp(t[:len(y):D, None] / D))
        delta = .5 * (recent - usual)[ix] * np.exp(-lead / D)
        if solar:
            delta += _solar(start, lead, usual)
        weight = .7
    else:
        # Estimate the recent level separately from the daily shape.
        resid = z - usual[t[:len(y)] % D]
        offset = np.average(resid, weights=good * np.exp(t[:len(y)] / (D if low else 12)))
        delta = (1 - strength) * offset * np.exp(-lead / (D * (4 if low else 14)))
        weight = .85 if low else .4
    mix = (weight + strength * (.85 - weight)) * (1 - np.exp(-(lead + 1) / 4))
    if not good[-1] and active:
        mix = 1 - np.exp(-lead / D)
    elif solar and not mask[-3:].all():
        mix = np.maximum(mix, .85)
    x = p + mix * (usual[ix] + delta + future - p)
    if active:
        x = _annual(x, start, name, past, lead, low, sigma)
    return x


def predict(y, H, m, freq, start, name, past):
    q = base.base(y, H, m, freq, start, name)
    try:
        key = past['key']
        if key not in _cache:
            _cache.clear()
            _cache[key] = {}
        if not name.endswith('load') and not (start.day == 31 and start.hour):
            return q
        out = q.copy()
        if name.endswith('load'):
            p = q.mean(0)
            out += _load(np.asarray(y, float), start, name, p, past) - p
        # All seven meters repeat a single reading on the 31st.
        for k in range(-start.hour, H, D):
            if (start + dt.timedelta(hours=k)).day != 31:
                continue
            block = out[:, max(0, k):k + D]
            if k < 0:
                block[:] = y[-1]
            elif name.startswith('low') or 'useless' in name:
                block[:] = block.mean(1, keepdims=True)
            else:
                block[:] = block[:, :1]
        if np.isfinite(out).all():
            return out
    except Exception:
        pass
    return q
