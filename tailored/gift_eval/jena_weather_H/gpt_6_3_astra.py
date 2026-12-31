import datetime
import numpy as np
import base

P = np.arange(1, 10) / 10


def quantiles(x, weight):
    order = np.argsort(x)
    w = weight[order]
    mass = np.cumsum(w)
    return np.interp(P * mass[-1], mass - w / 2, x[order])


def season_weight(lag, delta, H, width):
    # Distance to the middle of the forecast, wrapping around New Year.
    days = lag + H / 48
    dist = np.minimum(days, abs(365.25 - days))
    return np.exp(-.5 * ((dist / 75)**2 + (delta / width)**2))


def radiation(y, start, t, sun, H, b):
    # Fixed UTC+1. Six readings at :00 to :50 have their midpoint at :25.
    utc = start - datetime.timedelta(hours=1, minutes=5)
    light = base._A._sunlight(utc, 3600, t, 50.91, 11.57)
    x, future = light[:-H], light[-H:]
    clean = np.nanmin(y) >= 0
    daylight = np.maximum(b, 0) * (future > 0)
    if clean and H <= 48:
        return daylight

    # Estimate the distribution of transmission well away from the horizon.
    ok = (x > .04) & (y >= 0) & np.isfinite(y)
    ratio = y[ok] / x[ok]
    lag = -t[:-H][ok] / 24
    delta = sun[:-H][ok] - sun[-H:].mean()
    w = season_weight(lag, delta, H, .27)
    recent = np.exp(-lag / 12)
    typical = quantiles(ratio, w + .5 * recent)
    local = quantiles(ratio, recent)
    last = quantiles(ratio, np.exp(-lag))
    h = np.arange(H)
    f = np.exp(-h / 36)
    q = (typical[:, None] + (local - typical)[:, None] * f
         + (last - local)[:, None] * .4 * f**2) * future
    # Negative sensor faults disable base's solar normalization.
    if clean:
        weight = .5 * (1 - np.exp(-np.maximum(h - 48, 0) / 48))
        q = daylight * (1 - weight) + q * weight
    return q


def direction(y, q):
    # Match bearings on a circle, then take ordinary quantiles in degrees.
    h = min(q.shape[1], 48)
    angle = np.deg2rad(y)
    lag = np.array([0, 1, 2, 4, 8])
    i = np.arange(lag.max(), len(y) - h)
    dist = 1 - np.cos(angle[i[:, None] - lag] - angle[-1 - lag])
    score = dist @ np.exp(-lag / 3)
    valid = np.flatnonzero(np.isfinite(score))
    if len(valid) >= 100:
        idx = i[valid[np.argsort(score[valid])[:len(valid) // 20]]]
        sample = y[idx[:, None] + np.arange(1, h + 1)]
        p = np.nanquantile(sample, P, axis=0)
        f = .65 * np.exp(-np.arange(h) / 30)
        q[:, :h] = p * f + q[:, :h] * (1 - f)
    return np.clip(q, 0, 360)


def climate(y, name, day, sun, H, b):
    wind = 'wind' in name
    if wind or name.startswith('carbon'):
        y = np.where(y < 0, np.nan, y)

    # Vapour pressure is nearly exponential in temperature (or dew point).
    sat = name.startswith('saturation')
    moist = name.startswith(('specific', 'actual', 'water vapour concentration'))
    deficit = 'deficit' in name
    key = 'air temperature (degC)' if sat else 'dew point (degC)' if moist else name
    c = base._A._season(base.CARD[key]['months'], day)
    if sat or moist:
        y = np.log(y)
        c *= .067
    elif deficit:
        y = np.log1p(y)
    elif wind:
        c.fill(0)

    # Each column starts at the same hour relative to the forecast origin.
    n = len(y) // 24 * 24
    rows = (y - c[:-H])[-n:].reshape(-1, 24)
    lag = np.arange(len(rows), 0, -1)
    delta = sun[:-H][-n::24] - sun[-H:].mean()
    w = season_weight(lag, delta, H, .45) + .25 * np.exp(-lag / 30)
    cols = []
    for col in rows.T:
        ok = np.isfinite(col)
        cols.append(quantiles(col[ok], w[ok]))
    q = np.array(cols).T
    q = (np.roll(q, 1, 1) + 2 * q + np.roll(q, -1, 1)) / 4
    q = q[:, np.arange(H) % 24] + c[-H:]
    if sat or moist:
        q = np.exp(q)
    elif deficit:
        q = np.maximum(np.expm1(q), 0)

    h = np.arange(1, H + 1)
    if wind:
        f = .75 * (1 - np.exp(-h / 18))
    else:
        # Correct the daily cycle mainly on short days, after two days.
        f = .75 * (1 - np.exp(-np.maximum(0, h - 48) / 48))
        f *= np.clip(.5 - sun[-H:], 0, 1)
    a = b * (1 - f) + q * f
    if moist:
        # More confidence in the seasonal spread than the location.
        a += .5 * (b[4] - a[4])
    if name.startswith('wind direction'):
        return direction(y, a)
    if name.startswith('relative'):
        return np.clip(a, 0, 100)
    return np.maximum(a, 0) if wind or moist or sat or deficit else a


def rain(y, H):
    good = np.isfinite(y)
    age = np.arange(len(y))[::-1]
    w = 1 + 3 * np.exp(-age / (24 * 30))
    q = np.tile(quantiles(y[good], w[good])[:, None], (1, H))
    # Keep the mass at zero and condition the first day on recent wet spells.
    wet = y > 0
    if not wet.any() or not good[-1]:
        return q
    level = wet.astype(int) + (y > np.median(y[wet]))
    recent = np.convolve(wet, np.ones(6), mode='full')[:len(y)] > 0
    match = good & (level == level[-1]) & (recent == recent[-1])
    h = min(24, H)
    idx = np.flatnonzero(match[:-h])
    if len(idx) >= 30:
        p = np.nanquantile(y[idx[:, None] + np.arange(1, h + 1)], P, axis=0)
        f = np.exp(-np.arange(h) / 12)
        q[:, :h] = q[:, :h] * (1 - f) + p * f
    return q


def improve(y, H, start, name, b):
    if 'rain' in name:
        return rain(y, H)
    if name.startswith('air pressure'):
        return b
    t = np.arange(-len(y), H)
    day = start.timetuple().tm_yday - 1 + (start.hour + t) / 24
    sun = np.cos((day - 172) * 2 * np.pi / 365.25)
    if 'radiation' in name:
        return radiation(y, start, t, sun, H, b)
    return climate(y, name, day, sun, H, b)


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        q = improve(np.asarray(y, float), H, start, name, b)
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(q, axis=0)
    except Exception:
        pass
    return b
