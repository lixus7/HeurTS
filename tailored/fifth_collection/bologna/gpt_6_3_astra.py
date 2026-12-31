"""Seven-day forecasts for Bologna's hourly bicycle counters."""
import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
from scipy.special import ndtri

import base


_ROME = ZoneInfo("Europe/Rome")
_Z = ndtri(np.arange(1, 10) / 10)[:, None]


def _clock(start, n, H):
    """Keep UTC indexing, with a separate hour for matching traffic profiles."""
    t = start.replace(tzinfo=dt.timezone.utc) - dt.timedelta(hours=n)
    step = dt.timedelta(hours=1)
    offset = np.array([(t + i * step).astimezone(_ROME).utcoffset().seconds // 3600
                       for i in range(n + H)])
    # In these records the morning peak moves from 04 to 06 UTC at the
    # autumn clock change. A single UTC-to-Rome shift still misses by one.
    day, hour = np.divmod(start.hour + np.arange(-n, H) + 2 * offset, 24)
    return day, hour, offset


def _daylight(doy, hour, offset):
    """Fraction of the hour in daylight or twilight at Bologna."""
    g = 2 * np.pi * (doy - 1) / 365
    dec = (.006918 - .399912*np.cos(g) + .070257*np.sin(g)
           - .006758*np.cos(2*g) + .000907*np.sin(2*g)
           - .002697*np.cos(3*g) + .001480*np.sin(3*g))
    eq = 229.18 * (.000075 + .001868*np.cos(g) - .032077*np.sin(g)
                   - .014615*np.cos(2*g) - .040849*np.sin(2*g)) / 60
    lat = np.deg2rad(44.5)
    arc = (np.sin(np.deg2rad(-.833)) - np.sin(lat)*np.sin(dec)) / (np.cos(lat)*np.cos(dec))
    half = np.arccos(arc) * 12 / np.pi
    noon = 12 + offset - 11.34/15 - eq
    sunrise, sunset = noon - half, noon + half
    return np.clip(np.minimum(hour + 1 - sunrise + .24, sunset - hour + .12), 0, 1)


def _calendar(start, day, hour, card):
    # Group the first hours after midnight with the preceding evening.
    evening = day - (hour < 4)
    weekday = (start.weekday() + evening) % 7
    multiplier = np.ones(len(day))
    special = np.zeros(len(day), bool)
    for date, (votes, log_scale) in card["days"].items():
        match = evening == (date - start.date()).days
        if votes.max() > .5:
            weekday[match] = votes.argmax()
        multiplier[match] = np.exp(log_scale)
        special[match] = votes.max() > .5 or abs(log_scale) > .15
    return weekday, multiplier, special


def _exposure(y, start, day, hour, offset, card, irregular):
    # The seasonal curve is a prior for the change between two dates.
    # The station's own history supplies the absolute rate.
    n = len(y)
    doy = start.timetuple().tm_yday + day
    mid = [15.5, 45, 74.5, 105, 135.5, 166, 196.5, 227.5, 258, 288.5, 319, 349.5]
    season = np.interp(doy, mid, card["months"], period=365.25)
    if irregular:
        return np.ones(len(day))

    def level(lo, hi):
        mask = (hour[:n] >= lo) & (hour[:n] < hi) & np.isfinite(y)
        return y[mask].mean() if mask.any() else 0.

    # Use the evening/afternoon contrast to distinguish near-blackout
    # counters from sites where traffic continues well after dusk.
    dark = np.clip(1.8 * level(20, 22) / max(level(15, 17), 1.), .03, .80)
    light = _daylight(doy, hour, offset)
    return np.exp(.75 * (season - season[n])) * (dark + (1 - dark) * light)


def _weights(a, b, h):
    """Partial pooling within workdays, weekends and late-night groups."""
    work = (a < 5) * np.where((a == 4) != (b == 4), .55, 1.)
    weekend = (a >= 5) * np.where(h < 10, .25, .55)
    w = np.where(b < 5, work, weekend)
    busy_night = ((a == 4) | (a == 5)) == ((b == 4) | (b == 5))
    w = np.where((h < 4) | (h >= 21), np.where(busy_night, 1., .04), w)
    return np.where(a == b, 1.5, w)


def _rate(count, exposure, w, cutoff):
    """Estimate counts per unit exposure, downweighting isolated shocks."""
    def estimate(weight):
        return (weight * count).sum(0) / np.maximum((weight * exposure).sum(0), 1e-8)

    rate = estimate(w)
    for _ in range(4):
        fitted = rate * exposure
        sd = np.sqrt(.5 + fitted + (.15 * fitted)**2)
        rate = estimate(w / np.maximum(1., np.abs(count - fitted) / (cutoff * sd)))

    # Shrink each hour's residual variance toward a count-noise prior.
    # Effective sample size also accounts for uncertainty in the fitted rate.
    fitted = rate * exposure
    residual2 = (count - fitted)**2 / (.5 + fitted + (.15 * fitted)**2)
    size = w.sum(0)**2 / np.maximum((w*w).sum(0), 1e-8)
    scatter = (w * np.minimum(residual2, 6.)).sum(0) / np.maximum(w.sum(0), 1e-8)
    variance = (6 + size * scatter) / (6 + size)
    return rate, variance * (1 + 1 / np.maximum(size, 2))


def _forecast(y, H, start, name):
    n = len(y)
    card = base.CARD[name]
    day, hour, offset = _clock(start, n, H)
    wd, factor, special = _calendar(start, day, hour, card)
    # These two counters have pronounced spikes or shifts in daytime zeros
    # and do not show the common autumn decline.
    irregular = name in ("Manzi", "Orti_II")
    scale = factor * _exposure(y, start, day, hour, offset, card, irregular)

    # One observation per historical day and target hour. Missing counts
    # carry zero weight. Prefer the later reading at a repeated hour.
    h = hour[n:]
    table = np.full((day[n-1] - day[0] + 1, 24), -1, dtype=int)
    valid = np.flatnonzero(np.isfinite(y))
    np.maximum.at(table, (day[valid] - day[0], hour[valid]), valid)
    index = table[:, h]
    ok = index >= 0
    j = np.maximum(index, 0)
    count = np.where(ok, y[j], 0.)
    w = _weights(wd[j], wd[n:], h)
    w *= ok * np.exp2(day[j] / (9. if irregular else 14.))
    w *= np.where(special[j], .2, 1.)
    if name != "Manzi":
        # Prefer the current clock regime. At Manzi one anomalous weekend
        # would otherwise dominate the few available weekend samples.
        w *= np.where(offset[j] == offset[n:], 1., .45)
    w = np.where(w.sum(0) > 0, w, ok.astype(float))
    rate, variance = _rate(count, scale[j], w, 3. if name == "Orti_II" else 1.25)
    mu = rate * scale[n:]

    # On weekends broad daytime peaks allow modest smoothing. Keep the
    # commuter peaks and sharp sunrise/sunset transitions unsmoothed.
    interior = (wd[n:] >= 5) & (h >= 9) & (h <= 16)
    interior[[0, -1]] = False
    delta = .5 * (np.roll(mu, 1) + np.roll(mu, -1)) - mu
    mu += .45 * interior * np.clip(delta, -.3 * mu, .3 * mu)

    rel = {"Manzi": .25, "Orti_II": .42}.get(name, .16)
    sigma = np.sqrt((mu + (rel * mu)**2) * (.2 + .8 * variance))
    sigma *= np.where(special[n:], 1.25, 1.)
    # First-order Poisson skew correction, followed by the counter's grid.
    q = mu + _Z * sigma + (_Z**2 - 1) / 6
    return np.maximum(0., np.rint(q))


def predict(y, H, m, freq, start, name):
    try:
        q = _forecast(np.asarray(y, float), H, start, name)
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(q, axis=0)
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
