"""Quarter-hour predictive distributions for Montréal bicycle counters."""
import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
from scipy.ndimage import gaussian_filter1d

import base


def _grid(start, n, horizon):
    """UTC positions -> local service days (04:00 to 03:45) and slots."""
    steps = np.arange(-n, horizon)
    hours, inverse = np.unique(steps // 4, return_inverse=True)
    utc = start.replace(tzinfo=dt.timezone.utc)
    zone = ZoneInfo("America/Toronto")
    offsets = [(utc + dt.timedelta(hours=int(h))).astimezone(zone).utcoffset()
               for h in hours]
    local = steps + np.array([int(t.total_seconds() / 900) for t in offsets])[inverse]
    day, slot = np.divmod(local + start.hour * 4 + start.minute // 15 - 16, 96)
    dates = [start.date() + dt.timedelta(days=i)
             for i in range(int(day.min()), int(day.max()) + 1)]
    return day - day.min(), slot, dates


def _history(y, rows, slots, days):
    # Average the two observations of a repeated quarter-hour in autumn.
    sums = np.zeros((days, 96))
    count = np.zeros_like(sums)
    valid = np.isfinite(y)
    idx = rows[valid], slots[valid]
    np.add.at(sums, idx, y[valid])
    np.add.at(count, idx, 1)
    return sums / np.maximum(count, 1), count > 0


def _calendar(dates, today, card):
    # Reuse the baseline's station-specific annual curve, on the log scale.
    doy = np.array([d.timetuple().tm_yday - .5 for d in dates])
    curve = base._A._season(card["months"], doy)
    scale = np.exp(curve - curve[today])
    weekday = np.array([d.weekday() for d in dates])
    for i, date in enumerate(dates):
        if date in card["days"]:
            like, log_factor = card["days"][date]
            if like[6] > .65:
                weekday[i] = 6
            scale[i] *= np.exp(log_factor)

    # Pool weekdays to learn the station's actual peak heights and timing.
    # Use modest within-week adjustments for commuting and late outings.
    hour = 4.125 + np.arange(96) / 4
    rush = (np.exp(-.5 * ((hour - 8) / 1.45)**2) +
            np.exp(-.5 * ((hour - 17) / 1.2)**2))
    night = np.clip((hour - 19) / 5, 0, 1)
    factors = np.array([1 - .10 * rush - .10 * night, 1 + .05 * rush,
                        1 + .04 * rush, 1 + .35 * night,
                        1 - .31 * rush + .06 * night,
                        1.05 - .10 * night, .95 - .10 * night])
    w = weekday[:, None]
    weekend = np.where(hour < 21, w >= 5, (w == 4) | (w == 5))
    return scale[:, None] * factors[weekday], weekend, rush


def _profile(values, have, exposure, weekend, rush, today):
    age = today - np.arange(len(values))
    weights = np.exp(-age[:, None] / 14) * have
    normalized = values / exposure
    observed = gaussian_filter1d(values, 3, axis=1)
    fitted = np.zeros_like(values)

    for is_weekend in (False, True):
        mask = weekend == is_weekend
        w = weights * mask
        if not np.all(w.sum(axis=0) > 0):
            raise ValueError("Insufficient history for this day type")

        # A broad local window distinguishes sustained dips and surges from
        # individual zeros. Reduce their influence on the ordinary-day shape.
        first = np.average(normalized, axis=0, weights=w)
        expected = gaussian_filter1d(first * exposure * have, 3, axis=1)
        ratio = (observed + .5) / (expected + .5)
        w *= np.minimum(1, 1.9 / ratio)**2 * np.minimum(1, ratio / .6)
        profile = np.average(normalized, axis=0, weights=w)

        if is_weekend:
            smooth = gaussian_filter1d(profile, 1.85, mode="nearest")
        else:
            fine = gaussian_filter1d(profile, .65, mode="nearest")
            broad = gaussian_filter1d(profile, 1.4, mode="nearest")
            smooth = rush * fine + (1 - rush) * broad
        fitted += mask * exposure * smooth
    return fitted


def _nb_mass(mu, cv, length):
    # Negative binomial, with extra variation from group arrivals at low
    # volumes and multiplicative variation in the day's traffic level.
    size = 1 / (cv**2 + .25 / np.maximum(1, mu))
    p = mu / (mu + size)
    pmf = np.empty((length, len(mu)))
    pmf[0] = np.exp(size * np.log1p(-p))
    k = np.arange(1, length)[:, None]
    pmf[1:] = (1 + (size - 1) / k) * p
    return np.cumprod(pmf, axis=0, out=pmf)


def _quantiles(mu):
    # Mix a low-traffic scenario with ordinary conditions. The weighted
    # mean remains mu. Invert the mixture CDF on nonnegative integers.
    top = float(mu.max())
    length = int(2 * top + 5 * np.sqrt(top) + 16)
    if length > 2048:
        raise ValueError("Count outside the expected range")
    mass = (.20 * _nb_mass(.40 * mu, .30, length) +
            .80 * _nb_mass(1.15 * mu, .24, length))
    cdf = np.cumsum(mass, axis=0)
    if np.any(cdf[-1] < .9):
        raise ValueError("Insufficient count support")
    return np.array([(cdf < p).sum(axis=0) for p in np.arange(1, 10) / 10],
                    dtype=float)


def _forecast(y, H, start, name):
    n = len(y)
    row, slot, dates = _grid(start, n, H)
    values, have = _history(y, row[:n], slot[:n], len(dates))
    today = row[n]
    exposure, weekend, rush = _calendar(dates, today, base.CARD[name])
    fitted = _profile(values, have, exposure, weekend, rush, today)
    return _quantiles(fitted[row[n:], slot[n:]])


def predict(y, H, m, freq, start, name):
    try:
        q = _forecast(np.asarray(y, dtype=float), H, start, name)
        if q.shape == (9, H) and np.isfinite(q).all() and (np.diff(q, axis=0) >= 0).all():
            return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
