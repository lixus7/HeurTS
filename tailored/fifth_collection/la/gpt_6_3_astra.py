"""Los Angeles daily service requests, forecast one district at a time."""
from datetime import date, timedelta

import numpy as np
import base


_PROBS = np.arange(1, 10) / 10
_Z = np.array([-1.28155, -.84162, -.52440, -.25335, 0.,
               .25335, .52440, .84162, 1.28155])


def _weekly(y, first, special):
    # Align the columns to the forecast week. Dates already label LA days.
    n = len(y)
    x = np.full((n + 6) // 7 * 7, np.nan)
    x[-n:] = y
    for day in special:
        k = (day - first).days
        if -n <= k < 0:
            x[k] = np.nan
    return x.reshape(-1, 7)


def _ordinary(x, first, months):
    # Keep the baseline's mild seasonal prior in the weekday estimator too.
    # Interpolate the log multipliers between the middle of each month.
    def season(offset):
        d = first + timedelta(days=offset)
        return d.month - 1 + (d.day - 15.5) / 30.5

    grid = [season(i) for i in range(-x.size, 7)]
    curve = np.interp(grid, np.arange(12), months, period=12)
    x = x * np.exp(curve[-7:] - curve[:-7].reshape(x.shape))
    # Big upward spikes distort a weekday's mean for weeks. Use a smooth
    # outlier weight around its median, on the scale of a count residual.
    med = np.nanmedian(x, axis=0)
    age = np.arange(len(x))[::-1, None]
    delta = (x - med) / (4 * np.sqrt(med))
    weight = 2 ** (-age / 6) * np.exp(-0.5 * delta**2)
    level = np.nansum(weight * x, axis=0) / np.nansum(weight, axis=0)

    # Pool the recent change across weekdays, limiting any one day's impact.
    r = np.clip(x / level - 1, -.12, .12)
    w = 2 ** (-age / .75) * level * np.isfinite(r)
    shift = np.nansum(w * r) / w.sum()
    return level * (1 + .65 * shift)


def _holiday(day, first, y, mu, med):
    """Estimate closures from earlier holidays, relative to their usual days."""
    def col(d):
        return (d - first).days % 7

    def ratio(month, number):
        d = date(2026, month, number)
        k = (d - first).days
        if -len(y) <= k < 0 and np.isfinite(y[k]):
            return np.clip(y[k] / med[col(d)], .35, 1.1)
        return None

    md = (day.month, day.day)
    normal = mu[col(day)]
    fri = mu[(4 - first.weekday()) % 7]
    sat = mu[(5 - first.weekday()) % 7]
    observed = ratio(7, 3)
    fourth = ratio(7, 4)
    if observed is None or fourth is None:
        return None
    if md == (9, 6):  # Sunday of a long weekend
        sunday = ratio(7, 5)
        if sunday is not None:
            return normal * (sunday + np.sqrt(fourth)) / 2
    if md == (9, 7):  # Labor Day, compare with the July holiday Friday
        return observed * (.75 * fri + .25 * normal)
    if md == (10, 12):
        return normal * (1 + observed) / 2
    if md == (11, 11):  # Veterans Day
        october = ratio(10, 12)
        if october is not None:
            return normal * (.6 * october + .4 * observed)
    if md == (11, 27):
        return fri * observed
    if md in ((11, 26), (12, 25)):
        # Fewer active services on a major holiday. On Christmas the
        # Thanksgiving count is already known and provides a closer analogue.
        quiet = .75 * sat * fourth + .25 * fri * observed
        if md == (12, 25):
            k = (date(2026, 11, 26) - first).days
            if -len(y) <= k < 0 and np.isfinite(y[k]):
                quiet = .4 * quiet + .6 * np.clip(y[k], .4 * quiet, 1.6 * quiet)
        return quiet
    return None


def _bursts(x):
    # District 1 has sustained runs of large additive counts. Estimate the
    # quieter weekday pattern first, then pool excesses across weekdays.
    low = np.nanquantile(x, .15, axis=0)
    excess = (x - low).ravel()
    ok = np.isfinite(excess)
    age = np.arange(len(excess))[::-1][ok]
    excess = excess[ok]
    order = np.argsort(excess)

    def weights(half_life):
        w = 2 ** (-age / half_life)
        return w / w.sum()

    def quantiles(w):
        v = w[order]
        return np.interp(_PROBS, np.cumsum(v) - .5 * v, excess[order])

    recent, long = weights(2), weights(28)
    # Average a mixture of regimes with a smoothed estimate of each quantile.
    mixed = quantiles(.7 * recent + .3 * long)
    smooth = .7 * quantiles(recent) + .3 * quantiles(long)
    return low + .5 * (mixed + smooth)[:, None]


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        if H != 7 or m != 7 or len(y) < 42:
            return b
        first = start.date()
        y = np.asarray(y, dtype=float)
        card = base.CARD[str(name)]
        special = set(card['days'])
        special.add(date(2026, 9, 6))
        x = _weekly(y, first, special)
        if np.min(np.isfinite(x).sum(axis=0)) < 4:
            return b
        days = [first + timedelta(days=i) for i in range(H)]
        if str(name) == '1':
            q = .7 * _bursts(x) + .3 * b
            for i, day in enumerate(days):
                if day in special:
                    q[:, i] = b[:, i]
        else:
            med = np.nanmedian(x, axis=0)
            if np.any(med <= 0):
                return b
            mu = _ordinary(x, first, card['months'])
            root = np.sqrt(mu)
            local = mu + 2 * root * _Z[:, None]
            # Give robust estimates extra influence when the base is high:
            # the conspicuous historical outliers are mostly upward.
            w = .6 + .3 * np.tanh((b[4] - mu) / root)
            q = b + w * (local - b)
            for i, day in enumerate(days):
                if day not in special:
                    continue
                center = _holiday(day, first, y, mu, med)
                if center is not None:
                    sigma = np.sqrt(4 * center + (.14 * center)**2)
                    h = center + sigma * _Z
                    q[:, i] = .8 * h + .2 * b[:, i]
                elif (day.month, day.day) in ((10, 13), (11, 12)):
                    q[:, i] = .5 * (local[:, i] + b[:, i])
                else:
                    q[:, i] = b[:, i]
        if np.isfinite(q).all():
            return np.maximum(q, 0)
    except Exception:
        return b
    return b
