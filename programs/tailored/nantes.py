"""Bicycle counts in Nantes. Fits a regularised flow for the 168 hours of the week, by the riding day on the Paris clock."""
import datetime as dt
from functools import lru_cache
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import nbinom

import base


PARIS = ZoneInfo("Europe/Paris")
PROBS = np.arange(1, 10)[:, None] / 10
WD, HOUR = np.divmod(np.arange(168), 24)
HOUR += 5  # 05:00 to 04:59 on the next day, so rides home after midnight belong to the day before
WEEKEND = WD >= 5
RUSH = ~WEEKEND & np.isin(HOUR, [7, 8, 9, 17, 18, 19])

# Variance of a count = FANO * mean + (CV * mean)^2. Commuting is more regular than weekend outings.
FANO = 1.3
CV = np.select([WEEKEND, RUSH, HOUR >= 21], [.35, .16, .27], default=.22)


@lru_cache(maxsize=16)
def _clock(start, n, H):
    stamp = start.replace(tzinfo=dt.timezone.utc)
    local = [(stamp + dt.timedelta(hours=i)).astimezone(PARIS)
             for i in range(-n, H)]
    hour = np.array([(t.hour - 5) % 24 + 5 for t in local])
    day = np.array([(t - dt.timedelta(hours=5)).date() for t in local])
    weekday = np.array([d.weekday() for d in day])
    age = np.arange(n, -H, -1) / 24
    return day, weekday, hour, age


def _calendar(start, name, n, H):
    day, wd, h, age = _clock(start, n, H)
    card = base.CARD[name]
    # Interpolate the monthly log factors of the starting point over the year. Leisure rides react more to the coming winter.
    months = np.arange(12) * 365.25 / 12 + 15
    doy = start.timetuple().tm_yday - 1 - age
    season = np.interp(doy, months, card['months'], period=365.25)
    scale = np.exp((season - season[n]) * np.where(wd >= 5, 1.6, 1.))

    closed = (day == dt.date(2026, 11, 11)) | (day == dt.date(2026, 12, 25))
    eve = day == dt.date(2026, 12, 24)
    special = closed | eve
    log_factor = np.array([card['days'].get(d, (None, 0))[1] for d in day])
    # During school holidays the offices stay open, and the hours before school in the morning change most.
    school = (wd < 5) & (log_factor < -.08) & ~special
    mult = np.where((h >= 7) & (h <= 8), 1.7, np.where(h >= 15, .8, 1.))
    scale *= np.exp(log_factor * np.where(school, mult, 1.))

    # Armistice Day and Christmas Day take the shape of a Sunday. Christmas Eve takes the shape of a Saturday,
    # keeps some working-day traffic during the day and has fewer rides at dinner time.
    ordinary = 24 * wd + h - 5
    like = np.select([closed, eve], [6, 5], default=wd)
    slot = 24 * like + h - 5
    blend = np.where(eve & (h < 16), .25, 0.)
    scale[eve & (h >= 18) & (h <= 23)] *= .5

    # Past special days do not take part in the fit of normal weeks. After the holidays, holiday samples count less.
    weight = np.exp(-age[:n] / 21)
    weight[special[:n]] = 0.
    if not school[n:].any():
        weight[school[:n]] *= .55
    return slot, scale, weight, ordinary[n:], blend[n:], special[n:]


def _prior():
    # Only the centre for the shrinkage. Commuting on working days, Sundays and weekend nights differ,
    # and every counter can move away from this prior with its own history.
    f = np.ones(168)
    f[(WD == 0) & (HOUR >= 12)] = .9
    f[(WD == 2) & (HOUR == 8)] = .88
    f[(WD == 3) & (HOUR >= 21)] = 1.3
    f[(WD == 4) & RUSH] = .8
    f[(WD == 4) & (HOUR >= 22)] = 1.3
    f[WD == 6] = .8
    f[(WD == 6) & (HOUR <= 9)] = .65
    f[(WD == 6) & (HOUR >= 20)] = .55
    late = HOUR >= 23
    f[late] = np.array([.8, 1., 1.2, .8, 1., 1., .7])[WD[late]]
    return f


@lru_cache(maxsize=1)
def _precision():
    """Prior precision matrix of the log flow. Days of one kind share a curve, and each weekday can deviate smoothly."""
    gap = HOUR[:, None] - HOUR
    # Late nights from Thursday to Saturday form their own group. Working days may have a sharp peak at eight.
    kind = np.where(HOUR >= 23, 2 + np.isin(WD, [3, 4, 5]), WEEKEND)
    same_kind = kind[:, None] == kind
    rough = np.where(WEEKEND, .20, .8)
    common = 2. + 2. * np.exp(-.5 * (gap / 2.5)**2)
    common += np.outer(rough, rough) * (gap == 0)

    same_day = WD[:, None] == WD
    amp = np.select([HOUR >= 22, WEEKEND, WD == 4], [.21, .17, .10], default=.07)
    daily = .5 + np.exp(-.5 * (gap / 2.8)**2) + .35 * np.eye(168)
    cov = common * same_kind + daily * same_day * np.outer(.72 * amp, .72 * amp)
    return np.linalg.inv(cov + .0001 * np.eye(168))


def _fit(y, slot, scale, weight):
    """Robust iterative weighted fit. Gradients and curvatures of the same hour of the week can simply be added."""
    def group(x):
        return np.bincount(slot, weights=x, minlength=168)

    penalty = _precision()
    level = max(np.average(y / scale, weights=weight), .1)
    reference = level * _prior()
    coef = np.log((group(y) + .1 * reference) / (group(scale) + .1) / reference)
    for _ in range(8):
        mu = scale * reference[slot] * np.exp(coef[slot])
        variance = mu * (FANO + CV[slot]**2 * mu)
        residual = (y - mu) / np.sqrt(variance)
        # Huber weights limit the influence of sudden spikes and short outages on the weekly curve.
        robust = np.minimum(1., 1.5 / np.maximum(abs(residual), .01))
        w = weight * robust * mu / variance
        mat = penalty + np.diag(group(w * mu))
        grad = group(w * (y - mu)) - penalty @ coef
        step = np.linalg.solve(mat, grad)
        coef += np.clip(step, -1, 1)
        if np.max(abs(step)) < .001:
            break
    return reference * np.exp(coef), np.diag(np.linalg.inv(mat))


def _forecast(y, H, start, name):
    n = len(y)
    slot, scale, weight, ordinary, blend, special = _calendar(start, name, n, H)
    g = np.flatnonzero(np.isfinite(y) & (weight > 0))
    curve, uncertainty = _fit(y[g], slot[g], scale[g], weight[g])
    j = slot[n:]
    mu = ((1 - blend) * curve[j] + blend * curve[ordinary]) * scale[n:]

    # A negative binomial distribution keeps zeros and whole numbers. Sparse samples and holidays keep more uncertainty.
    cv2 = CV[j]**2 + .48 * uncertainty[j] + .2**2 * special
    size = mu / (FANO - 1 + cv2 * mu)
    return nbinom.ppf(PROBS, size, size / (size + mu))


def predict(y, H, m, freq, start, name):
    try:
        history = np.asarray(y, dtype=float)
        valid = history[np.isfinite(history)]
        if not len(valid):
            return np.zeros((9, H))
        if np.ptp(valid) == 0:
            return np.full((9, H), valid[0])
        q = _forecast(history, H, start, str(name))
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(q, axis=0)
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
