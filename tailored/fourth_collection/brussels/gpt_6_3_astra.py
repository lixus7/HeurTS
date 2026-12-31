"""Brussels cycle counters. Forecast the counts on a local 15-minute grid."""
import datetime as dt
from zoneinfo import ZoneInfo

import numpy as np
from scipy.ndimage import gaussian_filter1d

import base


# Attach the hours after midnight to the previous evening.
_HOUR = 4 + (np.arange(96) + .5) / 4
_PEAK = (np.exp(-.5 * ((_HOUR - 8.5) / 1.6)**2)
         + np.exp(-.5 * ((_HOUR - 17.5) / 1.6)**2))


def _clock(start, n, H):
    zone = ZoneInfo("Europe/Brussels")
    t = start.replace(tzinfo=dt.timezone.utc, minute=0)
    ix = np.arange(-n, H) + start.minute // 15
    hours, rev = np.unique(ix // 4, return_inverse=True)
    offsets = np.array([
        int((t + dt.timedelta(hours=int(h))).astimezone(zone).utcoffset().total_seconds() / 900)
        for h in hours
    ])
    day, slot = np.divmod(ix + offsets[rev] + start.hour * 4 - 16, 96)
    dates = [start.date() + dt.timedelta(days=j)
             for j in range(int(day.min()), int(day.max()) + 1)]
    return dates, day - day.min(), slot


def _clean(y):
    # Gaps of at least eight hours without a cyclist are exceptional even
    # at the quiet sites. Preserve shorter runs of zeros as actual counts.
    y = np.array(y, float)
    edge = np.r_[-1, np.flatnonzero(y > 0), len(y)]
    tail = len(y) - edge[-2] - 1
    if tail < 32 or np.sum(y[-tail:] == 0) < 24:
        tail = 0
    for i in np.flatnonzero(np.diff(edge) > 32):
        y[edge[i] + 1:edge[i + 1]] = np.nan
    return y, tail


def _calendar(dates, name):
    card = base.CARD[name]
    month = card['months']
    # Interpolate the supplied monthly log levels. Leisure trips are
    # more sensitive to the season than regular commuting trips.
    season = np.interp([d.month - 1 + (d.day - .5) / 30.5 for d in dates],
                       np.arange(-.5, 13), np.r_[month[-1], month, month[0]])
    dow = np.array([d.weekday() for d in dates])
    factor = np.ones((len(dates), 96))
    holiday = np.zeros(len(dates), bool)
    for i, d in enumerate(dates):
        if d not in card['days']:
            continue
        like, log_level = card['days'][d]
        if like.sum() > .25:
            # Public holidays and Christmas Eve are evaluated separately.
            holiday[i] = True
        elif dow[i] < 5:
            # The school breaks affect rush hours most strongly.
            if d.month == 10:
                log_level = min(log_level, -.12)
            effect = .8 + .55 * _PEAK - .4 * np.clip((_HOUR - 19) / 4, 0, 1)
            factor[i] = np.exp(log_level * effect)
        else:
            factor[i] = np.exp(log_level)
    factor *= np.exp(season * np.where(dow >= 5, 1.6, 1.05))[:, None]
    return dow, factor, holiday, season


def _holiday_profile(d, name, profiles, season):
    # Use the card's weekday votes directly even when only a few weeks
    # have been seen. A public holiday largely removes the commute peaks.
    like, log_level = base.CARD[name]['days'][d]
    weights = like / like.sum()
    ordinary = profiles[d.weekday()] * np.exp(1.05 * season)
    weekend = (weights @ profiles) * np.exp(1.6 * season)
    if (d.month, d.day) == (12, 24):
        # Part of the morning commute remains, travel winds down early.
        share = np.interp(_HOUR, [4, 9, 13, 18], [.5, .5, .25, 0])
        evening = np.interp(_HOUR, [15, 20, 24], [1, .65, .6])
        return (share * ordinary + (1 - share) * weekend) * np.exp(log_level) * evening
    share = np.clip(1 - like.sum(), .05, .15) if d.weekday() < 5 else .5
    return (share * ordinary + (1 - share) * weekend) * np.exp(log_level)


def _priors():
    # Weak initial day-of-week contrasts in log space. Wednesday has an
    # early school finish, Friday a lighter commute, Fri/Sat later nights.
    h = _HOUR
    late = np.clip((h - 21) / 4, 0, 1)
    early = np.clip((11 - h) / 3, 0, 1)
    z = np.zeros((7, 96))
    z[2] = -.08 * _PEAK + .15 * np.exp(-.5 * (h - 12.5)**2)
    z[3] = .15 * late
    z[4] = -.2 * _PEAK + .6 * late
    z[5] = .15 * early + .5 * late
    z[6] = -z[5]
    return np.exp(z)


def _smooth(a, sigma):
    return gaussian_filter1d(a, sigma, mode='nearest')


def _profiles(x, dow, factor, age):
    out = np.zeros((7, 96))
    prior = _priors()
    for group in (range(5), range(5, 7)):
        weekday = group.start == 0
        use = np.isin(dow, group) & np.isfinite(x).any(axis=1)
        if not use.any():
            raise ValueError("Insufficient history for a weekly profile")
        u = dow[use]
        obs = np.nan_to_num(x[use] / factor[use])
        w = np.exp2(-age[use, None] / 14) * np.isfinite(x[use])
        exposure = np.maximum((w * prior[u]).sum(0), 1.e-6)
        mu = prior[u] * ((w * obs).sum(0) / exposure)
        for _ in range(3):
            # Bound the influence of both unusual days and isolated spikes.
            ratio = ((obs * w).sum(1) + 10) / ((mu * w).sum(1) + 10)
            limit = .23 if weekday else .35
            scale = np.clip(ratio, 1 - limit, 1 + limit) / np.maximum(.1, ratio)
            val = obs * np.minimum(scale[:, None], 1.5)
            sd = np.sqrt(1.3 * mu + (.18 * mu)**2 + 1.5)
            val = np.clip(val, mu - 3 * sd, mu + 3 * sd)

            # Smooth quiet bins more, preserving narrow morning peaks.
            raw = (val * w).sum(0) / exposure
            sm = _smooth(raw, 1.15 if weekday else 1.8)
            strength = np.where((_HOUR >= 7) & (_HOUR < 10), 10, 55) if weekday else 250
            common = raw + (sm - raw) / (1 + sm * exposure / strength)

            # Each weekday gets a smoothed ratio to the pooled curve.
            # Low counts and few repetitions shrink the ratio towards one.
            for k in group:
                wk = w * (u == k)[:, None]
                ref = common * prior[k]
                num = _smooth((val * wk).sum(0), 2.3)
                den = _smooth(ref * wk.sum(0), 2.3)
                shrink = 10 + 1.6 * _smooth(ref, 2.3)
                if k >= 4:
                    shrink *= .5
                out[k] = ref * (num + shrink) / (den + shrink)
            mu = out[u]
    return out


def _recent_level(x, pred, age):
    # Estimate changes in overall activity faster than changes in shape.
    valid = np.isfinite(x)
    residual = np.log((np.nansum(x, axis=1) + 30) / ((pred * valid).sum(1) + 30))
    weight = valid.mean(1) * np.exp2(-age / 4)
    level = np.average(np.clip(residual, -.32, .32), weights=weight)
    last = (age == 1) & (valid.mean(1) > .7)
    shock = np.clip(residual[last][0] - level, -.45, .45) if last.any() else 0.
    decay = np.exp(np.minimum(age, 0) / 1.5)
    return np.exp((.5 + .25 * decay) * level + .3 * shock * decay)


def _quantiles(mu, cv, tail):
    # Negative binomial with variance 1.15*mu + (cv*mu)^2.
    mu = np.maximum(.001, mu)
    over = .15 + cv**2 * mu
    prob = np.arange(1, 10)[:, None] / 10.
    if tail:
        # Mixture with a point mass at zero. Longer outages tend to persist.
        horizon = .25 + np.arange(len(mu)) / 96
        active = -np.expm1(-horizon / (1 + 2.5 * tail / 96))
        prob = 1 - (1 - prob) / active
    # All nine quantiles use the same CDF. By the one-sided Chebyshev
    # bound the 90th percentile is below mean + 4 standard deviations.
    upper = int(np.ceil(np.max(mu + 4 * np.sqrt(mu * (1 + over)))))
    if upper > 2048:
        raise ValueError("Outside the range of the cycle counters")
    k = np.arange(upper + 1, dtype=float)
    r = mu / over
    p = 1 / (1 + over)
    # P(k) / P(k-1) = (k+r-1)(1-p)/k, with P(0) = p**r.
    cdf = k + (r - 1)[:, None]
    cdf *= (1 - p)[:, None]
    cdf[:, 1:] /= k[1:]
    cdf[:, 0] = p**r
    np.cumprod(cdf, axis=1, out=cdf)
    np.cumsum(cdf, axis=1, out=cdf)
    # Nonpositive conditional probabilities fall in the mass at zero.
    return (cdf[None, :, :] < prob[:, :, None]).sum(axis=2).astype(float)


def _forecast(y, H, start, name):
    y, tail = _clean(y)
    dates, day, slot = _clock(start, len(y), H)
    x = np.full((len(dates), 96), np.nan)
    x[day[:-H], slot[:-H]] = y
    age = np.array([(start.date() - d).days for d in dates])
    dow, factor, holiday, season = _calendar(dates, name)
    x[holiday] = np.nan
    profiles = _profiles(x, dow, factor, age)
    pred = profiles[dow] * factor
    cv = np.where(dow >= 5, .27, np.where(dow == 4, .22, .18))
    for i in np.unique(day[-H:]):
        if holiday[i]:
            pred[i] = _holiday_profile(dates[i], name, profiles, season[i])
            cv[i] = .33
    pred *= _recent_level(x, pred, age)[:, None]
    return _quantiles(pred[day[-H:], slot[-H:]], cv[day[-H:]], tail)


def predict(y, H, m, freq, start, name):
    try:
        q = _forecast(y, H, start, name)
        if q.shape == (9, H) and np.isfinite(q).all() and (np.diff(q, axis=0) >= 0).all():
            return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
