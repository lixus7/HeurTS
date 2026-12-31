"""Hourly Norwegian traffic counts. All profiles use Oslo civil time."""
import datetime as dt
from functools import lru_cache
from zoneinfo import ZoneInfo

import numpy as np
from scipy.special import ndtri
import base


_Z = ndtri(np.arange(1, 10) / 10)[:, None]
# Dirdal, Venabygd, Hjerkinn, Hundtorptunnelen, Elvål and Soggemoen.
_RURAL = {'02152V319799', '12644V1060112', '24919V1060630',
          '44161V2411262', '73168V705238', '77722V249572'}
_RETAIL = {'00000V1702725', '68392V2574613'}


@lru_cache(maxsize=16)
def _clock(n, H, start):
    oslo = ZoneInfo('Europe/Oslo')
    utc = start.replace(tzinfo=dt.timezone.utc)
    ts = [(utc + dt.timedelta(hours=k)).astimezone(oslo) for k in range(-n, H)]
    d = np.array([(t.date() - start.date()).days for t in ts])
    h = np.array([t.hour for t in ts])
    # Sunday is row zero, Saturday row six.
    w = (d + start.weekday() + 1) % 7
    return d, w, h


def _weeks(y, H, start):
    n = len(y)
    d, w, h = _clock(n, H, start)
    # Work backwards in complete local days. Average the repeated autumn hour.
    take = (d[:n] < 0) & np.isfinite(y) & (y >= 0)
    idx = ((-d[:n][take] - 1) // 7, w[:n][take], h[:n][take])
    sums = np.zeros(((-d.min() + 6) // 7, 7, 24))
    num = np.zeros_like(sums)
    np.add.at(sums, idx, y[take])
    np.add.at(num, idx, 1)
    x = np.divide(sums, num, out=np.full_like(sums, np.nan), where=num > 0)
    age = np.arange(len(x))[:, None]
    date = (start.date().toordinal() - 7 * (age + 1)
            + (np.arange(7) - start.weekday() - 1) % 7)
    return x, date, (w[n:], h[n:])


def _smooth(x):
    a = np.pad(x, ((0, 0), (1, 1)), mode='edge')
    return (a[:, :-2] + 2*x + a[:, 2:]) / 4


def _profile(x, date, retail):
    # Compare same weekdays to the latest week. Trust large coherent changes
    # more than small fluctuations in the weekly level.
    ok = np.isfinite(x)
    covered = ok.any(axis=0)
    if covered.sum() < 7 * 20:
        raise ValueError('insufficient history')
    volume = np.nansum(x, axis=2)
    good = ok.sum(2) >= 21
    ratios = volume / np.maximum(volume[0], 1)
    change = np.zeros(len(x))
    for i in range(1, len(x)):
        use = good[i] & good[0]
        if use.sum() >= 2:
            change[i] = np.log(np.clip(np.median(ratios[i, use]), .45, 2.2))
    shift = change * (.55 + .4 * np.minimum(1, abs(change) / .25))
    z = 2 * np.sqrt(x * np.exp(-shift[:, None, None]) + .375)
    # If an hour is missing across every week, interpolate just that slot
    # from the other hours of its day, without filling individual lost weeks.
    for w in np.flatnonzero(~covered.all(axis=1)):
        seen = np.flatnonzero(covered[w])
        if len(seen) < 12:
            raise ValueError('insufficient coverage for weekday')
        missing = np.flatnonzero(~covered[w])
        z[0, w, missing] = np.interp(missing, seen, np.nanmedian(z[:, w][:, seen], 0))
        ok[0, w, missing] = True

    # Autumn school holidays span two different weeks across counties.
    weight = np.where(date <= dt.date(2026, 10, 11).toordinal(), .5, 1.)
    if retail:
        # Keep shopping Sundays out of the ordinary Sunday template.
        weight[:, 0] *= np.where(date[:, 0] >= dt.date(2026, 12, 6).toordinal(), .05, 1.)
        weight[date == dt.date(2026, 11, 27).toordinal()] *= .3
    weight *= 2. ** (-np.arange(len(x))[:, None] / 2)
    center = np.nanmedian(z, axis=0)
    dev = abs(z - center) / (1 + .035 * center)
    weights = weight[:, :, None] * ok / np.fmax(1., dev / 1.6)
    weights /= weights.sum(0)
    u = np.nansum(weights * z, axis=0)
    sq = (weights**2).sum(0)
    var = np.nansum(weights * (z-u)**2, axis=0) / np.maximum(1 - sq, .01)
    return u, sq, var


def _typical(u, sq):
    # Weekdays share rush hours. Pool noisy differences between days more
    # strongly than sustained differences. Give Friday more independence.
    common = u[1:5].mean(0)
    diff = u[1:6] - common
    trend = _smooth(_smooth(diff))
    noise = np.sqrt(sq[1:6]) * (1 + common * .02)
    noise[-1] *= .44
    signal = trend**2 + .3 * diff**2
    share = signal / (signal + .55 * noise**2)
    v = u.copy()
    v[1:6] = common + share * (.27 * diff + .73 * trend)

    # Gentle smoothing at count-noise scale, preserving sharp peak edges.
    limit = np.sqrt(sq) * 1.5
    limit[1:5] *= .52
    for _ in range(2):
        delta = _smooth(v) - v
        v += .4 * delta / (1 + (delta / limit)**2)
    return np.maximum(0., v**2 / 4 - .375)


def _spread(u, sq, var, rural):
    # The square-root transform gives Poisson noise approximately unit sd.
    # Allow extra traffic variation and pool observed scatter over nearby hours.
    cv = .21 if rural else .08
    prior = np.sqrt(1.15 + (.5 * cv * u)**2 / (1 + (u / 47)**2))
    ratio = np.where(sq < .98, np.minimum(1.22 * np.sqrt(var) / prior, 2.75), 1.)
    local = _smooth(_smooth(ratio))
    pooled = .55 * local + .25 * local.mean(1, keepdims=True) + .2 * local.mean()
    # Commuter hours repeat more reliably than weekend outings.
    day_scale = np.array([1.15, .9, .9, .9, .9, .9, 1.15])[:, None]
    return day_scale * prior * np.sqrt(1 + sq) * np.clip((1 + pooled) / 2, .65, 2.)


def _shopping_sunday(mu, x, date):
    # Norwegian stores may open 14-20 on the last three Sundays before
    # Christmas. Use the station's own Saturday/Sunday difference and update
    # the estimate with earlier open Sundays as soon as they are observed.
    h = np.arange(24)
    shop = np.interp(h, [12, 13, 14, 17, 19, 20, 21], [0, .32, 1, 1, .65, .22, 0])
    extra = np.maximum(mu[6, np.maximum(h - 2, 0)] - mu[0], 0)
    forecast = mu[0] + .55 * shop * extra
    recent = x[date[:, 0] >= dt.date(2026, 12, 6).toordinal(), 0]
    if len(recent):
        observed = (np.nansum(recent, 0) + forecast) / (1 + np.isfinite(recent).sum(0))
        forecast = np.where(shop > 0, observed, forecast)
    mu[0] = forecast
    return shop


def _calendar(mu, x, date, start, name):
    card = base.CARD[name]
    months = card['months']
    j = start.month - 1
    # Only forecast the drift to next week. Past changes are in the data.
    slope = (months[(j+1) % 12] - months[j-1]) / 60
    if start.day > 15:
        slope = (months[(j+1) % 12] - months[j]) / 30
    elif start.day < 14:
        slope = (months[j] - months[j-1]) / 30
    mu *= np.exp(.8 * 7 * slope)
    extra_cv = np.zeros_like(mu)
    sun, sat = mu[0].copy(), mu[6].copy()
    hours = np.arange(24)
    for i in range(7):
        day = start.date() + dt.timedelta(days=i)
        w = (day.weekday() + 1) % 7
        if day.month < 11 or day not in card['days']:
            continue
        _, log_gain = card['days'][day]
        if day.month == 12 and day.day >= 24:
            # Eve: last errands, then shops close and families gather.
            # The following public holidays have no regular commuter peak.
            if day.day == 24:
                factor = np.interp(hours, [0, 6, 10, 13, 16, 18, 23],
                                   [.75, .85, 1., .9, .45, .22, .55])
                mu[w] = (.8 * sat + .2 * sun) * factor
            elif day.day == 25:
                factor = np.interp(hours, [0, 8, 12, 16, 21], [.35, .35, .56, .77, .9])
                mu[w] = sun * factor
            else:
                mu[w] = .9 * sun
            extra_cv[w] = .27
        elif name in _RETAIL and w == 0 and day.month == 12:
            extra_cv[w] = .32 * _shopping_sunday(mu, x, date)
        elif day.month == 12 and day.day in (21, 22, 23) and name not in _RURAL:
            # Schools break up and the morning commute weakens first.
            share = (day.day - 19) * .12
            share *= np.interp(hours, [4, 7, 9, 12, 16, 21], [.2, 1, 1, .4, .7, .2])
            mu[w] += share * (sat - mu[w])
            mu[w] *= np.exp(.5 * log_gain)
            extra_cv[w] = .12
        else:
            mu[w] *= np.exp(log_gain)
            extra_cv[w] = min(.2, abs(log_gain))
    return mu, extra_cv


def predict(y, H, m, freq, start, name):
    try:
        x, date, idx = _weeks(np.asarray(y, float), H, start)
        u, sq, var = _profile(x, date, name in _RETAIL)
        mu = _typical(u, sq)
        sd = _spread(u, sq, var, name in _RURAL)
        mu, extra = _calendar(mu, x, date, start, name)
        sd = np.sqrt(sd**2 + mu * extra**2)
        t = 2 * np.sqrt(mu[idx] + .375) + _Z * sd[idx]
        out = np.rint(np.maximum(0., np.maximum(t, 0.)**2 / 4 - .375))
        if out.shape == (9, H) and np.isfinite(out).all():
            return out
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
