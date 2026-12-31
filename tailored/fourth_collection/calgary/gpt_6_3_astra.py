"""Seven daily Calgary service-request forecasts, starting on Sunday."""
from datetime import timedelta

import numpy as np
from scipy.special import ndtri

import base


# Dates on the daily labels, in the 2026 observation and forecast period.
_HOLIDAYS = {(7, 1), (8, 3), (9, 7), (9, 30), (10, 12), (11, 11), (12, 25)}
_REOPEN = {(7, 2), (8, 4), (9, 8), (10, 13), (11, 12)}
_NORMAL = ndtri(np.arange(1, 10) / 10.)[:, None]


def _ordinary_week(y, dates):
    """Fit seven log levels and a shared, bounded weekly slope for this ward."""
    counts = y.copy()
    for i, day in enumerate(dates):
        key = day.month, day.day
        if key in _HOLIDAYS:
            counts[i] = np.nan
        elif key in _REOPEN:
            counts[i] /= 1.075
    counts = counts.reshape(-1, 7)
    ok = np.isfinite(counts)
    if np.min(ok.sum(axis=0)) < 3:
        raise ValueError("Too few ordinary weeks")

    # Heterogeneous day-to-day noise. Weekends have fewer requests and
    # more relative scatter, so give them less influence on the slope.
    typical = np.maximum(1., np.nanmedian(counts, axis=0))
    rel = np.array([.17, .10, .10, .10, .10, .10, .15])
    scale = np.sqrt(1. / typical + rel**2)
    x = np.log(np.where(ok, np.maximum(1., counts), 1.))
    t = np.arange(-len(x), 0)[:, None]
    prior = ok * np.exp2(t / 6.) / scale**2
    weight = prior
    for _ in range(4):
        total = weight.sum(axis=0)
        mt = (weight * t).sum(axis=0) / total
        mx = (weight * x).sum(axis=0) / total
        # Within-weekday centering removes the seven intercepts.
        slope = (weight * (t - mt) * (x - mx)).sum() / (weight * (t - mt)**2).sum()
        slope = np.clip(slope, -.03, .03)
        level = mx - slope * mt
        residual = (x - level - t * slope) / scale
        weight = prior / np.maximum(1., np.abs(residual) / 2.)

    typical_week = np.exp(level)
    # Adjacent Saturday and Sunday can share the same weather.
    sunday = typical_week[0]
    if ok[-1, 6]:
        sunday *= np.exp(.4 * scale[0] * np.clip(residual[-1, 6], -2., 2.))
    return typical_week, sunday


def _calgary(y, start, name, baseline):
    n = len(y) // 7 * 7
    days = [start.date() + timedelta(days=i) for i in range(-n, 7)]
    week, sunday = _ordinary_week(y[-n:], days[:n])
    forecast = week.copy()
    forecast[0] = sunday
    spread = np.array([.19, .12, .12, .12, .12, .12, .19])
    for j, day in enumerate(days[n:]):
        key = day.month, day.day
        if key in _REOPEN:
            forecast[j] *= 1.075
        elif day.month == 12 and 21 <= day.day <= 26:
            # Use the supplied calendar directly in this component. This
            # avoids fitting all Christmas effects to one November holiday.
            like, log_change = base.CARD[name]['days'][day]
            if day.day == 25:
                forecast[j] = week[0] * np.exp(log_change)
            else:
                other = np.roll(week, -1)  # calendar weights start on Monday
                forecast[j] *= np.exp(log_change + like @ np.log(other / week[j]))
            if day.day >= 24:
                spread[j] = .24
        elif key in _HOLIDAYS:
            if j == 1:
                forecast[j] = sunday
            elif j == 3:
                # Some wards have a pronounced Wednesday peak even when
                # offices close. Keep part of that excess above Monday.
                excess = max(0., week[3] - week[1])
                holiday = week[0] + .8 * excess + .05 * week[1]
                forecast[j] = min(week[3], holiday)
                if key == (9, 30):
                    forecast[j] = .5 * (forecast[j] + week[3])
            spread[j] = .21

    center = .6 * forecast + .4 * baseline[4]
    # Blend baseline quantile offsets with an overdispersed count scale.
    sd = np.sqrt(center + (spread * center)**2)
    q = center + .5 * (baseline - baseline[4]) + .5 * _NORMAL * sd
    return np.maximum(q, 0.)


def predict(y, H, m, freq, start, name):
    history = np.asarray(y, dtype=float)
    baseline = base.base(history, H, m, freq, start, name)
    try:
        if H == 7 and start.weekday() == 6 and len(history) >= 28:
            q = _calgary(history, start, name, baseline)
            if q.shape == (9, H) and np.isfinite(q).all():
                return np.sort(q, axis=0)
    except Exception:
        # Keep the calendar baseline if the ward-specific fit fails.
        pass
    return baseline
