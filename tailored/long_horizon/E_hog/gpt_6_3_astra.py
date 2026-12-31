"""Hourly building loads, local Minneapolis time."""
import datetime
import numpy as np
import base

_WEEK = 7 * 24


def _season(day, building):
    # Relative demand. A smooth cold-season peak with a flat summer floor.
    winter = (1 + np.cos((day - 18) * (2 * np.pi / 365.25))) / 2
    heat = winter ** 2.5
    if building in (1, 8, 22):
        # These summer peaks span late July and August.
        summer = (1 - np.cos((day - 28) * (2 * np.pi / 365.25))) / 2
        if building == 22:
            return .4 + .2 * heat + summer ** 2.5, .65
        return .65 + heat + .65 * summer ** 8, 1.

    if building in (9, 18):
        floor = .04
    elif building in (3, 6, 11, 17, 20):
        floor = .2
    elif building in (2, 5, 14):
        floor = .65
    else:
        floor = .4
    return floor + heat, np.minimum(1., .5 + heat)


def _lodging(y, q, start, h):
    # In summer, blocks of high demand alternate with long idle intervals.
    low, high = np.percentile(y, [10, 97])
    if high <= 4 * low:
        return q
    weight = 1 - np.exp(-h / 24)
    idle = np.median(y) < high / 4
    if 5 <= start.month <= 8:
        if not idle and np.median(y[-24:]) > high / 4:
            return q
        hour = (start.hour + h) % 24
        weekday = (start.weekday() + (start.hour + h) // 24) % 7
        daytime = (hour >= 9) & (hour < 20)
        use = .15 * (weekday < 5) * (.5 + (weekday >= 2) + .8 * daytime)
        # Put the high-load state in the upper part of the distribution.
        active = np.clip(len(q) * use - np.arange(len(q))[::-1, None], 0, 1)
        target = low + (high - low) * active
        remaining = (datetime.date(start.year, 9, 1) - start.date()).days
        weight *= .8 * np.clip((remaining - (start.hour + h) / 24) / 14, 0, 1)
        return (1 - weight) * q + weight * target
    if idle and y[-72:].mean() > high / 2:
        # Recent sustained restart after a quiet month.
        profile = y[-72:].reshape(-1, 24).mean(0)
        return q + .5 * weight * (profile[h % 24] - q.mean(0))
    return q


def _correct(y, q, start, building):
    h = np.arange(q.shape[1])
    if building == 0:
        return _lodging(y, q, start, h)
    if building == 4 or np.count_nonzero(y) < len(y) / 2:
        return q
    if np.ptp(y if building == 5 else y[-_WEEK:]) == 0:
        return q

    day = start.timetuple().tm_yday + start.hour / 24
    past, _ = _season(day + np.arange(-len(y), 0) / 24, building)
    future, strength = _season(day + h / 24, building)
    # Apply the same time weights to the calendar and the measured load.
    week = y[-_WEEK:].mean()
    month = y.mean()
    anchor = (past.mean() + past[-_WEEK:].mean()) / 2
    scale = (month + week) / (2 * anchor)
    drift = (future - anchor) * scale * strength
    if week < month:
        drift = np.where(drift < 0, drift * (week / month), drift)

    center = q.mean(0)
    weight = 1 - np.exp(-h / 48)
    if building == 5:
        # Strong weekend shutdown. A single abnormal week has little leverage.
        weeks = y[-4 * _WEEK:].reshape(4, _WEEK)
        typical = np.median(weeks, axis=0)[h % _WEEK]
        center += .4 * weight * (typical - center)

    # When the recent window includes a repeated winter ceiling, it provides
    # a second estimate of scale, less sensitive to a single cold spell.
    if (building in (10, 12, 14, 15, 16, 21)
            and start.month in (12, 1, 2, 3)
            and np.mean(y > .97 * y.max()) > .03):
        peak, _ = _season(18, building)
        normal = .75 * y.max() * future / peak
        drift = .4 * drift + .6 * (normal - center[-2 * _WEEK:].mean())

    target = center + weight * np.maximum(drift, -.4 * center)
    return q + (target - q.mean(0))


def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        result = _correct(np.asarray(y, float), q, start, int(name.rsplit('_', 1)[1]))
        # Preserve the adjusted mean when clipping the lower tail at zero.
        mean = np.maximum(result.mean(0), 0)
        out = np.maximum(result, 0)
        pos = out.mean(0)
        out *= np.divide(mean, pos, out=np.ones_like(pos), where=pos > 0)
        if out.shape == (9, H) and np.isfinite(out).all():
            return np.sort(out, axis=0)
    except Exception:
        pass
    return q

