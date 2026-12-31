import datetime as dt

import numpy as np

import base


def _day(month, day):
    return dt.date(2015, month, day).toordinal()


NEW_YEAR = _day(1, 1)
PUBLIC = (_day(1, 19), _day(2, 16))
MEMORIAL = _day(5, 25)
FOURTH = _day(7, 4)
LABOR = _day(9, 7)
COLUMBUS = _day(10, 12)
VETERANS = _day(11, 11)
THANKS = _day(11, 26)
XMAS = _day(12, 25)
MAJOR = (NEW_YEAR, MEMORIAL, FOURTH, LABOR, THANKS, XMAS)
FRIDAYS = (MEMORIAL - 3, LABOR - 3)
PROBS = np.arange(1, 10) / 10


def _adjust(y, start, raw):
    n = len(y)
    steps = np.arange(-n, raw.shape[1])
    dates = start.toordinal() + steps
    dow = (start.weekday() + steps) % 7
    past, future = dates[:n], dates[n:]
    ok = np.isfinite(y)
    sundays = y[ok & (dow[:n] == 6)]
    if len(sundays) < 8:
        return raw

    # At some sites a major holiday is faster even than a typical Sunday.
    prev = y[ok & np.isin(past, MAJOR)]
    fast = np.quantile(sundays[-10:], .7)
    if len(prev):
        fast = (fast + np.median(prev)) / 2
    sq = np.quantile(sundays, PROBS)
    sun = dow[n:] == 6
    ref = np.median(raw[:, sun], axis=1) if sun.any() else sq
    spread = ((sq - sq[4]) + (ref - ref[4])) / 2
    holiday = fast + .75 * spread

    # How much of the gap to free flow did this site recover when
    # only some commuters were off? Shrink noisy ratios toward a prior.
    special = MAJOR + FRIDAYS + PUBLIC + (NEW_YEAR + 1, FOURTH - 1, COLUMBUS, VETERANS)
    ordinary = ok & ~np.isin(past, special)
    noise = np.median(np.abs(np.diff(y[ok]))) + 1e-6

    def relief(days, prior):
        lifts = []
        for ix in np.flatnonzero(ok & np.isin(past, days)):
            nearby = ordinary & (abs(past - past[ix]) <= 63)
            work = y[nearby & (dow[:n] == dow[ix])]
            quiet = y[nearby & (dow[:n] == 6)]
            if min(len(work), len(quiet)) < 3:
                continue
            usual = np.median(work)
            gap = max(0, np.quantile(quiet, .7) - usual)
            gain = np.clip(y[ix] - usual, 0, gap)
            lifts.append((gain + noise * prior) / (gap + noise))
        return np.mean(lifts) if lifts else prior

    public = relief(PUBLIC, 1/3)
    bridge = relief((NEW_YEAR + 1,), .5)
    observed = relief((FOURTH - 1,), .75)
    before = relief(FRIDAYS, public / 2)

    # Use Jan 2 as a proxy for the workdays between Christmas and New Year.
    weights = {COLUMBUS: public / 4, VETERANS: .75 * public}
    weekends = set()
    for monday in (MEMORIAL, LABOR):
        weights[monday - 3] = before
        weekends.update((monday - 2, monday - 1))
        weights[monday + 1] = public / 3
    weights[FOURTH - 2] = weights[FOURTH + 2] = public / 3
    weights[FOURTH - 1] = (1 + bridge) / 2
    weekends.add(FOURTH + 1)

    weights[THANKS - 3] = weights[THANKS - 2] = weights[THANKS + 4] = public / 4
    weights[THANKS - 1] = before
    weights[THANKS + 1] = observed
    weekends.update((THANKS + 2, THANKS + 3))

    weights[XMAS - 4] = weights[XMAS - 3] = before
    weights[XMAS - 2] = (before + public) / 2
    weights[XMAS - 1] = weights[XMAS + 6] = (bridge + observed) / 2
    weekends.update((XMAS + 1, XMAS + 2))
    weights[XMAS + 3] = weights[XMAS + 4] = weights[XMAS + 5] = bridge

    # Use the baseline for ordinary dates. Compare with unaffected
    # weekdays to avoid counting a base calendar adjustment twice.
    q = raw.copy()
    regular = ~np.isin(future, MAJOR + tuple(weights) + tuple(weekends))
    for j, day in enumerate(future):
        if day in MAJOR:
            q[:, j] = holiday
        elif day in weekends:
            q[:, j] = (raw[:, j] + holiday) / 2
        elif day in weights:
            peers = regular & (dow[n:] == dow[n + j])
            if not peers.any():
                continue
            normal = np.median(raw[:, peers], axis=1)
            lift = weights[day] * max(0, fast - normal[4])
            q[:, j] = normal + lift
    return q


def predict(y, H, m, freq, start, name):
    raw = base.base(y, H, m, freq, start, name)
    try:
        q = _adjust(np.asarray(y, float), start, raw)
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(q, axis=0)
    except Exception:
        pass
    return raw

