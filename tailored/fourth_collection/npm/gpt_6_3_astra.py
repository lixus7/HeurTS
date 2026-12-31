"""One Sunday-to-Saturday forecast for daily npm downloads."""

import numpy as np
import base


def _calendar(x, start, name, weeks):
    """Log multipliers for the fitted weeks and the forecast week."""
    # Average the calendar priors across packages for major closures. Their
    # sensitivity is better observed in their own history than in package names.
    days = base.CARD[name]["days"]
    pooled = {}
    for card in base.CARD.values():
        for day, (_, effect) in card["days"].items():
            pooled[day] = pooled.get(day, 0.) + effect / len(base.CARD)

    hist = x[-7 * weeks:].reshape(weeks, 7)
    core = np.median(hist[:, 2:5], axis=1)
    weekend = np.exp(np.median(hist[:, 6] - core))
    # A weekend at half the workday volume leaves the calendar prior unchanged.
    sensitivity = np.clip(1. + (.5 - weekend), .8, 1.2)

    # Measure past US holiday dips against nearby midweek traffic, correcting
    # for the usual Monday or Friday discount. Shrink noisy single-day ratios.
    today = start.date()
    strength = [sensitivity]
    for day, effect in pooled.items():
        if day.month not in (7, 9) or effect > -.05:
            continue
        j = len(x) + (day - today).days
        if not 0 <= j < len(x):
            continue
        wd = day.weekday()
        if wd not in (0, 4):
            continue
        mid = x[max(0, j - wd + 1):j - wd + 4]
        if mid.size >= 2:
            typical = np.quantile(hist[:, wd + 1] - core, .6)
            dip = x[j] - np.mean(mid) - typical
            strength.append(np.clip(dip / effect, .5, 1.8))

    us = np.mean(strength)
    result = np.zeros(7 * (weeks + 1))
    for day, effect in pooled.items():
        j = (day - today).days + 7 * weeks
        if 0 <= j < len(result):
            if effect < -.05 and day.weekday() < 5:
                # Christmas closures extend beyond the US.
                result[j] = effect * (us if day.month in (7, 9, 11) else sensitivity)
            else:
                result[j] = days.get(day, (None, 0.))[1]
    return result.reshape(-1, 7)


def _adjust(y, start, name, b):
    weeks = min(len(y) // 7, 8)
    x = np.log(y)
    calendar = _calendar(x, start, name, weeks)
    z = x[-7 * weeks:].reshape(weeks, 7) - calendar[:-1]

    # Tue-Thu are close to a plateau. Pool their shapes and limit the
    # influence of any one day's release spike, holiday or registry outage.
    core = np.median(z[:, 2:5], axis=1)
    offsets = z - core[:, None]
    shape = np.median(offsets, axis=0)
    shape[1] = np.quantile(offsets[:, 1], .6)  # occasional low Mondays
    shape[2:5] *= .5
    residual = np.clip(offsets - shape, -.045, .045)
    level = core + residual[:, 2:] @ np.array([.25, .25, .25, .20, .05])

    growth = np.clip(np.diff(level[-7:]), -.04, .04)
    slope = np.average(growth, weights=np.geomspace(.4, 1., len(growth)))
    pred = level[-1] + .7 * slope + shape
    pred[6] += .4 * np.clip(z[-1, 6] - level[-1] - shape[6], -.06, .06)

    # Today's Sunday is part of the same weekend as yesterday's Saturday.
    pairs = z[1:, 0] - z[:-1, 6]
    pred[0] = z[-1, 6] + .25 * np.median(pairs)
    weight = np.array([.85, .65, .65, .65, .65, .65, .4])
    center = b[4] + weight * (np.exp(pred + calendar[-1]) - b[4])

    # Preserve the base quantile shape. Sunday's short lead has a smaller
    # spread, unless the Saturday-Sunday relationship has been unstable.
    spread = b / b[4] - 1.
    pair_width = np.quantile(pairs, .9) - np.quantile(pairs, .1)
    width = max(spread[-1, 0] - spread[0, 0], 1e-6)
    spread[:, 0] *= np.clip(.3 + .7 * pair_width / width, .5, 1.)
    return np.maximum(0., center * (1. + spread))


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, dtype=float)
        if (H == m == 7 and freq == 'D' and start.weekday() == 6
                and len(y) >= 28 and np.all(np.isfinite(y)) and np.all(y > 0)
                and np.all(b[4] > 0)):
            q = _adjust(y, start, name, b)
            if q.shape == (9, H) and np.isfinite(q).all():
                return np.sort(q, axis=0)
    except Exception:
        pass
    return b
