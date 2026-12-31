"""Seven-day discharge quantiles for the eight SMHI stations (15-minute UTC)."""

import numpy as np


_DAY = 96
# Standard normal deciles. The two sides may have different log scales.
_Z = np.array([-1.28155, -.84162, -.52440, -.25335, 0.,
               .25335, .52440, .84162, 1.28155])[:, None]


def _duration(t, tau):
    """Integral of a rate that decays exponentially, in days."""
    return -tau * np.expm1(-t / tau)


def _northern(name, t, rates, daily, scale):
    # Junosuando and Tärendö have multi-day recessions and occasional steps.
    a, b, c = rates
    scale = np.clip(scale, .012, .08)
    drift = .55 * np.clip(np.quantile(daily[-10*_DAY:], .35), -scale, 0.)
    if max(rates) < 0:
        drift = min(drift, .5 * max(max(rates), -scale))

    # An unusually fast change can be a temporary gauge excursion. Allow
    # some of that displacement to unwind instead of projecting the jump.
    speed = .25*a + .4*b + .35*c
    jump = max(abs(a), abs(b), abs(c)) / scale
    trust = 1 / (1 + (jump / 2.2)**4)
    speed = trust * speed + (1-trust) * np.clip(-.35*c, -scale, scale)
    if name == '2358':
        speed = .7*speed + .3*drift
    age = _duration(t, 3.5 if name == '4' else 2.)
    change = speed*age + trust*drift*(t-age)
    width = .75 * scale * t**.8 * (.6 + .4*np.minimum(t/2, 1))
    return change, width


def _smooth(name, t, rates, daily, scale, x, level):
    # Oppli, Skangselforsen, Storvågen. A rise that has already slowed
    # should crest sooner. On a falling limb the local rate fades gradually.
    a, b, c = rates
    speed = .45*a + .4*b + .15*c
    scale = np.clip(scale, .03, .20)
    if speed <= 0:
        tau = {'2399': 2., '2598': 3., '2767': 4.}[name]
        change = max(speed, -.2) * _duration(t, tau)
    else:
        accel = np.clip((b-c)/scale, -1., 1.)
        tau = 1.8 if name == '2767' else 1.1*np.exp(accel)
        age = _duration(t, min(tau, .55/speed))
        # Recession after the crest depends on past drawdown rates and
        # how far this pulse has lifted flow above its recent low range.
        fall = np.clip(np.quantile(daily, .20), -.2, 0.)
        high = np.clip((level - np.quantile(x[-7*_DAY:], .2))/(5*scale), 0., 1.)
        tail = t if name == '2598' else _duration(t, 9.)
        strength = 1. if name == '2598' else .45
        change = min(speed, .4)*age + strength*fall*(.15 + .85*high)*(tail-age)
    width = scale * t**.75 * (.35 + .65*np.minimum(t/2, 1.))
    width = width * np.where(_Z > 0, 1 + .35*(-np.expm1(-t/2)), 1.)
    return change, width


def _flow(y, H, name):
    # A small shift is needed only for histories containing zero flow.
    shift = 0. if y.min() > 0 else .5*np.min(y[y > 0])
    x = np.log(y + shift)
    level = .5*x[-1] + .5*x[-4:].mean()
    t = np.arange(1, H+1)/_DAY

    def rate(lag):
        # Log change per day, comparing two-hour means to reduce rounding noise.
        return (x[-8:].mean() - x[-lag-8:-lag].mean()) * _DAY/lag

    a, b, c = rates = rate(24), rate(48), rate(96)
    daily = x[_DAY:] - x[:-_DAY]
    scale = np.quantile(np.abs(daily), .60)

    if name in ('4', '2358'):
        change, width = _northern(name, t, rates, daily, scale)
    elif name in ('2399', '2598', '2767'):
        change, width = _smooth(name, t, rates, daily, scale, x, level)
    elif name == '1236':
        # Sundstorp sometimes oscillates strongly within each day.
        speed = .4*b + .6*c
        if abs(b-c) > .3:
            speed = x[-_DAY:].mean() - x[-2*_DAY:-_DAY].mean()
        change = np.clip(speed, -.2, .25) * _duration(t, 2.)
        width = np.clip(scale, .13, .35) * t**.65
    else:
        # Brief peaks in the two small streams can dwarf the underlying flow.
        peak = level - np.median(x[-32:])
        excess = peak - np.clip(peak, -.35, .35)
        if name == '2128':
            recent = np.median(x[-48:]) - np.median(x[-96:-48])
            speed = np.clip(.5*a + .35*b + .15*c, -.4, .45)
            speed = np.clip(.5*speed + recent, -.2, .35)
            tau = 1.8 if max(rates) < 0 and min(rates) > -.5 else .65
            change = speed * _duration(t, tau)
        elif name == '2218':
            speed = np.clip(.6*rate(12) + .4*a, -.6, .55)
            surge = np.clip(c-.4, 0., 1.)
            change = speed*_duration(t, .4) + .4*surge*np.expm1(-t/1.5)
        else:
            raise ValueError('Unknown SMHI station')
        change += excess * np.expm1(-t/.2)
        width = np.clip(scale, .26, .48) * t**.48
        width = width * np.where(_Z > 0, 1.4 if name == '2128' else 1.1, 1.)

    return np.maximum(0., np.exp(level + change + _Z*width) - shift)


def predict(y, H, m, freq, start, name):
    try:
        values = np.asarray(y, dtype=float)
        good = np.flatnonzero(np.isfinite(values))
        if not good.size:
            return np.zeros((9, H))
        end = good[-1] + 1
        # Keep at most four weeks. Advance through a trailing gap from
        # the last observation instead of estimating a false flat trend.
        x = values[max(good[0], end-28*_DAY):end]
        valid = np.flatnonzero(np.isfinite(x))
        if len(valid) != len(x):
            x = np.interp(np.arange(len(x)), valid, x[valid])
        x = np.maximum(x, 0.)
        if len(x) < 2*_DAY or np.ptp(x) == 0:
            return np.full((9, H), x[-1])
        gap = min(len(values)-end, 7*_DAY)
        q = _flow(x, H+gap, str(name))[:, gap:]
        if q.shape == (9, H) and np.isfinite(q).all():
            return q
    except Exception:
        pass
    import base
    return base.base(y, H, m, freq, start, name)
