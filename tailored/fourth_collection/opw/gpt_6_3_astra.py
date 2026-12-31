"""Seven-day quantile forecasts for OPW quarter-hourly water levels."""

import numpy as np
from scipy.ndimage import percentile_filter, gaussian_filter1d
import base

_LEVELS = np.arange(1, 10) / 10
_Z = np.array([-1.282, -.842, -.524, -.253, 0., .253, .524, .842, 1.282])[:, None]
_TIDES = ('20020', '30061', '40060')


def _tide(y, H, name):
    """Robust harmonic regression, allowing low tide to be hidden by river flow."""
    n = len(y)
    t = np.arange(-n, H) / 4
    sea = name == '40060'
    weir = name == '30061'
    # Frequencies in degrees per hour, with relative scales for ridge fitting
    f = np.array([28.9841042, 30., 28.4397295, 30.0821373, 29.5284789, 28.5125831,
                  27.9682084, 15.0410686, 13.9430356, 14.9589314, 13.3986609,
                  57.9682084, 58.9841042, 57.4238337, 86.9523127, 87.9682084,
                  44.0251729, 42.92714])
    a = np.array([1., .45, .21, .13, .04, .04, .04, .1, .1, .03, .025,
                  .06, .045, .025, .03, .025, .02, .02])
    if not sea:
        a[11:] *= 2
    phase = np.deg2rad(np.outer(t, f))
    X = np.column_stack((np.ones(n+H), np.cos(phase), np.sin(phase)))
    A = X[:n]
    reg = np.diag(np.r_[0., (1.5 if sea else 3.) / np.tile(a, 2)**2])
    # The exposed coast follows a continuous tide. At the bridges, treat
    # each low-water plateau as a moving lower bound on the tidal curve.
    scale = np.diff(np.quantile(y, [.05, .95]))[0]/2
    if scale <= 0:
        raise ValueError("Insufficient tidal variation")
    if not sea:
        floor = gaussian_filter1d(percentile_filter(y, 12, size=51, mode='nearest'), 8)
        active = y > floor + (.08 if weir else .14)*scale
        w = active.astype(float)
    else:
        w = np.ones(n)
    for _ in range(6):
        b = np.linalg.solve((A.T*w) @ A + reg, A.T @ (w*y))
        fit = A @ b
        err = y - fit
        w = 1 / np.sqrt(1 + (err/(.25*scale))**2)
        if not sea:
            w *= active | (fit > floor + .04*scale)

    h = (np.arange(H) + 1)/96
    pred = X[n:] @ b
    # Recent sea-level anomalies decay faster than the tide.
    if sea:
        offset = .6*np.mean(err[-12:]) + .4*np.mean(err[-44:])
        pred += offset*np.exp(-h/.8)
        pred += (err[-1] - offset)*np.exp(-h/.08)
        width = .55*np.std(err) + .10*scale
        return pred + _Z*width*(1 - .75*np.exp(-h/.55))

    offset = np.average(err[-60:], weights=w[-60:] + .0001)
    offset = np.clip(offset, -.4*scale, .4*scale)
    pred += offset * np.exp(-h/.8)
    lo = np.percentile(y[-60:], 15)
    width = .5*np.std(err[active]) + .17*scale
    tide_q = pred + _Z*width*(1 - .5*np.exp(-h/.6))
    if weir:
        # The lower envelope tends to move in steps.
        sd = np.mean(np.abs(floor[96:] - floor[:-96]))
        floor_q = lo + _Z*(.04*scale + (sd + .06*scale)*(1 - np.exp(-h/3)))
    else:
        # Gradual drainage and a longer upper tail for renewed flooding.
        low, normal, high = np.quantile(floor, [.05, .50, .90])
        recent = np.median(floor[-7*96:])
        center = .55*recent + .45*normal
        bottom = center + (lo - center)*np.exp(-h/2.5)
        width = .10*scale + .35*(high - low)
        sd = .05*scale + width*(1 - np.exp(-h/1.5))
        floor_q = np.maximum(low - .04*scale, bottom + _Z*sd)
    q = np.maximum(floor_q, tide_q)
    return q + (y[-1] - max(fit[-1] + offset, lo))*np.exp(-h/.09)


# The two slowest stations often continue rising over multiple days.
_STORAGE = ('26351', '36018')
_SLOW = ('26022', '29009', '27003', '14125', '13072')
_FLASH = ('34121', '01041', '25308')
_FAST = ('16005', '19057', '19114', '24011', '09369', '23044')
# Short pulses superposed on sustained changes in the underlying stage.
_SUSTAINED = ('19114', '23044', '18106', '16156', '19057')


def _path(y, idx, days, name, scale):
    """Reference hydrograph at historical origins and the current origin."""
    v = y[idx, None]

    def delta(lag, smooth):
        windows = idx[:, None] - np.arange(smooth)
        return (y[windows] - y[windows - lag]).mean(1)[:, None] * (96 / lag)

    if name in _STORAGE + _SLOW:
        trend = .55*delta(24, 8) + .3*delta(48, 12) + .15*delta(88, 8)
        if name in _STORAGE:
            trend = .45*trend + .55*delta(88, 8)
            tau = np.where(trend > 0, 3., 1.8)
            return v + trend*tau*(1 - np.exp(-days/tau))
        if name == '13072':
            # Smooth over the small intraday oscillations.
            trend = .6*delta(48, 16) + .4*delta(80, 16)
            return v + trend*.6*(1 - np.exp(-days/.6))
        tau = np.where(trend > 0, .32, 1.8)
        p = v + trend*tau*(1 - np.exp(-days/tau))
        # Gradual drainage once the wave has passed.
        excess = np.maximum(p - np.quantile(y, .15), 0)
        return p - excess*(1 - np.exp(-.08*(days - 1 + np.exp(-days))))

    # Separate rapid runoff from sustained flow above the low-water level.
    floor = np.min(y) - .10*scale
    high = v - floor
    low = np.min(y[idx[:, None] - np.arange(0, 144, 4)], 1)[:, None]
    quick = name in _FLASH + _FAST
    # Recession rates in inverse days, by response type.
    if name in _FLASH:
        k, slow = 2., .42
    elif name in _FAST:
        k, slow = 1.55, .23
    else:
        k, slow = .75, .22
    if name in _SUSTAINED:
        slow = .12

    # The height gained in the last 36 h and the observed slope provide
    # two estimates of the fraction of the current level in rapid runoff.
    rate = .7*delta(8, 2) + .3*delta(20, 4)
    recent = np.clip((v - low)/high, 0, 1)
    by_rate = np.clip((-rate/high - slow)/(k - slow), 0, 1)
    weight = np.clip(-rate/high/k, 0, .40)
    frac = (1 - weight)*recent*(.8 if quick else .6) + weight*by_rate
    if name in _SUSTAINED:
        frac *= .7

    # On the rising limb allow a brief continuation before recession.
    peak = np.minimum(np.maximum(rate, 0)*(.05 if quick else .10), .4*high + .2*scale)
    lag = np.clip(rate/(k*high), 0., 1.)*(.08 if quick else .18)
    u = np.maximum(days - lag, 0.)
    return (floor + high*((1 - frac)*np.exp(-slow*u) + frac*np.exp(-k*u))
            + peak*(1 - np.exp(-days/.07))*np.exp(-k*u))


def _river(y, H, name):
    y = y[-56*96:]
    scale = np.mean(np.abs(y[96:] - y[:-96])) + 1.e-6
    # Denser near the origin, then interpolate along each quantile.
    grid = np.unique(np.minimum(H, np.r_[1, 4, 8, 16, 24, 36, 48, 72,
                                         96:192:24, 192:H:48, H]))
    days = grid / 96
    idx = np.arange(len(y)-1, 143, -8)[::-1]
    path = _path(y, idx, days, name, scale)
    stable = name in _STORAGE + _SLOW

    dist = np.quantile(y, _LEVELS)
    wet = np.quantile(y[-2*96:], _LEVELS)
    local = np.quantile(y[-10*96:], _LEVELS)
    typical = .55*dist + .45*local
    reference = typical[4]
    head = max(y[-1] - dist[4], 0.)
    amp = np.clip((wet[2] - dist[4])/(dist[-1] - dist[0] + scale), 0, 1)
    if name in _SUSTAINED:
        reference = .55*reference + .45*wet[4]
        back = .25*typical + .75*wet
    elif name in _FLASH:
        back = .8*typical + .2*wet
    else:
        back = .6*typical + .4*wet

    out = []
    for j, h in enumerate(grid):
        # Only use errors whose verifying observation is already available.
        hist = idx + h < len(y)
        err = y[idx[hist] + h] - path[hist, j]
        qs = np.quantile(err, _LEVELS)
        spread = qs - qs[4]
        d = days[j]
        weight = 1 - np.exp(-d/2)
        if stable:
            extra = scale*.55*d**.72
            a = path[-1, j] + .12*qs[4]
            # Below the typical level, gradually damp further drawdown.
            recovery = max(reference - a, 0)
            if name in _STORAGE:
                a += .28*weight*recovery
            elif name == '13072':
                a += weight*(.55*recovery - .15*max(a - reference, 0))
            else:
                a += .8*(1 - np.exp(-(d/2.7)**2))*recovery
            spread = np.clip(spread, -2*scale*d**.7, 3*scale*d**.7)
            pred = a + np.sign(_Z[:, 0])*np.hypot(spread, extra*_Z[:, 0])
            if name not in _STORAGE:
                pred = np.maximum(pred, min(y[-1], dist[0]) - .60*scale*np.sqrt(d))
        else:
            extra = .20*abs(path[-1, j] - y[-1]) + .12*scale*min(1, d)
            pred = path[-1, j] + qs[4] + np.sign(_Z[:, 0])*np.hypot(spread, extra*_Z[:, 0])
            # Shrink sparse long-horizon estimates towards observed levels.
            alpha = (.38 + .38*max(0, 1 - len(err)/110))*weight
            pred = (1 - alpha)*pred + alpha*back
            pred += .65*weight*max(0, reference - pred[4])
            pred += weight*(.06*scale + .15*amp*head)
            pred = np.maximum(pred, min(y[-1], dist[0]) - .25*scale)
        # New rainfall can create a much larger rise than a dry spell's fall.
        pred += np.maximum(_Z[:, 0], 0)*.35*scale*weight
        out.append(pred)
    t = np.arange(1, H+1)
    return np.array([np.interp(t, grid, row) for row in np.array(out).T])


def predict(y, H, m, freq, start, name):
    x = np.asarray(y, float)
    g = np.flatnonzero(np.isfinite(x))
    if not len(g):
        return np.zeros((9, H))
    if np.ptp(x[g]) == 0:
        return np.full((9, H), x[g[-1]])
    try:
        if len(g) >= H + 192 and g[-1] >= len(x) - 24:
            x = np.interp(np.arange(len(x)), g, x[g])
            q = _tide(x, H, name) if name in _TIDES else _river(x, H, name)
            if q.shape == (9, H) and np.isfinite(q).all():
                return np.sort(q, axis=0)
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
