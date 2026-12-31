"""Post-process subdaily quantiles using the series' own level dynamics."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

FAST = True
SLOW = True
PULSE = True
PROBS = np.arange(1, 10) / 10
EPS = 1e-10


def ramp(x, start, end):
    """0 at start and 1 at end, including descending ramps."""
    return np.clip((x - start) / (end - start), 0., 1.)


def ma(x):
    return np.mean(np.abs(x))


def _fast(x, q, m, h):
    days = len(x) // m
    if days < 3 or h[-1] <= .5:
        return q
    s = ma(x - np.median(x))
    if s < EPS:
        return q
    rows = x[-days*m:].reshape(days, m)
    level = rows.mean(1)
    # Protect strong daily patterns and confident forecasts.
    width = ma(q[8] - q[0])
    share = ma(level - np.median(level)) / s
    w = ramp(share, .35, .7) * ramp(width/s, 1.5, 3)
    if not w:
        return q

    def lag(days_back):
        k = int(days_back*m)
        return ma(x[k:] - x[:-k]) / s

    one, two = lag(1), lag(2)
    w *= ramp(one, .5, 1)
    # A dip at seven days is evidence that weekday matters.
    far = two
    if days >= 10:
        flank = np.mean([lag(j) for j in (5, 6, 8, 9)])
        trust = ramp(days, 9, 14)
        w *= 1 - trust*ramp(lag(7)/(flank + EPS), 1, .8)
        far += trust*(flank - far)
    w *= ramp(far, .75, 1.25)
    if not w:
        return q

    # First lag with mean absolute change equal to historical dispersion.
    half = lag(.5)
    curve = np.maximum.accumulate([0., lag(.25), half, one, two])
    tau = np.interp(1., curve, [0., .25, .5, 1., 2.])
    fade = ramp(h, max(.5, tau/2), max(1., 2*tau))
    if not fade[-1]:
        return q

    # Forecast equilibrium: retain intraday shape but average out unsupported
    # fluctuations between days. Leave large structured changes (e.g. tides).
    phase = np.arange(len(h)) % m
    k = len(h) // m
    anchor = q
    if k >= 2:
        later = q[:, m:k*m].reshape(9, k-1, m)
        typical = later.mean(1)
        w *= ramp(ma(later[4] - typical[4])/width, 1/3, 1/6)
        anchor = typical[:, phase]
    if not w:
        return q

    # Day-two rolling forecasts at past cuts, with extra weight on excursions
    # in the current direction. This tests two proxies, not the upstream model.
    t = np.arange(max(1, days//4), days-1)
    center = level.cumsum()[t-1] / t
    delta = level[t-1] - center
    weight = 1 + np.tanh(delta/s)*np.tanh((level[-1] - level.mean())/s)
    weight /= weight.mean() + EPS
    err = ma(weight*(level[t+1] - center))
    ref = ma(weight*(level[t+1] - level[t-1]))
    cv = ramp((ref - err)/(ref + .1*s), -.1, .1)

    # For independent Gaussian draws the relative dispersion is sqrt(2).
    v = ramp(far, 1., np.sqrt(2.)) * ramp(one, .75, 1.25) * (.5 + .5*cv)
    if v:
        by_phase = np.quantile(rows, PROBS, axis=0)
        marginal = np.quantile(x, PROBS)[:, None]
        pool = ramp(one/(half + EPS), .75, 1.)
        target = by_phase + pool*(marginal - by_phase)
        anchor = anchor + .9*v*(target[:, phase] - anchor)
    return q + .9*w*fade*(anchor - q)


def _slow(x, q, m, h):
    days = len(x) // m
    if days < 8 or h[-1] <= .25:
        return q
    s = x.std()
    if s < EPS:
        return q
    level = x[-days*m:].reshape(days, m).mean(1)
    # Smooth trajectories with little intraday or weekly structure.
    w = ramp(level.std()/s, .9, 1) * ramp(m*ma(np.diff(x))/s, 3, 1.5)
    w *= ramp(ma(x[7*m:] - x[:-7*m])/(ma(x[m:] - x[:-m]) + EPS), .8, 1.2)
    if not w:
        return q

    # Median slope over two days, robust to a single jump.
    k = m // 4
    a = x[-(len(x)//k)*k:].reshape(-1, k).mean(1)
    rows = np.lib.stride_tricks.sliding_window_view(a, 8)
    steps = np.diff(rows)
    rate = (m/k)*np.median(steps, axis=1)
    direction = np.sign(rate[-1])
    steady = ramp((direction*steps > 0).mean(1), .5, .875)
    w *= steady[-1]*ramp(abs(rate[-1])/s, 1., .5)
    if not w:
        return q

    # Integrate exponentially damped velocity. Zero represents persistence.
    tau = np.array([0., .5, 2., 8.])[:, None]

    def drift(t):
        return -tau*np.expm1(-t/np.maximum(tau, EPS))

    past = rate[:-8]
    change = a[15:] - a[7:-8]
    weight = steady[:-8]/(.1*s + abs(past - rate[-1]) + abs(rate[-1]))
    if weight.sum() == 0:
        return q
    errors = abs(change - drift(8*k/m)*past) @ weight
    mix = ((errors.min() + EPS)/(errors + EPS))**8
    mix /= mix.sum()
    common = np.mean(direction*(x[m:] - x[:-m]) > 0)
    skill = 1 - (errors @ mix + EPS)/(errors[0] + EPS)
    w *= ramp(common + skill, .45, .6)
    target = a[-1] + rate[-1]*(mix @ drift(h + k/(2*m)))
    return q + .9*w*ramp(h, .25, 1)*ramp(h, 14, 7)*(target - q[4])


def _pulse(x, q, m, h):
    """Repeated inactive hours and a variable daytime pulse."""
    k = min(len(x)//m, 14)
    if k < 2:
        return q
    lo = x.min()
    s = x.std()
    if s < EPS:
        return q
    a = x[-k*m:].reshape(k, m) - lo
    peak = a.max(0)
    w = ramp(np.mean(peak == 0), .2, .4)
    w *= ramp(np.mean(a.max(1) > 0), .5, 1)*ramp(a.mean(0).std()/s, .25, .5)
    if not w:
        return q
    shape = gaussian_filter1d(a, m/32, axis=1, mode='wrap')
    phase = np.arange(len(h)) % m
    template = np.quantile(shape, PROBS, axis=0)[:, phase]
    p = q - lo
    p = p + ramp(h, 0., .5)/k*(template - p)
    # Allow half an hour of drift in the active interval. The bound rapidly
    # relaxes away from the floor to allow a brighter day than any observed.
    bound = maximum_filter1d(peak, 2*(m//48)+1, mode='wrap')[phase]
    p = np.minimum(p, bound*(1.5 + bound/s))
    return q + w*(p + lo - q)


def adjust(y, q, H, m, freq):
    y = np.asarray(y, dtype=float)
    q = np.asarray(q, dtype=float)
    good = np.isfinite(y)
    if not np.isfinite(q).all():
        base = y[good][-1] if good.any() else 0.
        q = np.sort(np.where(np.isfinite(q), q, base), axis=0)
    if H == 0 or m < 8 or len(y) < 2*m or str(freq).upper().split('-')[0] in ('M','Q','A'):
        return q
    if good.sum() < 2*m or not good.any():
        return q
    values = y[good]
    if values.min() == values.max():
        return q
    # Homogeneous scaling protects the variance and cumulative sums.
    scale = np.max(abs(values))
    with np.errstate(all='ignore'):
        x = np.interp(np.arange(len(y)), np.flatnonzero(good), values/scale)
        h = np.arange(1, H+1)/m
        orig = q/scale
        p = orig
        if FAST:
            p = _fast(x, orig, m, h)
            if len(x) > 28*m:
                p = .5*p + .5*_fast(x[-28*m:], orig, m, h)
        if SLOW:
            p = _slow(x, p, m, h)
        if PULSE:
            p = _pulse(x, p, m, h)
        if np.array_equal(p, orig):
            return q
        if x.min() >= 0:
            p = np.maximum(p, 0.)
        result = np.where(p == orig, q, p*scale)
    if not np.isfinite(result).all():
        return q
    return np.maximum.accumulate(result, axis=0)
