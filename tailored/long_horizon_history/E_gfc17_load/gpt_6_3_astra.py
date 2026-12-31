"""Hourly demand in ISO New England load zones."""
import datetime as dt

import numpy as np

import base


_cache = {}
DAY, WEEK, YEAR = 24, 7, 365
MONTH = 30
WORK = 5


def _calendar(first, n, name):
    dates = [first.date() + dt.timedelta(days=i) for i in range(n)]
    dow = np.array([d.weekday() for d in dates])
    level = np.ones(n)
    holidays = base.CARD[name]['days']
    for i, d in enumerate(dates):
        if d in holidays:
            votes, change = holidays[d]
            if votes.sum() >= .5:
                dow[i] = votes.argmax()
            level[i] = np.exp(change)

    day = np.array([d.timetuple().tm_yday for d in dates])
    weekend = (dow >= WORK).astype(float)
    cool = np.exp(-.5*abs((day - 210)/35)**2.5) * (1 - .1*weekend)
    mid = YEAR//2
    heat = np.exp(-.5*(((day - 18 + mid) % YEAR - mid)/42)**2)
    # Sunday generally loses more daytime demand than Saturday.
    weekend *= 1 + .1*np.where(dow == WORK, -1, 1)
    x = np.column_stack((level, cool, heat, -weekend))

    # US summer time starts on the second Sunday in March.
    dst = np.array([(3, 8) <= (d.month, d.day - (d.weekday()+1) % WEEK) < (11, 1)
                    for d in dates])
    sun = 1.55*np.cos((day - 172)*2*np.pi/YEAR)
    dusk, dawn = 18 + dst + sun, 6 + dst - sun
    h = np.arange(DAY) + .5
    light = .1/(1 + np.exp(2*(dusk[:, None] - h)))
    light += .05/(1 + np.exp(2*(h - dawn[:, None])))
    return dow, x, light - light.mean(axis=1, keepdims=True)


def _daily(daily, x, name):
    # Four coefficients in MW. Regional priors stabilize seasons with
    # little coverage. Give volatile summer days less leverage.
    north = name in ('Maine', 'Vermont')
    coast = name in ('Southeast Massachusetts', 'Rhode Island')
    inland = name in ('West and Central Massachusetts', 'New Hampshire')
    cooling = .16 if north else .45 if coast else .32 if inland else .4
    heat = .3 if name == 'Vermont' else .2
    prior = np.array([1, cooling, heat, .1])
    prior *= np.median(daily/(x@prior))
    penalty = np.array([1, 10, 10, 10])
    xt = x.T/(1 + 3*x[:, 1])
    beta = np.linalg.solve(xt@x + np.diag(penalty), xt@daily + penalty*prior)

    # Estimate a robust local shift. Attribute most of a summer shift
    # to cooling so it fades as the weather moderates.
    daily, x = daily[-MONTH:], x[-MONTH:]
    expected = x@beta
    ratio = daily/expected
    weights = 1/(1 + ((ratio/np.median(ratio) - 1)/.1)**2)
    shift = np.average(ratio, weights=weights) - 1
    ac = x[:, 1]
    s = ac.mean()
    low = expected - beta[0]*(.02 + .15*np.sqrt(ac*beta[1]/beta[0]))
    anchor = np.quantile(daily/low, .2) - 1
    shift += .5*min(1., s*beta[1]/beta[0]/.1)*(anchor - shift)
    boost = s*shift/(s*s + .1)
    beta[1] += beta[0]*boost
    return beta*(1 + .25*(shift - s*boost))


def _history(past, name):
    rows = past['series'][name].reshape(-1, DAY).astype(float)
    n = len(rows)
    wd, x, lights = _calendar(past['first'][name], n + MONTH + 1, name)
    beta = _daily(rows.mean(axis=1), x[:n], name)

    # Strip the seasonal level, lighting and daily weather shock before
    # estimating the intraday shape. Cooling peaks in the afternoon.
    ac = x[:, 1, None]*beta[1]/beta[0]
    afternoon = .5*np.cos((np.arange(DAY) - 16)*2*np.pi/DAY)
    sensitivity = 1 + np.minimum(ac/.1, 1)*afternoon
    typical = (x@beta)[:, None] + beta[0]*(lights + ac*afternoon)
    err = rows - typical[:n]
    err -= err.mean(axis=1, keepdims=True)*sensitivity[:n]

    # Local workday/weekend profiles, with a partial correction for
    # each individual weekday estimated from all available weeks.
    age = np.arange(n, 0, -1)
    dist = (age + YEAR//2) % YEAR - YEAR//2
    width = 18
    weights = np.exp(-.5*(dist/width)**2) + np.exp(-age/width)
    weekday = np.arange(WEEK)[:, None]
    same = (wd[:n] < WORK) == (weekday < WORK)

    def profile(w):
        return (w@err)/w.sum(axis=1, keepdims=True)

    table = profile(weights*same) + .5*(profile(wd[:n] == weekday) - profile(same))
    normal = typical + table[wd]

    # Estimate relative volatility at each hour from weekly differences.
    residual = rows - normal[:n]
    z = residual[WEEK:] - residual[:-WEEK]
    vol = np.sqrt(weights[WEEK:]@(z*z))
    response = (np.sqrt(sensitivity) + vol/vol.mean())/2
    # Keep two hours before midnight, today and the forecast window.
    return tuple(a.ravel()[n*DAY-2:].copy() for a in (normal, response))


def _load(y, H, start, name, past, baseline):
    key = past['key']
    if key not in _cache:
        _cache.clear()
        _cache[key] = {}
    cache = _cache[key]
    if name not in cache:
        cache[name] = _history(past, name)
    window = slice(start.hour, start.hour + H + 2)
    normal, response = (a[window] for a in cache[name])
    r = (y[-2:] - normal[:2])/response[:2]
    k = np.arange(1, H + 1)
    carry = r[-1]*np.exp(-k/40)
    carry += (r[-1] - r[-2])*(1 - np.exp(-k/2))*np.exp(-k/6)
    center = normal[2:] + response[2:]*carry
    weight = 1 - np.exp(-k/DAY)/2
    return baseline + weight*(center - baseline)


def predict(y, H, m, freq, start, name, past):
    q = base.base(y, H, m, freq, start, name)
    try:
        baseline = q.mean(axis=0)
        center = _load(np.asarray(y, float), H, start, name, past, baseline)
        result = q + (center - baseline)
        if result.shape == (9, H) and np.isfinite(result).all():
            return result
    except Exception:
        pass
    return q
