import datetime as dt

import numpy as np

import base


def _calendar(start, days, name):
    dates = [start.date() + dt.timedelta(days=j)
             for j in range(int(days[0]), int(days[-1]) + 1)]
    wd = np.array([d.weekday() for d in dates])
    adjustment = np.zeros(len(dates))
    holidays = base.CARD[name]['days']
    for j, d in enumerate(dates):
        if d in holidays:
            votes, log_change = holidays[d]
            if votes.sum() >= .5:
                wd[j] = votes.argmax()
            adjustment[j] = np.expm1(log_change)

    # US daylight time starts on the second Sunday of March.
    dst = np.array([(3, 8) <= (d.month, d.day - (d.weekday()+1) % 7) < (11, 1)
                    for d in dates])
    doy = np.array([d.timetuple().tm_yday for d in dates])
    idx = days - days[0]
    return doy[idx], wd[idx], adjustment[idx], dst[idx]


def _load(y, H, start, name):
    n = len(y)
    days, hour = np.divmod(np.arange(-n, H) + start.hour, 24)
    day, wd, holiday, dst = _calendar(start, days, name)

    # Approximate changes relative to a mild weekday, as fractions of its mean.
    north = name in ('Maine', 'Vermont')
    coast = name in ('Southeast Massachusetts', 'Rhode Island')
    inland = name in ('West and Central Massachusetts', 'New Hampshire')
    cooling = .14 if north else .41 if coast else .28 if inland else .35
    heating = .26 if name == 'Vermont' else .14 if name == 'Maine' else .20
    weekend = .08 if north else .12 if inland or 'Boston' in name else .10
    off = holiday - weekend*(wd >= 5) + .01*((wd == 5).astype(float) - (wd == 6))

    ac = cooling * np.exp(-.5*((day - 210)/33)**2)
    heat = heating * np.exp(-.5*(((day - 18 + 182) % 365 - 182)/42)**2)
    afternoon = .5*np.cos((hour - 16)*np.pi/12)

    # Shift the lighting peaks with sunrise and sunset, keeping the daily mean.
    sun = 1.55*np.cos((day - 172)*2*np.pi/365)
    dusk, dawn = 18 + dst + sun, 6 + dst - sun
    lights = .08/(1 + np.exp(2*(dusk - hour - .5)))
    lights += .04/(1 + np.exp(2*(hour + .5 - dawn)))
    lights -= (.08*(24 - dusk) + .04*dawn)/24
    prior = 1 + off + heat + ac*(1 + afternoon) + lights

    # Estimate the local MW scale on complete days. A lower quantile gives
    # mild days more influence when the month contains a heat wave.
    full = slice((-start.hour) % 24, n - start.hour)
    rows = y[full].reshape(-1, 24)
    daily = rows.mean(axis=1)
    expected = prior[full].reshape(-1, 24)
    level = daily / expected.mean(axis=1)
    weights = np.exp(days[full][::24]/30)
    robust = weights / (1 + ((level/np.median(level) - 1)/.10)**2)
    scale = np.average(level, weights=robust)
    cool, warm = ac[full][::24], heat[full][::24]
    low = expected.mean(axis=1) - .02 - .15*np.sqrt(cool) - .08*np.sqrt(warm)
    anchor = np.quantile(daily/low, .20)
    scale += .6 * min(1., cool.mean()/.06) * (anchor - scale)

    # Remove weather variation before pooling hourly patterns. Saturday
    # and Sunday each borrow half their shape from the combined weekend.
    sensitivity = 1 + np.minimum(ac/.10, 1)*afternoon
    residual = rows/scale - expected
    residual -= residual.mean(axis=1, keepdims=True)*sensitivity[full].reshape(-1, 24)
    dow = wd[full][::24]

    def profile(mask):
        return np.average(residual[mask], axis=0, weights=weights[mask])

    both = profile(dow >= 5)
    table = np.array([profile(dow < 5)]*5 +
                     [(both + profile(dow == j))/2 for j in (5, 6)])
    typical = prior + table[wd, hour]
    anomaly = (y[-1]/scale - typical[n-1]) / sensitivity[n-1]
    carry = anomaly * np.exp(-np.arange(1, H+1)/32)
    return scale * (typical[n:] + sensitivity[n:]*carry)


def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        center = _load(np.asarray(y, float), H, start, name)
        # Shift all quantiles together, retaining base's hourly spread.
        result = q + .75*(center - q.mean(axis=0))
        if result.shape == (9, H) and np.isfinite(result).all():
            return result
    except Exception:
        pass
    return q
