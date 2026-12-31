"""Seven-day E-REDES forecasts, quarter-hourly UTC input and output."""
import datetime as dt

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtr, ndtri

import base


P = np.arange(1, 10) / 10
Z = ndtri(P)[:, None]
S = np.arange(96)
TOTAL = ('consumption_total', 'production_total')
LOADS = TOTAL + ('consumption_bt', 'consumption_mt', 'consumption_at', 'production_dgm')


def day_type(d):
    if (d.month, d.day) in ((10, 5), (12, 1), (12, 8), (12, 25)):
        return 7
    return d.weekday()


def calendar(start, n, H):
    # Only October to December is needed. On the Lisbon changeover Sunday
    # the archive has an extra one-hour delay, visible even in solar output.
    days = [start.date() + dt.timedelta(days=i) for i in range(-n, H//96 + 1)]
    oct31 = dt.date(start.year, 10, 31)
    change = oct31 - dt.timedelta(days=(oct31.weekday() + 1) % 7)
    summer = np.array([int(d < change) for d in days])
    delay = np.array([int(d == change) for d in days])
    return days, summer, delay


def wall_time(y, H, summer, delay):
    n = len(y)//96
    offset = 4*(summer - delay)
    idx = (96*np.arange(n) - offset[:n])[:, None] + S
    history = y[idx.clip(0, len(y)-1)]
    for i in np.flatnonzero(delay[:n-1]):
        # The clock catches up between 00:00 and 00:15 the next day.
        history.ravel()[i*96+93:i*96+97] = np.linspace(
            history[i, 92], history[i+1, 1], 6)[1:-1]
    h = np.arange(H)
    future = np.maximum(h + offset[n+h//96], 0)
    return history, future


def sun(days):
    # Solar noon UTC and half the daylight duration in quarter hours.
    g = 2*np.pi*(np.array([d.timetuple().tm_yday for d in days])-1)/365.25
    eq = 229.18*(.000075+.001868*np.cos(g)-.032077*np.sin(g)
                 -.014615*np.cos(2*g)-.040849*np.sin(2*g))
    dec = (.006918-.399912*np.cos(g)+.070257*np.sin(g)-.006758*np.cos(2*g)
           +.000907*np.sin(2*g)-.002697*np.cos(3*g)+.00148*np.sin(3*g))
    noon = 48 + 8.1/3.75 - eq/15
    length = np.arccos(-np.tan(np.deg2rad(39.5))*np.tan(dec))*48/np.pi
    return noon, length


def photovoltaic(y, H, days, delay):
    n = len(y)//96
    noon, length = sun(days)
    phase = (S+.5-noon[:, None]-4*delay[:, None])/length[:, None]
    # A moderate correction for peak output in addition to the time warp.
    scale = (length/length[n])**.8
    rows = range(max(0, n-32), n)
    hist = y.reshape(n, 96)/scale[:n, None]
    out = []
    for d in range(n, n+H//96):
        values = [np.interp(phase[d], phase[i], hist[i]) for i in rows]
        out.append(np.quantile(values, P, axis=0)*scale[d])
    return np.hstack(out)


def lighting(a, ordinary, days, summer):
    # Use the workday noon dip and evening ramp as proxies for the amount
    # of self-generation and lighting exposed to a change in daylight.
    u = np.median(a[ordinary][-20:], axis=0)
    dip = (u[36:40].mean()+u[66:70].mean())/2 - u[49:55].mean()
    ramp = u[78:82].mean() - u[68:72].mean()
    noon, length = sun(days)
    phase = (S+.5-noon[:, None]-4*summer[:, None])/length[:, None]
    solar = np.cos(np.pi/2*np.clip(phase, -1, 1))**1.4
    dark = 1/(1+np.exp((1-np.abs(phase))*14))
    return max(ramp, 0)/3*dark - (.2*np.ptp(u)+.5*max(dip, 0))*solar


def load_model(y, H, days, summer, delay, name):
    a, ix = wall_time(y, H, summer, delay)
    n = len(a)
    kind = 'total' if name in TOTAL else name.split('_')[-1]
    wd = np.array([day_type(d) for d in days])
    prev = np.array([day_type(d-dt.timedelta(days=1)) for d in days])
    restart = (prev >= 5) & (wd < 5)
    X = np.column_stack([np.ones(len(days)), wd >= 5, wd >= 6, restart,
                         wd == 4, wd == 1, wd == 3, wd == 7])
    adj = lighting(a, wd[:n] < 5, days, summer)
    # The grid totals agree to rounding. Market production is also affected
    # by holiday demand, though it excludes the distribution injections.
    card = base.CARD['consumption_total' if name in TOTAL else name]
    events = base.CARD['consumption_total'] if kind == 'dgm' else card
    season = np.interp([d.month+(d.day-15.5)/30.5 for d in days],
                       np.arange(1, 13), card['months'])
    special = np.array([events['days'].get(d, (None, 0.))[1] for d in days])
    growth = np.exp(.7*(season-season[n]) + special)
    a = (a-adj[:n])/growth[:n, None]

    # Weighted ridge regression for all 96 slots together. Pool ordinary
    # weekdays, and let the previous day off affect primarily the morning.
    w = 2.**(np.arange(-n, 0)/8) * np.where(summer[:n] != summer[n], .36, 1.)
    w *= np.where(wd[:n] == 7, .25, 1.) * np.where(delay[:n], .5, 1.)
    w *= np.where(special[:n] < -.03, .4, 1.)
    w /= w.max()
    x = X[:n]
    matrix = x.T*w
    penalty = np.array([0, .01, .015, .02, 1.8, 4, 4, .1])
    if kind == 'dgm':
        penalty[1:4] = [.1, .45, .3]
    early = np.linalg.solve(matrix@x + np.diag(penalty), matrix@a)
    penalty[3] = 4
    late = np.linalg.solve(matrix@x + np.diag(penalty), matrix@a)
    f = np.clip((S-24)/12, 0, 1)
    coef = early*(1-f) + late*f
    fit = X@coef
    for i, d in enumerate(days):
        if (d.month, d.day) == (12, 24):
            # From a shortened working day toward a Saturday afternoon.
            fit[i] += np.clip((S-16)/40, .25, 1)*coef[1]

    res = a-fit[:n]
    sigma = gaussian_filter1d(1.8*np.average(abs(res), axis=0, weights=w), 3)
    sigma = np.maximum(sigma, .55*sigma.mean())
    med = fit*growth[:, None] + adj
    center = med[n:].ravel()[ix]
    h = np.arange(H)
    lag = dict(dgm=70, at=55, mt=48, total=30, bt=36)[kind]
    error = y[-1] - med.ravel()[96*n+4*summer[n-1]-1]
    center += error*np.exp(-(h+1)/lag)
    if kind in ('at', 'mt'):
        shift = gaussian_filter1d(np.median(res[-3:], axis=0), 6, mode='wrap')
        center += .35*shift[ix % 96]*(1-np.exp(-h/lag))
    spread = sigma[ix % 96]*np.sqrt(1-np.exp(-(h+2)/22))
    j = n + ix//96
    unusual = (wd[j] == 7) | (prev[j] == 7) | (special[j] < -.03)
    spread *= np.where(unusual, 1.35, 1.)
    if kind == 'dgm':
        # The wind contribution to residual demand is asymmetric.
        sample = np.quantile(res[-21:], P)[:,None]
        sample = (sample-np.mean(res[-21:]))/(np.std(res[-21:])+1.e-9)
        return center + (.45*sample+.55*Z)*spread
    return center + Z*spread


def scheduled(y, H, days, summer, delay, name):
    a, ix = wall_time(y, H, summer, delay)
    n = len(a)
    h = np.arange(H)
    if name == 'injection_hidrica':
        # Pool adjacent slots and adapt to substantial changes in flow.
        a = a[-14:]
        vals = a[:, (S[:, None]+np.arange(-1, 2)) % 96]
        q = np.quantile(vals, P, axis=(0, 2))[:, ix % 96]
        shift = np.median(a[-2:]) - np.median(a)
        width = np.median(abs(a-np.median(a))) + 1e-9
        q += shift*np.clip((abs(shift)/width-1)/2, 0, 1)
        q += (y[-1]-q)*np.exp(-(h+1)/6)
        return q

    # Both industrial series spend long stretches on distinct plateaux.
    # Pool nearby slots within workdays, Saturdays or Sundays.
    mat = name == 'consumption_mat'
    wd = np.array([day_type(d) for d in days])
    group = np.clip(wd, 4, 5 if mat else 6)
    k = 3 if mat else 2
    slots = (S[:, None] + np.arange(-k, k+1)).clip(0, 95)
    profiles = {}
    for g in np.unique(group[n:]):
        rows = np.flatnonzero((group[:n] == g) & (wd[:n] != 7))[-24:]
        if not len(rows):
            raise ValueError("no comparable day")
        profiles[g] = np.quantile(a[rows][:, slots], P, axis=(0, 2))
    q = np.hstack([profiles[g] for g in group[n:]])[:, ix]
    level = np.median(y[-4:])
    if mat:
        q += (level-q)*np.exp(-(h+1)/16)
    else:
        ref = np.median(profiles[6][4, :20]) if wd[n] == 6 else np.median(a[-10:, :20])
        q += (level-ref)*np.exp(-h/80)
        general = np.quantile(a[-21:], P, axis=0)
        off = np.median(a[-3:]-general[4])
        q = .65*q + .35*(general[:, ix % 96]+off*np.exp(-h/250))
    return q


def wind(y, H, name):
    mat = y.reshape(-1, 96)[-42:]
    floor = np.zeros(96)
    if name == 'injection_rede_dist':
        # Quiet hours provide a proxy for non-wind network injections.
        floor = .75*gaussian_filter1d(np.quantile(mat, .1, axis=0), 4, mode='wrap')
    v = np.maximum(mat-floor, 0)
    q = np.quantile(v, P)[:, None]
    diff = np.quantile(v, P, axis=0) - q
    h = np.arange(1, H+1)
    slot = (h-1) % 96
    pattern = .4*gaussian_filter1d(diff, 6, axis=1, mode='wrap')[:, slot]

    # Short ramps fade in hours, weather systems persist longer. Reduce
    # dependence on the last sample progressively through the first days.
    last = v[-1, -1]
    rho = np.exp(-(h/96)**1.4)
    slope = (last-v[-1, -5])/4
    center = q[4]+(last-q[4])*rho + slope*h*np.exp(-h/7)
    center += .15*(np.median(v[-1, -16:])-q[4])*(1-rho)*np.exp(-h/288)

    # Blend the marginal spread with a conditional one on the rank scale.
    # Near a production limit the uncertainty is asymmetric.
    rank = np.clip(np.mean(v <= last), .005, .995)
    innovation = np.sqrt(1-rho**2)
    z = ndtri(rank)*rho + Z*innovation
    u = np.linspace(0, 1, 201)
    conditional = np.interp(ndtr(z), u, np.quantile(v, u))
    spread = .5*(conditional-conditional[4] + innovation*(q-q[4]))
    pred = center + spread + (1-rho)*pattern
    return floor[slot] + np.maximum(0, pred)


def forecast(y, H, start, name):
    days, summer, delay = calendar(start, len(y)//96, H)
    if name in LOADS:
        return load_model(y, H, days, summer, delay, name)
    if name == 'injection_fotovoltaica':
        return photovoltaic(y, H, days, delay)
    if name in ('consumption_mat', 'injection_cogeracao', 'injection_hidrica'):
        return scheduled(y, H, days, summer, delay, name)
    if name in ('injection_eolica', 'injection_rede_dist'):
        return wind(y, H, name)
    if name == 'injection_outras_tecnologias':
        # Recent night level plus a separate, repeatable daytime increment.
        a = y.reshape(-1, 96)
        night = np.median(a[:, np.r_[:23, 80:96]], axis=1)
        shape = np.median((a-night[:, None])[-14:], axis=0)
        h = np.arange(H)
        level = np.median(night[-21:])
        center = level + (np.median(y[-12:])-level)*np.exp(-h/200)
        center += shape[(h-4*delay[len(a)+h//96]) % 96]
        res = a[-21:] - shape
        pooled = np.quantile(res, P)[:, None]
        width = np.sqrt(1-np.exp(-(h+1)/72))
        noise = np.median(abs(np.diff(night[-21:])))
        return center + (pooled-pooled[4]+.5*noise*Z)*width
    raise ValueError("unknown series")


def predict(y, H, m, freq, start, name):
    try:
        if H == 672 and m == 96 and not (start.hour or start.minute) and len(y) >= 8*96:
            x = np.asarray(y, float)
            x = x[-(len(x)//96)*96:]
            ok = np.flatnonzero(np.isfinite(x))
            if len(ok) >= .9*len(x) and ok[-1] >= len(x)-96:
                x = np.interp(np.arange(len(x)), ok, x[ok])
                q = forecast(x, H, start, name)
                if q.shape == (9, H) and np.isfinite(q).all():
                    return np.maximum(0, np.sort(q, axis=0))
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
