import numpy as np
import base

P = np.arange(1, 10) / 10
YEAR = 365.25


def calendar(name, day):
    months = base.CARD[name]['months']
    return np.interp(day, (np.arange(12)+.5)*YEAR/12, months, period=YEAR)


def sun(day):
    # Daily horizontal insolation up to a constant factor.
    g = 2*np.pi*(day-2)/YEAR
    lon = 2*np.pi*(day-80)/YEAR + .033*(np.sin(g)-1)
    dec = np.arcsin(np.sin(np.radians(23.44))*np.sin(lon))
    lat = np.radians(50.91)
    u = np.sin(lat)*np.sin(dec)
    v = np.cos(lat)*np.cos(dec)
    h = np.arccos(-u/v)
    return (u*h+v*np.sin(h))*(1+.033*np.cos(g))


def quantile(z, weights=None):
    if weights is None:
        return np.nanquantile(z, P)[:, None]
    idx = np.flatnonzero(np.isfinite(z))
    idx = idx[np.argsort(z[idx])]
    w = weights[:, idx]
    c = (np.cumsum(w, axis=1)-w/2)/w.sum(axis=1, keepdims=True)
    values = z[idx]
    return np.array([np.interp(P, row, values) for row in c]).T


def radiation(y, day, H):
    # Compare transmission on days with similar incoming solar energy.
    s = sun(day)
    z = y/s[:-H]
    dist = np.log(s[None, :-H]/s[-H:, None])
    w = np.exp(-.5*(dist/.2)**2)
    w[:, ~np.isfinite(z)] = 0
    mass = w.sum(axis=1)
    q = quantile(z, w)
    # Stabilize the central quantiles when clear and cloudy days form two modes.
    center = w @ np.nan_to_num(z) / mass
    p = P[:, None]
    q += 2*p*(1-p)*(center-q[4])
    return np.sort(q, axis=0)*s[-H:], mass/(mass+14)


def moisture(y, day, H, name):
    # On a log scale the three moisture measures track dew point.
    key = 'dew point (degC)'
    mu = calendar(key, day)
    r = y if name == key else np.log(y)/.069
    # Fit a regularized phase correction to the historical anomalies.
    t = (calendar(key, day-15)-calendar(key, day+15))/2
    e = r-mu[:-H]
    valid = np.isfinite(e)
    x = t[:-H][valid]
    x = x-x.mean()
    lag = (x @ e[valid])/(x @ x + 120)
    mu += np.clip(lag, -1, 1)*t
    q = quantile(r-mu[:-H])+mu[-H:]
    return q if name == key else np.exp(.069*q)


def model(y, H, start, name, b):
    day = start.timetuple().tm_yday + np.arange(-len(y), H)
    lead = np.arange(1, H+1)
    rate = 3
    weight = 1.
    if 'radiation' in name:
        q, weight = radiation(y, day, H)
        rate = 2
    elif name.startswith(('actual water', 'specific humidity', 'water vapour concentration', 'dew point')):
        q = moisture(y, day, H, name)
        weight = min(1., len(y)/180)
        if name.startswith('dew'):
            weight *= .5
    elif name.startswith(('saturation', 'water vapour pressure deficit')):
        # Approximate log saturation pressure. VPD also scales with 100-RH.
        mu = .066*calendar('air temperature (degC)', day)
        if name.startswith('water'):
            mu -= calendar('relative humidity (%)', day)/20
        s = np.exp(mu)
        q = quantile(y/s[:-H])*s[-H:]
    elif name.startswith(('wind speed', 'maximum wind', 'relative humidity')):
        rh = name.startswith('relative')
        y = 100-y if rh else np.where(y < 0, np.nan, y)
        mu = calendar(name, day)
        if rh:
            mu = -mu/np.nanmean(y)
        valid = np.isfinite(y)
        x = mu[:-H][valid]
        x = x-x.mean()
        z = np.log(np.maximum(y[valid], np.nanquantile(y, .05)))
        slope = (x @ z)/(x @ x)
        s = np.exp(mu*np.clip(slope, 1, 3))
        q = quantile(y/s[:-H])*s[-H:]
        if rh:
            q = 100-q[::-1]
            weight = .5
    elif name.startswith(('wind direction', 'rainfall', 'duration')):
        s = sun(day)
        dist = s[None, :-H]-s[-H:, None]
        q = quantile(y, np.exp(-.5*(dist/.4)**2))
        weight = min(.8, len(y)/180)
    elif name.startswith(('air temperature', 'potential temperature', 'logger temperature', 'carbon dioxide')):
        if name.startswith('carbon'):
            y = np.where(y < 0, np.nan, y)
        mu = calendar(name, day)
        q = quantile(y-mu[:-H])+mu[-H:]
        weight = .5
    else:
        return b
    q = b+weight*(q-b)*(1-np.exp(-lead/rate))
    if name.startswith('relative humidity'):
        return np.clip(q, 0, 100)
    return q


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float)
    if not np.isfinite(y).any():
        return np.zeros((9, H))
    try:
        b = base.base(y, H, m, freq, start, name)
        if b.shape != (9, H) or not np.isfinite(b).all():
            raise ValueError
    except Exception:
        return np.repeat(quantile(y[np.isfinite(y)]), H, axis=1)
    try:
        with np.errstate(invalid='raise', divide='raise', over='raise'):
            q = model(y, H, start, name, b)
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(q, axis=0)
    except Exception:
        pass
    return b
