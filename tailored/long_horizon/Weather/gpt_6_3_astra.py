import datetime
import numpy as np
import base


def sun(start, j):
    # Observations are labelled by the end of the ten-minute interval.
    utc = start - datetime.timedelta(hours=1)
    return base._A._sunlight(utc, 600, j-1, 50.91, 11.57)


def light(y, t, start, name):
    n = len(y)
    # Align both edges of daylight before estimating cloud attenuation.
    g = sun(start, np.arange(-n-18, len(t)-n+18))
    edges = np.stack([g[i:i+n] for i in range(37)])
    offset = np.argmin(((edges > 0) != (y > 0)).sum(1) + (np.arange(-18, 19)/10)**2)
    s = g[offset:offset+len(t)]
    scale = 1 if name.startswith('short') else 2.5 if name.startswith('max') else 2
    prior = (500 + 250*s.max()) * scale
    s = s * (s / (.75*s.max()))**.15
    v = s[:n]
    level = (2*prior + (y @ v)/(v @ v))/3
    w = np.exp(t[:n]/12)*v
    now = (w @ y + .01*level)/(w @ v + .01)
    p = level + (now-level)*np.exp(-(t[n:]+1)/48)
    # Cloud variability in the window, away from the horizon.
    high = v > v.max()/4
    spread = np.quantile(y[high]/v[high], np.arange(1, 10)/10)
    spread -= spread.mean()
    return s[n:] * np.maximum(0, p + spread[:, None])


def rain(y, h, duration):
    # A point mass at zero, with a decaying probability of continued rain.
    a = (y[-1] + y[-3:].mean())/2
    prob = np.mean(y[-3:] > 0)
    if duration:
        rate = (600 + a)/2
        prob = min(1, a/rate)
        unit = 10
    else:
        rate = min(a, .3) + max(0, a-.3)*np.exp(-h/3)
        unit = .1
    prob = prob * np.exp(-h/(6 + 12*prob))
    wet = np.arange(1, 10)[:, None]/10 + prob - 1
    q = rate * np.maximum(0, 2*wet/(prob+1e-12))
    if duration:
        q = np.minimum(q*1.5, 600)
    return unit*np.round(q/unit)


def adjust(y, H, start, name, q):
    n = len(y)
    t = np.arange(-n, H)
    kind = name.split()[0]
    if kind == 'carbon':
        return q

    # The standardisation and calendar in base give a weak seasonal prior.
    def climate(key):
        day = base._A._doy(start, 600, t)
        return base.SCALE[key][0], base._A._season(base.CARD[key]['months'], day)

    mu, z = climate(name)
    # The observed solar noon moved earlier after May.
    shift = 8 if start.month >= 6 else 0
    clock = (t + start.hour*6 + start.minute/10 + shift)*np.pi/72
    x = y
    # Stationary covariance indexed by elapsed hours. Sample older data hourly.
    lag = np.arange(len(t))/6
    def decay(hours):
        return np.exp(-lag/hours)

    def smooth(hours):
        return (1+lag/hours)*decay(hours)

    noise = .002
    weight = .8
    cycle = None
    if name.startswith('air pressure'):
        mean = mu + .5*np.sin(clock) + .3*np.cos(2*clock+np.pi/3)
        k = .6*smooth(48) + .4*smooth(12) + .0005*smooth(1)
        noise = .0001
        weight = .75 + .25*decay(12)[1:H+1]
    elif kind in ('actual', 'specific', 'dew', 'water') and 'deficit' not in name:
        mean = mu + (z if kind == 'dew' else 2*z)
        # Weak afternoon drying in warm months, reversed in winter.
        swing = z / max(abs(base.CARD[name]['months']))
        mean -= .5*swing*np.cos(clock-4) * (1 if kind == 'dew' else mean/12)
        k = (1+lag/72)*decay(24) + .2
    elif 'wind direction' in name:
        weight = .5
        mean = np.full(len(t), 190.)
        k = .5*decay(12) + .25*decay(.5) + .1
        noise = .3
    else:
        wind = 'wind' in name
        # Thermal response lags insolation. Daytime mixing drives winds sooner.
        s = sun(start, np.arange(-n-288, H)+shift)
        w = np.exp(-np.arange(288)/(6 if wind else 30))
        v = np.convolve(s, w/w.sum(), 'valid')[1:]
        v -= v[:n].mean()
        if wind:
            mean = mu*np.exp(2*z)*.9 + (4 if kind == 'maximum' else 2.5)*v
            k = .5*decay(24) + .3*decay(3) + .1
            noise = .12
        else:
            a = 1
            if kind == 'saturation':
                mu, z = climate('air temperature (degC)')
                x = np.log(y/6.112)
                x = 243.12*x/(17.62-x)
            elif kind == 'relative':
                mu += 4
                z *= 1.5
                a = -4
            elif 'density' in name:
                a = -4.3
            elif kind == 'logger':
                a = 1.2
            elif 'deficit' in name:
                x = np.sqrt(y)
                mu, z, a = 2, 2*z, .25
            humid = kind in ('relative', 'water')
            if not humid:
                mu -= a
            mix = .75*s.max()**2
            cycle = (1-mix)*2*v/np.ptp(v[:n]) + mix*np.cos(clock-4)
            amp = min(4.5, 1+6*s.max()**2)
            mean = mu + z + a*amp*cycle
            if humid:
                # Prolonged saturation weakens the usual day-night contrast.
                saturated = y >= 100 if kind == 'relative' else y <= 0
                weight /= 1 + 2*saturated.mean()
                k = .8*decay(18) + .2*decay(3) + .15
            else:
                k = .4*smooth(18) + .6*decay(36) + .15

    # Condition on the observed weather and a slowly varying daily amplitude.
    i = np.r_[np.arange(0, n-12, 6), np.arange(n-12, n)]
    j = np.r_[i, n:n+H]
    d = abs(j[:, None]-i)
    K = k[d]
    if cycle is not None:
        K += (.5+decay(24))[d] * np.outer(cycle[j], cycle[i]) * (amp/8)**2
    beta = np.linalg.solve(K[:len(i)] + noise*np.eye(len(i)), (x-mean[:n])[i])
    p = mean[n:] + K[len(i):] @ beta
    if kind == 'saturation':
        p = 6.112*np.exp(17.62*p/(243.12+p))
    elif 'deficit' in name:
        p = np.maximum(p, 0)**2
    out = q + weight*(p-q.mean(0))
    if kind == 'relative':
        return np.clip(out, 0, 100)
    if 'wind direction' in name:
        return np.clip(out, 0, 360)
    if kind in ('dew', 'air', 'potential', 'logger'):
        return out
    return np.maximum(0, out)


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float)
    try:
        valid = y > -1000
        x = y if valid.all() else np.interp(np.arange(len(y)), np.flatnonzero(valid), y[valid])
        if 'radiation' in name:
            r = light(x, np.arange(-len(x), H), start, name)
        elif 'rain' in name:
            r = rain(x, np.arange(1, H+1), name.startswith('duration'))
        else:
            q = base.base(x, H, m, freq, start, name)
            r = adjust(x, H, start, name, q)
        if r.shape == (9, H) and np.isfinite(r).all() and (np.diff(r, axis=0) >= 0).all():
            return r
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
