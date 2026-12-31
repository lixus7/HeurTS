"""Jena weather: base for the first day, then a growing pull toward the normal level of the season.
Five days of history do not show what is normal for the time of year; daily anomalies are nearly forgotten after two or three days."""
import datetime as dt
import numpy as np
import base

T0, D0, P0, SW0 = 10.2, 5.0, 989.5, 100.       # yearly means: air temperature, dew point, pressure, short wave radiation
WMAX, TAU, TAUP, SHAPE, RAIN = .7, 1.6, 3., .3, .4   # largest pull, its time scale in days (pressure is slower), pull of the daily shape, rain is mostly zero
POSITIVE = ('humidity', 'vapour', 'wind', 'rain', 'radiation')


def season(name, day):
    return base._A._season(base.CARD[name]['months'], day)


def es(t):                                     # saturation vapour pressure over water (Magnus)
    return 6.11*np.exp(17.62*t/(243.12+t))


def normal(name, day):
    """normal daily mean for the day of the year; everything about heat and moisture follows from temperature, dew point and pressure"""
    k = name.split(' (')[0]; T = T0+season('air temperature (degC)', day); D = D0+season('dew point (degC)', day); one = np.ones_like(day)
    E, X = 1.04*es(D), 1.04*es(T)              # a little above es(mean) because es is convex
    if 'radiation' in k: return SW0*np.exp(1.15*season('short wave downward radiation (W/m2)', day))*(1. if k.startswith('short') else 2.4 if k.startswith('max') else 1.97)
    if k == 'wind speed': return 2.1*np.exp(season(name, day))
    if k == 'maximum wind speed': return 3.6*np.exp(season(name, day))
    if k == 'relative humidity': return 73+season(name, day)
    return {'air pressure': P0*one, 'air temperature': T, 'potential temperature': T+274, 'dew point': D, 'logger temperature': T+11, 'saturation water vapour pressure': X,
            'actual water vapour pressure': E, 'water vapour pressure deficit': X-E, 'specific humidity': 622*E/P0, 'water vapour concentration': 1000*E/P0,
            'air density': (P0-.378*E)*1e5/287.05/(T+273.15), 'wind direction': 180*one, 'rainfall': .012*one, 'duration of rain': 28*one}[k]


def adjust(q, y, H, m, start, name):
    x = np.arange(1, H+1)/m; day = (start-dt.datetime(start.year, 1, 1)).total_seconds()/86400+1+x
    L = normal(name, day); rain = 'rain' in name; ratio = rain or 'radiation' in name or 'wind sp' in name or 'deficit' in name
    w = WMAX*(1-np.exp(-x/(TAUP if name.startswith('air pressure') else TAU))); p = q.mean(0)
    if H >= m: c = np.r_[0, np.cumsum(p)]; i = np.clip(np.arange(H)-m//2, 0, H-m); d = (c[i+m]-c[i])/m      # daily mean of the forecast
    else: d = np.full(H, p.mean())
    if ratio: q = q*np.exp(np.clip(w*np.log(L/(np.maximum(d, 0)+1e-3*L)), -1.5, 1.5))
    else: q = q+w*(L-d)
    if rain: return q*(1-(1-(RAIN if name.startswith('rainfall') else np.sqrt(RAIN)))*np.sqrt(np.minimum(1, x)))   # minutes of rain last longer than amounts: cut less
    n = len(y)//m*m
    if n >= 2*m:
        a = y[-n:].reshape(-1, m).mean(0); a = (np.roll(a, 1)+a+np.roll(a, -1))/3; a = np.resize(a, H); h = a.mean()
        g = L*np.maximum(a/max(h, 1e-9), 0) if ratio else L+a-h
        q = q+SHAPE*w*(g-q.mean(0))
    return q


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float); bad = y < -900       # -9999 marks a failed reading
    if bad.any() and not bad.all(): y = np.interp(np.arange(len(y)), np.flatnonzero(~bad), y[~bad])
    b = np.asarray(base.base(y, H, m, freq, start, name), float)
    try:
        if name.startswith('carbon'): return b
        q = adjust(b, y, H, m, start, name)
        if any(k in name for k in POSITIVE): q = np.maximum(q, 0)
        if 'relative' in name: q = np.minimum(q, 100)
        if 'direction' in name: q = np.clip(q, 0, 360)
        q = np.sort(q, 0)
        return q if q.shape == b.shape and np.isfinite(q).all() else b
    except Exception:
        return b
