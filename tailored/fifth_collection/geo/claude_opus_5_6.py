"""奥地利气象站气温：base 与一个“气候常年值 + 距平衰减 + 日照推动的日变化”的小模型按时效掺和。"""
import math, numpy as np, base

# 各站十、十一、十二、一月的常年月平均气温（°C，按 1991-2020 的气候常识和海拔估的，不是任何一年的实况）
NORM = {'1': (8.2, 2.8, -1.4, -2.3), '23': (10.0, 4.8, 1.0, 0.0), '50': (9.6, 3.6, -0.8, -1.5), '71': (8.0, 3.2, -0.4, -1.3),
        '95': (9.0, 3.3, -1.8, -3.0), '121': (6.8, 1.1, -2.6, -3.5), '146': (7.4, 1.6, -2.2, -3.0), '167': (8.1, 2.8, -1.3, -2.3),
        '221': (10.3, 5.3, 1.2, 0.3), '2602': (10.2, 5.1, 0.9, -0.1), '4611': (9.3, 4.1, 0.4, -0.5), '5882': (10.8, 5.7, 1.7, 0.8),
        '7110': (8.3, 3.1, -0.9, -1.8), '9110': (8.6, 2.9, -1.5, -2.3), '10500': (8.2, 3.6, 0.2, -0.8), '11706': (6.9, 1.1, -2.9, -3.7),
        '12530': (8.9, 3.0, -1.6, -2.5), '14103': (10.4, 4.9, 1.2, 0.4), '15210': (7.9, 2.2, -1.6, -2.4), '16411': (9.3, 4.6, 1.2, 0.2),
        '17701': (5.6, -0.1, -4.1, -5.0), '19711': (7.9, 2.3, -1.7, -2.5), '21300': (8.5, 3.2, -1.5, -2.7)}
MID = np.array([288.5, 319., 349.5, 380.5])
WARM = .6                      # 近十来年比 1991-2020 年暖的部分
P = dict(k=20., rho=.75, sd=4.0, wq=(.3, .7), back=21)
Z = np.array([-1.2816, -.8416, -.5244, -.2533, 0, .2533, .5244, .8416, 1.2816])


def normal(name, d):
    """常年值：过四个月中点的三次曲线，十月以前按十月初的斜率外推"""
    c = np.polyfit((MID-320)/30, np.array(NORM[name]), 3); x = (np.asarray(d, float)-320)/30; lo = (274.-320)/30
    f = np.polyval(c, np.maximum(x, lo)); return f+np.minimum(x-lo, 0)*np.polyval(np.polyder(c), lo)+WARM


def sunresp(d, per):
    """某天（年内第几天）的晴空日照经过约三小时的热惯性以后的样子，减去日平均；世界时，奥地利中部"""
    g = 2*np.pi*(d-1)/365.25; dec = .006918-.399912*np.cos(g)+.070257*np.sin(g)-.006758*np.cos(2*g)+.000907*np.sin(2*g)
    h = (np.arange(per)+.5)*24/per; eq = 229.18*(.000075+.001868*np.cos(g)-.032077*np.sin(g)-.014615*np.cos(2*g)-.040849*np.sin(2*g))/60
    a = np.deg2rad(15*(h+13.5/15+eq-12)); la = np.deg2rad(47.4); s = np.maximum(np.sin(la)*np.sin(dec)+np.cos(la)*np.cos(dec)*np.cos(a), 0)
    r = np.exp(-np.arange(per)*24/per/3.); r /= r.sum(); x = np.real(np.fft.ifft(np.fft.fft(s)*np.fft.fft(r))); return x-x.mean()


def model(y, H, per, start, name):
    """返回 (每步的中位数, 日平均部分, 日变化部分)"""
    g = np.flatnonzero(np.isfinite(y)); i = np.arange(len(y)); j = np.clip(np.searchsorted(g, i), 1, len(g)-1)      # 两小时以内的缺口用直线补上
    y = np.where(np.isfinite(y) | (g[j]-g[j-1] > per//12) | (i > g[-1]) | (i < g[0]), y, np.interp(i, g, y[g]))
    n = len(y)//per; T = y[len(y)-n*per:].reshape(n, per); off = start.hour*3600+start.minute*60
    doy0 = (start-type(start)(start.year, 1, 1)).total_seconds()/86400+1; good = np.isfinite(T).mean(1) > .95
    dm = np.where(good, np.nanmean(np.where(np.isfinite(T), T, np.nan), 1), np.nan); dd = doy0+np.arange(-n, 0)+.5
    a = dm-normal(name, dd); ok = np.flatnonzero(good); b = a[ok].sum()/(len(ok)+P['k'])          # 本站跟常年值的偏差，往零收
    last = a[ok[-1]]-b if n-1-ok[-1] < 2 else 0.
    t = np.arange(H)/per; mean = normal(name, doy0+t)+b+last*P['rho']**(t+.5)
    J = ok[-P['back']:]; D = T[J]; tr = np.linspace(-.5, .5, per, endpoint=False)
    D = D-np.nanmean(D, 1, keepdims=True); shape = np.nanmean(D, 0); shape = shape-tr*(shape[-3:].mean()-shape[:3].mean()); shape -= shape.mean()
    k = max(6, per//24); shape = np.convolve(np.r_[shape[-k:], shape, shape[:k]], np.ones(2*k+1)/(2*k+1), 'valid')
    s0 = int(round(off/86400*per)) % per
    R = np.mean([np.roll(sunresp(x, per), -s0) for x in dd[J]], 0); gain = float((R*shape).sum()/(R*R).sum())
    diur = np.concatenate([shape+max(gain, 0)*(np.roll(sunresp(doy0+i+.5, per), -s0)-R) for i in range(H//per+1)])[:H]
    return mean+diur, mean, diur


def _go(y, H, m, freq, start, name, b):
    y = np.asarray(y, float); per = 144; med, mean, diur = model(y, H, per, start, name); t = (np.arange(H)+.5)/per
    w = P['wq'][0]+(P['wq'][1]-P['wq'][0])*np.minimum(t/3, 1); w = w*np.minimum(t/.5, 1)          # 头半天多听 base
    s = P['sd']*np.sqrt(1-P['rho']**(2*(t+.2))); q = med+Z[:, None]*s
    return np.sort((1-w)*b+w*q, 0)


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        with np.errstate(all='ignore'): q = _go(y, H, m, freq, start, name, b)
        return q if q.shape == b.shape and np.isfinite(q).all() else b
    except Exception: return b
