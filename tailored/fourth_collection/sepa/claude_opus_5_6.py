"""苏格兰河流水位：base 之外再算一份“退水曲线 + 下雨抬高多少”，按步数逐渐掺进去。出错就退回 base。"""
import numpy as np
from scipy.ndimage import median_filter
import base

Q = np.arange(1, 10)/10
W = 24                                    # 看退水快慢用的窗口：6 小时
WEIGHT, T0 = .75, 48                      # 掺多少；多少步以后掺到一半（头半天基本听 base）
ERR0 = .4                                 # 退水曲线拟合误差到这么大时减半（闸坝、堵塞、台阶）
TRUST = {'133157': 0., '234315': .5, '14945': .5}   # 闸控的 Glenlochar、水库 Spey Dam、回水顶托的 Lunan Burn
SCALE, WIDE = 1.1, 1.2                    # 冬天土壤湿，同样的雨抬得略高；留一点余宽
N0 = 10.                                  # 通用形状相当于多少天的自家历史
HS = np.array([1, 4, 8, 16, 24, 48, 72, 96, 144, 192, 240, 288, 336, 384, 432, 480, 528, 576, 624, 672])
# 各站合起来的形状：退水线以上的偏差分位数，除以“平均每天涨多少”。无量纲，只在自家历史短时起作用
PR = np.array([[-0.01, -0.01, -0.00, 0.00, 0.00, 0.00, 0.01, 0.01, 0.04],
               [-0.03, -0.01, -0.00, 0.00, 0.01, 0.01, 0.02, 0.04, 0.13],
               [-0.05, -0.01, -0.00, 0.00, 0.01, 0.02, 0.04, 0.09, 0.26],
               [-0.07, -0.02, -0.00, 0.01, 0.02, 0.05, 0.08, 0.16, 0.58],
               [-0.10, -0.02, -0.00, 0.02, 0.05, 0.08, 0.11, 0.26, 0.89],
               [-0.10, -0.01, 0.01, 0.05, 0.10, 0.17, 0.28, 0.65, 1.51],
               [-0.08, -0.00, 0.02, 0.08, 0.17, 0.27, 0.54, 0.97, 2.10],
               [-0.05, 0.01, 0.05, 0.11, 0.27, 0.38, 0.68, 1.33, 2.39],
               [-0.01, 0.04, 0.12, 0.29, 0.41, 0.64, 1.04, 1.58, 2.76],
               [0.02, 0.09, 0.25, 0.45, 0.64, 0.92, 1.33, 1.86, 2.93],
               [0.06, 0.21, 0.41, 0.52, 0.77, 1.09, 1.54, 2.06, 3.21],
               [0.10, 0.28, 0.49, 0.72, 0.92, 1.28, 1.70, 2.13, 3.59],
               [0.21, 0.34, 0.60, 0.84, 1.05, 1.33, 1.79, 2.32, 3.71],
               [0.26, 0.47, 0.72, 0.95, 1.17, 1.47, 1.81, 2.40, 3.84],
               [0.33, 0.55, 0.80, 1.02, 1.23, 1.55, 1.89, 2.52, 3.99],
               [0.39, 0.59, 0.82, 1.07, 1.31, 1.63, 2.02, 2.81, 4.07],
               [0.39, 0.63, 0.86, 1.13, 1.41, 1.66, 2.09, 2.99, 4.16],
               [0.39, 0.72, 0.89, 1.19, 1.46, 1.73, 2.32, 3.07, 4.21],
               [0.44, 0.75, 0.96, 1.24, 1.48, 1.89, 2.60, 3.15, 4.31],
               [0.50, 0.75, 1.04, 1.29, 1.57, 1.95, 2.63, 3.20, 4.35]])


def fill(y):
    g = np.isfinite(y); return np.interp(np.arange(len(y)), np.flatnonzero(g), y[g])


def fit_recession(v):
    """-dx/dt = a (x-c)^b，用没有下雨的 6 小时窗口拟合；每段水位一票。返回 (误差, c, a, b)"""
    s = np.convolve(np.pad(v, (2, 2), 'edge'), np.ones(5)/5, 'valid'); d = s[:-W]-s[W:]
    cu = np.r_[0, np.cumsum(np.maximum(np.diff(s), 0))]; ok = (d > 0) & (cu[W:]-cu[:-W] <= .1*d+1e-9)
    lo = np.quantile(v, .001); sp = np.quantile(v, .95)-lo+1e-6; X = ((s[:-W]+s[W:])/2)[ok]; R = d[ok]/W; best = None
    if ok.sum() < 60: return None
    for c in lo-sp*np.array([.02, .05, .1, .2, .35]):
        g = X > c+1e-6; u = np.log(X[g]-c); z = np.log(R[g]); k = np.digitize(u, np.linspace(u.min(), u.max()+1e-9, 13))-1; T = []
        for j in range(12):
            q = k == j
            if q.sum() >= 8: T.append((u[q].mean(), np.median(z[q]), min(q.sum(), 96)**.5))
        if len(T) < 3: continue
        U, Z, w = np.array(T).T; w = w/w.sum(); um = w@U; zm = w@Z
        b = np.clip((w@((U-um)*(Z-zm))+.075)/(w@(U-um)**2+.05), 1, 3); e = w@(Z-zm-b*(U-um))**2
        if best is None or e < best[0]: best = (e, c, np.exp(zm-b*um), b)
    return best


def recession(x0, p, H):
    _, c, a, b = p; h = np.arange(1, H+1); u = np.maximum(np.atleast_1d(x0)[:, None]-c, 1e-6)
    return c+u*np.exp(-a*h) if b < 1.001 else c+(u**(1-b)+(b-1)*a*h)**(1/(1-b))


def river(y, H):
    """(9,H) 分位数和拟合误差"""
    f = fill(y)[-90*96:]; f = np.r_[median_filter(f, 5, mode='nearest')[:-1], f[-1]]; p = fit_recession(f)   # 去掉一两格的坏读数
    if p is None or not np.isfinite(y[-96:]).any(): return None
    R = recession(f[-1], p, H)[0]; g = f[-45*96:]; n = len(g); rise = np.maximum(np.diff(g[::4]), 0).sum()/(n/96)
    o = np.arange(48, n, 8); P = recession(g[o-1], p, HS[-1]); Z = np.zeros((len(HS), 9))
    for i, h in enumerate(HS):                                            # 历史上每两小时起一次步，看实际比退水线高多少
        k = o+h-1 < n; d = max(n-h, 0)/96; w = d/(d+N0) if k.sum() > 5 else 0.
        Z[i] = (1-w)*rise*PR[i]+(w*np.quantile(g[o[k]+h-1]-P[k, h-1], Q) if w else 0)
    h = np.arange(1, H+1); r = SCALE*np.array([np.interp(h, HS, Z[:, i]) for i in range(9)]); r = r[4]+(r-r[4])*WIDE
    lo = np.quantile(f, .001); return np.maximum(R+r, min(f[-1], lo)-.03*(np.quantile(f, .95)-lo)), p[0]


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float); b = base.base(y, H, m, freq, start, name)
    try:
        t = TRUST.get(str(name), 1.)
        if t == 0: return b
        with np.errstate(all='ignore'): z = river(y, H)
        if z is None: return b
        x, e = z; h = (np.arange(1, H+1)/T0)**2; w = WEIGHT*t/(1+(e/ERR0)**2)*h/(1+h); q = np.sort(w*x+(1-w)*b, 0)
        return q if q.shape == (9, H) and np.isfinite(q).all() else b
    except Exception:
        return b
