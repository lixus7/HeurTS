"""英国各区光伏：太阳几何 × 天气分布。
天气逐日几乎不相关，所以一周预测 = 晴空曲线 × 历史上每个时隙"晴朗系数"的分布；再掺一点 base。"""
import numpy as np
import base

Q = np.arange(1, 10)/10
SUN = {'10': (52.2, .6), '11': (52.9, -.9), '12': (51.5, -.1), '13': (53.1, -3.1), '14': (52.5, -2.1), '15': (54.9, -1.65), '16': (53.8, -2.6),
       '17': (57.1, -3.7), '18': (55.9, -3.7), '19': (51.15, .4), '20': (51.3, -1.3), '21': (51.8, -3.6), '22': (50.9, -3.6), '23': (53.8, -1.2)}
SEASON, SHAPE = 1.2, 1.7      # 正午高度随季节的指数；一天之内随太阳高度的指数
HALF, NB = 30, 4              # 历史权重的半衰期（天）；左右各借几个时隙
WEIGHT = .7                   # 气候分布的份量，其余给 base


def sun_height(start, idx, lat, lon):
    """太阳高度的正弦，半小时内平均。时间戳标的是半小时的末尾，所以往前挪一步。"""
    out = 0.
    doy0 = start.timetuple().tm_yday+(start.hour*60+start.minute)/1440
    for f in (1/6, .5, 5/6):
        t = doy0+(np.asarray(idx, float)-1+f)/48; g = 2*np.pi*(t-1)/365.25; hr = (t % 1)*24
        dec = .006918-.399912*np.cos(g)+.070257*np.sin(g)-.006758*np.cos(2*g)+.000907*np.sin(2*g)-.002697*np.cos(3*g)+.00148*np.sin(3*g)
        eq = 229.18*(.000075+.001868*np.cos(g)-.032077*np.sin(g)-.014615*np.cos(2*g)-.040849*np.sin(2*g))/60
        a = np.deg2rad(15*(hr+lon/15+eq-12)); la = np.deg2rad(lat)
        out = out+np.maximum(np.sin(la)*np.sin(dec)+np.cos(la)*np.cos(dec)*np.cos(a), 0)/3
    return out


def climate(y, H, start, name):
    y = np.asarray(y, float); n = len(y)//48*48; y = y[len(y)-n:]; N = n//48; F = -(-H//48)
    s = sun_height(start, np.arange(-n, F*48), *SUN[name]).reshape(-1, 48); top = s.max(1, keepdims=True)
    g = (s/top)**SHAPE*top**SEASON; gh, gf = g[:N], g[N:]; D = y.reshape(N, 48)
    k = D/np.maximum(gh, .003); w = .5**(np.arange(N)[::-1]/HALF)[:, None]*gh/(gh+.003)*np.isfinite(D); k = np.where(np.isfinite(k), k, 0.)
    P = [(np.roll(k, d, 1), np.roll(w, d, 1)*(1-abs(d)/(NB+1))) for d in range(-NB, NB+1)]
    K = np.concatenate([p[0] for p in P]); W = np.concatenate([p[1] for p in P]); q = np.zeros((9, 48))
    for j in range(48):
        ok = W[:, j] > 0
        if gf[:, j].max() > 0 and ok.any():
            x, v = K[ok, j], W[ok, j]; o = np.argsort(x); x, v = x[o], v[o]; q[:, j] = np.interp(Q, (np.cumsum(v)-.5*v)/v.sum(), x)
    return np.maximum(q[:, None, :]*gf[None], 0).reshape(9, -1)[:, :H]


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        if len(y) < 7*48 or np.isfinite(np.asarray(y, float)[-28*48:]).mean() < .5: return b
        c = climate(y, H, start, name); q = np.sort(np.maximum(WEIGHT*c+(1-WEIGHT)*np.maximum(b, 0), 0), 0)
        return q if q.shape == (9, H) and np.isfinite(q).all() else b
    except Exception:
        return b
