"""moco：蒙哥马利县各警区每日出警数。计数噪声 + 收缩过的星期效应 + 慢水平，戴同一份年历，再和 base 混合。"""
import numpy as np, base
from scipy.stats import norm

Z = norm.ppf(np.arange(1, 10)/10)
PRIOR = np.array([0, 0, 0, 0, .03, .03, -.06])      # 周一..周日的常识先验：周五周六忙，周日闲；只值 KD 个星期的数据
HL, KD, CLIP, PHI, M0, W = 35., 8., 2.5, 1.6, 30., .7


def slow(y, H, wd0):
    """慢水平（半衰期 HL 天）乘星期效应（向先验收缩）；方差与均值成正比，比例从历史现算。wd0 是第一步的星期"""
    y = np.asarray(y, float); n = len(y); t = np.flatnonzero(np.isfinite(y)); x = y[t]; w = (wd0+t-n) % 7; a = .5**((n-1-t)/HL)
    L = np.average(x, weights=a); f = PRIOR.copy()
    for _ in range(6):
        mu = L*(1+f[w]); s = CLIP*np.sqrt(PHI*mu); L = (a*np.clip(x, mu-s, mu+s)/(1+f[w])).sum()/a.sum()
        e = x/L-1; f = np.array([(KD*PRIOR[k]+e[w == k].sum())/(KD+(w == k).sum()) for k in range(7)]); f -= f.mean()
    mu = L*(1+f[w]); s = 3.5*np.sqrt(PHI*mu); v = (np.sum(np.clip(x-mu, -s, s)**2/mu)+M0*PHI)/(len(x)+M0)
    h = L*(1+f[(wd0+np.arange(H)) % 7])
    return h+np.sqrt(v*h)*(Z[:, None]+.08*(Z[:, None]**2-1)+.04)      # 略向右偏


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        if np.isfinite(np.asarray(y, float)).sum() < 35: return b
        q = base._A.forecast(lambda z, h, *_: slow(z, h, start.weekday()), np.asarray(y, float).copy(), H, m, freq, start, base.INDEX_TZ, base.CARD.get(name))
        q = np.sort(np.maximum(W*np.sort(q, 0)+(1-W)*b, 0), 0)
        return q if q.shape == (9, H) and np.isfinite(q).all() else b
    except Exception:
        return b
