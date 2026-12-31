"""m4_daily：绝大多数序列是随机游走。中位数用最后一个值（漂移站得住时才加一点），宽窄一半按近期每天的变动现算、一半用 base 的；
只有历史里真看得出规律（逐日变化自己跟自己相关，且明显超出碰巧的程度）时，才按把握大小换回 base。"""
import numpy as np, base
from scipy.stats import t as T
Z = T.ppf(np.arange(1, 10)/10, 5)*.95

def structure(y):
    """逐日变化在 1 到 14 步上的自相关平方和，扣掉碰巧会有的量。返回 0（纯随机游走）到 1（有规律）。"""
    d = np.diff(y[-1001:]); u = np.abs(d).mean(); n = len(d)
    d = np.clip(d, -4*u, 4*u); d = d-d.mean(); v = (d*d).sum()
    if n < 30 or v <= 0: return 1.
    r = sum(((d[l:]*d[:-l]).sum()/v)**2-1/n for l in range(1, 15))
    return float(np.clip((r-14/n-.03)/.1, 0, 1))

def drift(y):
    """每天平均走多少。只在统计上站得住时才加，越不确定缩得越狠。"""
    d = np.diff(y[-1001:]); u = 8*np.abs(d).mean(); d = np.clip(d, -u, u); mu = d.mean(); t2 = mu*mu*len(d)/(d.var()+1e-12)
    return mu*max(0., 1-4/max(t2, 1e-9))

def walk(y, H):
    """随机游走的分位数：近 10、40、200 天的平均变动取平均，随步数开方变宽。"""
    d = np.abs(np.diff(y))[-1000:]; d = np.minimum(d, 8*d[-500:].mean()); a = np.arange(len(d))[::-1]
    s = np.mean([(d*w).sum()/w.sum() for w in (np.exp(-a/L) for L in (10, 40, 200))])
    h = np.arange(1, H+1); return y[-1]+drift(y)*h+1.2533*s*np.sqrt(h)*Z[:, None]

def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, float); z = y[np.isfinite(y)]
        if len(z) < 60 or not np.isfinite(y[-1]) or np.ptp(z[-30:]) <= 0: return b
        w = structure(z)
        if w >= 1: return b
        p = walk(z, H); q = p[4]+.5*(p-p[4])+.5*(b-b[4])
        if z.min() >= 0: q = np.maximum(q, 0)
        q = np.sort((1-w)*q+w*b, 0)
        return q if q.shape == (9, H) and np.isfinite(q).all() else b
    except Exception: return b
