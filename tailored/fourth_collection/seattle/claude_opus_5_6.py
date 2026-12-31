"""西雅图消防出警（按邮编区，每天几件到几十件）：围着一个慢慢挪的水平随机撒点的计数。
水平用当时的历史现算（半衰 60 天的平均），周内差别往常识收缩，散布用负二项，取整数件。出错退回 base。"""
import datetime as dt, numpy as np, base
from scipy.stats import nbinom
P = dict(hl=60., kw=500., k0=60., sun=.04, hol=.06)
Q = np.arange(1, 10)/10

def level(y, hl):
    """每天的权重（半衰 hl 天）、截过的历史、加权平均；离群的大日子（暴风、大火）按 3.5 个标准差截住"""
    g = np.isfinite(y); a = np.arange(len(y))[::-1]; w = np.where(g, .5**(a/hl), 0.); x = np.where(g, y, 0.)
    mu = (w*x).sum()/w.sum(); s = np.sqrt((w*(x-mu)**2).sum()/w.sum())
    return w, np.minimum(x, mu+3.5*max(s, np.sqrt(mu)))

def quiet(d, o):
    """常识：周日出警少一点；感恩节、圣诞节当天也少一点（写成比例，不是水平）"""
    th = dt.date(d.year, 11, 1); th += dt.timedelta((3-th.weekday()) % 7+21)
    return 1-o['hol'] if d == th or (d.month, d.day) == (12, 25) else 1-o['sun'] if d.weekday() == 6 else 1+o['sun']/6

def counts(y, H, start, o=P):
    y = np.asarray(y, float); n = len(y); w, x = level(y, o['hl']); g = np.isfinite(y); d0 = start.date()
    e = np.array([quiet(d0+dt.timedelta(i), o) for i in range(-n, H)]); mu = (w*x).sum()/(w*e[:n]).sum()
    d = np.arange(-n, H) % 7; f = np.ones(7); k = o['kw']/mu   # 周内差别：往常识收缩，水平越低、噪声越大就收得越狠
    for i in range(7):
        c = g & (d[:n] == i); f[i] = (x[c].sum()/x[g].mean()+k)/(e[:n][c].sum()+k)
    f /= f.mean(); m = mu*e[n:]*f[d[n:]]
    v = (w*(x-mu)**2).sum()/w.sum(); N = w.sum()**2/(w**2).sum(); r = v*N/(N-1)/mu     # 方差比均值，N 是有效天数
    r = max((N*r+o['k0']*(1+.012*mu))/(N+o['k0']), 1.)+1/N                               # 往略高于泊松收缩，再加上水平本身没估准的那份
    return nbinom.ppf(Q[:, None], (m/(r-1))[None], 1/r)

def predict(y, H, m, freq, start, name):
    try:
        with np.errstate(all='ignore'): q = np.sort(counts(y, H, start), 0)
        if np.isfinite(y).sum() >= 28 and q.shape == (9, H) and np.isfinite(q).all() and q.min() >= 0: return q
    except Exception: pass
    return base.base(y, H, m, freq, start, name)
