"""austin：各区每天的市政服务请求数。base 与"每个星期几的平均数"各一半；节日力度收向常识；感恩节、圣诞后垃圾清运顺延一天。"""
import datetime as dt
import numpy as np, base
from scipy.stats import nbinom
Q = np.arange(1, 10)/10
O = dict(hl=70., short=14., lam=.8, w=.5, gain=1., slide=.35)

def nbq(mu, phi):
    """均值 mu、方差 phi*mu 的负二项分位数，在整数之间插值"""
    phi = max(phi, 1.05); k = np.arange(0, int(mu+12*np.sqrt(phi*mu)+20)); c = nbinom.cdf(k, mu/(phi-1), 1/phi)
    return np.interp(Q, np.r_[0, c], np.r_[-.5, k+.5])

def weekday_means(z, hl):
    """每个星期几的平均数：久远的慢慢淡出，单日怪数压到 2.5 个标准差以内。第 0 个对应预测的第一天"""
    t = np.arange(len(z))-len(z); d = t % 7; g = np.isfinite(z); w = .5**(-t/hl)*g; v = np.where(g, z, 0.)
    mu = np.array([np.median(z[g & (d == j)][-12:]) for j in range(7)]); s = np.sqrt(np.maximum(mu, 1)*2.5)[d]
    for _ in range(5):
        x = np.clip(v, mu[d]-2.5*s, mu[d]+2.5*s); mu = np.array([(w*x)[d == j].sum()/w[d == j].sum() for j in range(7)])
    return mu, x, d, t, g, w

def member(z, H, o):
    mu, x, d, t, g, w = weekday_means(z, o['hl']); a = .5**(-t/o['short'])*g; n = len(z)
    lv = ((a*x).sum()/(a*mu[d]).sum())**o['lam']                                     # 最近两周比平常高还是低
    phi = float((w*(x-mu[d])**2/np.maximum(mu[d], 1)).sum()/w.sum()*n/max(n-7, 1))*1.05
    return np.stack([nbq(max(mu[h % 7]*lv, .5), phi) for h in range(H)], 1)

def slide(z, H, start, k):
    """感恩节、圣诞节当天不收垃圾，当天和之后的路线顺延一天：把那几天比平日多出来的请求往后挪一部分"""
    mu = weekday_means(z, 70.)[0]; add = np.zeros(H); D = [(start+dt.timedelta(days=h)).date() for h in range(H)]
    wd = {(start+dt.timedelta(days=j)).weekday(): mu[j] for j in range(7)}; mid = np.median([wd[j] for j in range(5)]); ex = lambda j: max(wd[j]-mid, 0.) if j < 5 else 0.
    for h, x in enumerate(D):
        thx = dt.date(x.year, 11, 1); thx += dt.timedelta(days=(3-thx.weekday()) % 7+21)
        for hol in (thx, dt.date(x.year, 12, 25)):
            i = (x-hol).days
            if hol.weekday() < 5 and i > 0 and x.weekday() <= 5 and i <= 5-hol.weekday(): add[h] = k*(ex(x.weekday()-1)-ex(x.weekday()))
    return add

def predict(y, H, m, freq, start, name, **kw):
    b = base.base(y, H, m, freq, start, name); o = {**O, **kw}
    try:
        with np.errstate(all='ignore'):
            y = np.asarray(y, float); C = base.CARD.get(name); prep = lambda g: base._A.prepare(y.copy(), H, m, freq, start, base.INDEX_TZ, C, gain=g)
            z, H2, back = prep(o['gain']); a = back(member(z, H2, o))
            l = np.tile(np.maximum(b[4], 1), (9, 1)); f = np.clip(back(l)[4]/np.maximum(prep(.05)[2](l)[4], 1e-9), .3, 3)     # 节日力度从 base 的换成收紧过的
            r = np.sort(np.maximum((1-o['w'])*b*f+o['w']*a+slide(z, H, start, o['slide']), 0), 0)
        return r if r.shape == (9, H) and np.isfinite(r).all() else b
    except Exception: return b
