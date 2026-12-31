"""温哥华 311 每日受理量：计数模型（水平 × 星期形状 × 假日，负二项分布）跟 base 掺在一起。"""
import datetime as dt
import numpy as np
from scipy import stats
import base as B

QS = np.arange(1, 10)/10
# 周一到周日的形状，22 个区合起来算的比例（不是水平）；各区再按自己的历史修正
DOW = np.array([1.197, 1.203, 1.148, 1.094, 1.076, .691, .591])
# hl 水平的半衰期（天）；pd 平日内部形状、pw 周末对平日的比例各往共同形状靠多少（按件数算）
# w 计数模型的份额；drift 每周的下行（对数）；disp 离散度的先验；cut 单日尖峰按几个标准差截
P = dict(hl=18., pd=10000., pw=300., w=.8, disp=.07, drift=-.01, cut=3.)
# 市政厅关门的日子：当周日算，后面是倍数
HOL = {dt.date(2026, 7, 1): 1., dt.date(2026, 8, 3): 1., dt.date(2026, 9, 7): 1., dt.date(2026, 9, 30): 1.05, dt.date(2026, 10, 12): 1.,
       dt.date(2026, 11, 11): 1.05, dt.date(2026, 12, 25): .6}
# 圣诞周：相对平常同一个星期几的倍数，凭常识估的
XMAS = {dt.date(2026, 12, 21): .92, dt.date(2026, 12, 22): .88, dt.date(2026, 12, 23): .80, dt.date(2026, 12, 24): .58, dt.date(2026, 12, 26): .80}


def model(y, H, start, p=P):
    """接下来 H 天的均值，和负二项的离散度"""
    n = len(y); d0 = start.date(); days = [d0+dt.timedelta(i) for i in range(-n, H)]
    wd = np.array([6 if d in HOL else d.weekday() for d in days]); x = np.array([HOL.get(d, XMAS.get(d, 1.)) for d in days])
    g = np.isfinite(y); Y = np.where(g, y, 0.); u = wd[:n]; t = np.arange(n); K = .5**(np.abs(np.subtract.outer(t, t))/14.); dow = DOW.copy(); a = p['disp']; Z = Y
    for _ in range(4):
        f = dow[wd]*x; F = f[:n]*g; lev = (K@Z+1e-9)/(K@F+1e-9); mu = lev*F          # 每个时刻附近的水平，两头都看
        Z = np.minimum(Y, mu+p['cut']*np.sqrt(mu+a*mu*mu)) if _ else Y
        e = lev*x[:n]*g; s = np.array([Z[u == j].sum() for j in range(7)]); c = np.array([e[u == j].sum() for j in range(7)])
        r = lambda j, q: (s[j].sum()+q)/((c[j]*DOW[j]).sum()+q)                        # 比共同形状高多少，往 1 靠
        wk, we = np.arange(5), np.arange(5, 7); one = np.array([r([j], p['pd']) for j in range(7)])
        one[wk] *= r(wk, p['pw'])/((one[wk]*DOW[wk]).sum()/DOW[wk].sum()); one[we] *= r(we, p['pw'])/((one[we]*DOW[we]).sum()/DOW[we].sum())
        dow = one*DOW; dow = dow/dow.mean()
    f = dow[wd]*x; F = f[:n]*g; mu = lev*F; a = (((Z-mu)**2-mu)*g).sum()/(mu**2).sum(); a = max((a*n+p['disp']*60)/(n+60), .01)
    w = .5**(np.arange(n, 0, -1)/p['hl']); L = (w*Z).sum()/(w*F).sum()
    return L*f[n:]*np.exp(p['drift']*(np.arange(H)+p['hl']/np.log(2))/7), a


def nbq(mu, a):
    """负二项的分位数，整数之间连成线"""
    r = 1/np.broadcast_to(a, mu.shape); q = np.empty((9, len(mu)))
    for i, u in enumerate(mu):
        k = np.arange(int(u*5+40)); q[:, i] = np.interp(QS, stats.nbinom.cdf(k, r[i], r[i]/(r[i]+u)), k+.5)
    return q


def predict(y, H, m, freq, start, name):
    b = B.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, float); mu, a = model(y, H, start); days = [start.date()+dt.timedelta(i) for i in range(H)]
        sp = np.array([d in HOL or d in XMAS for d in days]); xm = np.array([d >= dt.date(2026, 12, 21) for d in days])
        q = nbq(mu, a*np.where(xm, 2., 1.)); w = np.where(xm, .75, np.where(sp, 1., P['w'])); q = np.sort(w*q+(1-w)*b, 0)       # 假日只听计数模型；圣诞周没法回测，放宽，多掺点 base
        return q if q.shape == (9, H) and np.isfinite(q).all() else b
    except Exception:
        return b
