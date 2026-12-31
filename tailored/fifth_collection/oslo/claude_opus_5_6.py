"""奥斯陆共享单车：base 与一个“季节×星期×稳健水平”的计数模型混合。全部从当时拿到的历史现算。"""
import numpy as np, datetime as dt, base
from scipy import stats
Q = np.arange(1, 10)/10
# 星期形状的先验（对数，周一..周日）：通勤型，周末低；只当先验，历史会把它往自己那边拉
PRIOR = np.array([.08, .10, .10, .06, .02, -.40, -.45]); PRIOR -= PRIOR.mean()
# w 混合权重；hl 水平半衰期(天)；k 先验相当于几个同星期日；wk 星期形状半衰期；cs 离散度放大；we 天冷后周末比历史平均再低一点
P = dict(w=.5, hl=14., k=15., wk=42., season=1., cs=1.4, we=.95)

def simple(y, H, start, name, hl, k, wk, season, cs=1.15, sk=0., **_):
    y = np.asarray(y, float); n = len(y); idx = np.arange(-n, H); wd = (start.weekday()+idx) % 7
    s = np.zeros(n+H); card = base.CARD.get(name)
    if season and card is not None:
        s = season*base._A._season(card['months'], base._A._doy(start, 86400, idx)); s = s-s[n]
    g = np.isfinite(y); a = -idx[:n]-1.; f = PRIOR.copy(); W = .5**(a/hl)*g; Y = np.where(g, y, 0.)
    lev = 1.; K = np.exp(-.5*((a[:, None]-a[None])/10)**2)*g
    for _i in range(6):                                                    # 泊松型比率：总量之比，不怕零
        e = np.exp(s[:n]+f[wd[:n]]); lev = (W*Y).sum()/(W*e).sum()
        # 局部水平，避免把季节走势算进星期形状
        loc = (K@Y)/np.maximum(K@e, 1e-9)
        V = .5**(a/wk)*g; f2 = np.zeros(7)
        for d in range(7):
            j = wd[:n] == d; m = (V*Y)[j].sum(); b = (V*loc*np.exp(s[:n]))[j].sum(); r = V[j].sum()
            f2[d] = (r*np.log(max(m, .5)/max(b, 1e-6))+k*PRIOR[d])/(r+k)
        f = f2-f2.mean()
    mu = lev*np.exp(s+f[wd])
    # 离散度：泊松之外的那部分（天气），近期权重高
    V = .5**(a/45.)*g; ml = loc*np.exp(s[:n]+f[wd[:n]])
    cv2 = np.clip(((V*((Y-ml)**2-ml)).sum())/(V*ml**2).sum(), .03, .6)*cs
    # 负二项的连续化分位数
    m = np.maximum(mu[n:], .05); sh = 1/(cv2+1/m)
    G = stats.gamma.ppf(Q[:, None], sh[None], scale=(m/sh)[None])           # 右偏（计数）
    if sk: N = np.maximum(m*(1+stats.norm.ppf(Q)[:, None]/np.sqrt(sh)), 0); G = (1-sk)*G+sk*N   # 往对称靠
    return G

def predict(y, H, m, freq, start, name, **o):
    b = base.base(y, H, m, freq, start, name)
    try:
        v = np.asarray(y, float); r = v[-7:][np.isfinite(v[-7:])]
        if len(r) < 3 or (r[-3:] <= 0).all() or np.isfinite(v).sum() < 28: return b      # 停摆或缺数：交给 base
        p = {**P, **o}; q = (1-p['w'])*b+p['w']*simple(y, H, start, name, **p)
        q = q*np.where((start.weekday()+np.arange(H)) % 7 >= 5, p['we'], 1.)
        q = np.sort(np.maximum(q, 0), 0)
        return q if q.shape == (9, H) and np.isfinite(q).all() else b
    except Exception: return b
