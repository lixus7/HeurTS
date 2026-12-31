"""elhub：base 之外再写一份“日水平 × 按日型的钟点形状”的小模型，只用它的日水平去修 base。
小模型在去掉年历效应（钟、季节、圣诞）之后的历史上跑，所以这些效应与 base 完全一致。"""
import datetime as dt, numpy as np, base
from zoneinfo import ZoneInfo
# w 掺多少；rho 日水平异常每天留多少；tau 长期水平的记忆（天）；kw 周末差的收缩；ts 形状的记忆（天）；wt 当天已过钟点的分量
OPT = dict(w=.5, rho=.87, tau=20., kw=1., ts=8., wt=.6)

def member(z, H, d0, o):
    """z: 已换到当地钟点、去掉年历的历史；d0: 预测第一格的当地时间。返回中位数"""
    n = len(z); a = d0.hour; N = (n-a)//24; l = np.log(np.maximum(z, 1e-3*np.nanmedian(z)))
    hist = l[n-a-N*24:n-a].reshape(N, 24); tail = l[n-a:]; wdh = (d0.weekday()+np.arange(-N, 0)) % 7   # 整天一行；tail 是预测当天已经过去的一两个小时
    typ = lambda w: np.where(w < 5, 0, w-4)
    lev = np.nanmean(hist, 1); age = np.arange(N)[::-1].astype(float)
    # 周内效应：平日为零，周六、周日各一个，跟前后平日的平均比，收缩
    eff = np.zeros(7)
    for w in (5, 6):
        D = [lev[i]-np.nanmean([lev[j] for j in ((i-1, i+2) if w == 5 else (i-2, i+1)) if 0 <= j < N]) for i in range(N) if wdh[i] == w]
        D = np.array([x for x in D if np.isfinite(x)])
        if len(D): m = np.median(D); eff[w] = m*len(D)/(len(D)+o['kw']*np.mean((D-m)**2)/(m*m+1e-9)+.3)
    x = lev-eff[wdh]; g = np.isfinite(x); W = np.exp(-age/o['tau'])*g; mu = (W*np.where(g, x, 0)).sum()/W.sum()
    r = x-mu; r1 = np.nansum(r[-2:]*np.array([.3, .7]))                                       # 最近两天的异常
    # 钟点形状：按日型，最近的多算；周末少时向全体借一点
    sh = hist-lev[:, None]; T = typ(wdh); S = {}
    allw = np.exp(-age/o['ts'])
    for t in range(3):
        w = allw*(T == t); s0 = np.nansum(sh*allw[:, None], 0)/allw.sum(); S[t] = (np.nansum(sh*w[:, None], 0)+.15*s0)/(w.sum()+.15)
    if a:                                                                                    # 当天已过的钟点也说明一点水平
        w0 = d0.weekday(); e = np.nanmean(tail-S[int(typ(np.array(w0)))][:a])-mu-eff[w0]
        if np.isfinite(e): r1 = (1-o['wt'])*r1+o['wt']*e
    out = np.empty(H)
    for i in range(H):
        c = d0+dt.timedelta(hours=i); j = (c.date()-d0.date()).days; w = c.weekday()
        out[i] = mu+r1*o['rho']**(j+(1 if a == 0 else 1))+eff[w]+S[int(typ(np.array(w)))][c.hour]
    return np.exp(out)

def local(t): return t.replace(tzinfo=ZoneInfo('UTC')).astimezone(ZoneInfo('Europe/Oslo')).replace(tzinfo=None)

def mine(y, H, m, freq, start, name, o):
    f = lambda z, H2, m, freq: np.tile(member(np.asarray(z, float), H2, local(start), o), (9, 1))
    return base._A.forecast(f, y, H, m, freq, start, 'UTC', base.CARD.get(name))[4]

def predict(y, H, m, freq, start, name, o=OPT):
    y = np.asarray(y, float); q = base.base(y, H, m, freq, start, name)
    try:
        c = mine(y, H, m, freq, start, name, o); r = np.log(c/np.maximum(q[4], 1e-9))
        t0 = local(start); day = np.array([((t0+dt.timedelta(hours=i)).date()-t0.date()).days for i in range(H)])
        r = np.array([r[day == d].mean() for d in range(day[-1]+1)])[day]                    # 只取每天的水平差，钟点形状全听 base
        z = np.sort(q*np.exp(o['w']*np.clip(r, -.4, .4)), 0)
        return z if z.shape == (9, H) and np.isfinite(z).all() else q
    except Exception: return q
