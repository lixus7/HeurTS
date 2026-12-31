"""阿拉巴马州光伏电站，10 分钟一个点：把过去每一天按日出日落伸缩到要预测的那一天，再按远近和当前天气像不像加权取分位数，最后和 base 混合。"""
import datetime as dt
import numpy as np
import base

LAT, LON = 32.8, -86.8     # 州中部
P = dict(tau=30., bw=.16, fl=.01, mem=7., keep=.5, ns=2, w=.85)
# tau: 过去的天按多少天衰减；bw、fl: 天气相似的宽窄和下限；mem: 看当前天气时往回看多少步；keep: 当前天气的作用按天衰减；ns: 前后各借几格；w: 自己这份的分量
QS = np.arange(1, 10)/10


def sun(doy):
    """正午（当地标准时，小时）和半个白天的长度（小时）"""
    b = 2*np.pi*(np.asarray(doy, float)-81)/365; dec = np.deg2rad(23.45)*np.sin(b)
    eq = (9.87*np.sin(2*b)-7.53*np.cos(b)-1.5*np.sin(b))/60
    return 12-LON/15-6-eq, np.arccos(-np.tan(np.deg2rad(LAT))*np.tan(dec))*12/np.pi


def wquant(V, W):
    """按列的加权分位数，V、W: (n, H)"""
    o = np.argsort(V, 0); v = np.take_along_axis(V, o, 0); w = np.take_along_axis(W, o, 0); c = (np.cumsum(w, 0)-w/2)/w.sum(0); j = np.arange(V.shape[1]); r = []
    for q in QS:
        b = np.clip((c < q).sum(0), 1, len(c)-1); f = np.clip((q-c[b-1, j])/(c[b, j]-c[b-1, j]), 0, 1); r.append(v[b-1, j]*(1-f)+v[b, j]*f)
    return np.array(r)


def analog(y, H, start, p=P):
    n = len(y); N = n//144-1; age = np.arange(1, N+1)[:, None]; yy = np.where(np.isfinite(y), y, 0.); out = np.zeros((9, H))
    t0 = (start-dt.datetime(start.year, 1, 1)).total_seconds()/86400; tt = t0+(np.arange(H)+.5)/144; day = np.floor(tt)     # 一年里的第几天，从 0 起
    noon, half = sun(day+1); x = ((tt % 1)*24-noon)/half; i = np.flatnonzero(np.abs(x) < 1.06)                             # 夜里就是 0
    if not len(i): return out
    dd = np.floor(t0)-age; noon2, half2 = sun(dd+1); at = (dd+(noon2+x[i]*half2)/24-t0)*144+n-.5                          # age 天前，太阳走到同样位置时是历史的哪一格
    V = [np.interp(at+k, np.arange(n), yy) for k in range(-p['ns'], p['ns']+1)]; E = [np.sort(v[:40], 0)[-5] for v in V]; e0 = E[p['ns']]; nk = len(E)
    V = np.concatenate([v*np.clip((e0+1e-9)/(e+1e-9), .3, 3) for v, e in zip(V, E)])                                       # 前后几格也算进来，按晴天的曲线折算到这一格
    # 起点以前的光景，和过去各天同一时刻以前的光景比，越像的那天分量越大；越往后越不看它
    r = np.arange(1, 145); top = yy[n-r-144*np.arange(N)[:, None]]; g = np.exp(-r/p['mem']); env = np.quantile(top[:30], .9, 0)
    g = g*(env > .02*env.max()); D = (np.abs(top-top[0])*g).sum(1)/((env*g).sum()+1e-9)
    k = np.exp(-(D/p['bw'])**2/2)+p['fl']; k = np.r_[k/k[1:].mean(), 1.]
    j = np.minimum(age+(day[i]-day[0]).astype(int), N); W = np.exp(-age/p['tau'])*np.maximum(1+(k[j]-1)*np.exp(-i/144*p['keep']), 1e-6)
    out[:, i] = wquant(V, np.tile(W, (nk, 1))); return np.maximum(out, 0)


def predict(y, H, m, freq, start, name):
    b = np.asarray(base.base(y, H, m, freq, start, name), float)
    try:
        y = np.asarray(y, float)
        if len(y) < 15*144 or np.isfinite(y).mean() < .9: return b
        r = np.sort(np.maximum(P['w']*analog(y, H, start)+(1-P['w'])*b, 0), 0)
        return r if r.shape == (9, H) and np.isfinite(r).all() else b
    except Exception:
        return b
