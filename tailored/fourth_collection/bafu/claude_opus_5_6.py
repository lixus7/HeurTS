"""bafu 瑞士河流流量。底子是 base.base，外面加三样：渠道停水、慢河守住近日水平、快河按退水曲线走。出错退回 base。"""
import numpy as np, base
CANAL = {'2632', '2650'}                       # 库尔的两条磨坊渠：开着很稳，检修时整条关到零
SLOW = {'2110': .6, '2613': .6, '2355': .4}    # 湖水、大河、高山基流：往最近一天的水平靠
FAST = {'2070': .35, '2487': .35, '2290': .35, '2262': .35, '2500': .4}   # 雨后退水：中位数往退水曲线靠
D = 24


def _fill(y):
    y = np.asarray(y, float).ravel(); g = np.isfinite(y); return np.interp(np.arange(len(y)), np.flatnonzero(g), y[g])


def _recession(c, H):
    """不再下雨时的中位数路径：-dlogQ/dt = a + b*(logQ - 最低)，用历史里正在退水的日子拟合；不低于历史一成分位数"""
    e = 1e-3*np.median(c)+1e-9; x = np.log(np.maximum(c, e)); n = len(x)//12
    d = np.median(x[len(x)-n*12:].reshape(n, 12), 1); s = d[2:]-d[:-2]; k = s < 0
    if k.sum() < 6: return None
    mn = d.min(); r = -s[k]; X = d[:-2][k]-mn; P = np.c_[np.ones(len(X)), X]
    a, b = np.linalg.solve(P.T@P+np.diag([1e-3, .5]), P.T@r)
    if a < .005: a, b = .005, (X*(r-.005)).sum()/((X*X).sum()+.5)
    b = np.clip(b, 0, .9); v = np.median(x[-3:]); o = np.zeros(H)
    for i in range(H): v -= (a+b*max(v-mn, 0))/24; o[i] = v
    return np.maximum(o, min(np.log(max(np.quantile(c, .1), e)), np.median(x[-6:])))


def _canal(y, H, m, freq, start, name):
    c = _fill(y); top = np.quantile(c, .95)
    on = c > .3*np.median(c[c > .3*top]); level = np.median(c[on])
    if not (~on).any(): return base.base(y, H, m, freq, start, name)
    if not on[-3:].any():                      # 正关着：中位数是零，复水的机会按“已停多久”算，只放在上面几个分位数
        T = len(c)-np.flatnonzero(on)[-1]-1; h = np.arange(1, H+1); p = .8*h/(h+max(T, 48)); q = np.zeros((9, H))
        for i in range(5, 9): q[i] = np.where(p > 1-(i+1)/10, level, 0.)
        return q
    z = c.copy()                               # 开着：把停水那几天换成开着时同一钟点的值，再交给 base
    for i in np.flatnonzero(~on):
        j = np.arange(i % D, len(c), D); j = j[on[j]]
        z[i] = c[j[np.argmin(np.abs(j-i))]] if len(j) else level
    return base.base(z, H, m, freq, start, name)


def _adjust(q, y, H, name):
    c = _fill(y); l = np.log(np.maximum(q, 1e-6))
    if name in SLOW:
        x = np.log(np.maximum(c, 1e-6)); p = x[-D:].mean(); drop = p-x[-2*D:-D].mean()
        w = SLOW[name]*np.exp(-(drop/.1)**2)   # 水位正在快涨快落时不守
        day = np.arange(H)//D; mid = np.array([l[4][day == i].mean() for i in range(day[-1]+1)])[day]
        return np.exp(l+w*(p-mid))
    if name in FAST:
        r = _recession(c, H)
        if r is None: return q
        s = np.minimum(r-l[4], 0); W = FAST[name]*np.array([.25, .5, .7, .85, 1, .8, .6, .3, 0])[:, None]
        return np.exp(l+W*s)
    return q


def predict(y, H, m, freq, start, name):
    name = str(name)
    try:
        q = _canal(y, H, m, freq, start, name) if name in CANAL else _adjust(base.base(y, H, m, freq, start, name), y, H, name)
        q = np.sort(np.asarray(q, float), 0)
        if q.shape == (9, H) and np.isfinite(q).all(): return np.maximum(q, 0)
    except Exception: pass
    return base.base(y, H, m, freq, start, name)
