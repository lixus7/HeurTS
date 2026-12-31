"""zurich：Bahnhofstrasse 行人。base 之外掺一份“当地日类型 × 钟点”的稳健轮廓（雨天、停摆不带偏），再按常识修几个特殊日子的钟点形状。"""
import datetime as dt, numpy as np, base
Q = np.arange(1, 10)/10
O = dict(w=.6, half=21., near=.5, smooth=.2, wide=1.1, again=.5)   # again：开门的周日，听上一次开门的周日几成
GROUP = (0, 0, 0, 0, 1, 2, 3)                                   # 周一到周四、周五、周六、周日
CROSS = {(0, 1): .25, (1, 0): .25}                              # 别的日类型也借一点


def outage(y):
    """激光计数停摆：连着 5 个以上的 0，而这些钟点平时有不少人，当缺值（夜里本来就可能是 0）"""
    y = np.asarray(y, float).copy(); n = len(y); e = np.diff(np.r_[0, (y == 0).astype(int), 0]); k = np.arange(n) % 24
    t = np.array([np.nanmedian(y[k == h]) if np.isfinite(y[k == h]).any() else 0. for h in range(24)])[k]
    for a, b in zip(np.flatnonzero(e == 1), np.flatnonzero(e == -1)):
        if b-a >= 5 and t[a:b].max() > 30: y[a:b] = np.nan
    return y


def wq(x, w, q):
    """带权分位数，x (n,)，插值"""
    i = np.argsort(x); x = x[i]; w = w[i]; c = (np.cumsum(w)-.5*w)/w.sum(); return np.interp(q, c, x)


def profile(z, first, H, o):
    """z：去掉年历效应、对好当地钟的历史；first：第一步的当地时间"""
    n = len(z); a = first.hour; N = -(-(n-a)//24); T = np.full((N+1, 24), np.nan); i = np.arange(-n, 0)+a; T[i//24+N, i % 24] = z   # 第 N 行是预测的第一天，只有已经过去的几个钟点
    d0 = first.date().weekday(); wd = lambda k: (d0+k) % 7; age = N-np.arange(N+1); W = np.array([wd(k-N) for k in range(N+1)]); L = np.log(T+3)
    C = {}
    def weights(r):
        g = GROUP[r]; w = np.array([1. if x == r else o['near'] if GROUP[x] == g else CROSS.get((g, GROUP[x]), 0)*o['near'] for x in W]); return w*.5**(age/o['half'])
    def centre(r):
        w = weights(r); c = np.full(24, np.nan)
        for h in range(24):
            x, v = [], []
            for s, k in ((0, 1.), (-1, o['smooth']), (1, o['smooth'])):       # 相邻钟点只借“相对那一小时常态”的高低，见 rel
                j = h+s
                if 0 <= j < 24: e = L[:, j]-M[r][j]+M[r][h]; g = np.isfinite(e) & (w > 0); x.append(e[g]); v.append(w[g]*k)
            x = np.concatenate(x); v = np.concatenate(v)
            if len(x): c[h] = wq(x, v, .5)
        return c
    M = {}
    for r in range(7):
        w = weights(r); M[r] = np.array([(lambda g: wq(L[g, h], w[g], .5) if g.any() else np.nan)(np.isfinite(L[:, h]) & (w > 0)) for h in range(24)])
    for r in range(7): C[r] = centre(r)
    R = np.array([L[k]-C[W[k]] for k in range(N+1)]); wa = .5**(age/o['half'])
    S = np.zeros((9, 24))
    for h in range(24):
        x, v = [], []
        for s in (-2, -1, 0, 1, 2):
            j = (h+s) % 24; g = np.isfinite(R[:, j]); x.append(R[g, j]); v.append(wa[g]*(1-abs(s)/3))
        x = np.concatenate(x); S[:, h] = wq(x, np.concatenate(v), Q); S[:, h] -= S[4, h]
    j = np.arange(H)+a; q = np.stack([np.exp(C[wd(int(x)//24)][int(x) % 24]+o['wide']*S[:, int(x) % 24])-3 for x in j], 1)
    return np.sort(np.maximum(q, 0), 0)


def parts(y, H, m, freq, start, name, o=O, **opt):
    card = base.CARD.get(name); z, H2, back = base._A.prepare(outage(y), H, m, freq, start, base.INDEX_TZ, card, **opt)
    off = base._A._offsets(start, 3600, 0, 1, base.INDEX_TZ, 'Europe/Zurich')[0]
    return back(profile(z, start+dt.timedelta(seconds=float(off)), H2, o))


def local(start, a, b):
    """从起点数第 a..b-1 步的当地日期和钟点"""
    o = base._A._offsets(start, 3600, a, b, base.INDEX_TZ, 'Europe/Zurich'); t = [start+dt.timedelta(hours=int(i), seconds=float(s)) for i, s in zip(range(a, b), o)]
    return [x.date() for x in t], np.array([x.hour for x in t])


def shops(d, name):
    """商店开门的周日"""
    c = (base.CARD.get(name) or {}).get('days', {}); return d.weekday() == 6 and d in c and c[d][0][5] >= .5


def special(q, y, H, start, name):
    """年历给整天乘一个数，这里补钟点上的形状"""
    q = q.copy(); D, h = local(start, 0, H); days = (base.CARD.get(name) or {}).get('days', {})
    if any(shops(d, name) for d in D):
        n = min(len(y), 24*40); E, g = local(start, -n, 0); A = {}
        for d, k, v in zip(E, g, outage(y)[-n:]):
            if shops(d, name) and np.isfinite(v): A.setdefault(int(k), []).append(v)
        for i in range(H):
            if shops(D[i], name) and int(h[i]) in A: q[:, i] = np.maximum(q[:, i]+O['again']*(np.mean(A[int(h[i])])-q[4, i]), 0)
    for i in range(H):
        if (D[i].month, D[i].day) == (12, 24): q[:, i] *= np.interp(h[i], [15, 16, 17, 18], [1, .85, .6, .45])      # 平安夜 16 点关店
        elif D[i].month == 11 and D[i].weekday() == 3 and 18 <= D[i].day <= 24 and D[i] in days and days[D[i]][1] > .1:   # Lucy 亮灯，傍晚开始
            q[:, i] *= np.interp(h[i], [15, 17, 20, 22], [.9, 1.2, 1.2, 1.])
    return q


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, float); t = y[-24:]; dead = not (np.isfinite(t) & (t > 0)).any(); q = b     # 整天没有读数：设备停了，听 base
        with np.errstate(all='ignore'):
            if not dead:
                q = (1-O['w'])*b+O['w']*parts(y, H, m, freq, start, name); D = local(start, 0, H)[0]
                x = np.array([d.month == 12 and 24 <= d.day <= 26 for d in D]); u = np.array([shops(d, name) for d in D])
                if u.any() and any(shops(start.date()-dt.timedelta(k), name) for k in range(1, 40)): u[:] = False   # 已经见过开门的周日，反应强度就听历史的
                if x.any() or u.any():                                                       # 关店、开店跟亮灯、黑五灵不灵无关：年历的效应不打折
                    p = parts(y, H, m, freq, start, name, gain=0); q[:, x] = p[:, x]; q[:, u] = (1-O['w'])*b[:, u]+O['w']*p[:, u]
                q = special(q, y, H, start, name)
        q = np.sort(np.maximum(q, 0), 0)
        return q if q.shape == b.shape and np.isfinite(q).all() else b
    except Exception: return b
