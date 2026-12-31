import datetime as dt
import numpy as np
import base
# 做法：按“日子类型 + 时刻”从最近四周里取样本，加上眼下的偏差，得到九条分位数线；再跟 base 按步数混合。
Q = np.arange(1, 10)/10; S = 288
SAT, SUN = 5, 6
# 特殊日子：(像星期几, 占几成, 是否比那天还空)。其余部分按它本来的星期几算
DAYS = {k: (SUN, 1., 1) for k in ((9, 7), (11, 26), (12, 25), (1, 1))}
DAYS.update({(11, 25): (4, .5, 0), (11, 27): (SAT, 1., 0), (12, 24): (SAT, .8, 0)})      # 感恩节前一天像周五；节后周五、平安夜像周六
DAYS.update({(12, d): (SAT, .2, 0) for d in (21, 22, 23)})                               # 学校放假
YEND = {(12, d) for d in (28, 29, 30, 31)}; DAYS.update({k: (SAT, .6, 0) for k in YEND})  # 年末一周，学校和波音都停工
SOFT = {(11, 11): .3}
OPT = dict(near=.5, far=.2, end=.3, tau=60., sm=5, phi=.8, th=12., bw=5., bh=48., win=6)

def wq(v, w, lev):
    """每行的加权分位数；w = 0 的不算"""
    o = np.argsort(v, 1); v = np.take_along_axis(v, o, 1); w = np.take_along_axis(w, o, 1); t = w.sum(1, keepdims=True)
    c = (np.cumsum(w, 1)-.5*w)/t; r = np.arange(len(v)); out = []
    for q in lev:
        j = np.clip((c < q).sum(1), 1, v.shape[1]-1); a, b, x, z = c[r, j-1], c[r, j], v[r, j-1], v[r, j]
        z = np.where(z > 1e8, x, z); out.append(x+(z-x)*np.clip((q-a)/(b-a+1e-12), 0, 1))
    return np.array(out)

def profile(y, H, start, o=OPT):
    n = len(y); a = (start.hour*60+start.minute)//5; d0 = start.date(); N = (n+a)//S+1; E = N*S+a
    T = np.full((N+1)*S, np.nan); T[E-n:E] = y                                  # 第 N 行是今天，往上一行早一天
    D = [d0+dt.timedelta(i-N) for i in range(N+1)]; md = [(d.month, d.day) for d in D]; age = np.arange(N, -1, -1.)
    ty = np.array([d.weekday() for d in D]); w0 = np.array([SOFT.get(k, 1.) for k in md])
    for i, k in enumerate(md):
        if k in DAYS and DAYS[k][1] >= .6: ty[i] = DAYS[k][0]; w0[i] = .3       # 假日不混进平日，也只算小半个周末
    ye = np.array([k in YEND for k in md])
    sh = np.arange(-o['sm'], o['sm']+1); x0 = np.nanmean(y[-3:]) if np.isfinite(y[-3:]).any() else np.nan; mv = np.convolve(np.nan_to_num(T), np.ones(3)/3)[:len(T)]
    idx = a+np.arange(H); dd = idx//S; sl = idx % S; out = np.zeros((9, H))
    def one(t, k, c, lev):
        h = c+1.; g = np.where(ty == t, 1., 0.); mid = (ty >= 1) & (ty <= 3) & (1 <= t <= 3)
        g = np.where((ty < 5) & (ty != t), np.where(mid, o['near'], o['far']), g) if t < 5 else np.where((ty >= 5) & (ty != t), o['end'], g)
        g = g*w0
        if ((d0+dt.timedelta(k)).month, (d0+dt.timedelta(k)).day) in YEND: g = np.where(ye, 1., g)   # 年末几天互相最像
        g = g*np.exp(-(age+k)/o['tau']); u = np.flatnonzero(g > 1e-6); u = u[u < N]
        p = u[:, None, None]*S+sl[c][None, :, None]+sh; v = np.where((p >= 0) & (p < E), T[np.clip(p, 0, E-1)], np.nan)
        W = g[u][:, None, None]*np.ones(v.shape); b = (u-k)[:, None]*S+a-1+sh; ok = b-o['win']-3 >= E-n; b = np.clip(b, 0, E-1)
        f = o['phi']*np.exp(-h/o['th'])
        if f.max() > .01: v = v+f[None, :, None]*np.where(ok & np.isfinite(x0), x0-mv[b], 0)[:, None, :]        # 眼下比那天同一刻快或慢多少，慢慢消掉
        if k < 2:                                                                              # 刚才那一阵跟今天像的日子，分量重些
            L = np.arange(0, o['win'], 2); s = (T[np.clip(b[:, :, None]-L, 0, E-1)]-T[E-1-L])**2; s = np.sqrt(np.nansum(s, -1)/np.isfinite(s).sum(-1)); s = np.where(ok & np.isfinite(s), s/o['bw'], 2)
            W = W*np.exp(-np.minimum(s, 9)[:, None, :]*np.exp(-h/o['bh'])[None, :, None])
        v = v.transpose(1, 0, 2).reshape(len(c), -1); W = W.transpose(1, 0, 2).reshape(len(c), -1); z = np.isfinite(v)
        return wq(np.where(z, v, 1e9), np.where(z, W, 0), lev)
    for k in np.unique(dd):
        k = int(k); d = d0+dt.timedelta(k); c = np.flatnonzero(dd == k); t, s, e = DAYS.get((d.month, d.day), (0, 0., 0))
        q = s*one(t, k, c, Q**.6 if e else Q) if s else 0.
        out[:, c] = q+(1-s)*one(d.weekday(), k, c, Q) if s < 1 else q
    return np.minimum(out, np.nanquantile(y, .9995))

def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        with np.errstate(all='ignore'): p = profile(np.asarray(y, float)[-8192:], H, start)
        w = np.interp(np.arange(H), [0, 24, 48, 96], [.2, .4, .4, .8])
        for i in range(H):
            d = start+dt.timedelta(minutes=5*i)
            if DAYS.get((d.month, d.day), (0, 0.))[1] >= .6: w[i] = max(w[i], .9*min(1, i/24))          # 节日 base 改得不够
        q = np.sort(b+w*(p-b), 0)
        return q if q.shape == (9, H) and np.isfinite(q).all() else b
    except Exception: return b
