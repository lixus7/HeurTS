"""ECL：葡萄牙用电户。先调一次 base（它最多看 8192 步，约 341 天，看不全一年），再用 past 补它看不到的：
1. 季节：去年、前年同周同日同时刻的平滑水平，从起点前两周到第 h 步变了多少；自己的和 25 户形状最像的用户的中位数各占一半，换掉 base 那条全体共用的年历；
2. 圣诞到元旦：照往年同一日期比前后普通的同星期几低多少来改；算季节以前先把这几天填平，免得一次节日改两遍；
3. 形状：混进一点往年同周（前后各两周平均）的日内、周内形状；
4. 十月换时那天 01 点记的是两个小时之和。"""
import datetime as dt, numpy as np
import base

WIN, NEAR, BACK = 49, 25, 14            # 季节平滑的天数；同类取多少户；跟起点前多少天比
OWN, PEER = .5, .5                      # 自己、同类的季节各信多少
LIM, NEW = .4, .6                       # 季节的上限；和往年同期差这么多（对数，扣掉年增长）就是变样了，不信自己的往年
SHAPE = .1                              # 往年同周形状占多少
FEAST = .7                              # 节日那天照往年同一日期改多少
YR = 364*24
_P = {}


def fold(t):
    """十月最后一个星期日的 01 点：这一格是两个小时之和"""
    return t.month == 10 and t.day > 24 and t.weekday() == 6 and t.hour == 1


def feast(t):
    """圣诞到元旦"""
    return t.month*100+t.day >= 1224 or t.month == t.day == 1


def smooth(A, w):
    """沿天（第 1 维）居中平均 w 天，两头截短"""
    D = A.shape[1]; c = np.concatenate([np.zeros_like(A[:, :1], 'f8'), np.cumsum(A, 1, dtype='f8')], 1); d = np.arange(D); a = np.maximum(d-w//2, 0); b = np.minimum(d+w//2+1, D)
    return (c[:, b]-c[:, a])/(b-a).reshape(1, D, 1)


def learn(past):
    """整份历史只算一次：每户每天每时刻的平滑水平（对数）、累计和、最像的用户"""
    if past['key'] in _P: return _P[past['key']]
    _P.clear(); S = past['series']; F = past['first']; names = sorted(S); f0 = F[names[0]] if isinstance(F, dict) else F
    D = min(len(v) for v in S.values())//24; X = np.nan_to_num(np.array([S[k][:D*24] for k in names], 'f4')); n = len(X); e = .02*X.mean(1)[:, None]+1e-6
    A = X.reshape(n, D, 24).copy(); hol = [feast(f0+dt.timedelta(d)) for d in range(D)]
    for d in np.flatnonzero(hol):                         # 节日填成前后普通的同星期几
        j = [x for x in (d-14, d-7, d+7, d+14) if 0 <= x < D and not hol[x]]
        if j: A[:, d] = X.reshape(n, D, 24)[:, j].mean(1)
    V = smooth(A, WIN); L = np.log(sum(np.roll(V, k, 2) for k in range(-2, 3))/5+e[..., None]).astype('f4')
    J = min(D//7, 52); W = np.log(X[:, (D-7*J)*24:].reshape(n, J, 168).mean(1)+e); W -= W.mean(1, keepdims=True)
    ok = np.ptp(L.mean(2)[:, -365:], 1) < 1.2; near = np.zeros((n, NEAR), int)
    for i in range(n): d = np.where(ok, ((W-W[i])**2).mean(1), 9e9); d[i] = 9e9; near[i] = np.argsort(d)[:NEAR]
    _P[past['key']] = r = dict(L=L, D=D, f0=f0, near=near, ix={k: i for i, k in enumerate(names)}, X=X, Z=A.reshape(n, -1), cum=np.concatenate([np.zeros((n, 1)), np.cumsum(X, 1, dtype='f8')], 1))
    return r


def move(M, a, H):
    """M[..., 天, 时刻] 里，从 a 以前 BACK 天的水平到 a 以后每一步，变了多少"""
    h = a-BACK*24+np.arange(BACK*24+H); m = M[..., h//24, h % 24]; p = m[..., :BACK*24].reshape(m.shape[:-1]+(BACK, 24)).mean(-2)
    return m[..., BACK*24:]-np.take(p, np.arange(H) % 24, -1)


def shift(y, H, start, name, P):
    """未来 H 步要乘的倍数（对数），和往年同周的平均曲线；没有可用的往年时是 None"""
    i = P['ix'][name]; a = round((start-P['f0']).total_seconds()/3600); end = P['D']*24; c = P['cum'][i]; own, peer, clim = [], [], []
    lev = lambda s, e: np.log((c[e]-c[s])/(e-s)+1e-6); now = np.log(y[-672:].mean()+1e-6)
    for k in (1, 2):
        b = a-k*YR; g = 0
        if b < 28*24 or b+H > end: continue
        peer.append(np.median(move(P['L'][P['near'][i]], b, H), 0))
        if end-2160-k*YR >= 0: g = lev(end-2160, end)-lev(end-2160-k*YR, end-k*YR)
        if abs(now-lev(b-672, b)-g) < NEW:
            own.append(np.clip(move(P['L'][i], b, H), -LIM, LIM))
            j = b+np.arange(H)+168*np.arange(-2, 3)[:, None]; clim.append(P['Z'][i][np.where(j < end, j, j-168*(1+(j-end)//168))].mean(0))
    if not peer: return None, None
    s = np.clip(np.mean(peer, 0), -LIM, LIM); r = PEER*s+OWN*(np.mean(own, 0) if own else s)
    card = base.CARD.get(name)                            # 拿掉 base 的年历
    if card is not None: d = (start-dt.datetime(start.year, 1, 1)).total_seconds()/86400+np.arange(-BACK*24, H)/24; v = base._A._season(card['months'], np.minimum(d, 365.)); r = r-(v[BACK*24:]-v[:BACK*24].mean())
    return r, np.mean(clim, 0) if clim else None


def week(v):
    """居中一周的滑动平均，两头用整周延拓"""
    return np.convolve(np.pad(v, 84, mode='wrap'), np.ones(168)/168, 'valid')[:len(v)]


def feasts(p, y, start, name, P):
    """节日每一步要乘的倍数（对数）：往年同一日期比前后普通的同星期几低多少，今年也低多少。只比平日对平日"""
    X = P['X'][P['ix'][name]]; H = len(p); out = np.zeros(H); v = np.concatenate([y, p]); n = len(y); e = .02*y.mean()+1e-6; one = dt.timedelta(1)
    def gap(v, k, day):                                   # v[k:k+24] 是 day 这天：普通的同星期几的平均（对数）
        g = [v[k+24*j:k+24*j+24] for j in (-14, -7, 7, 14) if k+24*j >= 0 and k+24*j+24 <= len(v) and not feast(day+j*one) and (day+j*one).strftime('%m%d') not in ('1223', '0102')]
        return np.log(np.mean(g, 0)+e) if g else None
    for k in range(-start.hour, H, 24):
        day = start+dt.timedelta(hours=k)
        if not feast(day) or day.weekday() > 4 or n+k+24 > len(v): continue
        E = []
        for b in (1, 2):
            o = day.replace(year=day.year-b); j = round((o-P['f0']).total_seconds()/3600)
            if j < 0 or j+24 > len(X) or o.weekday() > 4: continue
            u = gap(X, j, o)
            if u is not None: E.append(np.log(X[j:j+24]+e)-u)
        g = gap(v, n+k, day)
        if E and g is not None: a = max(k, 0); f = FEAST*np.clip(g+np.mean(E, 0)-np.log(v[n+k:n+k+24]+e), -1.5, 1.5); out[a:k+24] = f[a-k:]
    return out


def predict(y, H, m, freq, start, name, past):
    y = np.asarray(y, float); n = len(y); z = y
    j = [i for i in range(n) if fold(start+dt.timedelta(hours=i-n))]
    if j: z = y.copy(); z[j] /= 1.95
    q = base.base(z, H, m, freq, start, name)
    try:
        P = learn(past); r, c = shift(z, H, start, name, P); r = q.copy() if r is None else q*np.exp(r)
        if c is not None and H >= 168:
            p = r.mean(0); a, b = week(p), week(c); r = r+SHAPE*np.where(b > .2*a, c*a/(b+1e-9)-p, 0)
            if y.min() >= 0: r = np.maximum(r, 0)
        r = r*np.exp(feasts(r.mean(0), z, start, name, P))
        r[:, [i for i in range(H) if fold(start+dt.timedelta(hours=i))]] *= 1.95
        r = np.sort(r, 0)
        return r if r.shape == (9, H) and np.isfinite(r).all() else q
    except Exception: return q
