"""博洛尼亚自行车计数。两处改动，都套在 base.base 外面：
1. 来源的时间戳把时区重复换算了一次：换冬令时那天整条曲线挪 2 小时，不是 1 小时。喂给 base 前，把换时以前的历史多往后挪 1 小时。
2. 掺一份“同类日子、同一钟点”的加权经验分位数，近的日子份量重，按年历的季节曲线折到目标日的水平。
3. 停报：连着缺 3 小时以上、或整整一天以上全是零而后来又恢复的，用前后同类日子同一钟点的中位数补上，免得 base 当成没车。
任何一步出错都退回 base。"""
import datetime as dt
from zoneinfo import ZoneInfo
import numpy as np
import base

Q = np.arange(1, 10)/10
OPT = dict(mix=.4, half=14., cls=.8, oth=.02, nb=.1, old=.2, tol=.04)
ROME = ZoneInfo('Europe/Rome'); UTC = dt.timezone.utc


def _off(t):
    return t.replace(tzinfo=UTC).astimezone(ROME).utcoffset().total_seconds()/3600


def change(n, start):
    """历史里最近一次换成冬令时的下标；没有就 None"""
    if _off(start) != 1: return None
    for d in range(1, min(n//24, 150)+1):
        if _off(start-dt.timedelta(days=d)) != 1:
            a = start-dt.timedelta(days=d)
            for j in range(25):
                if _off(a+dt.timedelta(hours=j)) == 1: return n-24*d+j
    return None


def cross(q, start, k):
    """预测段里正好换成冬令时（只有 10 月下旬那一周会碰上）：换时以后的部分往后挪 k 小时"""
    H = q.shape[1]
    if _off(start) == 1 or _off(start+dt.timedelta(hours=H-1)) != 1: return q
    j = next(i for i in range(H) if _off(start+dt.timedelta(hours=i)) == 1); z = q.copy(); a = np.arange(j, H)-k; z[:, j:] = q[:, np.where(a < 0, a+24, a)]
    return z


def move(y, c, k):
    """下标 c 以前的历史往后挪 k 小时"""
    z = y.copy()
    if c is not None and k > 0: z[k:c] = y[:c-k]
    return z


def lag(y, c, start):
    """换时前后的一天形状差几小时：按重复换算应是 2；形状明显更像差 1 的（跟着日头走的休闲线）用 1"""
    n = len(y); d = (n-c)//24
    if d < 5: return 2
    def prof(z, first, last):                                      # 离起点第 first..last 天，工作日的平均一天
        R = [z[n-24*i:n-24*(i-1)] for i in range(first, last+1) if n-24*i >= 0 and (start-dt.timedelta(days=i)).weekday() < 5]
        return np.nanmean(np.array(R), 0)
    new = prof(y, 1, min(d, 14)); r = {}
    for k in (1, 2): r[k] = np.corrcoef(new, prof(move(y, c, k), d+2, d+21))[0, 1]
    return 1 if r[1]-r[2] > OPT['tol'] else 2


def runs(b):
    e = np.flatnonzero(np.diff(np.r_[0, b.astype(int), 0])); return list(zip(e[::2], e[1::2]))


def outage(y):
    """停摆的零改成缺"""
    y = y.copy()
    for a, b in runs(y == 0):
        if b-a >= 24 and b < len(y): y[a:b] = np.nan
    return y


def fill(y, start, c, k):
    """长缺口补上普通日子的样子。返回给 base 的历史（换时以前只挪 k-1 小时）"""
    e = max(k-1, 0); x = move(y, c, e); L = [(a, b) for a, b in runs(np.isnan(x)) if b-a >= 3]
    if not L: return x
    z = move(y, c, k); n = len(y); f = z.copy(); wd = [(start+dt.timedelta(hours=i-n)).weekday() for i in range(n)]; kind = lambda i: max(wd[i]-4, 0)
    for i in np.flatnonzero(np.isnan(z)):
        J = sorted((abs(i-j), j) for j in range(i % 24, n, 24) if np.isfinite(z[j]) and kind(j) == kind(i))[:5]
        if J: f[i] = np.median([z[j] for _, j in J])
    for a, b in L:
        for i in range(a, b): x[i] = f[i+k-e] if c is not None and i+k-e < c else f[i]
    return x


def similar(y, H, start, c, card, o):
    """每个目标日：同类日子、同一钟点（带一点左右邻）的加权分位数"""
    n = len(y); D = n//24; T = y[n-24*D:].reshape(D, 24); K = H//24
    day = [(start+dt.timedelta(days=i)).date() for i in range(-D, K)]; wd = np.array([d.weekday() for d in day])
    age = np.arange(D, 0, -1)-1.; w0 = .5**(age/o['half'])
    if c is not None: w0 = np.where(np.arange(D)*24+n-24*D < c, w0*o['old'], w0)
    S = np.zeros(D+K); G = np.zeros(D+K); odd = np.zeros(D+K, bool)
    if card:
        doy = np.array([d.timetuple().tm_yday for d in day], float)
        if card['scale'] == 'ratio': S = base._A._season(card['months'], doy)
        for i, d in enumerate(day):
            if d in card['days']:
                p, l = card['days'][d]
                odd[i] = abs(l) > .05 or np.sum(p) > .3; G[i] = l
                if i >= D and np.sum(p) > .5: wd[i] = int(np.argmax(p))          # 圣诞、圣母无染原罪日按星期天看
    w0 = np.where(odd[:D], 0., w0); q = np.zeros((9, H))
    X = np.concatenate([np.roll(T, 1, 1), T, np.roll(T, -1, 1)], 0); g = np.isfinite(X)
    for j in range(K):
        t = wd[D+j]; w = w0*np.where(wd[:D] == t, 1., np.where((wd[:D] < 5) == (t < 5), o['cls'] if t < 5 else o['cls']*.6, o['oth']))
        V = np.where(g, X*np.tile(np.exp(S[D+j]+G[D+j]-S[:D]), 3)[:, None], 1e9)
        W = np.where(g, np.r_[w*o['nb'], w, w*o['nb']][:, None], 0.); r = np.argsort(V, 0); V = np.take_along_axis(V, r, 0); W = np.take_along_axis(W, r, 0)
        C = (np.cumsum(W, 0)-.5*W)/W.sum(0)
        for s in range(24):
            u = W[:, s] > 0; q[:, j*24+s] = np.interp(Q, C[u, s], V[u, s])
    return q


def combine(b, y, H, start, c, k, name, o=OPT):
    q = similar(move(y, c, k), H, start, c, base.CARD.get(name), o)
    b = cross(b, start, 1); q = cross(q, start, 2)                       # 年历给 base 挪过 1 小时，还差 1 小时
    return (1-o['mix'])*b+o['mix']*q


def predict(y, H, m, freq, start, name):
    raw = y = np.asarray(y, float); b = c = None; k = 0
    try:
        y = outage(y); c = change(len(y), start)
        k = 0 if c is None else lag(y, c, start)
        b = np.asarray(base.base(fill(y, start, c, k), H, m, freq, start, name), float)     # 年历自己会再挪 1 小时
        if b.shape != (9, H) or not np.isfinite(b).all(): b = None; k = 0
    except Exception: b = None; k = 0
    if b is None: b = np.asarray(base.base(raw, H, m, freq, start, name), float)
    try:
        if H % 24 == 0 and str(freq).upper() == 'H' and len(y) >= 24*10 and not np.all(y[-24:] == 0):     # 正停着零的只听 base
            with np.errstate(all='ignore'): q = combine(b, y, H, start, c, k, name)
            if q.shape == (9, H) and np.isfinite(q).all(): b = q
    except Exception: pass
    return np.sort(np.maximum(b, 0), 0)
