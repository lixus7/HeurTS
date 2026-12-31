"""nola：各警区每小时报警数。计数、最小是 1（没有报警的钟点不出现，读成 nan，其实是 0，也不参加打分）。
做法：nan 当 0，拟合带收缩的计数回归（本地钟点的平滑曲线 + 星期几 + 周末夜里的形状 + 最近的水平），
年历（夏令时、季节、节日）借 base 的，再把负二项分布去掉 0，取整数分位数。出错时退回 base。"""
import numpy as np
from zoneinfo import ZoneInfo
from scipy.special import gammaln
import base
Q = np.arange(1, 10)/10
OPT = dict(K=8, sd=.4, kw=2, sw=.15, sday=.04, half=42., lev=.05, disp=30.)


def zeros(y, gap=6):
    """零星的 nan 是 0；连着 gap 小时以上都没有，才当成真的缺数"""
    y = np.asarray(y, float).copy(); b = ~np.isfinite(y); i = 0; n = len(y)
    while i < n:
        if b[i]:
            j = i
            while j < n and b[j]: j += 1
            if j-i < gap: y[i:j] = 0.
            i = j
        else: i += 1
    return y


def design(t, o):
    """t: 本地时间，小时，从某个星期一零点数起。返回设计矩阵和各列的先验标准差"""
    h = t % 24; d = np.floor(t/24).astype(int) % 7; X = [np.ones(len(t))]; s = [10.]
    for k in range(1, o['K']+1):
        for f in (np.cos, np.sin): X.append(f(2*np.pi*k*(h+.5)/24)); s.append(o['sd']/k)
    for j in range(7): X.append((d == j)*1.); s.append(o['sday'])
    # 周末：从周五傍晚到周日傍晚，形状跟平日不同（夜里多、早上少）
    e = ((t-(4*24+17)) % 168 < 48)*1.; X.append(e); s.append(o['sw'])
    for k in range(1, o['kw']+1):
        for f in (np.cos, np.sin): X.append(e*f(2*np.pi*k*(h+.5)/24)); s.append(o['sw']/k)
    return np.array(X).T, np.array(s)


def rate(y, H, t0, o):
    """带收缩的泊松回归；y 的最后一格紧挨着 t0。返回以后 H 步的均值，和历史上拟合的均值"""
    n = len(y); X, s = design(t0+np.arange(-n, H), o); g = np.isfinite(y); a = X[:n][g]; v = y[g]
    age = (np.arange(-n, 0)[g]+.5)/-24; w = .5**(age/o['half']); P = np.diag(1/s**2); phi = 1.3
    b = np.zeros(X.shape[1]); b[0] = np.log(v.mean()+.1); P0 = P.copy(); c = np.zeros(len(b)); c[0] = b[0]
    for _ in range(12):
        mu = np.exp(np.clip(a@b, -5, 8)); W = w*mu/phi
        db = np.linalg.solve((a*W[:, None]).T@a+P0, a.T@(w*(v-mu)/phi)-P0@(b-c)); b = b+np.clip(db, -1, 1)
        if np.abs(db).max() < 1e-6: break
    m = np.exp(X@b)
    # 最近一两周的水平比整段的拟合高多少，收缩
    if o['lev'] > 0:
        r = .5**(age/7); A = (r*(v-m[:n][g])).sum(); B = (r*m[:n][g]).sum(); V = 1.3/o['lev']**2; m[n:] *= 1+A/(B+V)
    return m[n:], m[:n]


def truncq(mu, k):
    """去掉 0 的负二项（均值 mu，方差 mu+mu^2/k）的分位数，(9, H)，整数"""
    N = int(np.max(mu)*4+30); x = np.arange(1, N+1)[:, None]; p = np.exp(gammaln(x+k)-gammaln(k)-gammaln(x+1)+x*np.log(mu/(mu+k))+k*np.log(k/(mu+k)))
    F = np.cumsum(p, 0); F /= F[-1]; return np.array([1.+(F < q-1e-12).sum(0) for q in Q])


def model(y, H, m, freq, start, name, o):
    fit = {}
    lo = start.replace(tzinfo=ZoneInfo('UTC')).astimezone(ZoneInfo('America/Chicago')); t0 = lo.weekday()*24+lo.hour
    z = zeros(y)
    def f(x, h, m, freq):
        r, past = rate(np.where(np.isfinite(z), x, np.nan), h, t0, o); fit['m'] = past; fit['x'] = x; return np.repeat(r[None], 9, 0)
    mu = np.asarray(base._A.forecast(f, z, H, m, freq, start, 'UTC', base.CARD.get(name)), float)[4]
    e = fit['x']; p = fit['m']; g = np.isfinite(e) & np.isfinite(p)
    e, p = e[g], p[g]; a = max((((e-p)**2-p).sum()+2*(p**2).mean()*168/o['disp'])/((p**2).sum()+2*168*(p**2).mean()), .005)   # 额外的离散，往 1/disp 收缩
    return np.maximum(mu, .05), 1/a


def predict(y, H, m, freq, start, name, **k):
    o = {**OPT, **k}
    try:
        with np.errstate(all='ignore'):
            mu, r = model(np.asarray(y, float), H, m, freq, start, name, o); q = np.sort(np.maximum(truncq(mu, r), 1.), 0)
        if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception: pass
    return base.base(y, H, m, freq, start, name)
