"""佛兰德河道水位。在 base 上改两件事：涨水后按指数退水回到基流；分位数不远低于历史最低（河床、堰顶）。"""
import numpy as np, base as _b

P = dict(w=.7, tau=.8, k0=3., nb=7, qb=.5, ramp=.5, lo=.15, dn=.8, f0=.5, f1=.65, h0=.15, c=.8)


def _fill(y):
    g = np.flatnonzero(np.isfinite(y)); return np.interp(np.arange(len(y)), g, y[g])


def _level(z, m, days, q):
    """基流：最近 days 天水位的 q 分位数（取中位数，雨季会自己跟着抬高）"""
    return float(np.quantile(z[-int(days*m):], q))


def _tau(z, m, p):
    """这条序列自己的退水时间（天）：历史上水位偏高的时刻，一天后还剩多少；事件少，所以往一般值收"""
    n = len(z); d = int(p['nb']*m); sp = np.quantile(z, .9)-np.quantile(z, .3); r = []
    for t in range(d, n-m, m//8):
        e = z[t]-_level(z[:t], m, p['nb'], p['qb'])
        if e > .5*sp: r.append((e, z[t+m]-z[t]+e))
    if not r or sp <= 0: return p['tau']
    r = np.array(r); s = np.clip(r[:, 1]/r[:, 0], .02, .97); k = len(r)/8.                    # k：大约几天的证据
    a = np.exp(-1/p['tau']); return float(-1/np.log((k*np.median(s)+p['k0']*a)/(k+p['k0'])))


def _flash(z, m):
    """陡涨陡落的程度：隔一天的平均变化，比上任意两个时刻的平均差。缓慢漂移的河（地下水、运河）接近 0"""
    a = z[::4]; k = m//4; s = np.sort(a); n = len(s); g = 2*np.sum((2*np.arange(n)-n+1)*s)/(n*n)
    return float(np.mean(np.abs(a[k:]-a[:-k]))/max(g, 1e-9))


def adjust(q, y, H, m, p=P):
    z = _fill(y); h = np.arange(1, H+1)/m; age = (len(y)-1-np.flatnonzero(np.isfinite(y))[-1])/m      # age：末尾已经缺测多少天，这段时间水也在退
    B = _level(z, m, p['nb'], p['qb']); e = z[-1]-B; sp = max(np.quantile(z, .9)-np.quantile(z, .1), 1e-6)
    hot = float(np.clip((e/sp-p['h0'])/(1-p['h0']), 0, 1)*np.clip((_flash(z, m)-p['f0'])/(p['f1']-p['f0']), 0, 1))   # 现在有多"涨水"，平稳或缓慢漂移的河是 0
    med = q[4]; D = q-med
    if hot > 0:
        r = B+e*np.exp(-(h+age)/_tau(z, m, p)); s = p['w']*hot*(1-np.exp(-h/p['ramp']))*(r-med)
        D = np.where(D > 0, D, D*(1+(p['dn']-1)*hot))
        q = med+D+s*np.interp(np.arange(9), [4, 8], [1, p['c']])[:, None]                       # 上尾少挪一些：退水途中可能再下雨
    lo = np.nanmin(y)-p['lo']*(np.nanmax(y)-np.nanmin(y)); return np.sort(np.maximum(q, lo), 0)


def predict(y, H, m, freq, start, name):
    q = _b.base(y, H, m, freq, start, name)
    try:
        r = adjust(q, np.asarray(y, float), H, m)
        if r.shape == q.shape and np.isfinite(r).all(): return r
    except Exception: pass
    return q
