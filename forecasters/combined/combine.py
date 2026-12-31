"""合并：几份程序的九个分位数取平均，再把远处的水平朝“从历史起伏推出来的水平”挪。combine(分位数列表, y, H, m, freq)"""
import numpy as np
from functools import lru_cache


@lru_cache(8)
def _table(n, T):
    s = [1]
    while s[-1]*2 <= n//5: s.append(s[-1]*2)
    if n//3 > 1.4*s[-1]: s.append(n//3)
    W = [1]
    while W[-1]*3 <= max(1, n*2//5): W.append(W[-1]*3)
    s = np.array(s); W = np.array(W+([n] if W[-1] < n else [])); L = np.arange(max(2*n, n+T)+2.)
    tau = [t for t in (2., 8., 32., 128., 512., 2048.) if t <= max(2, n/5)]
    C = np.array([(L == 0)*1.]+[np.exp(-L/t) for t in tau]+[(1+L/t)*np.exp(-L/t) for t in tau]+[-.5*L])
    P = np.c_[np.zeros(len(C)), np.cumsum(C, 1)]; v = np.c_[np.zeros(len(C)), np.cumsum(2*P[:, 1:]-C[:, :1], 1)]
    A = ((4*v[:, s]-v[:, 2*s])/(2*s*s)).T; I, J = W[:, None], W[None]
    K = (v[:, I]+v[:, J]-v[:, abs(I-J)])/(2*I*J); h = np.arange(1, T+1); X = (P[:, h+W[:, None]]-P[:, None, h])/W[:, None]
    Kd = K[:, :-1, :-1]-K[:, :-1, -1:]-K[:, -1:, :-1]+K[:, -1:, -1:]
    return s, W, A, Kd, X[:, :-1]-X[:, -1:]-K[:, :-1, -1:]+K[:, -1:, -1:]


def krig(z, T):
    n = len(z); s, W, A, Kd, Xd = _table(n, T); c = np.r_[0., np.cumsum(z)]
    g = np.array([((c[2*k:]-2*c[k:-k]+c[:-2*k])**2).mean()/(2*k*k) for k in s]); w = 1/(g+.01*g.max()+1e-12)
    D = A*w[:, None]; nr = np.sqrt((D*D).sum(0))+1e-12; D = D/nr; G = D.T@D; b = D.T@(g*w); e = .03*np.eye(len(G))
    on = (np.linalg.solve(G+e, b) > 0)*1.; q = np.maximum(np.linalg.solve(G*on*on[:, None]+e, b*on), 0)/nr
    Kq = np.tensordot(q, Kd, 1); Kq = Kq+(1e-5*Kq[0, 0]+1e-10)*np.eye(len(Kq)); B = np.linalg.solve(Kq, np.tensordot(q, Xd, 1))
    m = (c[-1]-c[n-W])/W
    return m[-1]+(m[:-1]-m[-1])@B


def ridge(r, H):
    T = len(r); sz = [1]
    while sz[-1]*4 <= T/10: sz.append(sz[-1]*4)
    sz = np.array(sz); first = max(sz[-1]+1, int(T*.267)); lim = max(1, int(T*.467)); e = [1]
    while e[-1]*3 <= lim: e.append(e[-1]*3)
    if lim > 1.4*e[-1]: e.append(lim)
    s = np.r_[0., r.cumsum()]; t = np.arange(first, T+1, max(1, T//240)); base = s[t]/t
    P = [(s[t]-s[t-k])/k for k in sz]+[base]; X = np.stack([a-b for a, b in zip(P, P[1:])])
    q = [(s[T]-s[T-k])/k for k in sz]+[s[T]/T]; last = np.array(q[:-1])-np.array(q[1:]); v = r.var()+1e-6; lo = 0; K = []; C = []
    for u in e:
        g = t+u <= T; tt = t[g]
        if len(tt) < 3: break
        y = (s[tt+u]-s[tt+lo])/(u-lo)-base[g]; F = X[:, g]; h = (lo+1+u)/2; pen = (h+1)/T
        c = np.linalg.solve(F@F.T/len(tt)/v+pen*np.eye(len(sz)), F@y/len(tt)/v+pen*sz/(h+sz)).clip(-.15, 1.15)
        K.append(c@last); C.append(h); lo = u
    return s[T]/T+np.interp(np.arange(1, H+1), C+[max(T, C[-1]+1)], K+[K[-1]/2])


TAU, SHR = 8., 2.


def periods(m, freq, n):
    """由采样间隔给出可能的周期：小时、日、周、年和 m，至少见过两遍"""
    f = str(freq).upper().split('-')[0]; u = f.lstrip('0123456789'); k = int(f[:len(f)-len(u)] or 1) or 1
    sec = {'S': 1, 'T': 60, 'MIN': 60, 'H': 3600}.get(u)
    if sec: P = [86400/(sec*k)*j for j in (1/24, 1, 7, 365.25)]
    else: P = [p/k for p in {'D': [7, 365.25], 'B': [5, 261], 'W': [52.18], 'M': [12], 'MS': [12], 'ME': [12], 'Q': [4], 'QS': [4], 'QE': [4]}.get(u, [])]
    P = sorted({int(round(p)) for p in P+[m] if abs(p-round(p)) < .4 and p >= 2})
    return [p for p in P if 2*p <= n]


def near(ph):
    """相位方向上取相邻五个的平均"""
    return np.convolve(np.r_[ph[-2:], ph, ph[:2]], np.ones(5)/5, 'valid') if len(ph) > 2 else ph


def template(z, p):
    """周期样板，只留换一个周期还会重复的部分"""
    n = len(z); K = min(n//p, 40); a = z[n-K*p:].reshape(K, p); lv = a.mean(1, keepdims=True); d = np.zeros((K, 1))
    if K > 3: d[1:-1] = (lv[2:]-lv[:-2])/2; d[0] = lv[1]-lv[0]; d[-1] = lv[-1]-lv[-2]
    a = a-lv-d*((np.arange(p)-(p-1)/2)/p); w = np.exp(-np.arange(K)[::-1]/TAU); w /= w.sum(); ne = 1/(w@w)
    if K >= 4:
        md = np.median(a, 0); r = np.abs(a-md); lim = 2.5*np.maximum(1.4826*np.median(r)+1e-12, near(1.4826*np.median(r, 0))); a = md+np.clip(a-md, -lim, lim)

    def shrink(v):
        t = w@v; noise = (w@((v-t)**2)).mean()/max(ne-1, .5)
        return t*max(0., 1-SHR*(1+12/max(1, K-1)/p)*noise/((t*t).mean()+1e-30))   # 能估误差的点越少，扣得越多
    if p < 12: return shrink(a)
    r = max(1, p//24); u = np.concatenate((a[:, -r-1:], a, a[:, :r]), 1).cumsum(1); low = (u[:, 2*r+1:]-u[:, :-2*r-1])/(2*r+1)
    return shrink(low)+shrink(a-low)


def box(x,w,circ=False):
    a=w//2;b=w-1-a
    if circ:x=np.concatenate((x[...,-a:] if a else x[...,:0],x,x[...,:b]),-1)
    s=np.concatenate((np.zeros(x.shape[:-1]+(1,)),x.cumsum(-1)),-1);y=(s[...,w:]-s[...,:-w])/w
    return y if circ else np.concatenate((np.repeat(y[...,:1],a,-1),y,np.repeat(y[...,-1:],b,-1)),-1)
def band(z,m,cnt):
    n=len(z);e=z-z.mean(0);noise=(e*e).sum(0).mean()/((n-1)*cnt);return m*max(0.,1-1.25*noise/((m*m).mean()+1e-8))
def cycle(x,p,d=0):
    """周期 p 的样板，相位 0 是第一个要预测的点。d>0 时只留 p 里各个 d 之间的差别"""
    T=len(x);n,tail=divmod(T,p);y=x-box(x,p);z=y[tail:].reshape(n,p)
    if d:a=z.reshape(n,p//d,d);z=(a-a.mean(1,keepdims=True)).reshape(n,p)
    m=z.mean(0);cnt=n;b=d or p
    if tail and not d:m[-tail:]+=(y[:tail]-m[-tail:])/(n+1);cnt=T/p
    w=min(2*max(1,round(b/24))+1,b);slow=box(z,w,True);sm=box(m,w,True);t=band(slow,sm,cnt)+band(z-slow,m-sm,cnt);return t-t.mean()
def far(y, H, m, freq):
    """未来每一步的点预测，两种推法平均。推不了返回 None"""
    y = np.asarray(y, float)[-8192:]; g = np.flatnonzero(np.isfinite(y)); n = len(y)
    if len(g) < 4 or n < 24 or np.ptp(y[g]) == 0: return None
    x = np.interp(np.arange(n), g, y[g]); sc = x.std(); x = x/sc; i = np.arange(n+H)-n; P = periods(m, freq, n)
    z = x.copy(); F = np.zeros(H)
    for p in P: t = template(z, p)[i % p]; z = z-t[:n]; F += t[n:]
    a = F+np.clip(krig(z, H), z.min(), z.max())
    Q = [p for p in P if p >= 4]; d = m if m in Q else (Q[0] if Q else 0); w = next((p for p in Q if p > d and p % d == 0 and p <= 8*d), 0) if d else 0
    h = np.zeros(n); f = np.zeros(H)
    for p, q in ((d, 0), (w, d)):
        if p >= 2 and 2*p <= n: c = cycle(x, p, q)[i % p]; h += c[:n]; f += c[n:]
    u = (a+np.clip(f+ridge(x-h, H), x.min(), x.max()))/2*sc
    return u if np.isfinite(u).all() else None


def combine(qs, y, H, m, freq, a=8):
    q = np.mean(qs, 0); y = np.asarray(y, float)[-8192:]; n = len(y); g = min(1, max(0, n/200-1)); u = far(y, H, m, freq) if g and a else None
    if u is not None:
        p = min(min([p for p in periods(m, freq, n) if p >= 4], default=1), H); h = np.arange(1, H+1); d = u-q.mean(0)
        if p > 1: s = np.r_[0., np.cumsum(d)]; i = np.arange(H); lo = np.maximum(0, i-p//2); hi = np.minimum(H, i-p//2+p); d = (s[hi]-s[lo])/(hi-lo)
        q = q+d*h/(h+n/a)*g
        if np.nanmin(y) >= 0: q = np.maximum(q, 0)
    return np.sort(q, 0)
