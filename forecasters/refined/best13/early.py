"""起点后头半天的部件：每一步各做一次绝对误差回归，多听历史上也在这个钟点出发的样本。
用法：q = shift(q, y, H, freq)，q 是别的程序给的 (9, H) 分位数，整组挪向这里算的中位数，前四分之一天挪一半，之后很快退掉。
没有钟点、按天或更粗的数据、历史不足 14 天的，原样退回。只用 NumPy。"""
import numpy as np

def _clock(freq):
    f = str(freq).upper().split('-')[0]
    unit = f.lstrip('0123456789')
    k = int(f[:len(f)-len(unit)] or 1) or 1
    day = dict(S=86400, SEC=86400, T=1440, MIN=1440, H=24, D=1).get(unit, 0)
    return (day//k, 7*day//k) if day and day % k == 0 else (0, 0)


def _middle(v, w):
    # Weighted interquartile mean along each row.
    o = v.argsort(1) + np.arange(len(v))[:, None]*v.shape[1]
    c = w.ravel()[o].cumsum(1)
    c = (c/np.maximum(c[:, -1:], 1e-300)).clip(.25, .75)
    c[:, 1:] -= c[:, :-1].copy()
    c[:, 0] -= .25
    return 2*(v.ravel()[o]*c).sum(1)


_LAGS = np.r_[1:15, 21, 28]


class _Days:
    """Which earlier days resemble the target, judged per hour of the week.

    Costs live on a grid of at most 48 slots per day, aligned to the end."""

    def __init__(self, x, D):
        n = len(x)
        self.x, self.D, self.n = x, D, n
        self.g = g = max(1, D//48)
        self.S = S = D//g                       # slots per day
        z = x[n % g:].reshape(-1, g).mean(1)[-4096:] if g > 1 else x[-4096:]
        self.off = n-len(z)*g
        self.N = N = len(z)
        W = 7*S
        self.lags = L = _LAGS[_LAGS*S < N-1]
        e = np.zeros((len(L), N+(-N % W)))
        self.pad = pad = e.shape[1]-N
        for row, k in zip(e, L*S):
            np.abs(z[k:]-z[:-k], out=row[pad+k:])
        # Running sums give the smoothed cost around any single slot.
        self.sums = np.zeros((e.shape[1]+1, len(L)))
        e.T.cumsum(0, out=self.sums[1:])
        self.all = self.sums[-1]/(N-L*S)
        week = np.tile(e.reshape(len(L), -1, W).sum(1).T, (3, 1))
        c = np.r_[np.zeros((1, len(L))), week.cumsum(0)]
        i = np.arange(W, 2*W)
        self.cost = [(c[i+w+1]-c[i-w])/(2*w+1) for w in (S//8, S//2)]
        self.count = e.shape[1]//W - (np.arange(W)[:, None] < (pad+L*S) % W) - (pad+L*S)//W
        c = np.r_[0., x.cumsum()]
        self.day = np.r_[np.full(D, c[D]/D), (c[D:]-c[:-D])/D]   # mean of the day ending here

    def weights(self, j):
        S, end = self.S, self.N+self.pad
        j = j+self.pad
        p = j % (7*S)
        own = (j < end)[:, None] & (j[:, None] >= self.pad+self.lags*S)     # leave the target's own week out
        j = np.minimum(j, end-1)
        c = self.count.take(p, 0)-own
        cost, k = self.all, 1
        for table, w in zip(self.cost, (S//8, S//2)):
            mine = self.sums.take(np.minimum(j+w+1, end), 0)
            mine -= self.sums.take(np.maximum(j-w, 0), 0)
            mine *= own/(2*w+1)
            cost = cost + np.maximum(table.take(p, 0)-mine, 0)/k
            k = np.maximum(c, 1)
        cost /= c + (c > 0) + 1
        cost += .01*self.all.mean() + 1e-12
        cost = cost.min(1, keepdims=True)/cost
        cost *= cost
        return cost*cost

    def __call__(self, t, h):
        # Robust means of same-clock values and of within-day shapes.
        D = self.D
        h = (h-1) % (7*D)
        j = t+h
        lag = self.lags*D
        i = j[:, None]-lag
        w = self.weights((j-self.off)//self.g)*((i >= 0) & (h[:, None] < lag))
        v = self.x[i.clip(0, self.n-1)]
        end = ((t+(h//D+1)*D)[:, None]-lag).clip(0, self.n)
        ok = w.any(1)
        return np.where(ok, _middle(v, w), self.x[t-1]), np.where(ok, _middle(v-self.day[end], w), 0.)


def early(z, D):
    """第 1 到 D 步的中位数。z 是补好缺口的历史。"""
    n, a = len(z), 7*D
    days, t = _Days(z, D), np.arange(a, n)
    b = np.r_[z[:a], days(t, np.ones(len(t), int))[0]]          # 站在当时看，这个钟点平常是多少
    w = [1, 1]+[2**k for k in range(1, 14) if 2**(k+1) <= 2*D+2]
    cz, cb = np.r_[0., z.cumsum()], np.r_[0., b.cumsum()]
    t = np.arange(8*D, n)
    c = ((t-n) % D)/D
    v = .03+np.exp(-.5*(np.minimum(c, 1-c)/.1)**2)              # 钟点越近越重
    if len(t) > 1500:
        k = (t-n) % int(np.ceil(len(t)/1500)) == 0
        t, v = t[k], v[k]
    v = v*np.exp((t-n)/n)

    def recent(t):
        level, out, s = (cz[t]-cz[t-D])/D, [], 0
        for k in w:
            out += [(u[t-s]-u[t-s-k])/k-level for u in (cz, cb)]
            s += k
        return np.stack(out, 1), level

    r = D//16
    i = np.arange(n)
    lo, hi = np.maximum(i-r, 0), np.minimum(i+r+1, n)
    bump = z-(cz[hi]-cz[lo])/(hi-lo)

    def target(j, level, usual):
        return np.stack([usual-level, z[j-D]-level, z[j-7*D]-level, bump[j-D]], 1)

    F, L = recent(t)
    f, l = recent(np.array([n]))
    K = np.unique(np.r_[1, 2, 3, 4, (1.5**np.arange(4, 20)).astype(int), D])
    K = K[K <= D]
    p = np.zeros(F.shape[1]+4)
    p[-4:] = .7, .1, .1, 0.                                     # 事先的把握：多半照平常
    C = []
    for h in K:
        g = t+h-1 < n
        j, m = t[g]+h-1, v[g]
        A = np.c_[F[g], target(j, L[g], b[j])]
        y = z[j]-L[g]-A@p
        ridge = .001*(1+60*(1+h/4)*(m*m).sum()/m.sum()**2)
        u = m
        for _ in range(3):
            B = (A*u[:, None]).T@A/u.sum()
            d = np.diag(B)
            c = np.linalg.solve(B+np.diag(ridge*d+1e-10*d.mean()+1e-300), (A*u[:, None]).T@y/u.sum())
            e = abs(y-A@c)
            u = m/(e+.15*(m*e).sum()/m.sum()+1e-12)
        C.append(p+c)
    C = np.array(C)
    h = np.arange(1, D+1)
    C = np.stack([np.interp(h, K, k) for k in C.T], 1)
    A = np.c_[np.repeat(f, D, 0), target(n+h-1, np.repeat(l, D), days(np.full(D, n), h)[0])]
    return l[0]+(A*C).sum(1)


def shift(q, y, H, freq, share=.5):
    D = _clock(freq)[0]
    y = np.asarray(y, float)[-8192:]
    g = np.flatnonzero(np.isfinite(y))
    if D < 8 or len(g) < 14*D or np.ptp(y[g]) == 0 or g[-1] < len(y)-1-D//24:
        return q
    y, g = y[g[0]:], g-g[0]
    n = len(y)
    z = np.interp(np.arange(n), g, y[g])
    top = abs(z).max()
    z = z/top
    side = z.min() >= 0
    if side:
        z = np.sqrt(z)
    lo, hi = z.min(), z.max()
    u = early(z, D).clip(lo-.2*(hi-lo), hi+.2*(hi-lo))
    if side:
        u = np.maximum(u, 0)**2
    m = min(D, H)
    h = np.arange(1, m+1)
    d = np.zeros(H)
    d[:m] = (u[:m]*top-q[4, :m])*share*np.exp(-np.maximum(4*h/D-1, 0))*min(1, (n/D-9)/10)
    if not np.isfinite(d).all():
        return q
    r = np.where(q == 0, q, q+d)
    return np.maximum(r, 0) if side else r
