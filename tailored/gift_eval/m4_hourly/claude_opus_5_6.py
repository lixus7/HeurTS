import numpy as np, base
# 这份数据里约四成序列是“多年平均的逐时气温”（15 天滑动窗口平均出来的，光滑、慢慢漂）。base 把它当普通序列，漂移跟得不够。
# 交通这类“隔一周比隔一天更像”的，base 里再掺一点过去几周同一时刻的中位数；用电不掺。
WIN = 15          # 气候平均值的滑动窗口（天）
def period(y):    # 有几条每天少一个点，真实周期是 23
    r = {p: np.mean(abs(y[p:]-y[:-p])) for p in (23, 24)}; p = min(r, key=r.get)
    return p, r[p]/max(np.mean(abs(np.diff(y))), 1e-12)
def drift(y, p, H, K=20, phi=.6, th=.3, w=.8, sm=.2):
    d = y[len(y) % p:].reshape(-1, p); i = np.diff(d, axis=0); s = i.mean(1)
    mu = i[-K:].mean(0); M = s[-K:].mean(); mu = (1-w)*mu+w*M     # 长期每天漂多少：各钟点的，往全天平均收
    r = (2*s[-1]+s[-2])/3-M                                       # 最近两天比平常漂得快多少，会延续一阵
    z = d[-1]+sm*(d[-2]+s[-1]-d[-1]); o = []                      # 起点：读数只到 0.1，跟前一天匀一匀
    for k in range(1, H//p+2):
        z = z+mu+phi**k*r-(th*(s[len(s)+k-1-WIN]-M) if k <= WIN else 0)   # 15 天前刚进窗口的那天，今天移出去
        o.append(z)
    return np.concatenate(o)[:H]
def week(y, q, H):
    n = len(y); r = np.mean(abs(y[168:]-y[:-168]))/max(np.mean(abs(y[168:]-y[144:-24])), 1e-12)
    w = .2*min(max((.95-r)/.15, 0), 1)                            # 周规律不强就不掺
    k = [y[n-168*j:n-168*j+H] for j in range(1, 6) if n >= 168*j and H <= 168]
    return np.sort(q+w*(np.median(k, 0)-q[4]), 0) if w > 0 and len(k) > 2 else q
def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        x = np.asarray(y, float)
        if len(x) < 24*(WIN+8) or not np.isfinite(x).all(): return q
        p, r = period(x)
        if r > .4:
            z = week(x, q, H); return z if z.shape == q.shape and np.isfinite(z).all() else q
        f = drift(x, p, H); c = q[4]+.8*(f-q[4])
        z = np.sort(c+.75*(q-q[4]), 0)
        return z if z.shape == q.shape and np.isfinite(z).all() else q
    except Exception: return q
