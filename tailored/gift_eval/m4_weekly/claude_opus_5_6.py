"""m4_weekly：base 与“去掉年季节、月节拍以后再预测、最后加回来”的 base 各一半；定期才更新的序列，没到更新日就停住。"""
import numpy as np, base
YEAR = 52.1775                       # 一年有几周；一个月是它的 1/12（4.348 周），不是整数，整数周期对不准
SETS = [[4, 8, 12, 24], [1, 2, 3, 4, 5, 6, 8, 12, 24], list(range(1, 27))]   # 一年转几圈：只有季和月；再加年；全部
RIDGE, YRS, MIX = 40., 5, .5


def seas(y, H):
    """对数上的季节路径（历史加未来 H 步）。用最近五年的周变化拟合，轮流留出一年来验证，验证不过就全是零。"""
    n0 = len(y); x = np.log(y[-int(YEAR*YRS)-1:]); n = len(x); zero = np.zeros(n0+H)
    if n < 130: return zero
    d = np.diff(x); md = np.median(d); w = 1.4826*np.median(np.abs(d-md))
    if not w > 0: return zero
    d = np.clip(d-md, -8*w, 8*w); d = d-d.mean()
    age = ((n-1-np.arange(1, n))/YEAR).astype(int); nb = max(2, age.max()+int((age == age.max()).sum() > 26)); age = np.minimum(age, nb-1)
    T = 2*np.pi*np.arange(n-n0, n+H)[:, None]/YEAR; best = 0.; path = zero
    for S in SETS:
        F = T*np.array(S); P = np.c_[np.sin(F), np.cos(F)]; G = np.diff(P[n0-n:n0], axis=0); sc = np.sqrt((G**2).mean(0)); G = G/sc
        XX = G.T@G+RIDGE*np.eye(G.shape[1]); Xy = G.T@d; e = np.zeros(n-1)
        for b in range(nb):
            g = age == b; e[g] = d[g]-G[g]@np.linalg.solve(XX-G[g].T@G[g], Xy-G[g].T@d[g])
        r = 1-(e**2).sum()/(d**2).sum()
        if r > best: best = r; path = P@(np.linalg.solve(XX, Xy)/sc)
    z = path*np.clip((best-.03)/.1, 0, 1)
    return z-z[n0-n:n0].mean()


def hold(q, y, H):
    """每隔 p 周才更新一次的序列：下一次更新以前，值不会变。"""
    x = y[-105:]; last = len(x)-2-np.flatnonzero(np.diff(x) != 0)          # 每次变动离结尾几步，0 是最后一个点刚变
    for p in range(2, 14):
        g = last[last < max(40, 5*p)]
        if len(g) >= 4 and len(set(g % p)) == 1:
            j = p-1-g.min()
            if j > 0: q[:, :j] = y[-1]
            break
    return q


def predict(y, H, m, freq, start, name):
    q0 = base.base(y, H, m, freq, start, name)
    try:
        x = np.asarray(y, float)[-8192:]; g = np.isfinite(x); q = q0.copy()
        if g.sum() < 20 or not g[-1]: return q0
        x = np.interp(np.arange(len(x)), np.flatnonzero(g), x[g])
        if x.min() > 0:
            z = seas(x, H)
            if np.any(z):
                b = base.base(x*np.exp(-z[:-H]), H, m, freq, start, name)*np.exp(z[-H:])
                if np.isfinite(b).all() and np.abs(b).max() < 5*max(np.abs(q0).max(), x.max()): q = (1-MIX)*q0+MIX*b
        q = np.sort(hold(q, x, H), 0)
        return q if q.shape == (9, H) and np.isfinite(q).all() else q0
    except Exception:
        return q0
