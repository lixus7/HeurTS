import numpy as np, base


def _coef(l, g, G, ridge):
    """从这条序列自己的历史里算：过去 g 步涨落了多少，往后 h 步平均还会顺着走多少（岭回归，向 0 收）"""
    n = len(l); v = np.full(n, np.nan); v[g:] = l[g:]-l[:-g]
    s = np.sqrt(np.nanmean(v*v))+1e-12; v = np.clip(v, -3*s, 3*s); B = []
    for h in G:
        a = v[g:n-h]; b = np.clip(l[g+h:]-l[g:n-h], -3*s*max(h/g, .3), 3*s*max(h/g, .3)) if n-h > g else a[:0]
        k = np.isfinite(a) & np.isfinite(b)
        if k.sum() < 96: B.append(B[-1] if B else 0.); continue
        B.append((a[k]*b[k]).sum()/((a[k]**2).sum()+ridge*96*s*s))
    return np.clip(B, 0, 3), (v[-1] if np.isfinite(v[-1]) else 0.)


def _fix(q, y, H, g=24, ridge=3., fade=3.):
    x = np.asarray(y, float)[-8192:]; ok = np.isfinite(x)
    if ok.sum() < 500 or np.nanmin(x) < 0: return q
    x = np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok])
    e = .02*np.median(x)+1e-3; l = np.log(x+e); t = np.arange(1, H+1)
    G = np.array([1, 4, 12, 24, 48, 72, 96, 144, 192, 288, 384, 480, 576, 672]); G = G[G <= max(H, 1)]
    B, v = _coef(l, g, G, ridge)
    new = l[-1]+np.interp(t, G, B)*v                       # 最后的读数，加上顺势还会走的一段
    r = np.exp(-t/96/fade)*(new-np.log(np.maximum(q[4], 0)+e))
    if v < 0: r = np.where(r > 0, .5*r, r)                 # 正在退水而 base 退得更快：只往回拉一半
    return np.maximum((np.maximum(q, 0)+e)*np.exp(r)-e, 0)


def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        with np.errstate(all='ignore'): p = np.sort(_fix(q, y, H), 0)
        if p.shape == (9, H) and np.isfinite(p).all(): return p
    except Exception: pass
    return q
