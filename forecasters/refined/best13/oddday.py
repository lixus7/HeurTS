"""反常日：规整的曲线（用电、客流）里，有几天明显偏低，前后几周同一天都不这样，前后又都正常，多半是放假、停工。
预测前把这种天换成“平时该有的样子”，不然下周同一天会被它拖低。不用日历，只看数据自己。
只换偏低的（偏高的常是热浪一类，会再来，换了反而差）；还没恢复的不动（可能是新常态）；不规整的曲线不动。
用法：y = clean(y, freq)，再交给任何程序。只用 NumPy。"""
import numpy as np


def _day(freq):
    f = str(freq).upper().split('-')[0]; u = f.lstrip('0123456789'); k = int(f[:len(f)-len(u)] or 1) or 1
    d = dict(S=86400, SEC=86400, T=1440, MIN=1440, H=24).get(u, 0)
    return d//k if d and d % k == 0 else 0


def clean(y, freq, lo=1.8, hi=3., run=4, weeks=16, recent=56):
    D = _day(freq); y = np.asarray(y, float); g = np.flatnonzero(np.isfinite(y))
    if D < 8 or len(g) < 21*D or np.ptp(y[g]) == 0: return y
    n = len(y); a = max(g[0], n-weeks*7*D); x = np.interp(np.arange(a, n), g, y[g]); side = y[g].min() >= 0; z = np.sqrt(x) if side else x
    # 一天从平时最低的钟点切开（人的活动、用电都在后半夜最低）
    N = len(z)//D; off = len(z)-N*D; p = np.median(z[off:].reshape(N, D), 0); w = max(1, D//8) | 1; p = np.convolve(np.r_[p[-(w//2):], p, p[:w//2]] if w > 1 else p, np.ones(w)/w, 'valid')
    c = int(p.argmin()); st = off+c-D if off+c-D >= 0 else off+c; N = (len(z)-st)//D; X = z[st:st+N*D].reshape(N, D)
    if N < 21: return y
    # 每天的参照：前后四周里同一个星期几的逐点中位数，再按前后三天的高低整体挪
    R = np.array([np.median(X[sorted([d+7*j for j in (-4, -3, -2, -1, 1, 2, 3, 4) if 0 <= d+7*j < N], key=lambda u: abs(u-d))[:6]], 0) for d in range(N)])
    v = X.mean(1)-R.mean(1); R += np.array([np.median(v[[u for u in range(max(0, d-3), min(N, d+4)) if u != d]]) for d in range(N)])[:, None]
    e = abs(X-R).mean(1); r = e/(np.array([np.median(e[max(0, d-28):d+29]) for d in range(N)])+1e-9*abs(z).max()); bad = r > lo; f = np.zeros(N); i = 0
    while i < N:
        if not bad[i]: i += 1; continue
        j = i
        while j < N and bad[j]: j += 1
        if j-i <= run and j < N: f[i:j] = np.clip((r[i:j]-lo)/(hi-lo), 0, 1)
        i = j
    up = (X-R).mean(1)/(e+1e-12); reg = np.median(e)/(abs(X-np.median(X)).mean()+1e-12)      # 偏低才换；reg 越小越规整
    f = f*np.clip((-up-.2)/.3, 0, 1)*np.clip((.45-reg)/.15, 0, 1)
    if not (f[-recent:] > .3).any(): return y
    s = np.zeros(len(z)); s[st:st+N*D] = np.repeat(f, D); k = max(1, D//12); s = np.convolve(np.pad(s, k, 'edge'), np.ones(2*k+1)/(2*k+1), 'valid'); T = z.copy(); T[st:st+N*D] = R.ravel()
    q = z+(T-z)*s; q = np.maximum(q, 0)**2 if side else q; out = y.copy(); o = out[a:]; b = (s > 0) & np.isfinite(o); o[b] = q[b]; return out
