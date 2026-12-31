"""通用概率预测：先收回一次性的事件，再扣掉真正重复的周期，剩下的偏离按长短决定能留多久。常数手写，权重由眼前历史当场算。"""
import numpy as np
Q = np.arange(1, 10)/10
CAP, KAP, SHR, TAU, PEN, NL = 512, 2.5, 2., 8., 6., 12


def ma(x, k):
    """居中滑动均值，两端用能拿到的点"""
    n = len(x); k = min(k, n); a = k//2; s = np.r_[0., np.cumsum(x)]; i = np.arange(n)
    lo = np.maximum(0, i-a); hi = np.minimum(n, i+k-a)
    return (s[hi]-s[lo])/(hi-lo)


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


def clean(x, ok, P):
    """跟别的周期的同一相位比：先补缺，再把一次性的异常收到界上。连到末尾的不动，异常太多说明样板不对，也不动"""
    n = len(x); p = max([p for p in P if n >= 4*p and p >= 4], default=0)
    if not p: return x
    K = min(8, n//p); i = n-K*p; o = ok[i:].reshape(K, p)
    for it in range(1 if ok.all() else 0, 2):
        b = x[i:].reshape(K, p); lv = np.median(b, 1, keepdims=True); e = b-lv; md = np.median(e, 0); r = e-md
        s = 1.4826*np.median(np.abs(r))
        if s <= 1e-9*np.abs(x).max(): break
        if not it: x[i:] = np.where(o, b, lv+md).ravel(); continue
        L = 4*np.maximum(s, near(1.4826*np.median(np.abs(r), 0))); bad = (np.abs(r) > L).ravel(); j = len(bad)
        while j > 0 and bad[max(0, j-3):j].any(): j -= 1
        bad[j:] = False
        if 0 < bad.mean() < .1: x[i:] = np.where(bad, (lv+md+np.clip(r, -L, L)).ravel(), b.ravel())
    return x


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


def lines(z, T):
    """不是整数步的稳定振荡：前三分之二里一根根加，能预测后三分之一才收，再用全部历史重估"""
    n = len(z); t = np.arange(n+T)-n
    if n < 96: return np.zeros(n+T)
    base = z-ma(z, min(400, max(8, n//8))); b0 = max(0, n-1500)

    def fit(e, most, check):
        x = base[b0:e]; tt = t[b0:e]; m = len(x); N = 4 << int(np.ceil(np.log2(m))); f = np.zeros(0); r = x; best = (1., 0); y = base[e:n]; v0 = (x*x).mean()+1e-30; vy = (y*y).mean()+1e-30 if check else 1.

        def solve(X, lam):
            G = X@X.T; G.flat[::len(G)+1] *= 1+lam; G.flat[::len(G)+1] += 1e-9*m
            return np.linalg.solve(G, X@x)

        def wave(tt, f):
            A = np.outer(f, tt); return np.concatenate((np.cos(A), np.sin(A)))
        for k in range(1, most+1):
            S = np.abs(np.fft.rfft(r, N))**2; S[:int(6*N/m)] = 0; j = int(S.argmax())
            if j < 1 or j >= len(S)-1 or not len(f) and S[max(0, j-4):j+5].sum() < .2*S.sum(): break
            f = np.r_[f, 2*np.pi*j/N]
            for _ in range(2):   # 全部频率、振幅一起微调，挨得近的才分得开
                X = wave(tt, f); co = solve(X, 1e-4); D = (tt/m)*(X[:k]*co[k:, None]-X[k:]*co[:k, None])
                f = f+np.clip(solve(np.concatenate((X, D)), 1e-3)[2*k:]/m, -np.pi/m, np.pi/m)
            X = wave(tt, f); co = solve(X, 1e-3); r2 = x-co@X; q = (r2*r2).mean(); stop = q > .995*(r*r).mean() or q < .002*v0; r = r2
            if stop: break
            if check:
                g = ((y-co@wave(t[e:n], f))**2).mean()/vy
                if g < best[0]-.01: best = (g, k)
                if k >= 3 and best[0] > .97 or k-best[1] >= 3: break
        return best if check else co@wave(t, f) if len(f) else np.zeros(n+T)
    g, k = fit(n-min(n//3, 500), NL, True); g = 1-g
    return fit(n, k, False)*min(1, 1.3*g) if k and g > .15 else np.zeros(n+T)


def core(x, ok, T, P, m):
    n = len(x); S = np.zeros(n+T); z = x.copy(); ks = []
    for p in P:
        tp = template(z, p); s = tp[(np.arange(n+T)-n) % p]; S += s; z = z-s[:n]
        if np.abs(tp).max() > 0: ks.append((p, min(n//p, 40)))
    l = lines(z, T); S += l; z = z-l[:n]
    W = [1]
    while W[-1]*3 <= max(3, n//2): W.append(W[-1]*3)
    if W[-1] < n: W.append(n)
    W = np.array(W); d1 = min([p for p, _ in ks if p >= 4 and (p >= m or m < 4)], default=0); d2 = min([p for p in P if d1 and d1 < p <= 8*d1], default=0)
    st = max(3, min(n//4, 3*W[1]), min(n//3, d1)); lim = max(1, min(T, (n-st)//2, n//3)); A = [1]
    while A[-1] < lim: A.append(min(lim, 4*A[-1]))
    if len(A) > 2 and A[-1] < 1.6*A[-2]: A.pop(-2)
    hs = np.arange(1, T+1); tg = np.flatnonzero(ok); out = np.zeros((len(A), 9, T)); la = np.log(A)
    # gw：水平还在不在漂；fr：一步的跳动里真正的变化占多少。都由相隔几步的平均差距看出来
    vg = lambda l: np.abs(z[l:]-z[:-l]).mean()**2+1e-12
    l0 = max(1, min(T, n//6)); gw = np.clip(np.log2(vg(min(2*l0, n-2))/vg(l0)), 0, 1)**.7 if n >= 8 else 0.
    gw = 1-(1-gw)*min(1., n/120); l1 = min(16, max(2, n//4)); fr = np.clip((vg(l1)/vg(1)-1)/(l1-1), 0, 1)
    # 长窗口的水平用收过的序列：每段中位数连成慢基线，基线和离基线太远的点都收回来
    seg = max(d1, 24 if n > 200 else 7); c1 = np.r_[0., np.cumsum(z)]; c2 = c1; mad = lambda v: 1.4826*np.median(np.abs(v))+1e-9
    if n >= 4*seg:
        K = n//seg; b = np.median(z[n-K*seg:].reshape(K, seg), 1); q = np.median(b); s = 1.5*mad(b-q); b = np.interp(np.arange(n), n-K*seg+seg*(np.arange(K)+.5)-.5, q+np.clip(b-q, -s, s)); s = mad(z-b); c2 = np.r_[0., np.cumsum(b+np.clip(z-b, -s, s))]
    else: q = np.median(z); s = mad(z-q)*(1+2*gw**2); c2 = np.r_[0., np.cumsum(np.clip(z, q-s, q+s))]
    two = np.concatenate((c1, c2)); off = np.where(W > seg, n+1, 0)[:, None]; w = W[:-1, None]
    keep = w*w*fr/(1-fr+w*w*fr+1e-12)*(1-(1-gw)*np.minimum(1., 4*w/n)); life = (1-gw)/(KAP*w)

    def tail(t, w): return (c1[t+1]-c1[np.maximum(0, t+1-w)])/np.minimum(t+1, w)

    def around(j, t, r): a = np.maximum(j-r, 0); b = np.minimum(j+r, t)+1; return (c1[b]-c1[a])/(b-a)

    def feats(t, h):
        M = (two[off+t+1]-two[off+np.maximum(0, t+1-W[:, None])])/np.minimum(t+1, W[:, None]); F = [M[:-1]-M[1:]]
        w = np.clip(h, 4, max(4, n//4)); F.append(((tail(t, w)-tail(np.maximum(t-w, 0), w))*np.minimum(h/w, 1.))[None])
        if d1 and n >= 3*d1:   # 昨天、上周同一时刻比平常高多少
            r = max(1, d1//24); b = tail(t, d1); F += [(around(np.maximum(t+h-d1*-(-h//d1), 0), t, r)-b)[None], (around(np.maximum(t-d1, 0), t, r)-b)[None]]
            if d2 and n >= 3*d2: F.append((around(np.maximum(t+h-d2*-(-h//d2), 0), t, r)-tail(t, d2))[None])
        F = np.concatenate(F); return M[-1]+((np.exp(-h*life)*keep)*F[:len(W)-1]).sum(0), F
    for i, a in enumerate(A):
        f = tg[tg >= min(st+a//2, n-3)]; f = f if len(f) > 2 else tg[-3:]
        k = min(len(f), CAP); r = np.arange(k); t1 = f[((r+(r*.618034+.3*i) % 1)*len(f)/k).astype(int)]
        h = np.maximum(1, np.rint(a*(.6+.9*((r*.414214) % 1))).astype(int)) if a > 1 else np.ones(k, int); t0 = np.maximum(t1-h, 0); h = t1-t0
        g = h > 0; t0, t1, h = t0[g], t1[g], h[g]; b, F = feats(t0, h); e = z[t1]-b; w = np.exp((t1-n)/n); w /= w.mean(); ne = max(1., min(len(h), (n-st)/a)); v = w; B = np.zeros(len(F))
        for it in range(3):
            q = np.abs(e-B@F); s = q.mean()+1e-9
            if it: v = w*s/np.maximum(q, .15*s)
            Fv = F*v; G = Fv@F.T; G.flat[::len(F)+1] += (PEN+40*max(0, 1-n/200))*len(h)/ne*s*s+1e-9; B = np.linalg.solve(G, Fv@e)
        e = e-B@F; lo = A[i-1] if i else 0; hi = A[i+1] if i+1 < len(A) else 1e99; hu = hs[(hs > lo) & (hs < hi)] if len(A) > 1 else hs
        if not len(hu): continue
        b, F = feats(np.full(len(hu), n-1), hu); cen = b+B@F
        # 范围：同样远近的回测误差，按时段和最近的波动缩放。样板用了全部历史，误差偏小，略微放宽
        o = np.argsort(e); cw = np.cumsum(w[o]); qe = np.interp(Q, (cw-.5*w[o])/cw[-1], e[o]); sp = (qe-qe[4])*(1+min(.35, len(F)/len(h)+.5/ne)); sc = np.ones(len(hu))
        if len(h) >= 48:
            ae = np.minimum(np.abs(e-qe[4]), 6*s); av = ae.mean()+1e-30
            for p, K in ks[:2]:
                if K < 4 or p < 4: continue
                nb = min(p, 12); j = (t1-n) % p*nb//p; mu = (np.bincount(j, ae, nb)+8*av)/(np.bincount(j, minlength=nb)+8)/av; mu = (np.roll(mu, 1)+2*mu+np.roll(mu, -1))/4; sc *= mu[(hu-1) % p*nb//p]
            rc = ae[t1 >= n-max(a, min(n//5, max(d1, 24)))]
            if len(rc) > 5: sc *= (1+(rc.mean()/av-1)*.5*np.exp(-hu/max(24., d1*2.))*len(rc)/(len(rc)+15)).clip(.4, 2.5)
        if i+1 == len(A): sc = sc*np.maximum(1, hu/(1.5*a))**.25
        out[i][:, hu-1] = cen+qe[4]*ne/(ne+4)+sp[:, None]*sc
    u = np.interp(np.log(hs), la, np.arange(len(A))); wt = np.maximum(0, 1-np.abs(u-np.arange(len(A))[:, None]))
    return (wt[:, None]*out).sum(0)+S[n:]


def predict(y, H, m, freq):
    H = int(H); m = int(m or 1); y = np.asarray(y, float).ravel()[-8192:]; g = np.flatnonzero(np.isfinite(y))
    if not len(g): return np.zeros((9, H))
    v = y[g]; lo, hi = v.min(), v.max()
    if lo == hi: return np.full((9, H), lo)
    gap = len(y)-1-g[-1]; g = g-g[0]; n = g[-1]+1; ok = np.zeros(n, bool); ok[g] = True; sc = np.median(np.abs(v[v != 0])); u = v/sc
    k = max(1, len(u)//200); z = np.sort(u); a, b = (z[k], z[-1-k]) if len(u) > 20 else (z[0], z[-1]); pad = 3*(b-a)+1e-9; u = np.clip(u, a-pad, b+pad)
    pos = lo >= 0; tr = pos and b > 1.5*max(a, 1e-9) and len(u) >= 60; u = np.arcsinh(u) if tr else u; x = np.interp(np.arange(n), g, u); P = periods(m, freq, n)
    if n < 6: q = .5*x[-1]+.5*np.quantile(u, Q)[:, None]*np.ones(H)
    else: x = clean(x, ok, P); mu = x.mean(); sd = x.std()+1e-12; q = core((x-mu)/sd, ok, H+gap, P, m)[:, gap:]*sd+mu
    w = np.ptp(u); q = np.clip(q, u.min()-.6*w, u.max()+.6*w); q = (np.sinh(q) if tr else q)*sc
    if pos: q = np.maximum(q, 0)
    if pos and (v == 0).mean() >= .1:   # 零多的序列：按时段估零的概率
        r = (x[-min(n, 4096):] <= 1e-9)*1.; b = max([p for p in P if 4*p <= len(r)], default=1); K = len(r)//b; ph = r[len(r)-K*b:].reshape(K, b)[-12:].mean(0) if b > 1 else np.full(1, r.mean()); c = max(8, min(b, 48))
        h = np.arange(H)+gap; pz = ph[h % b]+(r[-c:].mean()-(ph[-c:].mean() if b > 1 else ph[0]))*np.exp(-h/max(8, b/2)); q = np.where(Q[:, None] <= pz-.02, 0, q)
    if np.all(v == np.rint(v)): q = np.rint(q)
    return np.sort(np.nan_to_num(q, nan=v[-1], posinf=hi, neginf=lo), 0)
