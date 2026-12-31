import math
import numpy as np
from scipy.optimize import nnls

TAU = np.arange(1, 10) / 10.0
ZQ = np.array([-1.28, -.84, -.52, -.25, 0, .25, .52, .84, 1.28])


def cycles(m, freq):
	"""候选周期：m，加上一天、一周、一年。"""
	s = str(freq or '').split('-')[0].strip()
	i = 0
	while i < len(s) and s[i].isdigit():
		i += 1
	k = max(1, int(s[:i] or 1))
	u = s[i:]
	sec = {'S': 1, 's': 1, 'SEC': 1, 'T': 60, 'MIN': 60, 'min': 60, 'H': 3600, 'h': 3600}.get(u)
	c = [m]
	if sec:
		d = 86400 / (sec * k)
		if d >= 2 and d == int(d):
			c += [int(d), int(7 * d)]
	elif u == 'D':
		c += ([7] if k == 1 else []) + [int(round(365.25 / k - 0.01))]
	elif u == 'B':
		c += [5, 261]
	elif u[:1] == 'W':
		c += [int(round(52 / k))]
	elif u[:1] == 'M':
		c += [12 // k]
	elif u[:1] == 'Q':
		c += [4 // k]
	out = []
	for p in sorted(set(int(q) for q in c if q >= 2)):
		if not out or p > 1.3 * out[-1]:
			out.append(p)
	return out


def nmed(X):
	"""逐列中位数，跳过 nan。"""
	S = np.sort(X, axis=0)
	c = np.sum(~np.isnan(X), axis=0)
	j = np.arange(X.shape[1])
	a = S[np.maximum((c - 1) // 2, 0), j]
	b = S[np.minimum(c // 2, X.shape[0] - 1), j]
	return np.where(c > 0, 0.5 * (a + b), np.nan)


def fillna(y, P):
	"""补缺：同相位中位数加当时的水平。"""
	ok = ~np.isnan(y)
	if ok.all():
		return y.copy()
	n = len(y)
	ix = np.arange(n)
	lin = np.interp(ix, ix[ok], y[ok])
	if not P or n < 3 * P:
		return lin
	K = n // P
	X = y[n - K * P:].reshape(K, P)
	lev = nmed(X.T)
	g = ~np.isnan(lev)
	if g.sum() < 2:
		return lin
	lev = np.interp(np.arange(K), np.flatnonzero(g), lev[g])
	for _ in range(2):
		ph = nmed(X - lev[:, None])
		ph = np.where(np.isnan(ph), 0.0, ph)
		l2 = nmed((X - ph).T)
		g = ~np.isnan(l2)
		lev = np.interp(np.arange(K), np.flatnonzero(g), l2[g])
	cen = n - K * P + (np.arange(K) + 0.5) * P
	est = np.interp(ix, cen, lev) + ph[(ix - (n - K * P)) % P]
	return np.where(ok, y, est)


def tame(y, P):
	"""跟别的圈同一相位比，收回一次性的事件。"""
	n = len(y)
	K = n // P
	if K < 4:
		return y
	K = min(K, 80)
	X = y[n - K * P:].reshape(K, P)
	c = np.median(X, axis=1)[:, None]
	p = np.median(X - c, axis=0)
	R = X - c - p
	a = np.abs(R)
	s = 1.4826 * np.median(a, axis=0)
	s = 0.25 * np.roll(s, 1) + 0.5 * s + 0.25 * np.roll(s, -1) if P >= 12 else s
	s = np.maximum(s, 0.5 * a.mean()) + 1e-12
	bad = (a > 4 * s).ravel()
	if not bad.any() or bad.mean() > 0.1:
		return y
	if bad[-1]:
		good = np.flatnonzero(~bad)
		bad[good[-1] + 1:] = False
	Z = (c + p + np.clip(R, -4 * s, 4 * s)).ravel()
	out = y.copy()
	out[n - K * P:] = np.where(bad, Z, X.ravel())
	return out


def template(r, P):
	"""收缩过的周期样板，和“不含自己那一圈”的样板值。"""
	n = len(r)
	K = min(n // P, 60)
	o = n - K * P
	X = r[o:].reshape(K, P)
	mu = X.mean(1)
	cen = (np.arange(K) + 0.5) * P - 0.5
	# 扣掉周期内的缓慢漂移，两端用半个斜率
	c2 = np.r_[cen[0] - P, cen, cen[-1] + P]
	m2 = np.r_[mu[0] - 0.5 * (mu[1] - mu[0]), mu, mu[-1] + 0.5 * (mu[-1] - mu[-2])]
	X = X - np.interp(np.arange(K * P), c2, m2).reshape(K, P)
	X = X - X.mean(1)[:, None]
	if K >= 5:
		md = np.median(X, axis=0)
		s = np.abs(X - md)
		s = 1.4826 * np.median(s, axis=0) + 0.3 * s.mean() + 1e-12
		X = np.clip(X, md - 2.5 * s, md + 2.5 * s)
	w = 0.5 ** (np.arange(K)[::-1] / 8.0)
	W = w.sum()
	ne = W * W / (w * w).sum()
	if P >= 12:
		g = np.exp(-0.5 * (np.arange(P // 2 + 1) / 4.0) ** 2)
		Xs = np.fft.irfft(np.fft.rfft(X, axis=1) * g, P, axis=1)
		parts = [Xs, X - Xs]
	else:
		parts = [X]
	T = np.zeros(P)
	C = np.zeros((K, P))
	for A in parts:
		t = w @ A / W
		v = (w @ (A - t) ** 2) / (W * (1 - 1 / ne))
		e = v.mean() / ne
		E = (t * t).mean()
		b = max(0.0, 1 - 2 * e / E) if E > 1e-20 else 0.0
		if b > 0:
			T += b * t
			C += b * (w / (W - w))[:, None] * (t - A)
	full = np.tile(T, n // P + 1)[-n:]
	loo = full.copy()
	loo[o:] += C.ravel()
	return T, full, loo


def tones(x):
	"""非整数周期：前三分之二拟合正弦，后三分之一验收。"""
	N = min(len(x), 1200)
	if N < 60:
		return None
	z = x[-N:]
	t = np.arange(N) - (N - 1.0)
	L = max(9, N // 8) | 1
	cs = np.r_[0.0, np.cumsum(np.pad(z, L // 2, mode='reflect'))]
	z = z - (cs[L:] - cs[:-L]) / L
	sd = z.std()
	if sd < 1e-9:
		return None
	z = np.clip(z, -5 * sd, 5 * sd)

	def design(om, tt):
		a = np.outer(tt, om)
		return np.cos(a), np.sin(a)

	def fit(zz, tt, kmax, score=None):
		M = len(zz)
		nf = 1 << int(math.ceil(math.log2(4 * M)))
		lo = int(nf * 8.0 / M) + 1
		win = np.hanning(M)
		om = np.zeros(0)
		res = zz
		tot = (zz * zz).sum() + 1e-30
		for k in range(kmax):
			S = np.abs(np.fft.rfft(res * win, nf))
			S[:lo] = 0
			om = np.r_[om, 2 * math.pi * int(np.argmax(S)) / nf]
			q = len(om)
			for it in range(2):
				C, D = design(om, tt)
				if it < 1:
					B = np.hstack([C, D])
					G = B.T @ B
					G[np.diag_indices(2 * q)] += 1e-3 * M
					ab = np.linalg.solve(G, B.T @ zz)
					e = zz - B @ ab
					J = (tt - tt.mean())[:, None] * (D * -ab[:q] + C * ab[q:])
					B2 = np.hstack([B, J])
					G = B2.T @ B2
					G[np.diag_indices(3 * q)] *= 1 + 1e-3
					G[np.diag_indices(3 * q)] += 1e-6 * M
					dl = np.linalg.solve(G, B2.T @ e)[2 * q:]
					om = om + np.clip(dl, -1.0 / M, 1.0 / M)
				else:
					B = np.hstack([C, D])
					G = B.T @ B
					G[np.diag_indices(2 * q)] += 1e-2 * M
					ab = np.linalg.solve(G, B.T @ zz)
					res = zz - B @ ab
			r2 = 1 - (res * res).sum() / tot
			if score is not None:
				score(om, ab)
				if r2 < (0.04, 0.1, 0.15, 0.2)[min(k, 3)] or (k > 1 and max(sc) < 0.03):
					break
				if k > 2 and max(sc[-3:]) < max(sc):
					break
		return om, ab

	c = 2 * N // 3
	zt, tb = z[c:], t[c:]
	den = (zt * zt).sum() + 1e-30
	sc = []

	def score(om, ab):
		C, D = design(om, tb)
		sc.append(1 - ((zt - np.hstack([C, D]) @ ab) ** 2).sum() / den)

	fit(z[:c], t[:c], 10, score)
	k = int(np.argmax(sc)) + 1
	if sc[k - 1] < 0.15:
		return None
	om, ab = fit(z, t, k)
	# 验收越勉强，振幅收得越多
	ab = ab * min(1.0, 0.5 + sc[k - 1])

	def wave(tt):
		C, D = design(om, tt)
		return np.hstack([C, D]) @ ab
	return wave


def wquant(u, w):
	o = np.argsort(u, kind='stable')
	c = np.cumsum(w[o])
	return np.interp(TAU, (c - 0.5 * w[o]) / c[-1], u[o])


def pinball(y, q):
	d = y - q
	return (np.maximum(d, 0) - (1 - TAU.reshape((9,) + (1,) * (d.ndim - 1))) * d).mean(0)


def alike(yc, d, H):
	"""未来每天的形状：多听像目标的那几天。"""
	K = min(len(yc) // d, 49)
	A = yc[len(yc) - K * d:].reshape(K, d)
	A = A - A.mean(1)[:, None]
	lags = [l for l in list(range(1, 15)) + [21, 28] if l < K]
	cost = np.empty((7, len(lags), d))
	same = ((K + np.arange(7)[:, None] - np.arange(K)) % 7 == 0) * 1.0
	for a, l in enumerate(lags):
		D = np.abs(A[l:] - A[:-l])
		g = same[:, l:]
		cost[:, a] = (g @ D + 2 * D.mean(0)) / (g.sum(1)[:, None] + 2)
	hw = max(1, d // 16)
	cs = np.cumsum(np.concatenate([cost[:, :, -hw - 1:], cost, cost[:, :, :hw]], axis=2), axis=2)
	cost = (cs[:, :, 2 * hw + 1:] - cs[:, :, :-2 * hw - 1]) / (2 * hw + 1)
	cost = cost + 0.05 * cost.mean() + 1e-9
	w = (cost / cost.min(axis=1, keepdims=True)) ** -4.0
	la = np.array(lags)
	out = np.zeros((7, d))
	for j in range(7):
		g = la >= j + 1
		V = A[K + j - la[g]]
		o = np.argsort(V, axis=0)
		V = np.take_along_axis(V, o, 0)
		q = np.take_along_axis(w[j][g], o, 0)
		q = np.cumsum(q, axis=0) / q.sum(0)
		q = np.diff(np.clip(q, 0.25, 0.75), axis=0, prepend=0.25)
		out[j] = (V * q).sum(0) * 2
	out -= out.mean(1)[:, None]
	return np.tile(out, (H // (7 * d) + 1, 1)).ravel()[:H]


def farlevel(z, wins, M, hh):
	"""由相邻两段的均值差推远处的水平。"""
	n = len(z)
	Ls = []
	l = 1
	while l <= n // 5:
		Ls.append(l)
		l *= 2
	Ls = np.array(Ls)
	cs = np.r_[0.0, np.cumsum(z)]
	G = np.array([np.mean((cs[2 * l:] - 2 * cs[l:-l] + cs[:-2 * l]) ** 2) for l in Ls]) / Ls ** 2.0
	if not G.max() > 1e-16:
		return np.full(len(hh), M[-1])
	ts = [2.0]
	while ts[-1] < n / 3:
		ts.append(ts[-1] * 3)
	rho = np.exp(-1.0 / np.array(ts + [10.0 * n]))

	def F(x):
		x = np.asarray(x, float)[..., None]
		f = x * (1 + rho) / (1 - rho) - 2 * rho * (1 - rho ** x) / (1 - rho) ** 2
		return np.concatenate([x, f], axis=-1)

	B = (4 * F(Ls) - F(2 * Ls)) / (Ls ** 2.0)[:, None]
	q = np.sqrt(n / Ls) / (G + 0.02 * G.max())
	# 慢成分的列很小，先归一再求非负系数
	nb = np.sqrt(((B * q[:, None]) ** 2).sum(0))
	co = nnls(B * q[:, None] / nb, G * q)[0] / nb
	a = np.asarray(wins, float)
	S = (F(a) @ co)
	V = (S[:, None] + S[None] - F(np.abs(a[:, None] - a[None])) @ co) / (2 * a[:, None] * a[None])
	tot = co.sum()
	big = 10 * tot
	V = V + big + np.eye(len(a)) * 1e-7 * tot
	kc = (rho ** hh[:, None])[:, None, :] * ((1 - rho ** a[:, None]) / (1 - rho) / a[:, None])[None]
	X = kc @ co[1:] + big
	return np.linalg.solve(V, X.T).T @ M


def smoothing(x, H, P):
	"""短历史：除季节，再平均约一百组指数平滑。"""
	n = len(x)
	S = np.zeros(P)
	mult = x.min() > 0
	v = np.log(x) if mult else x
	ph = np.arange(n) % P
	if P > 1 and n >= 2 * P:
		K = n // P
		o = n - K * P
		X = v[o:].reshape(K, P)
		cen = (np.arange(K) + 0.5) * P - 0.5
		mu = X.mean(1)
		sl = (mu[-1] - mu[0]) / (cen[-1] - cen[0])
		R = X - mu[:, None] - sl * (np.arange(P) - (P - 1) / 2)
		t = np.median(R, axis=0)
		e = ((R - t) ** 2).mean() / (K - 1)
		E = (t * t).mean()
		S = t * (max(0.0, 1 - 2 * e / E) if E > 1e-20 else 0.0)
		ph = (np.arange(n) - o) % P
	v = v - S[ph]
	if mult:
		v = np.exp(v)
	fs = S[(ph[-1] + np.arange(1, H + 1)) % P]
	al, be, fi = [a.ravel() for a in np.meshgrid([.1, .25, .45, .65, .85, 1.], [0., .05, .15, .35],
												 [.8, .9, .97, 1.], indexing='ij')]
	df = np.diff(v)
	b = np.where(be > 0, np.median(df[:8]), 0.0)
	# 不更新趋势且阻尼为 1：全程固定斜率
	b = np.where((be == 0) & (fi == 1), np.median(df), b)
	l = np.full(len(al), np.median(v[:3]) if n > 5 else v[0])
	Lv = np.empty((n, len(al)))
	Bv = np.empty((n, len(al)))
	for i in range(n):
		p = l + fi * b
		e = v[i] - p
		l = p + al * e
		b = fi * b + al * be * e
		Lv[i] = l
		Bv[i] = b
	cf = np.cumsum(fi[None] ** np.arange(1, H + 1)[:, None], axis=0)
	st = max(2, min(n // 4, 2 * P))
	hs = np.unique(np.round(np.geomspace(1, max(1, min(H, (n - st) // 2)), 8)).astype(int))
	loss = 0.0
	for h in hs:
		loss = loss + np.abs(v[st + h:, None] - Lv[st:n - h] - cf[h - 1] * Bv[st:n - h]).mean(0)
	w = (loss / (loss.min() + 1e-12) + 1e-3) ** -8.0
	f = (Lv[-1] + cf * Bv[-1]) @ w / w.sum()
	return np.maximum(f, 0) * np.exp(fs) if mult else f + fs


def core(y, H, m, freq):
	n = len(y)
	obs = ~np.isnan(y)
	v = y[obs]
	lo, hi = v.min(), v.max()
	pers = [p for p in cycles(m, freq) if n >= 2 * p]
	raw = fillna(y, pers[0] if pers else 0)
	pos = lo >= 0
	# 换尺度：不为负且高低差得多；历史短时平滑地退回直线
	sc = 0.0
	if pos:
		a, b = np.quantile(v, [0.05, 0.98])
		if b > 1.5 * a:
			sc = float(np.median(v[v > 0])) * (1 + (80.0 / n) ** 4)
			y1 = np.arcsinh(raw / sc)
	if not sc:
		y1 = raw
	c0 = float(np.median(y1))
	s0 = np.abs(y1 - c0)
	s0 = float(1.5 * np.median(s0) or s0.mean()) or 1.0
	y1 = (y1 - c0) / s0
	cl = [p for p in pers if n >= 4 * p and p < 3000 and not (p > 200 and len(pers) > 1 and p % pers[0])]
	yc = tame(y1, cl[-1]) if cl else y1
	extra = y1 - yc
	P1 = pers[0] if pers else 1
	d7 = len(pers) > 1 and pers[1] == 7 * P1 and P1 >= 6 and n >= 14 * P1
	HH = -(-H // P1) * P1 if d7 else H
	hh = np.arange(1, HH + 1)
	fut = n - 1 + hh

	# 周期样板，从短到长
	z = yc.copy()
	zl = yc.copy()
	seas = np.zeros(HH)
	longh = np.zeros(n)
	longf = np.zeros(HH)
	for i, p in enumerate(pers):
		T, full, loo = template(z, p)
		z = z - full
		zl = zl - loo
		f = T[(hh - 1) % p]
		seas += f
		if i:
			longh += full
			longf += f
	wave = tones(z)
	if wave is not None:
		a = wave(np.arange(n) - (n - 1.0))
		f = wave(hh.astype(float))
		z = z - a
		zl = zl - a
		seas += f
		longh += a
		longf += f
	zr = zl + extra

	# 还在不在漂；一步的跳动里有多少是噪声
	def gap(x, l):
		return float(np.abs(x[l:] - x[:-l]).mean())
	l = max(1, min(H, n // 5))
	k = max(1, l // 8)
	cs = np.r_[0.0, np.cumsum(z)]
	zs = (cs[k:] - cs[:-k]) / k
	hu = math.log2((gap(zs, 2 * l) + 1e-9) / (gap(zs, l) + 1e-9)) if len(zs) > 2 * l + 1 else 0.5
	ni = n / (2.0 * l)
	p0 = 0.25 + 0.25 / (1 + (n / 100.0) ** 2)
	hu = (ni * min(max(hu, 0), 0.6) + 3 * p0) / (ni + 3)
	drift = min(1.0, max(0.0, (hu - 0.12) / 0.3))
	l = min(12, max(2, n // 4))
	nu = min(1.0, max(0.0, (gap(z, 1) / (gap(z, l) + 1e-9) - 0.3) / 0.6)) if n > l + 2 else 0.3
	nu *= n / (n + 30.0)

	# 长窗口用收过的序列
	B = P1 if P1 >= 5 else 7
	zw = z
	if n >= 5 * B:
		K = n // B
		o = n - K * B
		bs = np.median(z[o:].reshape(K, B), axis=1)
		md = np.median(bs)
		wd = 1 + 3 * drift
		s = 1.4826 * np.median(np.abs(bs - md)) + 0.1 * np.abs(bs - md).mean()
		bs = np.clip(bs, md - 1.5 * wd * s, md + 1.5 * wd * s)
		bs = np.r_[np.full(o, bs[0]), np.repeat(bs, B)]
		r = z - bs
		s = 1.4826 * np.median(np.abs(r)) + 0.1 * np.abs(r).mean()
		zw = bs + np.clip(r, -wd * s, wd * s)
	csw = np.r_[0.0, np.cumsum(zw)]
	wins = [1]
	while wins[-1] * 3 < n:
		wins.append(wins[-1] * 3)
	wins = np.array(wins + [n])
	nk = len(wins) - 1
	longw = wins > max(B, 9)
	wk = wins[:-1].astype(float)

	def tails(t):
		st = np.maximum(t[:, None] + 1 - wins, 0)
		e = t[:, None] + 1
		return np.where(longw, csw[e] - csw[st], cs[e] - cs[st]) / (e - st)

	disc = np.ones(nk)
	disc[:3] = (1 - nu * np.array([1.0, 0.5, 0.2]))[:nk]
	rare = n / wk / (n / wk + 2)
	naive = [p for p in pers[:2] if n >= 4 * p]

	def feats(t, h):
		M = tails(t)
		D = M[:, :-1] - M[:, 1:]
		pr = (drift + (1 - drift) * rare * np.exp(-h[:, None] / (2.5 * wk))) * disc
		X = [D]
		for p in naive:
			j = t + h - p * (-(-h // p))
			X.append((z[np.maximum(j, 0)] - (cs[t + 1] - cs[np.maximum(t + 1 - p, 0)]) / p)[:, None])
		return np.hstack(X), M[:, -1] + (pr * D).sum(1), M

	# 范围跟着时刻走、跟着近期起伏走
	ph = np.ones(n)
	pf = np.ones(HH)
	for p in pers[:2]:
		K = min(n // p, 60)
		if K < 4:
			continue
		R = (zr / ph)[n - K * p:].reshape(K, p)
		R = R - np.median(R, axis=1)[:, None]
		q = np.abs(R - np.median(R, axis=0)).mean(0)
		if p >= 12:
			q = 0.25 * np.roll(q, 1) + 0.5 * q + 0.25 * np.roll(q, -1)
		if q.mean() < 1e-9:
			continue
		q = ((K * q / q.mean() + 4) / (K + 4)) ** (1 - 0.7 * drift)
		ph = ph * np.tile(q, n // p + 1)[-n:]
		pf = pf * q[(hh - 1) % p]
	a = np.abs(z - np.r_[z[:1], (cs[1:n] - cs[np.maximum(np.arange(1, n) - 3, 0)]) /
						 np.minimum(np.arange(1, n), 3)]) / ph
	wv = max(1, min(max(P1, 24), n // 4))
	ca = np.r_[0.0, np.cumsum(a)]
	va = a.mean() + 1e-9

	def vol(t, h):
		q = (ca[t + 1] - ca[np.maximum(t + 1 - wv, 0)]) / np.minimum(wv, t + 1) / va
		return np.clip(q, 0.15, 5) ** (0.6 * np.exp(-h / (4.0 * wv)))

	# 多起点回测：每段距离约 260 个目标，偏近期，对齐到真的观测
	t0 = max(1, min(n // 5, 2 * P1))
	ed = [1]
	while ed[-1] * 2 <= HH:
		ed.append(ed[-1] * 2)
	if len(ed) > 2 and HH + 1 - ed[-1] < ed[-1] // 2:
		ed.pop()
	ed.append(HH + 1)
	look = max(1500, 6 * HH, 10 * P1)
	seg = []
	for a, b in zip(ed[:-1], ed[1:]):
		b = min(b, n - t0)
		if b <= a:
			break
		N = min(260, (n - t0 - a) * (b - a))
		i = np.arange(N)
		h = a + ((i * 0.6180339887) % 1 * (b - a)).astype(int)
		sp = np.minimum(n - t0 - h, look)
		s = n - 1 - (sp * ((i + 0.5) / N) ** 1.2).astype(int)
		g = obs[s]
		if g.sum() < 4:
			break
		seg.append((s[g], h[g]))
	nq = len(naive)
	ctr, Gam, Qe, nind = [], [], [], []
	if seg:
		s = np.concatenate([q[0] for q in seg])
		h = np.concatenate([q[1] for q in seg])
		X, base, _ = feats(s - h, h)
		scl = ph[s] * vol(s - h, h)
		e0 = zl[s] - base
		err = np.empty(len(s))
		at = 0
		for q in seg:
			c = slice(at, at + len(q[0]))
			at = c.stop
			hb = q[1].mean()
			span = float(min(n - t0 - hb, look))
			A, e = X[c], e0[c]
			ind = span / np.maximum(np.r_[wk, np.full(nq, 4.0)], hb) + 0.3
			age = np.exp(-(n - 1 - s[c]) / (1.5 * look))
			sg = np.abs(e).mean() + 1e-9
			pen = np.diag((1.25 * sg) ** 2 / (ind * 0.3 ** 2) + 1e-10)
			r = e
			for _ in range(2):
				w = age / (np.abs(r) + 0.3 * sg)
				w /= w.sum()
				AW = A * w[:, None]
				g = np.linalg.solve(AW.T @ A + pen, AW.T @ e)
				r = e - A @ g
			err[c] = r + zr[s[c]] - zl[s[c]]
			qe = wquant(err[c] / scl[c], age)
			ni = span / hb + 0.3
			sh = ni / (ni + 4)
			dv = qe - qe[4]
			wid = (dv[7] - dv[1]) / 1.68 + 1e-9
			# 位置没挪够的部分算进宽度
			gr = math.sqrt(1 + min(3.0, ((1 - sh) * qe[4] / wid) ** 2)) * (1.02 + min(0.25, 1.0 / ni))
			dv = dv * gr
			if Qe:
				pv = Qe[-1] - Qe[-1][4]
				f = (pv[8] - pv[0]) / (dv[8] - dv[0] + 1e-9)
				if f > 1:
					dv = dv * min(f, 3.0)
			Qe.append(sh * qe[4] + dv)
			Gam.append(g)
			ctr.append(math.log(hb))
			nind.append(ni)
	else:
		sg = 1.25 * np.abs(np.diff(z)).mean() + 1e-3
		Qe = [sg * ZQ]
		Gam = [np.zeros(nk + nq)]
		ctr = [0.0]
	lh = np.log(hh)
	W = np.array([np.interp(lh, ctr, q) for q in np.eye(len(ctr))]).T
	G = W @ np.array(Gam)
	Q = (W @ np.array(Qe)).T
	# 历史里考不到的距离，按漂的程度继续放宽
	far = np.maximum(1.0, hh / math.exp(ctr[-1]) / 1.5) ** (0.5 * drift)
	Q = Q[4] + (Q - Q[4]) * far

	tn = np.full(HH, n - 1)
	X, base, M = feats(tn, hh)
	lev = base + (G[:, :nk] * X[:, :nk]).sum(1)
	ramp = min(1.0, max(0.0, (n - 200) / 200.0))
	if ramp > 0:
		k = ramp * hh / (hh + n / 4.0)
		lev = (1 - k) * lev + k * farlevel(zw, wins, M[0], hh.astype(float))
	med = lev + (G[:, nk:] * X[:, nk:]).sum(1) + seas
	if d7:
		q = med.reshape(-1, P1)
		q = (q - q.mean(1)[:, None]).ravel()
		k = 0.5 * min(1.0, (n / P1 - 7) / 21.0)
		med = med + k * (alike(yc, P1, HH) - q)
	Q = med + Q * pf * vol(tn, hh)

	# 同一时刻真的出现过什么
	if P1 >= 12:
		K = min(28, n // P1)
		V, add, p = y1 - longh, longf, P1
	else:
		K = min(28 * max(P1, 3), n)
		V, add, p = zr, seas, 1
	if seg and (K >= 5 if p > 1 else K >= 20):
		V = V[n - K * p:].reshape(K, p)
		kh = K // 2

		def emp(A):
			if p > 1:
				A = np.concatenate([np.roll(A, 1, 1), A, np.roll(A, -1, 1)])
			A = np.sort(A, axis=0)
			x = np.clip(TAU * len(A) - 0.5, 0, len(A) - 1)
			i = np.minimum(x.astype(int), len(A) - 2)
			return A[i] + (x - i)[:, None] * (A[i + 1] - A[i])
		q8 = emp(V[:-kh])
		tst = V[-kh:]
		l8 = pinball(tst, q8[:, None]).ravel()
		i0 = n - kh * p
		ws = []
		at = 0
		for i, q in enumerate(seg):
			c = slice(at, at + len(q[0]))
			at = c.stop
			g = q[0] >= i0
			if g.sum() < 12:
				ws.append(0.2)
				continue
			lm = pinball(err[c][g], Qe[i][:, None] * scl[c][g]).mean() * (1 + 0.5 / nind[i]) + 1e-9
			r = l8[q[0][g] - i0].mean() / lm
			ws.append(float(np.interp(r, [0.85, 1.0, 1.15], [0.8, 0.4, 0.0])))
		k = W @ np.array(ws)
		Q = (1 - k) * Q + k * (emp(V)[:, (hh - 1) % p] + add)

	Q = Q[:, :H] * s0 + c0
	if sc:
		Q = np.sinh(np.clip(Q, -30, 30)) * sc
	ramp = 0.4 * min(1.0, max(0.0, (250 - n) / 100.0))
	if ramp > 0 and n >= 5:
		Q = Q + ramp * (smoothing(raw, H, P1) - Q[4])
	rg = hi - lo
	Q = np.clip(Q, max(lo - 1.5 * rg, 0) if pos else lo - 1.5 * rg, hi + 1.5 * rg)
	return np.sort(Q, axis=0)


def predict(y, H, m, freq):
	H = int(H)
	m = int(m) if m and m == m else 1
	y = np.array(y, float).ravel()[-8192:]
	y[~np.isfinite(y)] = np.nan
	ix = np.flatnonzero(~np.isnan(y))
	if len(ix) == 0:
		return np.zeros((9, H))
	y = y[ix[0]:]
	v = y[~np.isnan(y)]
	big = float(np.abs(v).max())
	if big == 0 or v.min() == v.max():
		return np.full((9, H), v[-1])
	y = y / big
	v = v / big
	if len(v) >= 4 and v.max() - v.min() > 1e-12:
		with np.errstate(all='ignore'):
			try:
				Q = core(y, H, m, freq)
				if np.isfinite(Q).all():
					top = 1.7e308 / max(big, 1.0)
					return np.clip(Q, -top, top) * big
			except Exception:
				pass
	# 点太少：最后一个值，宽度随距离放大
	s = np.abs(np.diff(v)).mean() if len(v) > 1 else 0.0
	q = ZQ[:, None]
	Q = v[-1] + q * s * np.sqrt(np.minimum(np.arange(1, H + 1), 10.0))
	return (np.maximum(Q, 0) if v.min() >= 0 else Q) * big
