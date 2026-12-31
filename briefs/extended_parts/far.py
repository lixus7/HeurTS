"""远处水平部件：从历史自己的起伏推出“偏离多久消掉”，不靠远处的回测。可以整段拷走，只用 NumPy。

用法：u = far_level(z, H)。z 是补好缺、扣掉周期样板的历史，先除以一个尺度，让标准差在 1 上下。
返回未来每一步的水平，形状 (H,)。它是两种独立推法的平均：
1. krig：量相邻等长两段的均值差多少，配出“相隔多远还有多像”，再用一组尾部均值直接算每一步该留多少。
2. ridge：把最近 1、4、16、64……步的偏离对将来某一段的平均做带惩罚的回归，惩罚把系数拉向 k/(h+k)。
怎么用：设 q 是主预测的九个分位数，s 是周期样板往后推的值。先算 d = (s+u) - q 的平均，
把 d 在一个短周期内滑动平均，只留水平、不动形状，再把九个分位数一起挪 d*h/(h+n/8)。n 是历史长度。
历史不到 200 点不用，到 400 点才用足。用 tones.py 扣掉了非整数周期的，s 要把它一起算上。
"""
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


def far_level(z, H):
    lo, hi = z.min(), z.max()
    return (krig(z, H).clip(lo, hi)+ridge(z, H).clip(lo, hi))/2
