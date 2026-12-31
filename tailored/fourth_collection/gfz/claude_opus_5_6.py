"""地磁指数：太阳约 27 天转一圈，冕洞带来的扰动会按这个周期回来。base 只看得见一周的节拍，这里用一个小高斯过程补上，再跟 base 掺。"""
import numpy as np
from scipy.stats import norm
import base as B

Q = np.arange(1, 10)/10
Z = norm.ppf(Q)
# Cp 是由当天 8 个 ap 之和查表得来的（官方定义），C9 又由 Cp 归并；这里换成日均 Ap 的上界
CP_AP = np.array([22, 34, 44, 55, 66, 78, 90, 104, 120, 139, 164, 190, 228, 273, 320, 379, 453, 561, 729, 1119, 1399, 1699, 1999, 2399, 3199, 3200])/8.
C9_CP = np.array([.5, 2.5, 4.5, 6.5, 8.5, 10.5, 13., 16.5, 19., 20.])/10      # 每档 C9 居中的 Cp
P = dict(ar=.33, rho=.47, wid=1.1, tau=100., w=.85, sc=.95)
# 回归有多强、一圈几天，不写死：几种可能各算一遍，按各自解释手上历史的本事（似然）乘先验加权。先验来自常识：Kp 隔 27 天相关约 0.3 到 0.45，周期 26.7 到 27.3 天
GRID = [(r, d, a*b) for r, a in ((.10, .15), (.25, .25), (.40, .35), (.52, .25)) for d, b in ((26.7, .3), (27., .45), (27.3, .25))]

def cp2ap(c): return np.interp(c, np.arange(26)/10, np.r_[1.6, (CP_AP[1:]+CP_AP[:-1])/2])
def ap2cp(a): return np.interp(a, np.r_[1.6, (CP_AP[1:]+CP_AP[:-1])/2], np.arange(26)/10)

def maps(name):
    """读数 -> 近似正态的量，和换回来的函数"""
    if name in ('Kp', 'Hp30', 'Hp60'): return (lambda y: np.sqrt(np.maximum(y, 0))), (lambda x: np.maximum(x, 0)**2)
    f = lambda a: np.log(np.maximum(a, 0)+1); g = lambda x: np.maximum(np.exp(x)-1, 0)
    if name == 'Cp': return (lambda y: f(cp2ap(y))), (lambda x: ap2cp(g(x)))
    if name == 'C9': return (lambda y: f(cp2ap(np.interp(y, np.arange(10), C9_CP)))), (lambda x: np.interp(ap2cp(g(x)), C9_CP, np.arange(10)))
    return f, g

def kern(k, p):
    """相隔 k 天的相关：几天内的余势 + 每隔 27 天的回头（离得越多圈越淡）+ 当天独有的"""
    k = np.abs(k); d = (k+p['per']/2) % p['per']-p['per']/2
    short = p['rho']**k
    r = np.exp(-d**2/(2*p['wid']**2)-k/p['tau'])
    return p['ar']*short+p['rec']*r+(1-p['ar']-p['rec'])*(k == 0)

def gp(y, H, name, p, post=False):
    f, g = maps(name); x = f(np.asarray(y, float)); t = np.flatnonzero(np.isfinite(x)); t = t[t >= len(x)-400]; v = x[t]; n = len(t)
    h = len(x)+np.arange(H); one = np.ones(n); R = []; W = []
    for rec, per, pr in p.get('grid', GRID):
        a = {**p, 'rec': rec, 'per': per}
        K = kern(t[:, None]-t[None], a)+1e-6*np.eye(n); c = kern(h[:, None]-t[None], a)
        L = np.linalg.inv(K); den = one@L@one; mu = one@L@v/den; s2 = (v-mu)@L@(v-mu)/n
        W.append(np.log(pr)-.5*(n*np.log(s2)+np.linalg.slogdet(K)[1]+np.log(den)))
        var = 1-np.sum((c@L)*c, 1)+(1-c@L@one)**2/den
        R.append(mu+c@(L@(v-mu))+p['sc']*np.sqrt(s2*np.maximum(var, .05))*Z[:, None])
    W = np.exp(np.array(W)-max(W)); W /= W.sum()
    return W if post else g(np.tensordot(W, np.array(R), 1))

def predict(y, H, m, freq, start, name, p=P):
    b = B.base(y, H, m, freq, start, name)
    try:
        q = gp(y, H, name, p); r = np.sort((1-p['w'])*b+p['w']*q, 0)
        return r if r.shape == (9, H) and np.isfinite(r).all() else b
    except Exception: return b
