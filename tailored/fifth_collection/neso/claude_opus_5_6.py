"""英国各地区电力碳强度（NESO）。base 和“常态分布”模型按分位数各掺一部分：
短期看现在处在常态里的什么位置，两三天后回到这条序列自己的常态；日照、钟点、周末、圣诞按常识修正。所有水平都从传入的历史现算。"""
import datetime as dt, numpy as np
from zoneinfo import ZoneInfo
from scipy.special import ndtr, ndtri
from scipy.ndimage import gaussian_filter1d
import base as B

S = 48; ZQ = ndtri(np.arange(1, 10)/10); LON = ZoneInfo('Europe/London'); UTC = ZoneInfo('UTC')
W = .45        # 常态模型的份额
TAU = 30.      # 天气记忆，小时
WIN = 2        # 每个时段连同前后各几格一起算分布
LAG = 14       # base 跟的大约是最近两周的日照
HALF = .5      # 日照差只补一半：base 的年历里已经含了一部分季节变化
WEEKEND = .9   # 周末用电少，先减的是燃气
XMAS = {23: .95, 24: .9, 25: .8, 26: .82, 27: .87}
GAS = 394.     # 全靠燃气时的碳强度，各地区的顶

def sun(n0, n1, start):
    """每半小时的晴空日照（北纬 52 度），start 是第 0 格，UTC"""
    t = (start-dt.datetime(start.year, 1, 1)).total_seconds()/86400+(np.arange(n0, n1)+.5)/S; g = 2*np.pi*(t-1)/365.25
    dec = .006918-.399912*np.cos(g)+.070257*np.sin(g)-.006758*np.cos(2*g)+.000907*np.sin(2*g)
    eq = 229.18*(.000075+.001868*np.cos(g)-.032077*np.sin(g)-.014615*np.cos(2*g)-.040849*np.sin(2*g))/60
    a = np.deg2rad(15*((t % 1)*24-.1+eq-12)); la = np.deg2rad(52)
    return np.maximum(np.sin(la)*np.sin(dec)+np.cos(la)*np.cos(dec)*np.cos(a), 0)**1.15

def beta(Y, Z):
    """中午比早晚的连线低多少，折成每单位日照；不许为负"""
    if np.median(Y) <= 1: return 0.
    k = np.arange(12, 37); w = (k-13)/22
    f = lambda A: (A[:, 12:15].mean(1)[:, None]*(1-w)+A[:, 34:37].mean(1)[:, None]*w-A[:, k]).mean(0)
    d, e = f(Y), f(Z); return max(0., -(d@e)/(e@e))

def dayf(d):
    x = WEEKEND if d.weekday() >= 5 else 1.
    return min(x, XMAS.get(d.day, 1.)) if d.month == 12 else x

def bst(d): return int(dt.datetime(d.year, d.month, d.day, 12, tzinfo=UTC).astimezone(LON).utcoffset().total_seconds()//1800)

def normal(c, H, start):
    """常态模型：返回 (9,H) 分位数、base 该补的日照差、顶"""
    N = len(c)//S; n = N*S; Y = c[-n:].reshape(N, S); nd = -(-H//S); s = sun(-n, nd*S, start); SH = s[:n].reshape(N, S); SF = s[n:].reshape(nd, S)
    b = beta(Y, SH); top = max(GAS, Y.max()); D = [start.date()+dt.timedelta(days=i) for i in range(-N, nd)]; fac = np.array([dayf(d) for d in D]); off = [bst(d) for d in D]
    X = np.stack([np.roll(Y[i]+b*SH[i], off[i]) for i in range(N)])                      # 去掉日照，按当地钟点对齐
    q = np.zeros((9, nd*S)); rho = np.exp(-(np.arange(1, nd*S+1)/2+1.5)/TAU); z0 = None; t = np.arange(S)
    for d in range(nd):
        x = np.clip(np.roll(X, -off[N+d], 1)-b*SF[d], 0, top)*fac[N+d]/fac[:N, None]     # 历史每一天，换成这一天的日照、钟点、周几
        P = np.sort(np.concatenate([np.roll(x, -j, 1) for j in range(-WIN, WIN+1)]), 0); M = len(P)
        if z0 is None: v = x[-1, -6:]; R = P[:, -6:]; z0 = ndtri(((R < v).sum(0)+.5*(R == v).sum(0)+.5)/(M+1)).mean()   # 最近三小时在常态里的位置
        r = rho[d*S:d*S+S]; p = np.clip(ndtr(r*z0+np.sqrt(1-r*r)*ZQ[:, None])*M-.5, 0, M-1); i = np.minimum(p.astype(int), M-2); f = p-i
        q[:, d*S:d*S+S] = np.minimum(P[i, t]*(1-f)+P[i+1, t]*f, top)
    return gaussian_filter1d(q, 1., axis=1)[:, :H], (b*(SH[-LAG:].mean(0)-SF)).ravel()[:H], top

def predict(y, H, m, freq, start, name):
    b = B.base(y, H, m, freq, start, name)
    try:
        c = np.asarray(y, float); g = np.isfinite(c)
        if m != S or start.hour or start.minute or len(c) < 7*S or g.mean() < .7: return b
        if not g.all(): i = np.arange(len(c)); c = np.interp(i, i[g], c[g])
        q, sh, top = normal(c, H, start); a = np.where(b > 0, np.maximum(b+HALF*sh, 0), b)
        r = np.sort(np.clip((1-W)*a+W*q, 0, top), 0)
        return r if r.shape == (9, H) and np.isfinite(r).all() else b
    except Exception: return b
