"""美国每周出生数（每周从周三到下周二，标签是周三）。
对数出生数 = 水平（随机游走加几周的起伏）+ 一年一轮的曲线（形状慢慢变）+ 节日 + 圣诞元旦前后逐日的效应 + 噪声。
每一项给一个高斯先验，每次用起点以前的历史现算条件分布。出错时退回 base。"""
import datetime as dt
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.stats import norm
import base

DAY = dt.timedelta(1)
# 先验的大小（对数，.01 = 1%）和快慢，都是手写的整数
NOISE, WALK, WAVE, WAVE_WEEKS = .006, .004, .005, 8.   # 每周噪声；水平每周走多远；几周的起伏有多大、多长
YEAR, YEAR_DAYS, YEAR_KEEP = .03, 22., 60.             # 年曲线：高低多少，多少天算平滑，多少年变样
HOL, HOL_KEEP = .02, 100.                              # 一个节日让一周少多少，多少年变样
XMAS, XMAS_DAYS = .04, 2.                              # 12 月 11 日到 1 月 11 日逐日的效应，除以 7 之后落到那一周
KEEP = 940                                             # 最多看多少周


def nth(y, month, wd, k):
    """某月第 k 个星期 wd"""
    d = dt.date(y, month, 1); return d+DAY*((wd-d.weekday()) % 7+7*(k-1))


def holidays(y):
    """阵亡将士日、独立日、劳动节、感恩节、圣诞、元旦。周末的节日前后一天补休，落在同一个周三到周二里，所以不另算"""
    e = dt.date(y, 5, 31)
    return [e-DAY*e.weekday() if y > 1970 else dt.date(y, 5, 30), dt.date(y, 7, 4), nth(y, 9, 0, 1), nth(y, 11, 3, 4), dt.date(y, 12, 25), dt.date(y, 1, 1)]


def prior(first, N):
    """从 first 起 N 周的先验协方差"""
    i = np.arange(N); a = np.abs(i[:, None]-i); d0 = first.toordinal(); lag = np.arange(N); yr = lag/52.1775; w = 2*np.pi/365.2425
    k = YEAR**2*np.exp(-2*(np.sin(w*7*lag/2)/(w*YEAR_DAYS))**2-yr/YEAR_KEEP)+WAVE**2*np.exp(-lag/WAVE_WEEKS)
    k[0] += NOISE**2
    Z = np.zeros((N, 6)); C = np.zeros((N, 32))
    for y in range(first.year-1, first.year+N//52+3):
        for j, d in enumerate(holidays(y)):
            r = (d.toordinal()-d0)//7
            if 0 <= r < N: Z[r, j] = 1
        s = dt.date(y, 12, 11).toordinal()-d0
        for j in range(32):
            r = (s+j)//7
            if 0 <= r < N: C[r, j] += 1/7
    j = np.arange(32); G = np.exp(-.5*((j[:, None]-j)/XMAS_DAYS)**2)
    return k[a]+WALK**2*(np.minimum(i[:, None], i)+400.)+(HOL**2*(Z@Z.T)+XMAS**2*(C@G@C.T))*np.exp(-yr/HOL_KEEP)[a]


def model(y, H, start):
    y = np.asarray(y, float)[-KEEP:]; n = len(y); g = np.flatnonzero(np.isfinite(y) & (y > 0)); x = np.log(y[g]); mu = x.mean(); h = np.arange(n, n+H)
    K = prior(start.date()-DAY*7*n, n+H); X = K[np.ix_(g, h)]
    A = cho_solve(cho_factor(K[np.ix_(g, g)], check_finite=False), np.c_[x-mu, X], check_finite=False)
    m = mu+X.T@A[:, 0]; s = np.sqrt(np.diag(K)[n:]-(X*A[:, 1:]).sum(0))
    return np.exp(m+norm.ppf(np.arange(1, 10)/10)[:, None]*s), np.exp(np.median(x[-52:]))


def predict(y, H, m, freq, start, name):
    try:
        if np.isfinite(y).sum() < 156: raise ValueError
        q, lev = model(y, H, start)
        if q.shape == (9, H) and np.isfinite(q).all() and q.min() > .7*lev and q.max() < 1.4*lev: return np.sort(q, 0)
    except Exception: pass
    return base.base(y, H, m, freq, start, name)
