"""M4 年度序列。base 太保守：趋势只走了实际的一半左右。这里用最近 2、4、8、16 年的平均步子外推，跟 base 掺着用；
波动大的序列（一年动两成）趋势不可信，全听 base。范围一半多按这条序列自己每年动多少来定。"""
import numpy as np, base
from scipy.stats import t
Z = t.ppf(np.arange(1, 10)/10, 4); Z = Z/Z[-1]                    # 厚尾的分位数形状，0.9 处算 1
WIN = (2, 4, 8, 16)                                             # 看最近几年
FAST = 1.1                                                       # 步子略放大：补回被削掉的大步
KEEP = .3                                                        # 至少留三成 base
CALM, WILD = .05, .2                                             # 一年平均动 5% 以下放心外推，20% 以上全听 base


def steps(x):
    """逐年的步子；比平常大两倍半以上的削平，免得一次跳变被当成趋势"""
    d = np.diff(x); e = abs(d[-12:]); a = max(2.5*np.median(e), e.mean())   # 阶梯形的多数年份不动，中位数是零，拿平均兜底
    return np.clip(d, -a, a)


def slope(d):
    return FAST*np.mean([d[-k:].mean() for k in WIN])


def better(q, y, H):
    c = y[np.isfinite(y)]
    if len(c) < 5 or np.ptp(c[-12:]) == 0 or not np.isfinite(y[-1]): return q
    h = np.arange(1, H+1); d = steps(c); last = c[-1]
    vol = np.mean(abs(np.diff(c)[-12:]))/(np.mean(abs(c[-12:]))+1e-12)
    line = last+h*slope(d)                                       # 每年加这么多
    if c.min() > 0:                                              # 每年涨百分之几，两种各半
        line = .5*line+.5*last*np.exp(np.clip(h*slope(steps(np.log(c))), -1, .7))
    b = max(KEEP, min((vol-CALM)/(WILD-CALM), 1))
    mid = b*q[4]+(1-b)*line
    own = Z[:, None]*1.1*np.mean(abs(d[-12:]))*h**.8             # 自己的步子有多大，范围就多宽
    r = mid+.6*own+.4*(q-q[4])*(1.2+.1*(h-1))
    if c.min() >= 0: r = np.maximum(r, 0)
    return np.sort(r, 0)


def predict(y, H, m, freq, start, name):
    q = np.sort(base.base(y, H, m, freq, start, name), 0)
    try:
        with np.errstate(all='ignore'): r = better(q, np.asarray(y, float), H)
        return r if r.shape == q.shape and np.isfinite(r).all() else q
    except Exception:
        return q
