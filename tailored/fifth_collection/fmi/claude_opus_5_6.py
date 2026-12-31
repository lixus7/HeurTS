"""芬兰气象站每小时平均风速。底子是 base.base，再掺一份“回到本站常态”的模型：
风速开方后近似正态；眼下的偏离按快慢两种速度消退（天气过境约半天，环流约两三天），两天以后基本只剩本站自己的分布。
近处多听 base，远处多听这份模型。水平、宽窄都从当时的历史里现算。"""
import numpy as np
import base

Z = np.array([-1.2816, -.8416, -.5244, -.2533, 0., .2533, .5244, .8416, 1.2816])
FAST, SLOW, PART, KEEP = 14., 60., .6, .95      # 两种消退的小时数、快的占几成、去掉阵性噪声后剩多少
NEAR, FAR = .5, .75                             # 模型的份额：前 12 小时、48 小时以后，中间直线过渡
HALF = 40*24.                                   # 历史的权重每 40 天减半


def revert(y, H, half=HALF):
    g = np.flatnonzero(np.isfinite(y)); z = np.sqrt(np.maximum(y[g], 0)); age = len(y)-1-g
    w = .5**(age/half); w /= w.sum(); mu = (w*z).sum(); sd = max(np.sqrt((w*(z-mu)**2).sum()), .2)
    h = np.arange(1, H+1)+age[-1]               # 最后几个点缺测，就从最后一个读数算起
    r = KEEP*(PART*np.exp(-h/FAST)+(1-PART)*np.exp(-h/SLOW))
    return np.maximum(mu+r*(z[-1]-mu)+sd*np.sqrt(1-r*r)*Z[:, None], 0)**2


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float); q = base.base(y, H, m, freq, start, name)
    try:
        v = y[np.isfinite(y)]
        if len(v) < 7*24 or np.ptp(v[-12:]) == 0: return q      # 历史太短，或风杯冻住、读数不动：听 base
        w = NEAR+(FAR-NEAR)*np.clip((np.arange(H)-12)/36, 0, 1)
        p = np.sort(q+w*(revert(y, H)-q), 0)
        if p.shape == (9, H) and np.isfinite(p).all(): return p
    except Exception: pass
    return q
