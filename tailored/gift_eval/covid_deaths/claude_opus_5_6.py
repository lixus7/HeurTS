"""累计死亡数 = 眼前的水平 + 每天新增之和。新增的速度从最近一两周现算，加速/减速的势头逐渐收住；分位数按“将来新增总数”的倍数张开，不低于眼前的水平。"""
import numpy as np, base
from scipy.special import ndtri
Z = ndtri(np.arange(1, 10)/10)[:, None]
CAP = 2.             # 一天的新增最多算到前后两周平均的几倍（补报、改口径）
W7 = .4              # 速度：近 7 天占的份量，其余看近 14 天
UP, DN = .35, .75    # 加速只信三成半，减速信七成半
TU, TD = 15., 20.    # 势头几天后收住
LIM = .06            # 每天最多涨跌 6%
K = .3               # 中位数比平均略低（零星死亡，偏态）
S0, S1, C = .06, .3, 10.   # 倍数的宽窄：起步、30 天时、人数少时另加

def daily(y):
    """每天新增；补报、改口径的一天压到同期其他日子（去掉最大的一天）平均的几倍。"""
    d = np.maximum(np.diff(y), 0); x = d.copy(); n = len(d)
    for i in range(max(0, n-42), n):
        a = max(0, i-14); w = np.sort(np.delete(d[a:i+15], i-a))[:-1]
        x[i] = min(d[i], CAP*w.mean()+3+CAP)
    return x

def own(y, H):
    d = daily(y); h = np.arange(1, H+1.); n = d[-28:].sum()
    g = np.log((d[-14:].sum()+2)/(d[-28:-14].sum()+2))/14
    s, t = (UP, TU) if g > 0 else (DN, TD); g = np.clip(g*s, -LIM, LIM)
    r = (W7*d[-7:].mean()+(1-W7)*d[-14:].mean())*n/(n+1)      # 人数很少时往零收
    mu = r*np.cumsum(np.exp(g*(5+t*(1-np.exp(-h/t)))))
    med = np.maximum(mu-K*np.minimum(1, mu), 0)
    sd = np.minimum(np.sqrt(S0**2+S1**2*h/30+C/(n+2)+.5/(mu+1)), 1.6)
    return y[-1]+np.maximum((med+.25)*np.exp(Z*sd)-.25, 0)

def predict(y, H, m, freq, start, name):
    q0 = base.base(y, H, m, freq, start, name)
    try:
        x = np.asarray(y, float); g = np.flatnonzero(np.isfinite(x)); x = np.interp(np.arange(len(x)), g, x[g])
        if len(x) < 45 or x[-1] <= 0: return q0
        if x[-1] == x[-29]: q = np.maximum(q0, x[-1])         # 四周没动：听 base，只是不许往下掉
        else:
            q = own(x, H); j = np.maximum(np.diff(x), 0)[-14:].sum()
            if j > 30 and daily(x)[-14:].sum() < j/2: q = (q+np.maximum(q0, x[-1]))/2   # 刚有一次大跳（改口径）：旧速度未必还作数，和 base 各信一半
        q = np.maximum.accumulate(np.sort(q, 0), 1)             # 累计值只升不降
        return q if q.shape == q0.shape and np.isfinite(q).all() else q0
    except Exception: return q0
