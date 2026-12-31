"""日本餐馆每日客数：base 和一份"星期几"分量按历史长短加权。每次只调一次 base。"""
import numpy as np, datetime as dt, base
Q = np.arange(1, 10)/10
SEASON = {1: -.03, 2: -.02, 3: .05, 4: .02, 12: .10}     # 常识：一二月淡，三月送别、四月迎新和赏樱，十二月忘年会（对数）

def odd(d):   # 年末年初、黄金周、盂兰盆：不拿来学平常的一周
    t = (d.month, d.day); return t >= (12, 20) or t <= (1, 4) or (5, 1) <= t <= (5, 5) or (8, 11) <= t <= (8, 16)

def wq(x, w):   # 加权分位数
    i = np.argsort(x); x = x[i]; w = w[i]; return np.interp(Q, (np.cumsum(w)-.5*w)/w.sum(), x)

def week(y, H, start, name):
    """平方根尺度：水平（近的重）+ 星期几的偏离（看得长）；范围用自己的残差，同一星期几的加重。店休是 nan，直接跳过"""
    n = len(y); days = [(start+dt.timedelta(i)).date() for i in range(-n, H)]; card = (base.CARD.get(name) or {}).get('days', {})
    wd = np.array([6 if d in card and card[d][0][6] > .5 else d.weekday() for d in days])          # 假日当周日
    g = np.isfinite(y) & ~np.array([odd(d) for d in days[:n]])
    if g.sum() < 10: return None
    s = np.exp([SEASON.get(d.month, 0.) for d in days]); a = n-np.flatnonzero(g); x = np.sqrt(np.maximum(y[g], 0)/s[:n][g]); k = wd[:n][g]
    w, v, u = (np.exp(-a/t) for t in (300., 60., 20.)); r = np.ones(len(x)); e = np.zeros(7)
    for _ in range(8):                                                                             # 稳健：离群的日子（包场、错数）降权
        m = (w*r*(x-e[k])).sum()/(w*r).sum()
        for j in range(7): c = (k == j)*w*r; e[j] = (c*(x-m)).sum()/(c.sum()+.3)
        z = np.abs(x-m-e[k]); r = 1/np.maximum(1, z/(2.5*np.median(z)+1e-9))
    l = sum(b*(t*r*(x-e[k])).sum()/(t*r).sum() for b, t in ((.7, v), (.3, u))); z = x-m-e[k]; q = np.zeros((9, H))
    for j in range(7):
        h = wd[n:] == j
        if h.any(): q[:, h] = np.maximum(l+e[j]+wq(z, w*(1+4*(k == j))), 0)[:, None]**2
    return q*s[n:]

def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, float)
        with np.errstate(all='ignore'): q = week(y, H, start, name)
        if q is None: return b
        f = np.clip(.7-np.isfinite(y).sum()/1000, .4, .7); q = np.sort(b+f*(q-b), 0)             # 历史越短，base 越认不清一周的形状，越多听这份
        return q if q.shape == b.shape and np.isfinite(q).all() else b
    except Exception: return b
