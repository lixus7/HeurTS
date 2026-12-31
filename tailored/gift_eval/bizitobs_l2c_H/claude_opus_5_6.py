"""每周重来一遍的业务流程：周一爬升，周六排空，周日归零。
按“一周里的第几个小时”取过去各周（连同前后几小时）的分位数，再把起点当下的偏差按约十小时的记忆带进去，最后掺 base：开头七成，往后两成。"""
import numpy as np, base
Q = np.arange(1, 10)/10
WEEK, SUN = 168, 144                 # 一周的小时数；周日零点是这一周的第 144 小时（周一零点算 0）


def wq(v, w):
    """每一列的加权分位数，w=0 表示没有"""
    o = np.argsort(np.where(w > 0, v, np.inf), 0); v = np.take_along_axis(v, o, 0); w = np.take_along_axis(w, o, 0)
    c = np.cumsum(w, 0)-w/2; s = w.sum(0); n = (w > 0).sum(0); J = np.arange(v.shape[1]); r = []
    for p in Q:
        i = np.clip((np.where(w > 0, c, np.inf) < p*s).sum(0), 0, n-1); a = np.maximum(i-1, 0); d = c[i, J]-c[a, J]
        u = np.where(d > 0, (p*s-c[a, J])/np.where(d > 0, d, 1), 1.); r.append(v[a, J]+(v[i, J]-v[a, J])*np.clip(u, 0, 1))
    return np.array(r)


def weekly(y, H, start, k, rho):
    n = len(y); first = start.weekday()*24+start.hour; h = np.arange(WEEK); how = (first+h) % WEEK
    wk = np.arange(1, n//WEEK+2)[:, None]; V = []; W = []
    for j in range(-k, k+1):         # 前后 k 小时一起看，但不跨过周日零点和周一零点：那里是断崖
        ok = (how+j >= 0) & (how+j < WEEK) & ((how+j >= SUN) == (how >= SUN))
        i = n+h+j-WEEK*wk; g = (i >= 0) & (i < n) & ok; v = y[np.clip(i, 0, n-1)]; g &= np.isfinite(v)
        V.append(np.where(g, v, 0.)); W.append(g*(1-abs(j)/(k+1)))
    V = np.array(V); W = np.array(W); q = wq(V.reshape(-1, WEEK), W.reshape(-1, WEEK)); sd = np.maximum((q[7]-q[1])/2, 0)
    # 现在比往常这个钟点高多少（以散布为单位）；过去每一周在同一钟点也算一遍，差多少就按记忆挪多少
    def dev(i):
        if i < 0 or not np.isfinite(y[i]): return 0.
        f = (i-n) % WEEK; return float(np.clip((y[i]-q[4, f])/sd[f], -3, 3)) if sd[f] > .3 else 0.
    L = min(H, 48); c = np.arange(L); a = np.where(np.cumsum((first+c) % WEEK == SUN) > 0, 0., rho**(c+1.))
    past = np.array([dev(n-1-WEEK*w) for w in wk[:, 0]]); out = q[:, np.arange(H) % WEEK].copy()
    out[:, :L] = wq((V[:, :, :L]+a*sd[:L]*(dev(n-1)-past)[:, None]).reshape(-1, L), W[:, :, :L].reshape(-1, L))
    return np.maximum(out, 0)


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, float)
        if len(y) < 3*WEEK or np.isfinite(y[-3*WEEK:]).mean() < .8: return b
        with np.errstate(all='ignore'):
            q = weekly(y, H, start, 6 if name.endswith('dim2') else 10, .95 if name.endswith('dim0') else .9)
            w = .2+.5*np.exp(-np.arange(H)/8)          # 头几个小时 base 看当下的走势更细，多听它；往后只留两成
            q = np.sort((1-w)*q+w*b, 0)
        return q if q.shape == (9, H) and np.isfinite(q).all() else b
    except Exception:
        return b
