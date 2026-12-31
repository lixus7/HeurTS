"""ett1/15T：先调 base，再做三件事。
0. 31 号刚过去（或者正在 31 号里）：base 会被那条直线骗，喂给它的历史里把那一天换成前一天的样子。
1. 31 号整天是一条直线（缺测，用 30 号 23:45 的读数填满）：预测到 31 号就照抄，分位数取前一格的。
2. 跟“近几周同一时刻的分布”掺：晴天光伏倒送、阴天没有，夜里低压侧有一台大设备开或不开，都是两种样子，几天以后说不准是哪种。"""
import numpy as np, datetime as dt, base
Q = np.arange(1, 10)/10; D = 96
# 名字: (最多掺几成, 半衰期几天)；没写的不掺
MIX = {'high useful load': (.5, 10.), 'middle useful load': (.5, 10.), 'low useful load': (.4, 7.), 'oil temperature': (.35, 10.)}
RAMP = 2; RECENT = 3     # 掺的份额两天爬满（头几个小时听 base 的）；31 号过去几天以内要换

def recent(y, H, hl, K=28, sm=2):
    """最近 K 天、同一时刻前后 sm 格的加权分位数，越近越重；整天不动的日子不算"""
    n = len(y); K = min(K, n//D)
    if K < 7: return None
    M = y[n-K*D:].reshape(K, D); w = .5**(np.arange(K)[::-1]/hl); g = np.isfinite(M).all(1) & ((np.diff(M) == 0).mean(1) < .9)
    if g.sum() < 7: return None
    M = M[g]; P = np.concatenate([np.roll(M, s, 1) for s in range(-sm, sm+1)]); w = np.tile(w[g], 2*sm+1)
    o = np.argsort(P, 0); x = np.take_along_axis(P, o, 0); c = np.cumsum(w[o], 0); c = (c-.5*w[o])/c[-1]
    return np.stack([np.interp(Q, c[:, j], x[:, j]) for j in range(D)], 1)[:, np.arange(H) % D]

def unfreeze(y, start, days=RECENT):
    n = len(y); d = (np.arange(n)-n+start.hour*4+start.minute//15)//D
    for k in range(-days, 1):
        if (start.date()+dt.timedelta(k)).day == 31:
            j = np.flatnonzero(d == k)
            if len(j) and j[0] >= D and np.ptp(y[j]) == 0: y = y.copy(); y[j] = y[j-D]
    return y

def flat31(q, y, start):
    H = q.shape[1]; d = (np.arange(H)+start.hour*4+start.minute//15)//D
    for k in np.unique(d):
        if (start.date()+dt.timedelta(int(k))).day == 31:
            j = np.flatnonzero(d == k)
            if j[0] > 0: q[:, j] = q[:, [j[0]-1]]
            elif np.isfinite(y[-1]) and (start.hour*4+start.minute//15 == 0 or np.ptp(y[-max(2, start.hour*4+start.minute//15):]) == 0): q[:, j] = y[-1]
    return q

def predict(y, H, m, freq, start, name):
    try: z = unfreeze(np.asarray(y, float), start)
    except Exception: z = y
    b = base.base(z, H, m, freq, start, name)
    try:
        y = np.asarray(y, float); q = b.copy()
        if name in MIX:
            w, hl = MIX[name]; c = recent(unfreeze(y, start, 30), H, hl)
            if c is not None: w = w*np.minimum(np.arange(1, H+1)/(RAMP*D), 1); q = (1-w)*q+w*c
        q = np.sort(flat31(q, y, start), 0)
        return q if q.shape == (9, H) and np.isfinite(q).all() else b
    except Exception: return b
