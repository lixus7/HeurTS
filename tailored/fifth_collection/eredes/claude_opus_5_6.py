"""eredes 专用预测程序：base 打底，光伏自建晴空模型，修 10-25 错位，把节假日知识在恒等的序列之间共用。"""
import math, datetime as dt
import numpy as np
import base

LAT, LON = 39.5, -8.1
Q = np.arange(1, 10)/10


def _sun(start, idx):
    """太阳高度正弦、时角（弧度，正午为 0）、日落时角、赤纬；idx 是相对 start 的 15 分钟步，取步中点"""
    d0 = (start-dt.datetime(start.year, 1, 1)).total_seconds()/86400
    t = d0+(np.asarray(idx, float)+.5)/96; g = 2*np.pi*(t-1)/365.25; hr = (t % 1)*24
    dec = .006918-.399912*np.cos(g)+.070257*np.sin(g)-.006758*np.cos(2*g)+.000907*np.sin(2*g)-.002697*np.cos(3*g)+.00148*np.sin(3*g)
    eq = 229.18*(.000075+.001868*np.cos(g)-.032077*np.sin(g)-.014615*np.cos(2*g)-.040849*np.sin(2*g))/60
    h = np.deg2rad(15*(hr+LON/15+eq-12)); la = math.radians(LAT)
    s = np.sin(la)*np.sin(dec)+np.cos(la)*np.cos(dec)*np.cos(h)
    return s, h, np.arccos(np.clip(-np.tan(la)*np.tan(dec), -1, 1)), dec


def _noon(dec):
    """晴天正午、朝南 30 度板面的相对出力：入射角乘大气透过率"""
    e = np.sin(math.radians(LAT))*np.sin(dec)+np.cos(math.radians(LAT))*np.cos(dec)
    tl = math.radians(LAT-30); inc = np.sin(tl)*np.sin(dec)+np.cos(tl)*np.cos(dec)
    return inc*.75**(e**-.678)


def _wq(v, w, q):
    """带权分位数，v (n,), w (n,)"""
    o = np.argsort(v); v = v[o]; w = w[o]; c = (np.cumsum(w)-.5*w)/w.sum()
    return np.interp(q, c, v)


def pv(y, H, start, half=14., days=42, smooth=2):
    n = len(y); N = min(days, n//96); idx = np.arange(-N*96, H)
    s, h, hs, dec = _sun(start, idx); x = h/hs; up = np.abs(x) < 1.06; a = _noon(dec); z = y[-N*96:]/a[:N*96]
    # 每个历史日插到同一根“日出到日落”的轴上
    G = np.linspace(-1.06, 1.06, 54); P = []; W = []
    for d in range(N):
        j = np.arange(d*96, d*96+96); k = j[up[j] & np.isfinite(z[j])]
        if len(k) < 20: continue
        P.append(np.interp(G, x[k], z[k], left=0, right=0)); W.append(.5**((N-d)/half))
    P = np.array(P); W = np.array(W)
    if len(P) < 5: raise ValueError
    # 相邻位置并在一起取分位数，天数少也稳
    F = np.zeros((9, len(G)))
    for i in range(len(G)):
        F[:, i] = _wq(P[:, i], W, Q)
    if smooth:
        K = np.array([1, 2, 1.])/4
        E = np.pad(F, ((0, 0), (1, 1)), mode='edge'); F = np.stack([np.convolve(r, K, 'valid') for r in E])
    f = slice(N*96, N*96+H); o = np.zeros((9, H))
    for k in range(9): o[k] = np.where(up[f], np.interp(x[f], G, F[k])*a[f], 0)
    return np.maximum(o, 0)


REST = {dt.date(2026, 10, 5), dt.date(2026, 12, 1), dt.date(2026, 12, 8), dt.date(2026, 12, 25)}   # 全国假日，电价和开工都按周末算
MIX = {'consumption_mat': .6, 'injection_cogeracao': .5}


def usual(y, H, start, half=20., k=3):
    """按当地钟点、分工作日和休息日，取历史分布的九个分位数（近的日子权重大，前后 45 分钟并在一起）"""
    a = len(y)-int((start-dt.datetime(2026, 10, 25)).total_seconds()//900)
    if 4 < a <= len(y)-4: y = y.copy(); y[4:a+4] = y[:a].copy(); y[:4] = np.nan      # 夏令时的历史挪到冬令时的钟点
    n = len(y)//96; z = y[-n*96:].reshape(n, 96); D = (H+95)//96
    g = np.array([(lambda d: d.weekday() >= 5 or d in REST)((start+dt.timedelta(days=i)).date()) for i in range(-n, D)])
    P = np.concatenate([np.roll(z, i, 1) for i in range(-k, k+1)]); w = np.tile(.5**(np.arange(n, 0, -1)/half), 2*k+1); C = {}
    for v in set(g[n:].tolist()):
        o = np.tile(g[:n] == v, 2*k+1)
        if (g[:n] == v).sum() < 3: raise ValueError
        C[v] = np.stack([_wq(P[o, j][f], w[o][f], Q) for j in range(96) for f in [np.isfinite(P[o, j])]], 1)
    return np.concatenate([C[bool(v)] for v in g[n:]], 1)[:, :H]


def unshift(y, start):
    """换冬令时那天（10-25）这个来源把钟点标错：0 点那一小时空着，其余 23 小时都晚标了一小时。挪回去，最后一小时插值。"""
    n = len(y); a = n-int((start-dt.datetime(2026, 10, 25)).total_seconds()//900)
    if a < 4 or a+96 >= n or np.isfinite(y[a:a+4]).any() or not np.isfinite(y[a+4:a+97]).all(): return y
    y = y.copy(); y[a:a+92] = y[a+4:a+96].copy(); y[a+92:a+96] = np.interp(np.arange(1, 5), [0, 5], [y[a+91], y[a+96]])
    return y


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float); raw = y
    try: y = unshift(y, start)
    except Exception: y = raw
    try:
        if name == 'injection_fotovoltaica':
            q = pv(y, H, start)
        elif name == 'production_total':                   # 和 consumption_total 是同一串数，那张年历卡的节假日更实
            q = base.base(y, H, m, freq, start, 'consumption_total')
        elif name == 'production_dgm':                     # 总量减去配网注入：放假时少的那一块全落在它身上
            card = dict(base.CARD[name], days=base.CARD['consumption_total']['days'])
            with np.errstate(all='ignore'): q = np.asarray(base._A.forecast(base._R.predict, y, H, m, freq, start, base.INDEX_TZ, card, gmax=1.3), float)
        else:
            q = base.base(y, H, m, freq, start, name)
            if name in MIX and start.hour == start.minute == 0:     # 第一天多信 base（它看得见眼下开着还是停着）
                q = np.sort(q, 0); w = MIX[name]*np.where(np.arange(H) < 96, .4, 1.); q = q+w*(usual(y, H, start)-q)
        q = np.sort(q, 0)
        if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception:
        pass
    return base.base(raw, H, m, freq, start, name)
