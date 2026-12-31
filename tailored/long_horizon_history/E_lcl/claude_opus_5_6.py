"""伦敦单户用电。
1. 时间戳其实是 UTC，人按当地钟过日子。底子自己接上的历史跨着拨钟，所以这里把全部历史（past 加 y）搬到起点那时的钟上，再整段交给底子，最后搬回来。
2. 第二次调底子只看每天的平均用量（可以看到一年以前），用来把水平校准一点。
3. 往最近的平均日形状、中位日形状各靠一点：前者照顾 MSE，后者照顾 MAE。人已经出门好几天的，2、3 都不做。"""
import datetime as dt
from zoneinfo import ZoneInfo
import numpy as np
import base

Z, U = ZoneInfo('Europe/London'), dt.timezone.utc
LONG = 8192                        # 底子最多看多长
LEV, AVG, MID = .2, .2, .1         # 每日水平、平均日形状、中位日形状各占多少
T_AVG, T_MID, DAYS = 14, 30, 150   # 两种日形状的记忆（天），最多往回看几天
_O = {}


def offsets(start, n, H):
    """从起点前 n 步到起点后 H 步，当地钟比 UTC 快几小时；同一个起点各条序列共用"""
    k = (start, n, H)
    if k not in _O:
        if len(_O) > 4: _O.clear()
        s = start.replace(tzinfo=U)
        _O[k] = np.array([(s+dt.timedelta(hours=i)).astimezone(Z).utcoffset().seconds//3600 for i in range(-n, H)])
    return _O[k]


def to_wall(y, d):
    """d：每一步比起点那时的钟快几小时。撞在一起的取平均，空出来的用隔天同一时刻补"""
    n = len(y); j = np.arange(n)+d; k = (j >= 0) & (j < n); s = np.zeros(n); c = np.zeros(n)
    np.add.at(s, j[k], y[k]); np.add.at(c, j[k], 1); x = s/np.maximum(c, 1)
    for i in np.flatnonzero(c == 0): x[i] = x[i+24] if i+24 < n else x[i-24]
    return x


def joined(y, start, name, past):
    """past 接上最近的 y"""
    i = round((start-past['first'][name]).total_seconds()/3600)-len(y); v = past['series'][name]
    if i <= 0: return y
    if i > len(v): raise ValueError('past 跟 y 接不上')
    return np.r_[np.asarray(v[:i], float), y]


def away(x):
    """最近四天都没人（一天里的高峰比平常小得多）"""
    s = np.sort(x[-720:].reshape(-1, 24), 1); p = s[:, -6:].mean(1)-np.median(s[:, :6]); N = len(p)
    return (p <= .25*np.median(np.sort(p)[-(2*N//3):]))[-4:].all()


def shapes(x, H, t):
    """最近的平均日形状（周末、平日各自往总平均收缩）和中位日形状，越近的日子越重；t：当地钟的起点"""
    N = min(len(x)//24, DAYS); z = x[-N*24:]; h = np.arange(-N*24, H)+t.hour; we = ((h//24+t.weekday()) % 7 > 4).astype(int); h = h % 24
    age = np.repeat(np.arange(N)[::-1], 24); a, b = np.exp(-age/T_AVG), np.exp(-age/T_MID); A = np.zeros((2, 24)); B = np.zeros((2, 24))
    for g in range(24):
        i = np.flatnonzero(h[:N*24] == g); m = (a[i]*z[i]).sum()/a[i].sum()
        for k in (0, 1):
            j = i[we[i] == k]; A[k, g] = ((a[j]*z[j]).sum()+3*m)/(a[j].sum()+3)
            j = j[np.argsort(z[j])]; c = np.cumsum(b[j]); B[k, g] = z[j[np.searchsorted(c, c[-1]/2)]]
    return A[we[N*24:], h[N*24:]], B[we[N*24:], h[N*24:]]


def _predict(y, H, m, freq, start, name, past):
    a = joined(y, start, name, past); x = a[-LONG:]; n = len(x); o = offsets(start, n, H); d = o-o[n]; move = d.any()
    if move: x = to_wall(x, d[:n])
    q = np.maximum(base.base(x if d[:n].any() else y, H, m, freq, start, name), 0)
    if n >= 720 and not away(x):
        try:
            v = a[-(len(a)//24*24):].reshape(-1, 24).mean(1); D = H//24
            if D:
                l = base.refined(v, D, 7, 'D').mean(0); w = q[:, :D*24].mean(0).reshape(D, 24).mean(1)
                r = np.clip(l/np.maximum(w, 1e-6), .3, 3)**LEV
                if np.isfinite(r).all(): q = q*np.r_[np.repeat(r, 24), np.full(H-D*24, r[-1])]
        except Exception: pass
        A, B = shapes(x, H, start+dt.timedelta(hours=int(o[n]))); q = (1-AVG-MID)*q+AVG*A+MID*B
    if move:
        j = np.arange(H)+d[n:]; q = q[:, np.maximum(np.where(j >= H, j-24, j), 0)]
    return np.sort(np.maximum(q, 0), 0)


def predict(y, H, m, freq, start, name, past=None):
    y = np.asarray(y, float)
    try:
        q = _predict(y, H, m, freq, start, name, past)
        if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception: pass
    return base.base(y, H, m, freq, start, name)
