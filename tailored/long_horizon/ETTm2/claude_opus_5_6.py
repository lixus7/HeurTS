"""ETTm2：在 base 外面加两条规律。
1. 逢 31 号，七条序列整天冻结在 30 号 23:45 的值上，1 号 0:00 恢复（历史里 9 次全中，是采集或填补造成的）。
2. 负荷的低谷和高峰几天内就回到常态，base 太信最近的水平；往近 7 天逐时刻中位数收（春节放假另算）。"""
import math, numpy as np, datetime as dt
import base
D = 96                                       # 一天的点数
PULL = {'high useful load': (.4, 96), 'high useless load': (.4, 96), 'middle useful load': (.4, 96),
        'middle useless load': (.4, 96), 'oil temperature': (.3, 96), 'low useful load': (.2, 192)}   # 收多少、几步爬上去
CNY = (dt.datetime(2017, 1, 28), dt.datetime(2018, 2, 16))        # 春节初一；工厂放假，负荷约为平时八成，前后各有一段九成
OIL = (15., 208)                             # 油温一年的振幅（度）和最热的一天（年内第几天）


def _is31(start, n0, n1):
    return np.array([(start+dt.timedelta(minutes=15*i)).day == 31 for i in range(n0, n1)], bool)


def _holiday(start, n0, n1):
    g = np.ones(n1-n0)
    for c in CNY:
        x = (start-c).total_seconds()/86400+np.arange(n0, n1)/D
        g[(x >= -6) & (x < 11)] = .9; g[(x >= -2) & (x < 5)] = .8
    return g


def _fill(y, bad):
    # 冻结的点换成前后各一天同一时刻的平均（只有一边就用一边）
    z = y.copy(); n = len(y)
    for i in np.flatnonzero(bad):
        v = [y[j] for j in (i-D, i+D) if 0 <= j < n and not bad[j]]
        if v: z[i] = np.mean(v)
    return z


def _pull(q, z, start, name):
    k = min(7, len(z)//D)                              # 用最近几整天
    if name not in PULL or k < 4: return q
    w, r = PULL[name]; H = q.shape[1]; main = name[:3] != 'low' and name[:3] != 'oil'
    d = (z[-k*D:]/(_holiday(start, -k*D, 0) if main else 1)).reshape(k, D)
    M = np.median(d, 0); M = M-M.mean()+np.median(d.mean(1))      # 日形取中位数，水平取七天日均的中位数
    t = np.tile(M, H//D+1)[:H]
    if main: t = t*_holiday(start, 0, H)
    if name == 'oil temperature':                                 # 七天的中点到要预测的那一步，季节走了多少
        x = start.timetuple().tm_yday+start.hour/24; c = lambda u: np.cos(2*math.pi*(u-OIL[1])/365.25)
        t = t+OIL[0]*(c(x+np.arange(H)/D)-c(x-k/2))
    return q+w*(1-np.exp(-np.arange(1, H+1)/r))*(t-q.mean(0))


def _run(y, H, m, freq, start, name):
    bad = _is31(start, -len(y), 0)
    if bad.any() and np.abs(np.diff(y)[bad[1:]]).max(initial=0) > 1e-9: bad[:] = False   # 这个 31 号没有冻结，照常用
    z = _fill(y, bad) if bad.any() else y
    q = base.base(z, H, m, freq, start, name)
    if bad[-1]: q = (q+base.base(y, H, m, freq, start, name))/2    # 刚冻结完，不知道这一天走到哪了：补的和原样的各信一半
    q = _pull(q, z, start, name)
    f = _is31(start, 0, H)
    if f.any() and (bad[-1] or not _is31(start, -1, 0)[0]):
        a = int(np.argmax(f)); b = a+int(f[a:].sum())
        q[:, a:b] = y[-1] if a == 0 else q[:, a-1:a]
    return q


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float)
    try:
        q = np.sort(np.asarray(_run(y, H, m, freq, start, name), float), 0)
        if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception: pass
    return base.base(y, H, m, freq, start, name)
