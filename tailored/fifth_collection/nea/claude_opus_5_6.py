"""新加坡气温（nea）：base 掺一份“同一时刻的历史分位数”（先按月均年历折算到预测那一周），再把下侧略微放宽。出错就退回 base。"""
import datetime as dt
import numpy as np
import base

Q = np.arange(1, 10)/10
W = .3        # 同时刻分位数占的份额
HL = 20.      # 历史每老 20 天，权重减半
LOW = 1.15    # 中位数以下的宽度乘这么多：下雨降温又急又深，还常常全岛一起来
DAYT, NIGHT = 1.4, .65   # 入冬时白天最高温比夜里最低温降得多（东北季风，云多雨多），平均起来约为 1


def slot_quantiles(y, H, m, start, name):
    n = len(y); sec = 86400//m; idx = np.arange(-n, H)
    hour = ((start.hour*3600+start.minute*60+idx*sec)/3600+8) % 24                # 新加坡当地时间
    card = base.CARD.get(name); sea = np.zeros(n+H)
    if card is not None:
        doy = (start-dt.datetime(start.year, 1, 1)).total_seconds()/86400+idx*sec/86400
        sea = base._A._season(card['months'], doy)
    f = NIGHT+(DAYT-NIGHT)*np.clip(np.cos((hour-14)*np.pi/12)*.5+.5, 0, 1)
    age = -idx[:n]*sec/86400; w0 = .5**(age/HL); out = np.empty((9, H)); hw = max(1, m//24)
    ph = idx[:n] % m; day0 = sea[n:n+m].mean()
    for s in range(m):
        d = np.abs(ph-s); d = np.minimum(d, m-d); j = np.flatnonzero((d <= hw) & np.isfinite(y))
        v = y[j]+(day0-sea[j])*f[n+s] if s < H else y[j]                            # 折算到第一天的季节水平
        o = np.argsort(v); v = v[o]; w = w0[j][o]; c = (np.cumsum(w)-.5*w)/w.sum()
        out[:, s::m] = np.interp(Q, c, v)[:, None]
    return out+(sea[n:]-day0)*f[n:]


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        x = np.asarray(y, float)
        if m != 96 or H < m or np.isfinite(x).sum() < 7*m: return b
        with np.errstate(all='ignore'):
            q = (1-W)*b+W*slot_quantiles(x, H, m, start, name)
            q = np.sort(q, 0); q[:4] = q[4]+(q[:4]-q[4])*LOW
        return q if q.shape == (9, H) and np.isfinite(q).all() else b
    except Exception:
        return b
