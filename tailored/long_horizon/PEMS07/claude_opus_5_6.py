"""PEMS07：洛杉矶高速流量。base 只看得到 2.5 天，不知道今天、明天是星期几；这里把星期规律补上。"""
import numpy as np
import base

# 从历史里看出来的规律：相对周二至周四同一钟点的倍数（各站中位数，手工取整）
HRS = (2.7, 4, 5.5, 7.5, 9.5, 11, 17, 21.5)               # 节点的钟点，中间在对数里连线
SAT = (1.47, .92, .48, .62, 1., 1.1, .97, 1.12)           # 周六：清早少一半，上午十点以后和平日一样
SUN = (1.38, .7, .28, .38, .78, 1., .9, 1.04)             # 周日：清早只有三成
NIGHT = (1.62, 1.84)                                      # 周五、周六的午夜
FRI = 1.14                                                # 周五 21.5 点
EVE = .04                                                 # 周一到周四，晚上一天比一天多 4%
CARRY, DECAY = .8, 24                                     # 刚才一小时的偏差往后带八成，约两小时（24 格）消掉大半
# 以上 30 个数。平日和周末互推时，高峰不看本站形状，只用白天水平（周末没有通勤高峰，流量是平的）


def _week():
    """一周 2016 格的对数倍数"""
    h = np.arange(2016)/12+1/24; k = h % 24
    x = [100, 113, 117.5, 120]+[120+a for a in HRS]+[144]+[144+a for a in HRS]+[168, 172]
    v = np.log([1, 1, FRI, NIGHT[0], *SAT, NIGHT[1], *SUN, 1, 1])
    w = np.interp(h, x, v); w[h < 4] = np.interp(h[h < 4]+168, x, v)
    late = np.interp(k, (0, 4, 17, 21, 24), (1, 0, 0, 1, 1.5))
    d = (h-4)//24                                         # 凌晨算前一天的晚上
    return w+np.where((d >= 0) & (d < 4), EVE*(d-2)*late, 0)


WEEK = _week()


def _peak(h, we):
    """高峰的程度 0..1。推平日只管早高峰；推周末早晚都管"""
    am = np.interp(h, (5.5, 6.5, 8.5, 9.5), (0, 1, 1, 0)); pm = np.interp(h, (14, 15, 18, 19), (0, 1, 1, 0))
    return np.where(we, np.maximum(am, pm), am)


def own(y, H, start):
    """去掉星期规律，取同一钟点前几天的平均（同类日子、近的日子权重大），再乘回星期规律。y 的最后一维是时间"""
    y = np.maximum(np.asarray(y, float), 0); n = y.shape[-1]; K = 12
    s = start.weekday()*288+(start.hour*60+start.minute)//5; i = (s+np.arange(-n, H)) % 2016
    w = WEEK[i]; h = (i % 288+.5)/12; d = i//288; we = d >= 5; day = (h > 9.5) & (h < 15)
    p = np.cumsum(np.concatenate([y[..., :1]*0]+[y[..., :1]]*6+[y]+[y[..., -1:]]*6, -1), -1)
    ys = np.maximum(p[..., 13:]-p[..., :-13], 0)/13; c = .01*ys.mean(-1, keepdims=True)+1e-9
    z = np.log(ys+c)-w[:n]; lv = np.median(z[..., day[:n]], -1, keepdims=True)       # 平滑、去星期；白天水平
    num = np.zeros(y.shape[:-1]+(H+K,)); den = np.zeros(num.shape); t = np.arange(n-K, n+H)
    for k in range(1, 7):
        j = t-288*k; g = np.flatnonzero((j >= 0) & (j < n)); a = j[g]; b = t[g]; x = we[a] != we[b]
        u = .8**k*np.where(x, .1, np.where(we[b] & (d[a] != d[b]), .6, 1.))
        u = u*np.where((z[..., a]-lv < -1.5) & (h[a] > 6.5) & (h[a] < 21), .05, 1)    # 白天几乎没车：停摆，不当真
        r = np.where(x, 1-_peak(h[b], we[b]), 1.)
        num[..., g] += u*(lv+r*(z[..., a]-lv)); den[..., g] += u
    p = num/den; e = (z[..., -K:]-p[..., :K]).mean(-1, keepdims=True)                 # 刚才一小时的偏差
    p = p[..., K:]+CARRY*np.clip(e, -.7, .7)*np.exp(-np.arange(H)/DECAY)
    return np.maximum(np.exp(p+w[n:])-c, 0)


def predict(y, H, m, freq, start, name):
    try:
        v = np.asarray(y, float)
        if len(v) >= 576 and (v > 0).mean() > .5:         # 长期停摆的站交给 base
            p = own(v, H, start); q = p*(1+.12*np.array([-1.28, -.84, -.52, -.25, 0, .25, .52, .84, 1.28])[:, None])
            if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception: pass
    return base.base(y, H, m, freq, start, name)
