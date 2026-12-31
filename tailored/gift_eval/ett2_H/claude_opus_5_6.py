"""ett2/H：base 当油温没有季节（它的年历按摄氏度写，数据的单位却大好几倍），这里从历史现算年波补上；六条负荷直接用 base。"""
import datetime as dt
import numpy as np
import base

PEAK = 203.      # 气温最高大约在一年的第几天（七月下旬）
LAG = 4.         # base 的水平大致代表起点以前几天（天）
REV = .4         # 油温水平最多向这个季节的常年水平回归多少
TAU = 8.         # 冷暖异常消退的时间（天）
YEAR = 365.25


def _wave(start, a, b):
    """起点后第 a..b-1 小时的年波，最高为 1"""
    d0 = (start-dt.datetime(2016, 1, 1)).total_seconds()/86400
    return np.cos(2*np.pi*(d0+np.arange(a, b)/24-PEAK)/YEAR)


def _oil(y, q, H, start):
    n = len(y); g = np.isfinite(y); x = _wave(start, -n, 0); z = _wave(start, 0, H)
    if g.sum() < 150*24: return q
    lev, amp = np.linalg.lstsq(np.c_[np.ones(g.sum()), x[g]], y[g], rcond=None)[0]     # 水平和振幅从历史现算
    if not 0 < amp < 3*np.nanstd(y): return q
    k = int(LAG*24); q = q+amp*(z-_wave(start, -k, -k+1))
    day = np.array([q[4][i//24*24:i//24*24+24].mean() for i in range(H)])
    return q+REV*(1-np.exp(-np.arange(H)/24/TAU))*(lev+amp*z-day)


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    if name != 'oil temperature': return b
    try:
        q = np.sort(_oil(np.asarray(y, float), b, H, start), 0)
        if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception:
        pass
    return b
