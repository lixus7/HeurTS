"""ett1 日数据。
1 油温：日值是一天 96 个刻钟读数之和，底子的年历却按摄氏度（一天的平均）写季节，等于把升温降温缩小到 1/96。
  这里把季节按正确单位从历史里减掉，预测完再加回来。
2 有功负荷：底子年历的季节起伏只有正负 3%，县城负荷冬夏高、春秋低，差得多；按最近的水平补上季节的走向。
3 无功负荷：直接交底子。"""
import datetime as dt
import numpy as np
import base

PER_DAY = 96                                                          # 一天的刻钟数：日总和 = 96 * 日平均
OIL = [6, 7.5, 10, 13.5, 16.5, 19, 21, 20.5, 17.5, 14, 10.5, 7]       # 油温月平均（摄氏度，常识；只用相对起伏）
LOAD = [1.1, 1., .95, .88, .88, 1., 1.2, 1.2, 1., .88, .93, 1.06]     # 有功负荷各月相对全年平均（常识）


def season(months, start, back, H):
    """过去 back 天到以后 H 天的季节曲线（三个谐波）"""
    w = 2*np.pi/365.25
    X = lambda t: np.stack([np.ones(len(t))]+[f(k*w*t) for k in (1, 2, 3) for f in (np.cos, np.sin)], -1)
    b = np.linalg.lstsq(X((np.arange(12)+.5)*365.25/12), np.array(months, float), rcond=None)[0]
    return X((start-dt.datetime(start.year, 1, 1)).total_seconds()/86400+np.arange(-back, H))@b


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float)
    try:
        q = None
        if name == 'oil temperature':
            n = len(y); c = PER_DAY*season(OIL, start, n, H); c = c-c[n]
            q = base.base(y-c[:n], H, m, freq, start, name)+c[n:]
        elif name.endswith('useful load'):
            c = season(LOAD, start, 7, H)
            q = base.base(y, H, m, freq, start, name)+np.nanmean(np.abs(y[-60:]))*(c[7:]-c[:7].mean())
        if q is not None:
            q = np.sort(np.asarray(q, float), 0)
            if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
