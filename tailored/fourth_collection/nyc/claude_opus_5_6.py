"""纽约 311 各社区区每日请求数。base + 稳健的“星期形状 x 近期水平”，上尾放宽，大节日的跌幅加护栏。"""
import datetime as dt
import numpy as np
import base

HL, NW, SH, MIX, UP = 28, 8, .9, .3, 1.2        # 半衰期（天）、用几周、星期形状收缩、混合比例、上尾倍数
HOL = {(2026, 11, 26): (.60, .88), (2026, 12, 25): (.58, .88)}      # 感恩节、圣诞节：相对平常同一星期几的合理范围


def level_week(z, H, m=7, freq='D'):
    """去掉节假日以后的历史 -> 星期形状（去头去尾平均）加近期水平，分位数取自它自己的残差"""
    y = np.log(np.maximum(np.asarray(z, float), 1)); k = min(len(y)//7, NW)*7; Z = y[-k:].reshape(-1, 7)
    D = np.sort(Z-np.nanmedian(Z, 1, keepdims=True), 0); p = np.nanmean(D[1:-1], 0)*SH; p = p-p.mean()
    e = (Z-p).ravel(); g = np.isfinite(e); w = .5**(np.arange(k)[::-1]/HL)*g; e = np.where(g, e, 0)
    c = np.median(e[-28:][g[-28:]]); s = 1.5*np.median(np.abs(e[g]-c))+.02
    l = (w*np.clip(e, c-2*s, c+2*s)).sum()/w.sum()          # 一天的暴增（停暖、暴雨）不许带偏水平
    r = e-l; o = np.argsort(r); cw = (np.cumsum(w[o])-w[o]/2)/w.sum()
    return np.exp(l+1.06*np.interp(np.arange(1, 10)/10, cw, r[o])[:, None]+np.resize(p, H)[None])


def guard(q, y, H, start):
    for h in range(H):
        d = start.date()+dt.timedelta(days=h); f = HOL.get((d.year, d.month, d.day))
        if f:
            x = y[len(y)+h-7*np.arange(1, 7)]; x = np.median(x[np.isfinite(x)]); a = np.clip(q[4, h], f[0]*x, f[1]*x)
            if q[4, h] > 0 and np.isfinite(a): q[:, h] *= a/q[4, h]
    return q


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float); b = base.base(y, H, m, freq, start, name)
    try:
        s = np.sort(np.asarray(base._A.forecast(level_week, y.copy(), H, m, freq, start, base.INDEX_TZ, base.CARD.get(name)), float), 0)
        q = (1-MIX)*b+MIX*s; q[5:] = q[4]+(q[5:]-q[4])*UP
        q = np.sort(np.maximum(guard(q, y, H, start), 0), 0)
        return q if q.shape == (9, H) and np.isfinite(q).all() else b
    except Exception:
        return b
