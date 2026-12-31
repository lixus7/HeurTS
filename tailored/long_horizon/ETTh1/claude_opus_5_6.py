"""ETTh1：先调 base，再按每条序列的脾气把点预测往“近期日形状 / 常态水平”挪；分位数线整体平移，宽窄不动。"""
import numpy as np, datetime as dt
import base

# 手写的常态水平（从整段历史看出来的大概数，不是拟合的）
LOW_USEFUL = 2.6      # 低压有功平时每天 2 到 3，夏天和尖峰过后都回到这里
LOW_USELESS = 1.0     # 低压无功平时约 1.0，偶尔整段掉到 -0.6 左右，停几天到一个月再跳回来
DOWN = 0.2            # 日中位数低于它就算“掉下去了”
REACTIVE = {'high useless load': (1.5, .3), 'middle useless load': (0.5, .15)}     # 常态，最多收几成


def ramp(days, a, tau):
    return a*(1-np.exp(-days/tau))


def season(name, start, a, b):
    """base 年历里的年周期曲线（油温），第 a 到 b 步"""
    x = np.arange(a, b); doy = (start-dt.datetime(start.year, 1, 1)).total_seconds()/86400+x/24
    return base._A._season(base.CARD[name]['months'], doy)


def point(p, y, H, start, name):
    n = len(y)//24*24
    if n < 240: return p
    y = y[-n:]; D = y.reshape(-1, 24); h = np.arange(H) % 24; t = (np.arange(H)+1)/24
    if name == 'low useful load':                       # 日形状取中位数和（削掉尖峰的）平均各一半，几天内回到常态
        R = D[-21:]; s = .5*np.median(R, 0)+.5*np.clip(R, 0, 5).mean(0)
        s = s[h]+ramp(t, .8, 5)*(LOW_USEFUL-s.mean())
        w = .45+.35*np.clip(abs(p.mean()-LOW_USEFUL)-.5, 0, 1)      # base 停在反常的水平上时，少信它
        return (1-w)*p+w*s
    if name == 'low useless load':                      # 两个状态分开算
        m = np.median(D, 1); up = m > DOWN
        s = np.median(D[up], 0) if up.sum() > 4 else np.full(24, LOW_USELESS)
        s = (s+.3*(LOW_USELESS-s.mean()))[h]
        if up[-1]: return .5*p+.5*s
        g = ramp(t, 1, 25)                              # 现在掉着：先停在下面，再慢慢按概率回到常态
        return (1-g)*(.5*p+.5*np.median(D[~up], 0)[h])+g*s
    if name in REACTIVE:                                # 无功：水平漂，越远越往常态收一点
        c, a = REACTIVE[name]
        return p+ramp(t, a, 10)*(c-p.mean())
    if name == 'oil temperature':                       # 去掉年周期后的近 30 天平均，再加回年周期
        s = (y-season(name, start, -n, 0)).reshape(-1, 24)[-30:].mean(0)
        return .8*p+.2*(s[h]+season(name, start, 0, H))
    return p                                            # 高压、中压有功：试过的改法冷季都变差，直接用 base


def predict(y, H, m, freq, start, name):
    q = np.sort(base.base(y, H, m, freq, start, name), 0)
    try:
        y = np.asarray(y, float); p = q.mean(0); r = q+(point(p, y, H, start, name)-p)
        if r.shape == q.shape and np.isfinite(r).all(): return r
    except Exception:
        pass
    return q
