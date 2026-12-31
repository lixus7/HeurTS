"""新加坡 NEA 站点的 15 分钟气温分位数。"""
import datetime

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtri

import base


DAY = 96
LEVELS = np.arange(1, 10) / 10


def _profile(x):
    """在每个时刻按天做加权统计，再沿日周期平滑半小时。"""
    days = len(x)
    weights = np.exp2(np.arange(1 - days, 1) / 18)
    quant = np.empty((9, DAY))
    avg = np.empty(DAY)
    for j, column in enumerate(x.T):
        good = np.isfinite(column)
        order = np.argsort(column[good])
        vals = column[good][order]
        w = weights[good][order]
        w /= w.sum()
        avg[j] = w @ vals
        quant[:, j] = np.interp(LEVELS, np.cumsum(w) - .5 * w, vals)
    return gaussian_filter1d(np.vstack((avg, quant)), 2, axis=1, mode='wrap')


def _prior(hour, amplitude):
    """用平滑日周期描述午后对流和降温，分位距单位为摄氏度。"""
    def pulse(peak):
        distance = (hour - peak + 12) % 24 - 12
        return np.exp(-.5 * (distance / 4)**2)

    # 午后低温侧受阵雨影响更大，傍晚还会留有余凉。
    cold = 1.3 + 2.5 * pulse(16)
    warm = 1.1 + .6 * pulse(16)
    scale = np.clip(.5 + .1 * amplitude, .7, 1.1)
    z = ndtri(LEVELS)[:, None] / ndtri(.9)
    spread = np.where(z < 0, -abs(z)**1.1 * cold, z * warm)
    return pulse(17), scale * spread, scale


def _adjust(y, H, start, name, b):
    days = min(42, len(y) // DAY)
    if days < 7:
        return b
    x = np.asarray(y[-days * DAY:], float).reshape(days, DAY)
    if np.min(np.isfinite(x).sum(axis=0)) < 4:
        return b
    # 复用基线的月度年历，在相同季节水平上比较各天。
    local = start + datetime.timedelta(hours=8)
    doy = (local - datetime.datetime(local.year, 1, 1)).total_seconds() / 86400
    season = base._A._season(base.CARD[name]['months'],
                             doy + np.arange(-days, H // DAY) + .5)
    hist = x - season[:days, None]
    profile = _profile(hist)
    avg, quant = profile[0], profile[1:]
    hour = (24 * doy + (np.arange(DAY) + .5) / 4) % 24
    amplitude = np.ptp(quant[4])
    storm, prior, scale = _prior(hour, amplitude)
    empirical = quant - quant[4]

    # 短期晴热样本容易低估午后的降温风险。用多个时刻的 20% 分位距
    # 衡量这种不足，历史里已经常见降温时不再下调。
    dry = np.average(empirical[1] - prior[1], weights=storm**2)
    normal = .6 * avg + .4 * quant[4]
    center = .5 * (normal + season[days:, None] + b[4].reshape(-1, DAY))
    # 日较差小的海岛、海岸站减弱这项修正。
    land = np.clip((amplitude - 2.) / 3, 0., 1.)
    center -= .2 * land * max(dry, 0.) * storm

    # 清晨实况随时间淡出。前一日持续异常时，另留少量较慢的影响。
    residual = hist[-1] - normal
    t = np.arange(1, H + 1).reshape(-1, DAY)
    if np.isfinite(residual[-40:]).sum() >= 20:
        day = np.nanmean(residual)
        extreme = np.sign(day) * max(0., abs(day) - .7 * scale)
        slow = .2 * np.nanmean(residual[-40:]) + .3 * extreme
        center += slow * np.exp(-t / 80)
    if np.isfinite(residual[-1]):
        gap = center[0, 0] - normal[0] - season[days - 1]
        center += (residual[-1] - gap) * np.exp(-t / 17)

    # 分开估计低温侧与高温侧。起报时已知最近温度，不确定性从小到大。
    width = .25 * (b - b[4]) + np.tile(.25 * empirical + .5 * prior, H // DAY)
    if np.isfinite(residual[-1]):
        width *= np.sqrt(1 - np.exp(-t.ravel() / 7))
    return center.ravel() + width


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        if m == DAY and H % DAY == 0:
            q = _adjust(y, H, start, name, b)
            if q.shape == (9, H) and np.isfinite(q).all():
                return np.sort(q, axis=0)
    except Exception:
        pass
    return b
