"""RMI 站压，10 分钟采样，所有时间常数以小时计。"""
import numpy as np
from scipy.special import ndtri

import base


_Z = ndtri(np.arange(1, 10) / 10.0)[:, None]
_DAY = 144


def _tide(x, H):
    """估计半日和全日气压潮。相位以预测起点为零，延续同一个 UTC 时钟。"""
    phase = np.arange(-len(x), H) * (2 * np.pi / _DAY)
    basis = np.column_stack((np.cos(2 * phase), np.sin(2 * phase),
                             np.cos(phase), np.sin(phase)))
    # 前后各隔 6 小时的二阶差分消去线性趋势，两组谐波分别放大 4 和 2 倍。
    d = 2 * x[36:-36] - x[72:] - x[:-72]
    A = basis[36:len(x) - 36] * [4, 4, 2, 2]
    beta = np.zeros(4)
    for _ in range(5):
        # 降低锋面过境等剧烈弯折对周期估计的影响。
        weights = 1 / np.maximum(1, np.abs(d - A @ beta))
        beta = np.linalg.lstsq(A * weights[:, None], d * weights, rcond=None)[0]
    return basis @ np.clip(beta, -0.7, 0.7)


def _adjust(y, H, baseline):
    tide = _tide(y, H)
    x = y - tide[:-H]
    h = np.arange(1, H + 1) / 6.0
    mu = x.mean()
    # 用水平和相隔一天的差共同估计波动。日相关约 0.6 时差分方差约为 0.8 倍。
    daily_change = x[_DAY:] - x[:-_DAY]
    scale = np.sqrt(0.5 * (x.var() + np.mean(daily_change**2) / 0.8))
    scale = np.clip(scale, 8.0, 14.0)

    # 用半小时小窗的均值估计三小时变压，减轻末点量化噪声。
    slope = (x[-3:].mean() - x[-21:-18].mean()) / 3
    level = 0.5 * (x[-1] + x[-3:].mean() + slope / 6)
    anomaly = level - mu
    speed = np.sqrt(np.mean((x[-72:] - x[-90:-18])**2)) / 3
    activity = speed / (scale / 18)
    low = np.clip(-anomaly / scale - 1, 0, 1.5) * min(activity / 2, 1)
    high = max(1 - activity, 0) * np.clip(anomaly / scale, 0, 1)

    # 二阶阻尼系统。气压倾向先衰减，水平后回归。活动的深低压比平稳高压消散快。
    fast = 7 / (1 + 0.6 * low)
    slow = 44 * (1 + high) / (1 + low)
    u, v = np.exp(-h / slow), np.exp(-h / fast)
    c = (slow * u - fast * v) / (slow - fast)
    r = slow * fast * (u - v) / (slow - fast)
    center = mu + c * anomaly + r * slope + tide[-H:]

    # 第二天逐渐交还给基线。限制它继续沿起点方向偏离均值的幅度，
    # 允许已经反向的预报保留一定幅度。起点接近常态时两侧对称。
    strength = np.clip(4 * anomaly / scale, -1, 1)
    upper = np.maximum(center, mu + 0.6 * scale * (1 - max(strength, 0)))
    lower = np.minimum(center, mu - 0.6 * scale * (1 + min(strength, 0)))
    bounded = np.clip(baseline[4], lower, upper)
    median = center + np.clip((h - 24) / 24, 0, 1) * (bounded - center)

    # 约四天才有一次独立天气过程。样本少时，降低对本站历史均值的信任。
    uncertainty = 4 / (4 + len(x) / _DAY)
    median += uncertainty * (1 - np.exp(-h / 24)) * (baseline[4] - median)

    # 条件方差扣除已知水平和斜率解释的部分，加入均值、斜率及测量的不确定性。
    variance = np.maximum(0, 1 - c**2 - r**2 / (slow * fast))
    variance += uncertainty * (1 - c)**2
    sigma = np.sqrt(scale**2 * variance + (0.16 * r)**2 + 0.1**2)
    sigma *= 1 + np.clip(0.4 * (activity - 1), -0.3, 0.6) * np.exp(-h / 24)
    return median + _Z * sigma


def predict(y, H, m, freq, start, name):
    baseline = base.base(y, H, m, freq, start, name)
    try:
        x = np.asarray(y, dtype=float)
        ok = np.isfinite(x)
        if ok.sum() < 5 * _DAY or not ok[-1] or ok[-21:].sum() < 18:
            return baseline
        if not ok.all():
            x = np.interp(np.arange(len(x)), np.flatnonzero(ok), x[ok])
        if np.ptp(x[-_DAY:]) == 0:
            return baseline
        q = _adjust(x, H, baseline)
        if q.shape == (9, H) and np.isfinite(q).all():
            return q
    except Exception:
        pass
    return baseline
