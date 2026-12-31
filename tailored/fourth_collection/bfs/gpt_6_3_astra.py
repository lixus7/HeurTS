"""BfS 日均环境伽马剂量率。内部单位为 nSv/h，即一个读数刻度。"""

import numpy as np
import base


# 以历史七日差的平均绝对值为单位，近似滚动预测残差的分位间距。
# 孤立的高读数使上尾较长。
_OFFSETS = np.array([-3.4, -2.2, -1.35, -0.65, 0., 0.75, 1.6, 2.7, 4.5]) / 3


def _adjust(y, H, baseline):
    x = np.rint(np.asarray(y, dtype=float) * 1000)
    if len(x) < 28 or np.isfinite(x[-10:]).sum() < 7:
        return baseline
    valid = np.flatnonzero(np.isfinite(x))
    gap = len(x) - 1 - valid[-1]
    if gap > 2:
        return baseline
    x = x[:valid[-1] + 1]
    weekly = np.abs(x[7:] - x[:-7])
    weekly = weekly[np.isfinite(weekly)]
    if len(weekly) < 14 or np.ptp(x[np.isfinite(x)][-14:]) == 0:
        return baseline

    # 短样本中略微收缩波动尺度，限制极端事件对以后各周的影响。
    scale = np.clip(0.8 * weekly.mean() + 0.2 * 3., 1.6, 4.5)
    low = np.nanquantile(x[-10:], 0.2)
    floor = (np.nanmin(x[-7:]) + low) / 2
    normal = (0.6 * (floor + 0.7 * scale)
              + 0.2 * np.nanmedian(x[-7:]) + 0.2 * np.nanmedian(x[-28:]))

    # 骤升比缓升更像短时沉降。跨缺测的变化不算单日跳升。
    rise = np.diff(x[-8:])
    strength = np.fmax(rise, x[-7:] - low - 5.)
    recent = np.clip((strength - 3.) / 4., 0., 1.)
    age = np.arange(6, -1, -1) + gap
    event = np.nanmax(recent * 0.85 ** np.maximum(age - 1, 0))
    spike = np.clip((strength[-1] - 3.) / 3., 0., 1.)
    background = (1 - event) * normal + event * (floor + 0.35 * scale)

    # 平缓变化在前一两天保留较多，尖峰不沿用到下一周。
    decay = np.exp(-0.5 * (np.arange(H) + gap))
    transient = 0.7 * (x[-1] - background) + 0.15 * scale
    center = background + (1 - spike) * transient * decay
    b = baseline * 1000
    center += 0.25 * (1 - event) * (1 - spike) * (b[4] - center)

    # 平稳时首日区间较窄，刚升高时需同时容纳继续升高与快速回落。
    activity = np.clip((np.fmax(rise[-1], x[-1] - low - 1.) - 1.) / 4., 0., 1.)
    width = scale * (1 - 0.25 * decay) * (1 + 0.75 * activity * decay)
    q = center + 0.8 * _OFFSETS[:, None] * width + 0.2 * (b - b[4])
    return np.maximum(np.rint(q), 0.) / 1000


def predict(y, H, m, freq, start, name):
    baseline = base.base(y, H, m, freq, start, name)
    try:
        q = _adjust(y, H, baseline)
        if q.shape == (9, H) and np.isfinite(q).all() and np.all(np.diff(q, axis=0) >= 0):
            return q
    except Exception:
        pass
    return baseline
