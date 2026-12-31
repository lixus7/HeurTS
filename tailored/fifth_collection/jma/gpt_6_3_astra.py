"""日本气象站日均温的七天分位数预测。"""
import datetime as dt

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.special import ndtri

import base


# 粗略的多年平均气温（摄氏度），给只有夏秋历史的站点提供年平均的参考。
_ANNUAL = {
    "11016": 7.0,  "14163": 9.2,  "21323": 8.9,  "31312": 10.7,
    "34392": 12.8, "36127": 13.4, "41277": 14.0, "44132": 15.8,
    "46106": 16.2, "50331": 17.0, "52586": 16.2, "54232": 14.0,
    "57066": 14.8, "61286": 16.2, "63518": 17.0, "66408": 15.9,
    "68132": 15.2, "72086": 16.7, "74182": 17.3, "82182": 17.3,
    "85142": 16.9, "87376": 17.7, "92011": 23.5, "94081": 24.5,
}
_Z = ndtri(np.arange(1, 10) / 10)[:, None]


def _season(months, start, offsets):
    # 月均值和月中值差约为月曲线二阶差分的 1/24。
    year = start.year
    jan = dt.date(year, 1, 1)
    edges = [(dt.date(year, m, 1) - jan).days for m in range(1, 13)]
    edges.append((dt.date(year + 1, 1, 1) - jan).days)
    mid = np.asarray(edges[:-1]) + np.diff(edges) / 2
    curvature = np.roll(months, 1) + np.roll(months, -1) - 2 * months
    # 年历合并时各站的季节振幅有收缩，略作恢复。
    v = 1.06 * (months - curvature / 24)
    spline = CubicSpline(np.r_[mid, mid[0] + edges[-1]],
                         np.r_[v, v[0]], bc_type="periodic")
    return spline((start.date() - jan).days + offsets + 0.5)


def _forecast(y, H, start, name):
    x = np.asarray(y, dtype=float)[-42:]
    months = np.asarray(base.CARD[name]["months"], dtype=float)
    season = _season(months, start, np.arange(-len(x), H))
    normal = _ANNUAL[name] + season
    anomaly = x - normal[:len(x)]
    valid = np.flatnonzero(np.isfinite(anomaly))
    island = name in ("92011", "94081")
    rho, momentum = (0.72, 0.05) if island else (0.60, 0.15)

    # 以比多年平均暖约一度为先验，用本站近六周及近一周的距平更新。
    level = 1.0
    h = np.arange(1, H + 1)
    center = normal[-H:].copy()
    if valid.size:
        long_mean = anomaly[valid].mean()
        recent = valid[valid >= len(x) - 7]
        short_mean = anomaly[recent].mean() if recent.size else long_mean
        level = 0.70 * level + 0.10 * long_mean + 0.20 * short_mean
        j = valid[-1]
        h = h + (len(x) - 1 - j)
        center += (anomaly[j] - level) * rho**h
        if j > 0 and np.isfinite(anomaly[j - 1]):
            change = np.clip(anomaly[j] - anomaly[j - 1], -4, 4)
            center += momentum * change * np.maximum(0, (2.5 - h) / 1.5)
    center += level

    # 年温差提供各站波动尺度的参考，入冬随气温走低而放宽。
    amplitude = np.ptp(months) / 2
    variance = (0.22 * amplitude - 0.06 * season[-H:])**2
    changes = np.diff(anomaly)
    changes = changes[np.isfinite(changes)]
    if changes.size >= 14:
        # 平稳一阶过程有 Var(差分) = 2(1-rho) Var(距平)。
        local = (2 * np.var(anomaly[valid]) + np.var(changes) / (2 * (1 - rho))) / 3
        variance = 0.5 * (variance + local)
    spread = np.sqrt(variance * (1 - rho**(2 * h))) if valid.size else np.sqrt(variance)
    return center + _Z * spread


def predict(y, H, m, freq, start, name):
    try:
        q = _forecast(y, H, start, str(name))
        if q.shape == (9, H) and np.isfinite(q).all():
            return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
