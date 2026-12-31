"""南特自行车计数。按巴黎当地的骑行日，拟合带正则化的每周 168 小时流量。"""
import datetime as dt
from functools import lru_cache
from zoneinfo import ZoneInfo

import numpy as np
from scipy.stats import nbinom

import base


PARIS = ZoneInfo("Europe/Paris")
PROBS = np.arange(1, 10)[:, None] / 10
WD, HOUR = np.divmod(np.arange(168), 24)
HOUR += 5  # 05:00 至次日 04:59，凌晨的回程归到前一天
WEEKEND = WD >= 5
RUSH = ~WEEKEND & np.isin(HOUR, [7, 8, 9, 17, 18, 19])

# 观测方差 = FANO * 均值 + (CV * 均值)^2。通勤比周末出游更有规律。
FANO = 1.3
CV = np.select([WEEKEND, RUSH, HOUR >= 21], [.35, .16, .27], default=.22)


@lru_cache(maxsize=16)
def _clock(start, n, H):
    stamp = start.replace(tzinfo=dt.timezone.utc)
    local = [(stamp + dt.timedelta(hours=i)).astimezone(PARIS)
             for i in range(-n, H)]
    hour = np.array([(t.hour - 5) % 24 + 5 for t in local])
    day = np.array([(t - dt.timedelta(hours=5)).date() for t in local])
    weekday = np.array([d.weekday() for d in day])
    age = np.arange(n, -H, -1) / 24
    return day, weekday, hour, age


def _calendar(start, name, n, H):
    day, wd, h, age = _clock(start, n, H)
    card = base.CARD[name]
    # 用底子的月度对数系数做周期插值。休闲骑行对入冬更敏感。
    months = np.arange(12) * 365.25 / 12 + 15
    doy = start.timetuple().tm_yday - 1 - age
    season = np.interp(doy, months, card['months'], period=365.25)
    scale = np.exp((season - season[n]) * np.where(wd >= 5, 1.6, 1.))

    closed = (day == dt.date(2026, 11, 11)) | (day == dt.date(2026, 12, 25))
    eve = day == dt.date(2026, 12, 24)
    special = closed | eve
    log_factor = np.array([card['days'].get(d, (None, 0))[1] for d in day])
    # 校假期间办公室仍开放，早晨上学时段受影响最大。
    school = (wd < 5) & (log_factor < -.08) & ~special
    mult = np.where((h >= 7) & (h <= 8), 1.7, np.where(h >= 15, .8, 1.))
    scale *= np.exp(log_factor * np.where(school, mult, 1.))

    # 停战纪念日和圣诞节用周日形状。平安夜用周六形状，
    # 白天保留部分工作日交通，晚餐时段减少出行。
    ordinary = 24 * wd + h - 5
    like = np.select([closed, eve], [6, 5], default=wd)
    slot = 24 * like + h - 5
    blend = np.where(eve & (h < 16), .25, 0.)
    scale[eve & (h >= 18) & (h <= 23)] *= .5

    # 过往特殊日不参与普通周拟合。复课后降低校假样本权重。
    weight = np.exp(-age[:n] / 21)
    weight[special[:n]] = 0.
    if not school[n:].any():
        weight[school[:n]] *= .55
    return slot, scale, weight, ordinary[n:], blend[n:], special[n:]


def _prior():
    # 仅作收缩中心。工作日的通勤、周日营业和周末夜生活有别，
    # 各点位在拟合时都能根据自己的历史偏离这些先验。
    f = np.ones(168)
    f[(WD == 0) & (HOUR >= 12)] = .9
    f[(WD == 2) & (HOUR == 8)] = .88
    f[(WD == 3) & (HOUR >= 21)] = 1.3
    f[(WD == 4) & RUSH] = .8
    f[(WD == 4) & (HOUR >= 22)] = 1.3
    f[WD == 6] = .8
    f[(WD == 6) & (HOUR <= 9)] = .65
    f[(WD == 6) & (HOUR >= 20)] = .55
    late = HOUR >= 23
    f[late] = np.array([.8, 1., 1.2, .8, 1., 1., .7])[WD[late]]
    return f


@lru_cache(maxsize=1)
def _precision():
    """对数流量的先验精度矩阵。每类日子共享曲线，各星期几可平滑偏移。"""
    gap = HOUR[:, None] - HOUR
    # 周四至周六深夜单分一组。工作日允许八点有很尖的峰。
    kind = np.where(HOUR >= 23, 2 + np.isin(WD, [3, 4, 5]), WEEKEND)
    same_kind = kind[:, None] == kind
    rough = np.where(WEEKEND, .20, .8)
    common = 2. + 2. * np.exp(-.5 * (gap / 2.5)**2)
    common += np.outer(rough, rough) * (gap == 0)

    same_day = WD[:, None] == WD
    amp = np.select([HOUR >= 22, WEEKEND, WD == 4], [.21, .17, .10], default=.07)
    daily = .5 + np.exp(-.5 * (gap / 2.8)**2) + .35 * np.eye(168)
    cov = common * same_kind + daily * same_day * np.outer(.72 * amp, .72 * amp)
    return np.linalg.inv(cov + .0001 * np.eye(168))


def _fit(y, slot, scale, weight):
    """稳健迭代加权拟合。相同周内小时的梯度和曲率可以直接相加。"""
    def group(x):
        return np.bincount(slot, weights=x, minlength=168)

    penalty = _precision()
    level = max(np.average(y / scale, weights=weight), .1)
    reference = level * _prior()
    coef = np.log((group(y) + .1 * reference) / (group(scale) + .1) / reference)
    for _ in range(8):
        mu = scale * reference[slot] * np.exp(coef[slot])
        variance = mu * (FANO + CV[slot]**2 * mu)
        residual = (y - mu) / np.sqrt(variance)
        # Huber 权重限制突发尖峰和临时停摆对周曲线的影响。
        robust = np.minimum(1., 1.5 / np.maximum(abs(residual), .01))
        w = weight * robust * mu / variance
        mat = penalty + np.diag(group(w * mu))
        grad = group(w * (y - mu)) - penalty @ coef
        step = np.linalg.solve(mat, grad)
        coef += np.clip(step, -1, 1)
        if np.max(abs(step)) < .001:
            break
    return reference * np.exp(coef), np.diag(np.linalg.inv(mat))


def _forecast(y, H, start, name):
    n = len(y)
    slot, scale, weight, ordinary, blend, special = _calendar(start, name, n, H)
    g = np.flatnonzero(np.isfinite(y) & (weight > 0))
    curve, uncertainty = _fit(y[g], slot[g], scale[g], weight[g])
    j = slot[n:]
    mu = ((1 - blend) * curve[j] + blend * curve[ordinary]) * scale[n:]

    # 用负二项分布保留零和整数刻度。样本稀疏或节日时多留一些不确定性。
    cv2 = CV[j]**2 + .48 * uncertainty[j] + .2**2 * special
    size = mu / (FANO - 1 + cv2 * mu)
    return nbinom.ppf(PROBS, size, size / (size + mu))


def predict(y, H, m, freq, start, name):
    try:
        history = np.asarray(y, dtype=float)
        valid = history[np.isfinite(history)]
        if not len(valid):
            return np.zeros((9, H))
        if np.ptp(valid) == 0:
            return np.full((9, H), valid[0])
        q = _forecast(history, H, start, str(name))
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(q, axis=0)
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
