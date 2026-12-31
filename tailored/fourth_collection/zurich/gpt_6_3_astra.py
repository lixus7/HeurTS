"""班霍夫大街分区行人计数。时间索引是 UTC，人流作息按苏黎世当地钟点。"""
from datetime import datetime, timedelta, timezone
from functools import lru_cache
from zoneinfo import ZoneInfo

import numpy as np
import base


TZ = ZoneInfo("Europe/Zurich")
HR = np.arange(24)
Z = np.array([-1.282, -.842, -.524, -.253, 0., .253, .524, .842, 1.282])[:, None]
KERNEL = np.exp(-.5 * ((HR[:, None] - HR) / 1.5) ** 2)
KERNEL /= KERNEL.sum(1, keepdims=True)


def curve(*points):
    return np.interp(HR, *zip(*points))


@lru_cache(16)
def clock(n, H, start):
    first = start.replace(tzinfo=timezone.utc)
    ts = [(first + timedelta(hours=k)).astimezone(TZ) for k in range(-n, H)]
    origin = ts[0].date()
    dates = [origin + timedelta(days=k) for k in range((ts[n].date() - origin).days)]
    days = np.array([(a.date() - origin).days for a in ts[:n]])
    hours = np.array([a.hour for a in ts[:n]])
    return dates, days, hours, ts[n - 4:]


def history(y, dates, days, hours):
    # 重复的当地 02 时合并成一小时。只用已结束的当地日期拟合周型。
    a = np.zeros((len(dates), 24))
    count = np.zeros_like(a)
    keep = (days < len(dates)) & np.isfinite(y) & (y >= 0)
    idx = (days[keep], hours[keep])
    np.add.at(a, idx, y[keep])
    np.add.at(count, idx, 1)
    x = np.divide(a, count, out=np.full_like(a, np.nan), where=count > 0)
    # 日间连续的零疑似停测。保留夜里和孤立的零。
    zeros = x == 0
    adjacent = np.zeros_like(zeros)
    adjacent[:, 1:] |= zeros[:, :-1]
    adjacent[:, :-1] |= zeros[:, 1:]
    x[zeros & adjacent & (HR >= 5) & (HR <= 22)] = np.nan
    return x


def median(x, weights):
    """按列算带时间权重的中位数，小样本在相邻观测的权重中点间插值。"""
    result = np.full(24, np.nan)
    for j in HR:
        use = np.isfinite(x[:, j]) & (weights > 0)
        if use.any():
            a, w = x[use, j], weights[use]
            idx = np.argsort(a)
            w = w[idx]
            result[j] = np.interp(.5 * w.sum(), w.cumsum() - .5 * w, a[idx])
    return result


def intervals(m, residual, weights, weekend):
    # 先验方差由计数噪声及客流的相对波动构成。周末和深夜更不稳定。
    frac = curve((0, .34), (4, .3), (6, .14), (8, .1), (17, .1),
                 (19, .15), (21, .21), (23, .28))
    if weekend:
        frac = np.maximum(frac, .24)
    sd = np.sqrt((frac * m) ** 2 + 2 * m + 4)
    err = np.clip(residual / sd, -4, 4)
    w = weights[:, None] * np.isfinite(err)
    n = w.sum(0) ** 2 / np.maximum((w ** 2).sum(0), 1e-10)

    def scale(e):
        # 标准正态正部的期望约 0.399。邻近小时共享信息，小样本向先验收缩。
        dev = np.nansum(w * np.maximum(e, 0), 0) / np.maximum(w.sum(0), 1e-10)
        ratio = dev / .399 * np.sqrt((n + 1) / np.maximum(n - 1, 1))
        change = np.where(n > 1.25, (ratio - 1) * n / (n + 4), 0)
        return np.clip(1 + KERNEL @ change, .65, 2.1)

    lo, hi = scale(-err), scale(err)
    width = .25 * (lo + hi) + .5 * np.where(Z < 0, lo, hi)
    return np.maximum(0, m + Z * sd * width)


def week(x, wd):
    age = len(x) - np.arange(len(x))
    weights = np.exp2(-age / np.where(wd >= 5, 24., 14.))
    work = median(x, weights * (wd < 4))
    means = []
    for j in range(7):
        w = weights * (wd == j)
        raw = median(x, w)
        raw = np.where(np.isfinite(raw), raw, work)
        n = np.sum((w > 0) & (np.isfinite(x).sum(1) >= 12))
        if j < 4:
            # 同一星期几的偏差在邻近小时平滑。下班后的星期差异更明显。
            delta = np.clip((raw - work) / (work + 20), -.2, .2)
            strength = curve((0, 1.4), (2, 1), (6, .8), (15, .7), (18, 1), (21, 1.6))
            mix = np.minimum(1, strength * min(.7, n / (n + 3)))
            m = work + mix * (work + 20) * (.35 * delta + .65 * (KERNEL @ delta))
        elif j == 4:
            # 周五通勤、午间借用其他工作日，晚间独立。
            mix = curve((0, .2), (4, .5), (6, .35), (8, .15), (10, .2),
                        (12, .4), (14, .1), (18, 0))
            m = raw * (1 - mix) + mix * work
        else:
            # 周末样本少，中位数会跳到某一次高峰或低谷，混入限制极端值后的均值。
            clipped = np.minimum(x, 2.5 * raw + 20)
            den = np.sum(np.isfinite(x) * w[:, None], 0)
            mean = np.divide(np.nansum(clipped * w[:, None], 0), den,
                             out=raw.copy(), where=den > 0)
            m = raw + min(1., 4 / (n + 1)) * (mean - raw)
        means.append(np.maximum(0, m))
    means = np.array(means)
    residual = x - means[wd]
    return np.array([intervals(m, residual, weights * ((wd < 4) if j < 4 else (wd == j)), j >= 5)
                     for j, m in enumerate(means)])


def calendar(d, name, exposure):
    """年历给出日期和强度。分时配置对历史和预测采用同一套规则。"""
    card = base.CARD[name]
    like, boost = card["days"].get(d, (np.zeros(7), 0.))
    key = d.month, d.day
    wd = d.weekday()
    log = np.zeros(24)
    kind = "regular"
    if d.month == 10 and boost < 0:
        # 学校放假主要影响早高峰及午间。
        log += boost * curve((4, 0), (6, 3), (8, 3), (10, 1.5), (12, 1.5), (14, 0))
    if like[6] > .5:
        return "closed", np.exp(boost) * np.ones(24)
    if like[5] > .5:
        kind = "shopping" if wd == 6 else "eve"
    if (11, 1) <= key <= (12, 23):
        oct_base, nov, dec = card["months"][9:12]
        retail = curve((7, 0), (10, .8), (14, 1), (17, 1), (20, .7), (23, 0))
        level = (nov - oct_base) * min(1, d.day / 14) if d.month == 11 else nov - oct_base
        if key >= (11, 19):
            # 灯饰和市集开始后，增加的需求集中在购物和晚间，早高峰影响小。
            ramp = np.clip((d - d.replace(month=11, day=19)).days / 26, 0, 1)
            level += (dec - nov) * (.45 + .55 * ramp)
            lights = curve((15, 0), (18, 1), (20, 1), (22, .5), (23, 0))
            log += (dec - nov) * lights * (2.4 if wd < 4 or wd == 6 else 1.25)
        log += level * retail
        if key == (11, 19):
            kind = "lighting"
            log += boost * curve((14, 0), (16, .6), (18, 4), (20, 3.5), (22, 2), (23, 1))
        elif kind == "regular":
            log += boost * retail
            if key == (11, 27):
                kind = "sale"
        # 早高峰与周六高峰接近的分区，少放大节日购物需求。
        log *= exposure
        if d.month == 12 and d.day >= 21:
            log -= .2 * curve((5, 0), (7, 1), (8, 1), (10, 0))
    if wd == 6 and kind == "regular":
        # 休闲散步随傍晚日照缩短。用冬至前的天数和钟表偏移近似日落差。
        days = (d.replace(month=12, day=21) - d).days
        dst = datetime(d.year, d.month, d.day, 12, tzinfo=TZ).dst().total_seconds() / 3600
        sun = 2 * (1 - np.cos(2 * np.pi * days / 365.25)) + dst
        log += .16 * sun * curve((14, 0), (17, .35), (19, 1), (21, .8), (23, .3))
    return kind, np.exp(log)


def model(y, H, start, name):
    dates, days, hours, times = clock(len(y), H, start)
    x = history(y, dates, days, hours)
    wd = np.array([d.weekday() for d in dates])
    commute = x[wd < 5, 7:10]
    peak = x[wd == 5, 12:17]
    exposure = 1.
    if np.isfinite(commute).any() and np.isfinite(peak).any():
        ratio = np.nanmedian(commute) / max(1., np.nanmedian(peak))
        exposure = np.clip(1.5 * (1 - ratio), .5, 1.)

    kinds, factors = zip(*(calendar(d, name, exposure) for d in dates))
    kinds, factors = np.array(kinds), np.array(factors)
    normal = x / factors
    normal[kinds != "regular"] = np.nan
    pred = week(normal, wd)

    @lru_cache(None)
    def daily(d):
        kind, factor = calendar(d, name, exposure)
        q = pred[d.weekday()]
        widen = 1.
        if kind == "shopping":
            # 周日开店只借用周六的营业时段。已有购物周日时校正其强度。
            share = curve((8, 0), (10, .25), (12, .75), (16, .8), (18, .45), (20, 0))
            q = q * (1 - share) + pred[5] * share
            past = np.flatnonzero(kinds == "shopping")
            if past.size:
                ratio = (x[past] / factors[past] - q[4]) / (q[4] + 20)
                change = np.nansum(np.clip(ratio, -.5, .5), 0) / (2 + past.size)
                q = q * (1 + (KERNEL @ change) * np.minimum(1, 2 * share))
            widen = 1.15
        elif kind == "eve":
            # 平安夜早晨通勤减少，商店提前关门。
            share = curve((4, 0), (7, .5), (10, .7))
            q = (share * pred[5] + (1 - share) * q) * curve(
                (5, 1), (7, .75), (10, 1), (14, 1), (16, .7), (18, .35), (21, .3))
            widen = 1.35
        elif kind == "closed":
            q = pred[6]
            widen = 1.35
        elif kind == "lighting":
            widen = curve((15, 1), (18, 2), (21, 2), (23, 1.3))
        elif kind == "sale":
            widen = 1.25
        q = np.maximum(0, q[4] + widen * (q - q[4])) * factor
        # 节日凌晨延续前一天的作息，避免把通常周六夜里的高峰搬到这里。
        if kind == "closed" or (d.month, d.day) == (12, 27):
            late = curve((0, .95), (2, .75), (5, 0))
            q = q * (1 - late) + pred[0] * late
        return q

    hourly = np.stack([daily(t.date())[:, t.hour] for t in times], axis=1)
    q = hourly[:, 4:]
    # 周六夜间的客流延续到周日凌晨，短期偏差在四小时内衰减。
    if np.isfinite(y[-4:]).all():
        shift = np.clip((y[-4:].sum() + 10) / (hourly[4, :4].sum() + 10) - 1, -.6, .8)
        q[:, :4] *= 1 + .7 * shift * np.array([1., .75, .5, .25])[:H]
    return q


def predict(y, H, m, freq, start, name):
    try:
        q = model(np.asarray(y, dtype=float), H, start, name)
        if q.shape == (9, H) and np.isfinite(q).all():
            return np.sort(q, axis=0)
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
