"""按完整日修正水平。LEVEL 只作平移，FLOOR 单独处理长时贴底。"""
from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter1d

LEVEL = True
FLOOR = True
# 约一季历史和一个月预测，共用同一套 128 阶分解。
HISTORY, FUTURE = 96, 32


@lru_cache(None)
def _prior():
    """Cholesky factors of first differences, shared by all series and cuts."""
    size = HISTORY + FUTURE
    t = np.arange(size + 1)
    # 沿用 lev.py 对快慢成分的先验，固定随机种子使 64 次抽样可复现。
    # -t/30 给游走项一个月的尺度。周效应约八周衰减，年项只表达慢波。
    rng = np.random.default_rng(0)
    basis = np.array([t == 0, np.exp(-t), np.exp(-t/3), np.exp(-t/10),
                      np.exp(-t/40), -t/30])
    cov = rng.dirichlet([1.2, 1, 1, .7, .5, .35], 64) @ basis
    # 允许周期项缺席（两格零），其余按约半个数量级覆盖弱到强。
    for wave in [(t % 7 == 0)*np.exp(-t/56), np.cos(2*np.pi*t/365.25)]:
        cov += rng.choice([0, 0, .3, 1, 3, 10], 64)[:, None]*wave

    # Differencing cancels the unknown intercept and turns -lag into white noise.
    k = 2*cov[:, :-1] - cov[:, 1:] - cov[:, abs(t[:-1]-1)]
    L = np.zeros((len(k), size, size))
    for i in range(size):
        col = k[:, :size-i] - np.einsum('ki,kji->kj', L[:, i, :i], L[:, i:, :i])
        L[:, i:, i] = col / np.sqrt(col[:, :1])
    return L, np.log(L.diagonal(axis1=1, axis2=2)).cumsum(1)


def _forecast(x, days):
    L, logdet = _prior()
    n = len(x)-1
    # All innovations are causal. At each cut, integrate out the scale.
    e = np.empty((len(L), n))
    for i, dx in enumerate(np.diff(x)):
        e[:, i] = (dx - np.einsum('ki,ki->k', L[:, i, :i], e[:, :i])) / L[:, i, i]
    ll = -logdet[:, :n] - .5*np.arange(1, n+1)*np.log((e*e).cumsum(1)+1e-30)
    w = np.exp(ll-ll.max(0))
    w /= w.sum(0)
    inc = np.einsum('kfn,kn->kf', L[:, n:n+days, :n], e)
    pred = x[-1] + (w[:, -1] @ inc).cumsum()

    # Simulate earlier predictions versus a four-day fade to the past mean.
    # 至少留前三分之一作起始历史。最多回看一周，短序列留出不超过约四分之一。
    h = min(days, 7, max(n//4, 1))
    cut = np.arange(max(3, n//3), n-h+1)
    lead = np.arange(1, h+1)
    train = e[:, None, :]*(np.arange(n) < cut[:, None])
    steps = train @ L[:, :n, :n].swapaxes(1, 2)
    idx = cut[:, None]+lead
    delta = steps[:, np.arange(len(cut))[:, None], idx-1]
    test = x[cut, None]+np.einsum('ki,kif->if', w[:, cut-1], delta).cumsum(1)
    fade = (np.cumsum(x)[cut]/(cut+1)-x[cut])[:, None]
    base = x[cut, None] + fade*lead/(lead+4)
    score = np.abs(test-x[idx]).mean()
    ref = np.abs(base-x[idx]).mean()
    # 相对误差差距约四分之一时，升到满信心或降到底。
    confidence = np.clip(.5 + 4*(ref-score)/(ref+score+1e-20), 0, 1)
    return pred, confidence


def _level(z, q):
    n, m = z.shape
    days = min(FUTURE, q.shape[1]//m)
    # 四个水平加一次留出。缺测超过一小时左右或触底频繁时日均可能失真。
    if n < 5 or days < 2 or np.mean(~np.isfinite(z)) > .05:
        return q
    if np.mean(z == np.nanmin(z)) > .1 or not np.isfinite(z).any(1).all():
        return q
    x = np.nanmean(z, 1)
    s = np.nanstd(z)
    if s == 0 or np.ptp(x) < 1e-12*s:
        return q
    v = q[:, :days*m].reshape(9, days, m)
    # 正态中央 80% 的宽度约为 2.56 个标准差。区间越窄，越信任现版。
    sig = (v[8]-v[0]).mean(1)/2.56
    trust = np.clip((sig.mean()/s-.35)/.4, 0, 1)
    if n >= 10:
        # Protect well-resolved weekly patterns.
        week = np.nanmean(abs(z[7:]-z[:-7]))
        other = np.nanmean(abs(z[3:]-z[:-3]))
        u = z - x[:, None]
        weekly = np.nanmean(abs(u[7:] - u[:-7]))
        normal = np.nanmean(abs(u[3:] - u[:-3]))
        ratio = min(week/(other+1e-20), weekly/(normal+1e-20))
        trust *= np.clip((ratio-.65)/.35, 0, 1)

    d = np.diff(x)
    r = 2*(d[1:] @ d[:-1])/(d[1:] @ d[1:] + d[:-1] @ d[:-1])
    # 日均解释约八至九成方差，且相邻增量中等到强相关，才外推斜率。
    drift = np.clip((r-.3)*3, 0, 1)*np.clip((x.std()/s-.9)*20, 0, 1)
    tail = z[-1, -m//4:]
    if trust+drift == 0 or not np.isfinite(tail).any():
        return q
    pred, conf = _forecast(x, days)
    last = np.nanmean(tail)
    # 末六小时对日均的偏离约对应半天的变化，乘二并按增量相关性逐日衰减。
    path = last+2*(last-x[-1])*(r**np.arange(1, days+1)).cumsum()

    def limit(delta):
        return delta*sig/(sig+.5*abs(delta)+1e-20)

    # 自考参照只有简化回落曲线，所以最多改变一半的份额。
    change = (1-drift)*trust*(.5+.5*conf)*limit(pred-v.mean((0, 2)))
    change += drift*limit(path-v[4].mean(1))
    change *= 1 - np.exp(-np.arange(days)/2)
    # Constrain the entire shift to preserve all within-day differences.
    if np.nanmin(z) >= 0:
        change = np.maximum(change, -np.maximum(v[0].min(1), 0))
    out = q.copy()
    out[:, :days*m] += change.repeat(m)
    return out


def _floor(z, q):
    """Long runs at a fixed floor. Pool nearby phases when days are scarce."""
    n, m = z.shape
    if not np.isfinite(z).all() or np.ptp(z) == 0:
        return q
    floor = z.min()
    fixed = np.all(z == floor, axis=0)
    if fixed.mean() < .2:
        return q
    radius = int(np.ceil(m/24))
    lock = np.all([np.roll(fixed, j) for j in range(-radius, radius+1)], 0)
    # At least two active days must overlap. A single isolated spike
    # cannot justify an arbitrarily large template.
    repeat = np.partition(z, -2, axis=0)[-2].max()-floor
    # 保护带以外固定三到九小时渐入。次峰达到全幅四分之一才不再打折。
    support = np.clip(4*lock.mean() - .5, 0, 1)*min(1, 4*repeat/np.ptp(z))
    if support == 0:
        return q
    root = np.sqrt(z-floor).mean(0)
    profile = gaussian_filter1d(root, m/48, mode='wrap')**2
    H = q.shape[1]
    # 固定半天时给满份额。四天左右已有多个同相位样本，减少额外平滑。
    w = min(2*lock.mean(), 1)*support/(1+(n/4)**2)*np.minimum(1, np.arange(H)*4/m)
    target = np.resize(profile, H)
    center = q.mean(0)-floor
    # Scale down toward the floor, shift up to preserve the spread.
    mult = np.where(target < center, (q-floor)/np.maximum(center, 1e-30), 1)
    out = np.maximum(q + w*(target-center)*mult, floor)
    locked = np.resize(lock, H)
    out[:, locked] += support*(floor-out[:, locked])
    return out


def adjust(y, q, H, m, freq):
    """接受九行有序分位数。证据不足时原样返回，不修改输入数组。"""
    y = np.asarray(y, float)
    q = np.asarray(q, float)
    if not np.isfinite(q).all():
        vals = y[np.isfinite(y)]
        anchor = vals[-1] if len(vals) else 0.
        q = np.sort(np.where(np.isfinite(q), q, anchor), axis=0)
    # 仅处理一圈恰为一天，且至少每两小时一次的历史。
    if m < 12 or H <= m or len(y) < 2*m:
        return q
    unit = str(freq).upper().split('-')[0]
    name = unit.lstrip('0123456789')
    ticks = dict(H=24, T=1440, MIN=1440, S=86400, SEC=86400)
    if name not in ticks or m*int(unit[:-len(name)] or 1) != ticks[name]:
        return q
    with np.errstate(all='ignore'):
        z = y[-min(len(y)//m, HISTORY)*m:].reshape(-1, m)
        if not np.isfinite(z).any() or np.isinf(z).any():
            return q
        scale = np.nanmax(abs(z))
        if not 0 < scale < np.inf or np.nanmin(z) == np.nanmax(z):
            return q
        z = z/scale
        start = q/scale
        p = _level(z, start) if LEVEL else start
        if FLOOR:
            # 四周足以确认固定时段，避免跨季节变化。
            p = _floor(z[-28:], p)
        if p is start:
            return q
        out = np.where(p == start, q, p*scale)
        if np.any(np.diff(out, axis=0) < 0):
            out.sort(axis=0)
        return out if np.isfinite(out).all() else q
