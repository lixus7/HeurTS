"""Evidence-gated adjustments. Each switch can be disabled independently."""
import numpy as np

WEEK = True
YEAR = True
FAR = True
DAYLIGHT = True


def _week(y, q):
    """Forecast whole weeks from rolling, same-weekday medians."""
    # 8 周拟合，至少 4 周验证，最多验证一年。缺失超过两成时
    # 每个星期几往往只剩六七个值，保守地用八成完整度作门槛。
    n = min(60, len(y) // 7)
    if n < 12:
        return q
    z = y[-7*n:].reshape(n, 7)
    if np.isfinite(z).mean() < .8:
        return q
    # Each row except the last has a held-out week immediately after it.
    b = np.lib.stride_tricks.sliding_window_view(z, 8, axis=0)
    v = np.nanmedian(b, axis=-1)
    err = (z[8:] - v[:-1]).ravel()
    mad = np.nanmedian(abs(err))
    flat = np.nanmedian(abs(z[8:] - np.nanmedian(v[:-1], axis=1)[:, None]))
    if not flat > mad > 0:
        return q
    # A slowly varying residual is a reason to keep the base's level.
    drift = np.nanmedian(abs(err[4:] - err[:-4]))
    # 取半周（4 天）衡量水平持续性。相对平坦预测省 25% 才开始，
    # 省一半给满。残差变化不到典型误差的一半就不动，达到一倍时
    # 给 1.5*(1-.5)=.75，最多给 .8。周内标准差从 2 到 3 倍误差放行。
    a = np.clip(4*(.75 - mad/flat), 0, 1) * np.clip(1.5*(drift/mad - .5), 0, .8)
    # Require a clear weekday signal above the typical validation error.
    a *= np.clip(np.nanstd(v[-1])/mad - 2, 0, 1)
    if not a > 0:
        return q
    h = np.arange(q.shape[1])
    u = v[-1, h % 7]
    # 前两天保留新水平的信息，份额依次为通常的 1/2、3/4。
    return q + a*np.minimum(.5 + .25*h, 1)*np.where(np.isfinite(u), u - q[4], 0.)


def _year(y, q):
    """Annual peers, scaled to the level of the previous four weeks."""
    k = min(52, q.shape[1])
    n = len(y)
    lags = np.rint(np.arange(1, 9)*(365.2425/7)).astype(int)
    # First row is the forecast. Next 52 are rolling validation origins.
    t = n - np.r_[0, np.arange(k, k+52)]
    lags = lags[lags <= n-4]
    if len(lags) < 3 or t[-1] < lags[1]+4:
        return q
    ix = t[:, None] - np.r_[0, lags]
    z = y[np.clip(ix[:, :, None] + np.arange(-4, k), 0, n-1)]
    good = ix >= 4
    a = z[:, :, :4].mean(axis=2, keepdims=True)
    if not np.all(a[good] > 0) or np.any(z[good] < 0) or not np.isfinite(z[good]).all():
        return q
    r = z[:, :, 4:]/a
    r[~good] = np.nan
    center = np.nanmedian(r[:, 1:], axis=1)
    target = r[1:, 0]
    err = np.mean(abs(target - center[1:]))
    base = np.mean(abs(target - 1))
    if not base > err:
        return q
    # 比四周均值少错 25% 时给 75%，上限为半个 10% 到 90% 区间乘份额。
    w = min(3*(1 - err/base), .75)
    d = center[0]*a[0, 0, 0] - q[4, :k]
    s = (q[8, :k] - q[0, :k])/2
    out = q.copy()
    out[:, :k] += w*np.clip(d, -s, s)
    return out


def _match(z):
    # How much closer are two days one week apart than at nearby lags?
    def dist(k):
        return np.mean(abs(z[k:] - z[:-k]))
    ref = (dist(5) + dist(6) + dist(8) + dist(9))/4
    return 1 - dist(7)/ref if ref > 0 else 1.


def _far(y, q, m):
    """Remove unsupported weekly variation."""
    n = len(y)
    H = q.shape[1]
    h = np.arange(1, H+1)
    # 最初的 1/16 历史长度不动，再用 1/4 历史长度平滑过渡。
    a = np.clip(4*h/n - .25, 0, 1)
    if not a[-1]:
        return q
    sd = y.std()
    # 日均标准差占总标准差一半以上才放行。
    x = y[-(n//m)*m:].reshape(-1, m)
    v = x.mean(1).std()/sd
    out = q
    if len(x) < 12 or H < 7*m or v <= .5:
        return out
    # 12 天使 9 天间隔也有 3 对。比较 7 天和两侧各两个邻近间隔。
    # 日内增量较少受慢变化影响，去均值形状证据减半。周相似性
    # 提升 20% 就保留，日均波动占比从 1/2 到 3/4 时最多去掉 3/4。
    skill = max(_match(np.diff(x, axis=1)), .5*_match(x - x.mean(1)[:, None]))
    w = np.clip(1 - 5*skill, 0, 1)*np.clip(4*(v - .5), 0, 1)
    # Keep the mean profile over weekdays, subtract only the weekly deviation.
    z = q[4, -(H//(7*m))*7*m:].reshape(-1, 7, m).mean(0)
    drift = (z - z.mean(0)).ravel()[(h-1-H) % (7*m)]
    return out - a*w*.75*drift


def _solar(y, q, m):
    """Find a contiguous active part of the day using circular concentration."""
    # 至少 16 格才有足够分辨率。用两周兼顾天气波动和季节变化。
    # 活跃期短于 15% 太稀，长于 75% 很难确认有连续的夜间。
    if m < 16:
        return q
    z = y[-min(14, len(y)//m)*m:].reshape(-1, m)
    b = z.min()
    if not DAYLIGHT or len(y) < 28*m:
        return q
    # 只看比最低值高出多少，零在哪里不影响结果
    z, y, q = z - b, y - b, q - b
    base, b = b, 0.
    q0 = q
    pos = z > b
    v = pos.mean()
    if not .15 < v < .75:
        return q0 + base
    a = np.exp(2j*np.pi*np.arange(m)/m)
    c = np.sum(pos*a)/np.sum(pos)
    if abs(c) < .45:
        return q0 + base
    u = np.angle(a/c)/np.pi
    # 圆均值模长约 .45、.70 对应均匀活跃约 15、11 小时。
    # 给边缘留 30% 的余量，余下的夜间至少 95% 贴底。
    night = abs(u) > 1.3*v
    if not night.any() or np.mean(pos[:, night]) > .05:
        return q0 + base
    w = np.clip(4*(abs(c) - .45), 0, 1)
    h = np.arange(q.shape[1])
    if b == 0:
        # Relative change in active duration over adjacent fortnights.
        prev = np.mean(y[-28*m:-14*m] > 0)
        rate = (v-prev)/v
        # 由两周中心（7 天前）外推。相对变化 10% 给足权重，
        # 每两周限 15%，最多外推 1.5 期。经验分位数约占 2/3，
        # 高度按时长平方估计，近似低太阳高度下的正午辐照变化。
        ratio = 1 + np.clip(rate, -.15, .15)*np.minimum((7+h/m)/14, 1.5)
        # Stretch about the circular center, interpolating each quantile.
        vals = np.quantile(z, np.arange(1, 10)/10, axis=0)
        ix = h % m + u[h % m]*(m/2)*(1/ratio-1)
        left = np.floor(ix).astype(int)
        pred = vals[:, left % m] + (vals[:, (left+1) % m] - vals[:, left % m])*(ix-left)
        w *= min(10*abs(rate), 1)
        p = q + w*.65*(pred*ratio**2 - q)
        p[:, night[h % m]] *= 1-w
        return p + base


def adjust(y, q, H, m, freq):
    q = np.asarray(q, float)
    x = np.asarray(y, float)
    ok = np.isfinite(x)
    if not np.isfinite(q).all():
        fallback = x[ok][-1] if ok.any() else 0.
        q = np.sort(np.where(np.isfinite(q), q, fallback), axis=0)
    if H < 1 or ok.sum() < 4 or x[ok].min() == x[ok].max():
        return q
    f = str(freq).upper().split('-')[0]
    p = q
    with np.errstate(all='ignore'):
        if f == 'D' and WEEK:
            p = _week(x, q)
        elif f == 'W' and YEAR:
            p = _year(x, q)
        elif f.lstrip('0123456789') in ('S', 'T', 'MIN', 'H') and m >= 4 and len(x) >= 2*m and ok.all():
            # At least two cycles with four bins per cycle for daily contrasts.
            if FAR:
                p = _far(x, q, m)
            if DAYLIGHT:
                p = _solar(x, p, m)
        if p is q or not np.isfinite(p).all():
            return q
        if x[ok].min() >= 0:
            p = np.maximum(p, 0)
        return np.maximum.accumulate(p, axis=0)
