"""Temporal convolution network with fixed filters and rank pooling."""
from functools import lru_cache
import numpy as np

EPS = 1e-12


@lru_cache(maxsize=128)
def build(m, freq, H, L):
    """L is the power-of-two context bucket, H includes any trailing gap."""
    m, H, L = int(m), int(H), int(L)
    clocks = {'10S': (6, 360), '5T': (288, 2016), '15T': (96, 672),
              'H': (24, 168), 'D': (7, 365), 'W': (52,), 'M': (12,),
              'Q': (4,)}
    periods = sorted({p for p in (m,) + clocks.get(freq, ()) if 1 < p <= L})
    search = min(512, L // 4)
    taps = {}
    for p in set(periods).union(range(3, search + 1)):
        size = 2 * (p // 24) + 1
        taps[p] = np.ones(size) / size

    widths = 2 ** np.arange(max(1, L.bit_length() - 2))
    boxes = tuple(np.full(w, 1. / w) for w in widths)
    # Level and slope-augmented branches share the same level filters.
    prior = np.stack([np.where(widths == 1, 2., 1.),
                      np.where(widths < 2, 0., .4)])
    h = np.arange(1, H + 1)
    ds = 2 ** np.arange(max(1, min(H * 2, max(L // 4, 1)).bit_length()))
    ds = ds[:1 + np.searchsorted(ds, H)]

    def transport(t):
        # Compensate box delay and damp the slope beyond three widths.
        return (t + (widths - 1) / 2) / widths / (1 + (t / (3 * widths)) ** 2)

    log_h = np.log2(h).clip(max=np.log2(ds[-1]))
    mix = np.maximum(1 - abs(log_h - np.log2(ds[:, None])), 0)
    return dict(periods=periods, search=search, taps=taps,
                phase_score=np.array([1., .5]), boxes=boxes,
                haar=np.array([1., -1.]), prior=prior, ds=ds,
                proj=transport(h[:, None]).T, lag=transport(ds[:, None]),
                mix=mix, stretch=np.maximum(1, h / ds[-1]) ** .25,
                ranks=np.arange(1, 10) / 10)


def _center(x, p):
    """Align a causal box with a delayed identity inside the observed prefix."""
    n = len(x)
    c = np.r_[0., x.cumsum()]
    low = (c[p:] - c[:-p]) / p
    # Continue the pooled signal at its two boundaries by a fixed difference.
    k = min(p, n - p)
    t = np.arange(n) - (p - 1) * .5
    return (np.interp(t, np.arange(len(low)), low)
            + np.minimum(t, 0) * (low[k] - low[0]) / k
            + np.maximum(t - (n - p), 0) * (low[-1] - low[-1-k]) / k)


def _season(x, p, kernel):
    """Pool along dilation p, with the newest cycle in the last row."""
    n = len(x)
    z = x - _center(x, p)
    extra = (-n) % p
    a = np.r_[np.zeros(extra), z].reshape(-1, p)
    count = np.full(p, len(a), float)
    count[:extra] -= 1
    mid = np.median(a, axis=0)
    deviation = a - mid
    deviation[0, :extra] = 0
    bound = 4 * np.mean(abs(deviation)) + EPS
    a = mid + deviation.clip(-bound, bound)
    a[0, :extra] = 0

    def gate(b):
        u = b.sum(0) / count
        noise = ((b*b).sum(0) - u*u*count).sum() / max(1, n-p)
        u -= u.mean()
        energy = np.mean(u*u)
        gain = np.clip(1 - 1.45 * noise * p / n / (energy + EPS**2), 0, 1)
        return u * gain, gain * p / n

    if len(kernel) == 1:
        return gate(a)
    r = len(kernel) // 2
    padded = np.pad(a, ((0, 0), (r, r)), mode='wrap')
    b = np.convolve(padded.ravel(), kernel, 'same').reshape(len(a), -1)[:, r:-r].copy()
    b[0, :extra] = 0
    smooth, low = gate(b)
    detail, high = gate(a - b)
    return smooth + detail, high + (low - high) / len(kernel)


def _extra(x, r, score_weights):
    """Hard attention over shifts. FFT computes the zero-padded inner products."""
    z = x - _center(x, 2*r)
    s = abs(z).mean() * 4 + EPS
    fft = np.fft.rfft(z.clip(-s, s), 1 << (2*len(z)-1).bit_length())
    corr = np.fft.irfft(fft * fft.conj())[:r+1]
    corr /= corr[0] + EPS**2
    idx = np.arange(3, r+1)
    contrast = corr[idx] - np.maximum(0, corr[idx//2])
    score = score_weights[0] * corr[idx] + score_weights[1] * contrast
    j = score.argmax()
    gain = np.clip((score[j] - .48) * 4, 0, 1) * np.clip(contrast[j] * 5, 0, 1)
    return int(idx[j]), gain


def _encode(x, W):
    n = len(x)
    out = np.zeros(W['mix'].shape[1])
    load = 0.
    past, future = np.arange(-n, 0), np.arange(len(out))
    for p in W['periods']:
        if n * 2 >= 3 * p:
            a, ratio = _season(x, p, W['taps'][p])
            load += ratio
            x = x - a[past % p]
            out += a[future % p]
    if W['search'] >= 12:
        p, g = _extra(x, W['search'], W['phase_score'])
        a, ratio = _season(x, p, W['taps'][p])
        a *= g
        load += g * ratio
        x = x - a[past % p]
        out += a[future % p]
    return x, out, load


def _read(x, W):
    """Dyadic convolution bank, L1 channel attention and nine rank heads."""
    n = len(x)
    c = np.r_[0., x.cumsum()]
    running = c[1:] / np.arange(1, n+1)
    lo = np.empty((len(W['boxes']), n))
    diff = np.zeros_like(lo)
    pos, neg = W['haar']
    for i, kernel in enumerate(W['boxes']):
        # Rectangular FIR via a prefix difference. Normalize partial boxes.
        w = len(kernel)
        lo[i, :w-1] = running[:w-1]
        lo[i, w-1:] = (c[w:] - c[:-w]) * kernel[0]
        diff[i, w:] = pos * lo[i, w:] + neg * lo[i, :-w]

    # A sustained ramp has the same slope on adjacent scales.
    finer = np.r_[diff[:1], 2*diff[:-1]]
    local = abs(diff - finer)
    scale = abs(diff) + abs(diff).mean(axis=1, keepdims=True) + EPS
    stability = 1 / (1 + (local / scale)**2 * 4)
    diff = diff * stability
    step = abs(np.diff(x)).mean() + EPS
    med, tails = [], []
    for j, d in enumerate(W['ds']):
        # Two delayed residual channels per scale. Discard the warm-up.
        stop = n - d
        region = slice(stop//4, stop)
        error = x[d + stop//4:] - lo[:, region]
        trend = error - W['lag'][j, :, None] * diff[:, region]
        att = np.stack((abs(error).mean(1), abs(trend).mean(1)))
        # Softmax on negative log-amplitude, with a fixed channel prior.
        power = 4 + min(12, np.sqrt(n/d))
        weight = W['prior'] * ((att.min() + EPS) / (att + EPS))**power
        weight /= weight.sum()
        a, b = weight.sum(0), weight[1]
        res = weight[0] @ error + b @ trend
        q = np.quantile(res, W['ranks'])
        bias = q[4] / (1 + 5*d/n) * min(1, step / (abs(q[4]) + EPS))
        base = a @ lo[:, -1] + bias
        med.append(base + (b * diff[:, -1]) @ W['proj'])
        tails.append((q - q[4]) * (1 + .4*np.sqrt(d/n)))
    mix = W['mix']
    return (np.array(med)*mix).sum(0) + (np.array(tails).T @ mix)*W['stretch']


def forward(x, W):
    """Input is the finite, scaled observed prefix."""
    x = np.asarray(x, dtype=float)
    one = float(x.min() >= 0) - float(x.max() <= 0)
    s = (.6 * max(np.median(abs(x)), .5*np.mean(abs(x))) + EPS) if one else 4.
    low, median, high = np.quantile(x, [.1, .5, .9])
    skew = one * (high + low - 2*median) / (high - low + EPS)
    s = s + abs(one) * np.clip(-skew * 4, 0, 1) * 4
    z = np.arcsinh(x/s)
    z = z - z[-1]
    residual, season, load = _encode(z, W)

    # Median skip with clipped innovations after extracting periodic peaks.
    delta = abs(np.diff(residual))
    cap = 6*np.median(delta) + .5*delta.mean() + EPS
    pad = np.pad(residual, (1, 1), 'edge')
    mid = np.median(np.stack([pad[:-2], residual, pad[2:]]), 0)
    mid[-1] = np.median(residual[-3:])
    smooth = mid + (residual - mid).clip(-cap, cap)
    pred = _read(smooth, W)

    # Restore the part of residual variance lost to phase pooling.
    leverage = min(load, 1/3)
    pred = pred[4] + (pred - pred[4]) * np.sqrt((1+leverage)/(1-leverage)) + season
    span = np.ptp(z)
    pred = pred.clip(z.min()-span, z.max()+span) + np.arcsinh(x[-1]/s)
    out = s * np.sinh(pred.clip(-35, 35))

    # The direct rank skip preserves the point mass at zero.
    sparse = np.clip(5 * (np.mean(x == 0) - .15), 0, 1) * abs(one)
    out = (1-sparse) * out + sparse * np.quantile(x, W['ranks'])[:, None]
    return np.maximum(0, out) if one > 0 else np.minimum(0, out) if one < 0 else out


def predict(y, H, m, freq):
    y = np.asarray(y, dtype=float)
    ok = np.flatnonzero(np.isfinite(y))
    if not len(ok):
        return np.zeros((9, H))
    v = y[ok]
    if v.min() == v.max():
        return np.full((9, H), v[0])
    missing = len(y) - 1 - int(ok[-1])
    n = int(ok[-1] - ok[0] + 1)
    k = max(0, len(v) - 1 - max(1, len(v)//100))
    scale = np.partition(abs(v), k)[k] or np.max(abs(v))
    with np.errstate(over='ignore', under='ignore'):
        x = np.interp(np.arange(n) + ok[0], ok, (v/scale).clip(-16, 16))
        L = 1 << (n.bit_length() - 1)
        W = build(int(m), str(freq), int(H) + missing, L)
        out = forward(x, W)[:, -H:] * scale
    return np.sort(np.nan_to_num(out), axis=0)
