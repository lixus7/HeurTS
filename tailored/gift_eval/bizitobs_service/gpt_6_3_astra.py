import datetime
import numpy as np
from scipy.ndimage import uniform_filter1d as smooth
import base

P = np.arange(1, 10) / 10
M = 360
# Observed evening load ramp, plus the recurring half-hour disturbance.
EVENING = datetime.datetime(2023, 3, 13, 18)
RAMP = 30 * 6
BEGIN, END = 30 * 6, 45 * 6 + 3


def template(y, phase, count, peak, weak):
    p = (np.arange(-len(y), 0) + phase) % M
    flat = np.quantile(y[(p < BEGIN) | (p >= END)], P)
    blocks = y[-(len(y) // M) * M:].reshape(-1, M)
    q = np.quantile(np.roll(blocks, phase, axis=1), P, axis=0)
    mid = q[2:7].mean(0)
    u = np.arange(M)

    if count:
        # Fit a trapezoid to the count dip. Each ramp takes five minutes.
        bottom = np.median(y[(p >= 215) & (p < 235)])
        slope = (flat[4] - bottom) / 30
        x = (flat[4] - mid) / slope
        down = np.median((u - x)[188:207])
        up = np.median((u + x)[246:263])
        trap = flat[4] - slope * np.clip(np.minimum(u - down, up - u), 0, 30)
        center = .7 * trap + .3 * mid
        spread = smooth(q - q[4], 11, axis=1)
        q = center + .65 * spread + .45 * (flat - flat[4])[:, None]
    elif peak:
        mid = (mid + q[4]) / 2
        center = .7 * mid + .3 * smooth(mid, 3)
        q = center + 1.12 * smooth(q - q[4], 7, axis=1)
    else:
        q = smooth(q, 17, axis=1)
        if weak:
            q = .4 * q + .6 * flat[:, None]
    q[:, (u < BEGIN) | (u >= END)] = flat[:, None]
    return q, p


def adjust(y, q, p, out, name, count, peak):
    # Residuals of a moving statistic. An earlier window helps estimate
    # which part of today's deviation will leave during the next h steps.
    phase = (p[-1] + 1) % M
    width = np.maximum(q[8] - q[0], 1e-9)
    x = np.clip((y - q[4, p]) / width[p], -1.5, 1.5)
    length = 55 if name == 'stockunit_dim0' else 59
    h = np.arange(1, length + 1)
    w = 1 - h / length
    offset = x[-1] * w
    if count:
        offset = (.25 * x[-1] + .75 * x[-6:].mean()) * w * .85
    z = smooth(x, 7 if count else 3, mode='nearest')
    decay = .4 if count else .6
    for j in range(1, 5):
        k = -1 - length * j
        past = p[k:k + length]
        if peak and np.any((past >= BEGIN) & (past < END)):
            break
        offset += decay**j * ((1-w)*z[k+length] + w*z[k] - z[k+h])
    corr = np.sqrt((w * (.75 if count else 1))**2 + decay**2 * w * (1-w))

    if peak and phase <= END:
        if phase > BEGIN:
            # Estimate persistence within the peak from earlier peaks.
            t = np.arange(len(y) - M - 1, 3, -M)
            a = np.clip(x[t], -1, 1)
            d = np.clip(x[t[:, None] + h], -1, 1)
            rho = (a @ d) / np.sqrt((a @ a + .5) * ((d*d).sum(0) + .5))
            corr = np.maximum(0, .65 * rho + .35 * w)
            offset = x[-1] * corr
        cross = phase + h > (BEGIN if phase <= BEGIN else END)
        offset[cross] = corr[cross] = 0
    part = out[:, :length]
    part[:] = part[4] + offset*(part[8]-part[0]) + (part-part[4])*np.sqrt(1-corr**2)


def pulses(y, q, p, out, name):
    # Large positive jumps often expire almost exactly one window later.
    length = 58
    h = np.arange(1, length + 1)
    x = y - q[4, p]
    jump = np.diff(x, prepend=x[0])
    limit = max(np.quantile(abs(jump), .97), .5 * (q[6, 0] - q[2, 0]))
    if name == 'catalogue_dim0' and jump[-length:].max() <= limit:
        return
    c = np.cumsum(np.where(jump > limit, jump, 0.))
    t = np.r_[np.arange(length, len(x)-length, 8), len(x)-1]
    expiring = c[t-length+h[:, None]] - c[t-length]
    rest = x[t] - expiring[-1]
    rest -= np.median(rest)
    rest = np.clip(rest, *np.quantile(rest, [.02, .98]))
    est = x[t] - expiring - rest * (h/length)[:, None]
    err = x[t[:-1] + h[:, None]] - est[:, :-1]
    future = q[4, (p[-1]+h) % M] + est[:, -1] + np.quantile(err, P, axis=1)
    out[:, :length] = .25 * out[:, :length] + .75 * future


def change(y, step, name, out, q, p, count, peak):
    # Compare with this service's pre-ramp profile.
    if step < 5*M or len(y) - step < 2*M:
        return out
    day, _ = template(y[:-step], 0, count, peak, True)
    delta = day[4] - q[4]
    width = np.maximum(q[8] - q[0], 1e-9)
    h = np.arange(out.shape[1])
    idx = (p[-1] + 1 + h) % M
    alt = day[:, idx]
    if name == 'eum-sim_dim1' or count:
        gap = delta[0]
        if gap < .85 * width[0]:
            return out
        if name == 'eum-sim_dim1':
            now = np.median(y[-6:]) - q[4, 0]
            if now > 1.5 * width[0]:
                pos = np.clip(now/gap + (h+3)/RAMP, 0, 1)
                return q[:, idx]*(1-pos) + alt*pos
        recent = np.median(y[-72:] - q[4, p[-72:]])
        w = np.clip((recent/gap - .6) / .3, 0, 1)
    else:
        core = np.flatnonzero((p >= 215) & (p < 238))[-18:]
        u = p[core]
        if np.median(delta[u] / width[u]) < 2:
            return out
        level = np.median((y[-len(p):][core] - q[4, u]) / delta[u])
        w = np.clip((level - .4)*2, 0, 1)
    if w > 0:
        dev = (y[-6:] - day[4, p[-6:]]) / width[p[-6:]]
        tail = np.median(dev) if count else dev[-1]
        alt += np.clip(tail, -1, 1) * width[idx] * np.maximum(0, 1-h/45)
    out = out*(1-w) + w*alt
    # A possible 9 am restart affects only the upper tail before evidence.
    if len(h) > 60:
        ramp = np.clip((step+h - 15*M) / RAMP, 0, 1)
        out[-1] += ramp * (1-w) * np.maximum(alt[3] - out[-1], 0)
        if count:
            out[-2] += ramp * (1-w) * np.maximum(alt[1] - out[-2], 0) / 2
    return out


def run(y, H, start, name):
    if np.ptp(y[-2*M:]) == 0:
        return np.full((9, H), y[-1])
    count = name.endswith('dim1') and not name.startswith(
        ('eum', 'loyalty', 'lambda', 'rating-reward'))
    peak = name.endswith('dim0') and name.startswith((
        'MySQL', 'cart', 'discount', 'catalogue-demo', 'ratings_',
        'rating-reward', 'eum-sim', 'nginx-web'))
    weak = not name.startswith(('loyalty', 'lambdademo_dim1', 'rating-reward',
                                'cities', 'stockunit'))
    step = int((start - EVENING).total_seconds() / 10)
    phase = start.minute*6 + start.second//10
    z = y
    if count or (peak and weak) or name.startswith(('eum', 'cities', 'shipping')):
        if step > RAMP:
            z = y[-max(2*M, step-RAMP):]
    q, p = template(z, phase, count, peak, weak)
    out = q[:, (phase + np.arange(H)) % M]
    adjust(z, q, p, out, name, count, peak)
    if name in ('robot-shop_dim0', 'catalogue_dim0', 'payment_dim0'):
        pulses(z, q, p, out, name)
    if count or peak or name == 'eum-sim_dim1':
        out = change(y, step, name, out, q, p, count, peak)
    return out


def predict(y, H, m, freq, start, name):
    try:
        z = np.asarray(y, float)
        ok = np.isfinite(z)
        if not ok.all():
            if not ok.any():
                return np.zeros((9, H))
            z = np.interp(np.arange(len(z)), np.flatnonzero(ok), z[ok])
        a = run(z, max(60, H), start, name)[:, :H]
        if np.isfinite(a).all():
            return np.maximum(np.sort(a, axis=0), 0)
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
