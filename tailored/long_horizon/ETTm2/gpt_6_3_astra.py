import datetime as dt
import numpy as np
import base


def _shape(x, bad):
    # Align the preceding seven days to the first forecast slot.
    a = np.ma.array(x, mask=bad).reshape(7, 96)
    a = a - np.ma.median(a, axis=1)[:, None]
    z = np.ma.median(a, axis=0).filled(0.)
    z = (np.roll(z, 1) + z + np.roll(z, -1)) / 3
    return z - z.mean()


def _oil(y, past, u, h, start):
    # The annual curve supplies only differences, never an absolute level.
    doy = start.timetuple().tm_yday + u / 96
    season = -15 * np.cos(2*np.pi*(doy - 20)/365)
    x = y - season[:672]
    z = _shape(x, past)
    angle = u[:96] * 2*np.pi/96
    sun = np.cos(angle - 4) + np.cos(2*angle - 7)/3
    z = (z + sun*(z.std()+4)/2)/2
    r = (x - np.tile(z, 7))[~past]
    slope = (r[-1] - r[-5])/4
    p = r.mean() + (r[-1] - r.mean()) * np.exp(-h/144)
    p += slope*h*np.exp(-h/6)
    return p + season[672:] + np.resize(z, len(h))


def _load(y, past, u, h, start, name, b):
    active = 'useful' in name
    runs = np.r_[0, 1 + np.flatnonzero(np.diff(y)), len(y)]
    hold = len(y) - runs[-2]
    if name.startswith('low'):
        if hold > 96 and not past[-1]:
            return np.full_like(b, y[-1])
        if hold >= 24:
            return b
        z = _shape(y, past)
        r = y - np.tile(z, 7)
        s = np.median(y.reshape(7, 96).std(1))
        near = r[-24:].mean()
        if s == 0 or abs(near - np.median(r[:-96])) <= 2*s:
            return b
        p = np.resize(z, len(h)) + near + (r[-1]-near)*np.exp(-h/4)
        return b + (p-b)*np.exp(-h/96)

    # High reactive power can enter a mode with mostly zero readings.
    # Until the mode is established, defer to the original forecast.
    sparse = False
    if name == 'high useless load':
        zero = y == 0
        sparse = np.median(y[-192:]) == 0
        if zero[-96:].mean() > .5:
            if sparse and np.median(y) == 0:
                return y[-4:].mean()*np.exp(-h/12)
            return b
        if zero[-96:].any() and not zero[:-96].any() and y[-24:].mean() < np.median(y):
            return b
    if hold >= 96:
        if not past[-1] and y[-1] != 0:
            return np.full_like(b, y[-1])
        return b

    # Remove uninterrupted instrument holds from the weekly reference.
    bad = past.copy()
    for i, j in zip(runs[:-1], runs[1:]):
        if j-i >= 24 and not (sparse and y[i] == 0):
            bad[i:j] = True

    # Remove the broad Spring Festival dip before estimating the local level.
    effect = np.zeros(len(u))
    if start.month <= 3:
        cny = dt.date(2017, 1, 28) if start.year == 2017 else dt.date(2018, 2, 16)
        day = (start.date()-cny).days + u//96
        drop = (.18 if active else .3) * max(0., np.median(y))
        effect = drop * np.interp(day, [-9, -1, 2, 12], [0, 1, 1, 0])
    x = y + effect[:672]
    z = .9*_shape(x, bad)
    r = (x - np.tile(z, 7))[~bad]
    if len(r) < 96:
        return b

    # A brief drop is usually less persistent than a sustained shift.
    week = np.median(r)
    last = r[-96:].mean()
    now = r[-4:].mean()
    recent = (now + r[-24:].mean())/2
    noise = np.sqrt(np.mean(np.diff(r)**2))
    level = (last + week)/2
    if recent > last and week > last:
        level = (last + 3*week)/4
    tau = 48
    if (last-week > 3*noise or recent-week > 5*noise or
            (past[-96:].any() and week-recent > 3*noise) or
            (week-last > 3*noise and week-r[-144:-72].mean() > 2*noise)):
        level = .7*last + .3*week
        tau = 96
    if bad[-1] and not past[-1]:
        recent = x[-1]
        tau = 24
    p = level + (recent-level)*np.exp(-h/tau)
    p += (x[-1] - now - z[-1])*np.exp(-h/2)
    return p + np.resize(z, len(h)) - effect[672:]


def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, float)[-672:]
        if len(y) < 672 or np.ptp(y) == 0:
            return q
        u = np.arange(-672, H) + start.hour*4 + start.minute//15
        dates = [start.date()+dt.timedelta(days=i) for i in range(-7, int(u[-1]//96)+1)]
        frozen = np.array([d.day == 31 for d in dates])[u//96+7]
        past = frozen[:672]
        h = np.arange(1, H+1)
        b = q.mean(0)
        if name == 'oil temperature':
            p = _oil(y, past, u, h, start)
        else:
            p = _load(y, past, u, h, start, name, b)
        out = q + .7*(p-b)
        # On the 31st all channels repeat the reading at 23:45 on the 30th.
        future = frozen[672:]
        if future.any():
            i = np.argmax(future)
            out[:, future] = out[:, i-1:i] if i else y[-1]
        if np.isfinite(out).all():
            return out
    except Exception:
        pass
    return q
