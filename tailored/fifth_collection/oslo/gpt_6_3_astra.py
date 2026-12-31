"""Seven-day departure counts for Oslo Bysykkel, starting on Sunday."""

import numpy as np
from scipy.special import ndtri
import base


_Z = ndtri(np.arange(1, 10) / 10.)[:, None]
_WEEKEND = np.array([0, 6])
# Central station and nearby stops, Skøyen and the Aker Brygge waterfront.
_HUBS = {"392", "527", "572", "1755", "2328", "6026"}


def _average(block, half_life):
    """Each row is a week, oldest first. Give no weight to missing days."""
    w = 2. ** (-np.arange(len(block) - 1, -1, -1) / half_life)
    ok = np.isfinite(block)
    return np.average(block[ok], weights=np.broadcast_to(w[:, None], block.shape)[ok])


def _adjust(y, start, name, q):
    # Use the same calendar as base. This puts recent weeks on a comparable
    # scale and lets us apply the holiday adjustments just once per estimate.
    z, _, restore = base._A.prepare(y, 7, 7, 'D', start, base.INDEX_TZ, base.CARD[name])
    weeks = z[-7 * min(len(z) // 7, 8):].reshape(-1, 7)
    work = weeks[:, 1:6]
    rest = weeks[:, _WEEKEND]
    if np.isfinite(work[-3:]).sum() < 6 or np.isfinite(rest).sum() < 4:
        return q

    # The weekday level can change much faster than the weekend contrast.
    level = _average(work, 1.)
    ratio = _average(rest, 3.) / _average(work, 3.)
    prior = .5 if str(name) in _HUBS else .75
    ratio = .5 * (np.clip(ratio, .15, 1.5) + prior)

    # Convert the pooled mean to a median under modest multiplicative noise.
    weather_cv = .25
    typical = level / np.sqrt(1 + weather_cv**2)
    local = np.full(7, typical)
    local[_WEEKEND] *= ratio
    if np.isfinite(z[-1]):
        # Saturday and Sunday can share weather and availability shocks.
        local[0] += .2 * (z[-1] - local[0])
    local = restore(np.tile(local, (9, 1)))[4]

    weight = np.full(7, .5)
    weight[_WEEKEND] = .8
    center = (1 - weight) * q[4] + weight * local

    # Poisson variation plus shared daily demand variation. Keep some of
    # base's station-specific spread and asymmetry, especially for holidays.
    sd = np.sqrt(center + (weather_cv * center)**2)
    spread = .7 * (sd * _Z + _Z**2 / 6.) + .3 * (q - q[4])
    return np.maximum(1., center + spread)


def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        if H == 7 and m == 7 and freq == 'D' and start.weekday() == 6 and len(y) >= 28:
            out = _adjust(np.asarray(y, float), start, name, q)
            if out.shape == (9, H) and np.isfinite(out).all():
                return np.sort(out, axis=0)
    except Exception:
        pass
    return q
