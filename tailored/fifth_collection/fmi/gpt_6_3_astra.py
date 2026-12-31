"""Hourly wind speed quantiles for the Finnish stations, with UTC timestamps."""
import numpy as np
from scipy.special import ndtri
import base


_PROBS = np.arange(1, 10) / 10
_Z = ndtri(_PROBS)
_OFFSHORE = {"100932", "100997", "105392"}
_COAST = {"100683", "108020", "874863"}
# Approximate latitude bands for the daylight term.
_LAT = {
    "101044": 61, "101237": 61, "101291": 62, "101485": 63,
    "101636": 63, "101690": 64, "101826": 65, "137190": 67,
    "101939": 68, "101987": 68, "102047": 69,
}


def _calendar(start, offsets, name):
    day = start.timetuple().tm_yday - 1 + (start.hour + offsets) / 24
    # Use half of the card's seasonal adjustment. A few weeks of windy
    # weather can already account for much of the apparent autumn rise.
    months = base.CARD[name]["months"]
    mid = np.array([15.5, 45, 74.5, 105, 135.5, 166, 196.5, 227.5, 258, 288.5, 319, 349.5])
    season = np.exp(0.5 * np.interp(day, mid, months, period=365.25))

    # Surface mixing peaks a little after solar noon. It weakens as the
    # noon sun gets lower and disappears during polar night.
    dec = 23.44 * np.sin(2 * np.pi * (day - 80) / 365.25)
    sun = np.maximum(0, np.sin(np.deg2rad(90 - _LAT.get(name, 60) + dec)))
    bell = np.exp(-0.5 * ((np.arange(24) - 11.5) / 2.6)**2)
    mix = sun * (bell - bell.mean())[(start.hour + offsets) % 24]
    return season, mix


def _wind(y, H, start, name):
    n = len(y)
    good = np.flatnonzero(np.isfinite(y))
    if good.size < 96 or np.ptp(y[good]) == 0:
        raise ValueError("insufficient wind history or variation")
    season, mix = _calendar(start, np.arange(-n, H), name)
    x = y[good] / season[good]
    # Let the local climate change slowly, without chasing individual fronts.
    w = np.exp2((good - n) / (42 * 24))
    w /= w.sum()
    mean = w @ x
    sd = np.sqrt(w @ (x - mean)**2)

    # Regularize the station's midday contrast towards a weak effect on
    # the coast and no daytime heating effect on exposed islands.
    prior = 1.0
    if name in _OFFSHORE:
        prior = 0.0
    elif name in _COAST or name == "101939":  # Luosto is an exposed fell.
        prior = 0.4
    f = mix[good]
    ridge = 0.02
    slope = (w @ (f * (x - mean)) + ridge * prior * sd) / (w @ (f*f) + ridge)
    anomaly = x - slope * f

    # Smooth noisy sample quantiles but retain some skew at each station.
    order = np.argsort(anomaly)
    ranks = np.cumsum(w[order]) - 0.5 * w[order]
    empirical = np.interp(_PROBS, ranks, anomaly[order])
    center = w @ anomaly
    spread = np.sqrt(w @ (anomaly - center)**2)
    climate = 0.5 * (empirical + center + spread * _Z)

    # Condition on the last available wind, accounting for any missing
    # hours at the boundary. Restore the marginal variance at long leads.
    lead = np.arange(n, n + H) - good[-1]
    # An 18-hour decay gives about half the initial influence at 12 h.
    rho = np.exp(-lead / 18)
    location = climate[4] + rho * (anomaly[-1] - climate[4]) + slope * mix[n:]
    width = np.sqrt(1 - rho**2)
    q = location + (climate[:, None] - climate[4]) * width
    return np.maximum(q * season[n:], 0)


def predict(y, H, m, freq, start, name):
    try:
        q = _wind(np.asarray(y, dtype=float), H, start, str(name))
        if q.shape == (9, H) and np.isfinite(q).all():
            return q
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)
