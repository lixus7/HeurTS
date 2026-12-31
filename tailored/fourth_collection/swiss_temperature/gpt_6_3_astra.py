"""SwissMetNet 10-minute temperatures. All observation times are UTC."""
import base
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import ndtri


# Rough November climate priors in Celsius, estimated by region and elevation.
# These are deliberately coarse, not measurements or station normals.
_NOV = dict(ABO=2.5, ARO=1, BIA=7.5, BOL=4, CDM=2, CHU=7,
            CRM=6, EGH=-5, FAH=5.5, GIH=6, GRE=6, HAI=5,
            KOP=5.5, LUZ=6, MOA=5.5, MVE=3, PAY=5.5, PSI=6,
            RUE=5.5, SCU=2.5, SPF=4.5, THU=5.5, VIO=4, ZER=1)
_HIGH = {'ABO', 'ARO', 'CDM', 'EGH', 'MVE', 'SCU', 'ZER'}
_Z = ndtri(np.arange(1, 10)/10)[:, None]
_HOURS = np.arange(144)/6


def _solar(day):
    """Approximate solar clock at 47 N, 8 E and relative daily irradiation."""
    g = 2*np.pi*(day-1)/365.25
    dec = .409*np.sin(2*np.pi*(day-80)/365.25)
    angle = np.arccos(-np.tan(np.deg2rad(47))*np.tan(dec))
    noon = 12 - 8/15 - 3.82*(.000075 + .001868*np.cos(g) - .032077*np.sin(g)
                            - .014615*np.cos(2*g) - .040849*np.sin(2*g))
    energy = np.cos(dec)*(np.sin(angle)-angle*np.cos(angle))
    half = angle*12/np.pi
    ticks = np.column_stack((0*day, noon-half, noon+2, noon+half, 24+0*day))
    return ticks, energy


def _profiles(a, day):
    # Use days as replicates, aligned by sunrise, afternoon peak and sunset.
    n = len(a)
    ticks, energy = _solar(day)
    d = a - a.mean(1, keepdims=True)
    aligned = np.array([np.interp(np.interp(_HOURS, ticks[n], clock), _HOURS, row)
                        for clock, row in zip(ticks[:n], d)])
    w = np.exp(np.arange(-n, 0)/18)
    w /= w.sum()
    # Daytime heating weakens as the days shorten.
    scale = np.sqrt(energy/energy[n])
    prof = gaussian_filter1d((w/scale[:n]) @ aligned, 3, mode='wrap')
    curve = np.array([np.interp(np.interp(_HOURS, clock, ticks[n]), _HOURS, prof)
                      for clock in ticks[n:]])
    return .95 * scale[n:, None] * (curve - curve.mean(1, keepdims=True))


def model(y, H, start, name):
    n = len(y)//144
    a = y[-n*144:].reshape(n, 144)
    day = start.timetuple().tm_yday - 1 + np.arange(-n, (H+143)//144) + .5
    mon = base.CARD[name]['months']
    # Express daily means on a common November basis using the supplied calendar.
    season = 1.1*(np.interp(day, [258, 288.5, 319, 349.5, 380.5],
                            mon[[8, 9, 10, 11, 0]]) - mon[10])
    residual = a - season[:n, None]
    climate = .65*_NOV[name] + .35*residual.mean()
    profile = _profiles(a, day)
    t = (np.arange(H)+1)/6
    hour = np.arange(H)%144
    level = climate + np.interp(t/24, np.arange(len(day))-n+.5, season)

    # At night the current reading is most informative. Once the sun rises,
    # blend in the last 24 h, then let the weather anomaly decay over days.
    current = .5*y[-1] + .5*y[-3:].mean()
    now = current - profile[0, 0] - level[0]
    recent = residual[-1].mean() - climate
    mix = .6*np.clip((t-5)/7, 0, 1)
    anomaly = (now + mix*(recent-now))*np.exp(-t/48)
    median = level + profile.ravel()[:H] + anomaly

    # Pool same-hour variability with a regional prior for short records.
    prior = 4.1 if name in _HIGH else 3.4
    var = gaussian_filter1d(residual.var(axis=0, ddof=1), 6, mode='wrap')
    weight = n/(n+30)
    variance = weight*var[hour] + (1-weight)*prior**2
    variance *= -np.expm1(-t/22)
    # Morning warming depends on cloud cover. Its timing is especially
    # uncertain on day one, even when the preceding night is well predicted.
    variance += 3*np.exp(-.5*((t-13)/3.5)**2)
    return median + _Z*np.sqrt(variance)


def predict(y, H, m, freq, start, name):
    try:
        x = np.asarray(y, float)
        good = np.isfinite(x)
        if len(x) >= 7*144 and good.mean() > .9 and good[-6:].any():
            if not good.all():
                x = np.interp(np.arange(len(x)), np.flatnonzero(good), x[good])
            result = model(x, H, start, name)
            if result.shape == (9, H) and np.isfinite(result).all():
                return result
    except Exception:
        pass
    return base.base(y, H, m, freq, start, name)

