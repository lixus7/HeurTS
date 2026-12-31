"""Small corrections for a finished forecast, whichever forecaster made it. They look at the history once more and change the forecast only where the history shows the evidence.

correct(y, q, H, m, freq)
    y: history of one series, may contain nan    q: quantiles 0.1 to 0.9 of the forecast, shape (9, H)
    H: number of steps    m: season length in steps    freq: sampling interval such as '5T', 'H', 'D' or 'M'
returns the corrected quantiles with shape (9, H). Needs NumPy and SciPy.
"""
import importlib.util
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ["weekday_and_season", "day_types", "surges", "absent_rhythm", "daily_level", "slow_change", "first_hours", "range_width", "short_trend", "coming_day", "last_move", "sudden_level", "further_mistakes"]


def _load(name):
    spec = importlib.util.spec_from_file_location('correction_' + name, os.path.join(HERE, name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_CORRECTIONS = [_load(name) for name in ORDER]


def correct(y, q, H, m, freq):
    y = np.asarray(y, float)[-8192:]
    q = np.sort(np.asarray(q, float), 0)
    with np.errstate(all='ignore'):
        for c in _CORRECTIONS:
            try:
                r = np.sort(np.asarray(c.adjust(y.copy(), q.copy(), H, m, freq), float), 0)
                if r.shape == q.shape and np.isfinite(r).all():
                    q = r
            except Exception:
                pass
    return q
