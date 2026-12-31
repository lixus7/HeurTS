"""The forecasters of HeurTS in one place. Every forecast has the shape (9, H) and holds the quantiles 0.1 to 0.9.

general(y, H, m, freq)                                              one program for any series
tailored(y, H, m, freq, start, source, name, inside=None)           the average of the programs for one source
tailored_with_history(series, first, H, m, freq, per_day, start, source, name, inside=None)
                                                                    the programs that read all earlier values of a dataset

y is the history of one series and may contain nan. H is the number of steps to forecast, m the length of the season in steps,
and freq the sampling interval, such as "5T", "H", "D", "W", "M", "Q" or "A". docs/guide.md explains the other arguments.
"""
import functools
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _folder in ("tailored", os.path.join("forecasters", "refined")):
    sys.path.insert(0, os.path.join(_HERE, _folder))

import numpy.linalg  # noqa: E402, F401
import scipy.linalg  # noqa: E402, F401
import forecast as _tailored  # noqa: E402
import forecaster as _general  # noqa: E402
from threadpoolctl import ThreadpoolController  # noqa: E402

_threads = ThreadpoolController()


def _one_core(f):
    """The matrices are small, so NumPy is fastest on one core."""
    @functools.wraps(f)
    def run(*args, **kwargs):
        with _threads.limit(limits=1, user_api="blas"):
            return f(*args, **kwargs)
    return run


general = _one_core(_general.predict)
tailored = _one_core(_tailored.forecast)
tailored_with_history = _one_core(_tailored.forecast_with_history)

__all__ = ["general", "tailored", "tailored_with_history"]
