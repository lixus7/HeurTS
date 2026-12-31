"""Two SciPy functions rewritten with NumPy, because the page does not load SciPy.

Six of the programs import uniform_filter1d and nnls. register() offers them under the usual names.
"""
import sys
import types
import numpy as np

PAD = {'reflect': 'symmetric', 'nearest': 'edge', 'wrap': 'wrap', 'mirror': 'reflect', 'constant': 'constant'}


def uniform_filter1d(input, size, axis=-1, output=None, mode='reflect', cval=0.0, origin=0):
    x = np.moveaxis(np.asarray(input, float), axis, -1)
    left = size // 2 + origin
    pad = [(0, 0)] * (x.ndim - 1) + [(left, size - 1 - left)]
    x = np.pad(x, pad, PAD[mode], **({'constant_values': cval} if mode == 'constant' else {}))
    # SciPy moves the window one step at a time. The same order of additions gives the same last digits.
    first = np.cumsum(x[..., :size], -1)[..., -1:]
    return np.moveaxis(np.cumsum(np.concatenate([first, x[..., size:] - x[..., :-size]], -1), -1) / size, -1, axis)


def nnls(A, b, maxiter=None):
    """Least squares with coefficients that are not negative, by Lawson and Hanson."""
    A, b = np.asarray(A, float), np.asarray(b, float)
    G, c = A.T @ A, A.T @ b
    n = len(c)
    x, on = np.zeros(n), np.zeros(n, bool)
    tol = 10 * max(A.shape) * np.spacing(1.0) * np.abs(A).sum(0).max()
    w = c.copy()
    for _ in range(maxiter or 3 * n):
        if on.all() or not (w[~on] > tol).any():
            break
        on[np.argmax(np.where(on, -np.inf, w))] = True
        while True:
            z = np.zeros(n)
            z[on] = np.linalg.lstsq(A[:, on], b, rcond=None)[0]
            low = on & (z <= 0)
            if not low.any():
                break
            step = (x[low] / (x[low] - z[low])).min()
            x += step * (z - x)
            on &= x > 1e-14 * max(1.0, np.abs(x).max())
            x[~on] = 0
            if not on.any():
                z = np.zeros(n)
                break
        x = z
        w = A.T @ (b - A @ x)
    return x, float(np.linalg.norm(A @ x - b))


def register():
    top = types.ModuleType('scipy')
    for name, f in (('ndimage', uniform_filter1d), ('optimize', nnls)):
        m = types.ModuleType('scipy.' + name)
        setattr(m, f.__name__, f)
        setattr(top, name, m)
        sys.modules['scipy.' + name] = m
    sys.modules['scipy'] = top
