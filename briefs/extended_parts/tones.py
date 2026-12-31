"""非整数周期部件，从 prog.py 原样抽出，可以整段拷走。只用 NumPy。

用法：z = _periodic(x, P)。x 是没有缺失的历史，P 是整数周期列表，只放历史里满 3 圈的，最多取最短的两个。
返回 None 就是没通过验收，照旧用整数周期。通过时 z(i) 给出第 i 步的周期部分（i 从 0 数，可以超过 len(x) 往后推）。
z 不含水平：先减掉 z，再给剩下的部分估水平和消退。

验收条件，缺一条都返回 None：
1. 历史至少 100 点。P 是空的也不要调用：没有整数周期可比，验收就没有对手。
2. 先减滑动平均，窗口两侧各为历史的十二分之一。转不满 10 圈的慢波不要。
3. 只用前三分之二找频率，每加一个正弦波，剩余能量要减少总能量的 1% 以上，最多 8 个。
4. 用它猜后三分之一。两边误差都先减掉自己的平均，再算平均绝对误差。
5. 对手有两类：全猜零，和按 P 里每个整数周期折叠（前三分之二里最近最多 14 圈，至少 3 圈）。误差要低于最好对手的 0.9 倍。
通过以后在全部历史上重新估一次。
"""
import numpy as np


def _basis(f, u):
    z = 2*np.pi*np.outer(f, u)
    return np.r_[np.cos(z), np.sin(z)]


def _ls(B, y, ridge):
    G = B @ B.T
    G.flat[::len(G)+1] += ridge*np.diag(G) + 1e-12
    return np.linalg.solve(G, B @ y)


def _smooth(x):
    n = len(x)
    w = max(4, n//12)
    i = np.arange(n)
    a, b = np.maximum(0, i-w), np.minimum(n, i+w+1)
    c = np.r_[0., x.cumsum()]
    return (c[b]-c[a])/(b-a)


def _tones(d, share):
    # A few pure tones with real-valued frequencies (cycles per step).
    n = len(d)
    u = np.arange(n)-n/2
    N = 1 << (4*n-1).bit_length()
    lo = -(-10*N//n)
    win = np.hanning(n)
    f, r, B = np.zeros(0), d, np.zeros((0, n))
    total = old = d @ d
    for _ in range(8):
        a = abs(np.fft.rfft(r*win, N))**2
        a[:lo] = 0
        j = int(a[:-1].argmax())
        if j <= lo:
            break
        l = np.log(a[j-1:j+2]+1e-30)
        s = np.clip(.5*(l[0]-l[2])/(l[0]-2*l[1]+l[2]-1e-12), -.5, .5)
        g = np.r_[f, (j+s)/N]
        B = np.r_[B, _basis(g[-1:], u)]
        q = d - _ls(B, d, .002) @ B
        if old - q @ q < share*total:
            break
        f, r, old = g, q, q @ q
    k = len(f)
    if not k:
        return None
    for _ in range(2):
        B = _basis(f, u)
        c = _ls(B, d, .002)
        slope = 2*np.pi*u*(c[k:, None]*B[:k] - c[:k, None]*B[k:])
        step = _ls(np.r_[B, slope], d - c @ B, .01)[2*k:]
        f = f + step.clip(-.3/n, .3/n)
    c = _ls(_basis(f, u), d, .002)
    return lambda i: c @ _basis(f, i-n/2)


def _periodic(x, P):
    # Accept tones only if a fit on the first two thirds predicts the last
    # third clearly better than folding at whole-number periods.
    n = len(x)
    m = 2*n//3
    if n < 100:
        return None
    d = x - _smooth(x)
    z = _tones(d[:m], .01)
    if z is None:
        return None
    i = np.arange(m, n)

    def miss(g):
        e = d[m:]-g
        return abs(e-e.mean()).mean()

    best = miss(0*i)
    for p in P:
        k = min(m//p, 14)
        if k > 2:
            best = min(best, miss(d[m-k*p:m].reshape(k, p).mean(0)[(i-m) % p]))
    return _tones(d, .01) if miss(z(i)) < .9*best else None
