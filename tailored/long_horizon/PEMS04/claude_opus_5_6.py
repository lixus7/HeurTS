"""PEMS04：两天半的历史里常常没有要预测的那种日子（平日/周六/周日）。
做法：手写三种日子的典型日内曲线，乘上本站水平，再用高斯过程（同钟点相关、同类日子更相关、同一天内短相关）从 720 步里学本站偏差，最后和 base 混合。"""
import datetime as dt, functools, numpy as np, base
from scipy.interpolate import PchipInterpolator
# 从历史里看出来的数（共 30 个）：曲线 24 个，假日 1 个，傍晚逐日走高 1 个，早晚高峰 4 个
K = np.arange(8)*3+1.5                                           # 等距节点，每 3 小时一个
V = np.array([[38, 101, 323, 281, 292, 333, 252, 129],           # 周一到周四，全体站平均流量（辆/5 分钟）
              [60, 56, 172, 299, 325, 318, 235, 170],            # 周六
              [60, 39, 107, 256, 308, 300, 228, 128]], float)    # 周日
HOL = dict.fromkeys([dt.date(2018, 1, 15), dt.date(2018, 2, 19)], .4)   # 马丁·路德·金日、总统日：周日占四成
EVE, AM, PM, ANTI, AMP = .035, 6, 17.5, .3, .5                    # 傍晚每天多 3.5%；早晚高峰钟点；早晚此消彼长、早高峰各站差别更大
# 方法本身的设置：高斯过程的幅度、尺度（小时）、稳健门槛，和 base 的份量
P = dict(rob=1.5, common=.35, kind=.25, day=.1, noise=.08, ell=1.2, tau=6., near=.3, far=.2)


@functools.lru_cache(None)
def curves():
    x = np.r_[K-24, K, K+24]; return [PchipInterpolator(x, np.log(np.tile(v, 3))) for v in V]


def curve(day, h):
    """这一天的典型曲线和它的类别（0 平日、1 周末、中间是假日）"""
    c = [np.exp(f(h)) for f in curves()]; w = day.weekday(); s = HOL.get(day)
    if s is not None: return (1-s)*c[0]+s*c[2], s
    if w < 5: c[0] = np.where((w == 4) & (h > 9), np.maximum(c[0], c[1]), c[0])*np.exp(EVE*(w-2)*np.clip((h-17)/3, 0, 1))
    return (c[1], 1.) if w == 5 else (c[2], 1.) if w == 6 else (c[0], 0.)


def grid(start, a, b, k):
    """第 a..b 步，每 k 步一格：绝对小时、钟点、典型曲线、类别、日号"""
    t0 = dt.datetime(start.year, start.month, start.day); off = (start-t0).total_seconds()/3600
    t = off+(np.arange(a, b, k)+(k-1)/2)/12; d = np.floor(t/24).astype(int); h = t-24*d; m = np.zeros(len(t)); s = np.zeros(len(t))
    for i in np.unique(d): j = d == i; m[j], s[j] = curve((t0+dt.timedelta(int(i))).date(), h[j])
    return t, h, m, s, d


def kern(A, B, p):
    t, h, _, s, d = A; u, g, _, r, e = B
    z = np.abs(h[:, None]-g); z = np.minimum(z, 24-z); R = np.exp(-.5*(z/p['ell'])**2); w = np.abs(t[:, None]-u)
    same = 1-np.abs(s[:, None]-r)
    pk = lambda h, c: np.exp(-((h-c)/3)**2)
    bump = lambda h, s: (pk(h, PM)/2-pk(h, AM))*(1-s)
    R = R*np.outer(1+AMP*pk(h, AM), 1+AMP*pk(g, AM))
    return .3**2+ANTI**2*np.outer(bump(h, s), bump(g, r))+p['common']**2*R+p['kind']**2*R*same+p['day']**2*np.exp(-w/p['tau'])


def gp(y, H, start, p=P, k=6):
    n = len(y)//k*k; x = y[-n:].reshape(-1, k).mean(1); A = grid(start, -n, 0, k); B = grid(start, 0, H, k)
    L = x.sum()/A[2].sum(); C = kern(A, A, p); D = kern(B, A, p); w = np.ones(len(x))
    for _ in range(3):
        mu = L*A[2]; v = p['noise']**2+1/np.maximum(mu, 1)/k*2; r = x/np.maximum(mu, 1e-9)-1
        a = np.linalg.solve(C+np.diag(v*w), r); z = v*w*a/np.sqrt(v); w = np.maximum(1, np.abs(z)/p['rob']) if p['rob'] else w; L *= float(np.clip(1+(C@a).mean(), .3, 3))
    f = mu.sum()/A[2].sum()*B[2]*(1+D@a)
    return np.maximum(np.interp(np.arange(H), np.arange(len(f))*k+(k-1)/2, f), 0)


def share(start, H):
    """base 的份量：头几个小时、日子类别没变时它很准；历史里缺这种日子时不用它"""
    s = grid(start, -576, H, 1)[3]; i = np.arange(H); f = s[576:]; a = np.abs(s[288+i % 288]-f) < .1; b = np.abs(s[i % 288]-f) < .1
    return np.maximum(P['near']*a*np.clip(2-i/48, 0, 1), P['far']*(a & b))


def predict(y, H, m, freq, start, name):
    b = base.base(y, H, m, freq, start, name)
    try:
        w = share(start, H); c = b.mean(0); q = np.sort(np.maximum(b-c+w*c+(1-w)*gp(np.asarray(y, float), H, start), 0), 0)
        return q if np.isfinite(q).all() and q.shape == (9, H) else b
    except Exception:
        return b
