"""ETTm2：底子已能看 8192 步，日形和短期起伏全交给它，外面只加四件事。
1. 逢 31 号七条序列整天冻结在 30 号 23:45 的值上，1 号恢复（采集或填补造成）：历史里补好，预测里画平线。
2. 主负荷的水平往"常态"拉一部分。常态 = 最近 3、14、28 天日均值的中位数再平均：低谷多半几天就恢复，换了台阶也跟得上。
   无功会随补偿电容投切换台阶、不一定回来，所以拉得少。
3. 油温的水平往回归轨迹拉一部分：回多快由 past 里的分段小回归（每段 4 个系数）学来，再往季节曲线上的气候水平靠；
   跟"一天半左右回到最近 56 天常态"的简单轨迹各半，因为近来的常态可以跟全史不同。
4. 春节的负荷比例取自 past 里 2017 年那次。"""
import math, numpy as np, datetime as dt
import base
D, L, B = 96, 720, 48                        # 一天的点数；看得到的历史；油温水平分段的长度
USE, VAR, OIL = ('high useful load', 'middle useful load'), ('high useless load', 'middle useless load'), 'oil temperature'
W = {OIL: .6, **{n: .35 for n in USE}, **{n: .2 for n in VAR}}      # 拉多少；两条 low 照交底子
KS = (3, 14, 28)                             # 常态看几天
CNY = (dt.datetime(2017, 1, 28), dt.datetime(2018, 2, 16))        # 春节初一
WIN = (16, 96, 288, 672)                     # 油温的水平特征：最近 4 小时、1、3、7 天的平均
_M = {}


def _t(s, i): return s+dt.timedelta(minutes=15*int(i))


def _is31(s, a, b):                          # 从 s 数第 a..b-1 步是不是 31 号
    o = s.hour*4+s.minute//15; k = (np.arange(a, b)+o)//D; d0 = s.date()
    u = {j: (d0+dt.timedelta(int(j))).day == 31 for j in np.unique(k)}
    return np.array([u[j] for j in k], bool)


def _fill(y, bad):                           # 冻结的点换成前后各一天同一时刻的平均（只有一边就用一边）
    z = y.copy(); n = len(y)
    for i in np.flatnonzero(bad):
        v = [y[j] for j in (i-D, i+D) if 0 <= j < n and not bad[j]]
        if v: z[i] = np.mean(v)
    return z


def _frozen(y, bad):                         # 这些 31 号真的冻结了吗
    return bad.any() and np.abs(np.diff(y)[bad[1:] & bad[:-1]]).max(initial=0) < 1e-6


def _first(past, name): F = past['first']; return F[name] if isinstance(F, dict) else F


def _season(s, k):                           # 油温一年的起伏：振幅 15 度，7 月底最热
    x = s.timetuple().tm_yday+s.hour/24+s.minute/1440+np.asarray(k)/D
    return 15*np.cos(2*math.pi*(x-208)/365.25)


def _daily(past, name):                      # 从零点对齐的整天
    F = _first(past, name); g = -(F.hour*4+F.minute//15) % D; F = _t(F, g)
    s = np.asarray(past['series'][name], float)[g:]; s = s[:len(s)//D*D]
    return F, _fill(s, _is31(F, 0, len(s)))


def _shape(d):                               # 日形：每个时刻先截掉两头再平均
    d = d-d.mean(1, keepdims=True); q = np.mean(np.clip(d, *np.quantile(d, [.1, .9], 0)), 0); return q-q.mean()


def _oil(past):                              # 油温：日形、气候水平、每半天一段的回归（重复加权的稳健岭回归）
    F, s = _daily(past, OIL); n = len(s); sh = _shape(s[-56*D:].reshape(-1, D)); x = s-np.tile(sh, n//D)-_season(F, np.arange(n))
    c = np.r_[0, np.cumsum(x)]; I = np.arange(L, n-L+1, 29); m = lambda a, w: (c[a]-c[a-w])/w; sd = s.std()+1e-9
    md = np.median([m(I-D*j, D) for j in range(7)], 0); A = np.stack([m(I, w)-md for w in WIN], 1)/sd; C = []
    for j in range(L//B):
        y = (m(I+B*(j+1), B)-md)/sd; w = np.ones(len(A))
        for _ in range(8):
            G = (A*w[:, None]).T@A; b = np.linalg.solve(G+.005*np.trace(G)*np.eye(4), (A*w[:, None]).T@y)
            r = np.abs(y-A@b); w = 1/np.maximum(r, np.median(r)+1e-6); w /= w.max()
        C.append(b)
    return dict(F=F, x=x, sh=sh, clim=np.median(x), C=np.array(C))


def _cny(past):                              # 2017 春节前后每天的水平，除以节前节后平常水平的连线
    F, s = _daily(past, USE[1]); d = s.reshape(-1, D).mean(1); i = round((CNY[0]-F).total_seconds()/86400)
    if i < 21 or i+27 > len(d): return None
    a, b = np.median(d[i-21:i-7]), np.median(d[i+13:i+27]); k = np.arange(-14, 20)
    r = np.array([np.median(d[i+j-1:i+j+2]) for j in k])/np.interp(k, [-14, 20], [a, b])
    return k+.5, np.where((k >= -7) & (k < 13), np.minimum(r, 1), 1)


def _get(past, f):                           # 同一份 past 只算一次；换了新的就扔掉旧的
    if past['key'] not in _M: _M.clear(); _M[past['key']] = {}
    M = _M[past['key']]
    if f not in M: M[f] = f(past)
    return M[f]


def _holiday(h, s, a, b):
    g = np.ones(b-a)
    if h is not None:
        for c in CNY: g = g*np.interp((s-c).total_seconds()/86400+np.arange(a, b)/D, *h, left=1, right=1)
    return g


def _smooth(e):                              # 一天宽的滑动平均
    c = np.cumsum(np.r_[0, np.full(D//2, e[:D].mean()), e, np.full(D//2, e[-D:].mean())]); return (c[D:D+len(e)]-c[:len(e)])/D


def _load(z, H, start, name, past):          # 主负荷的常态水平，乘上春节比例
    h = _get(past, _cny); s = np.asarray(past['series'][name], float); e = round((start-_first(past, name)).total_seconds()/900)-len(z); a = max(0, e-KS[-1]*D)
    x = np.r_[_fill(s[a:e], _is31(start, a-e-len(z), -len(z))), z]; x = x/_holiday(h, start, -len(x), 0)
    d = x[len(x) % D:].reshape(-1, D).mean(1); return np.mean([np.median(d[-k:]) for k in KS])*_holiday(h, start, 0, H)


def _temp(z, H, start, past):                # 油温的水平轨迹
    o = _get(past, _oil); n = len(z); p = start.hour*4+start.minute//15; k = np.arange(-n, 0); x = z-_season(start, k)-o['sh'][(k+p) % D]
    md = np.median(x[-7*D:].reshape(7, D).mean(1)); lv = md+o['C']@(np.array([x[-w:].mean() for w in WIN])-md); t = np.arange(len(lv))
    lv = lv+.6*(1-np.exp(-(t+.5)/6))*(o['clim']-lv); h = np.arange(H)
    e = round((start-o['F']).total_seconds()/900)-n; r = np.r_[o['x'][max(0, e+n-56*D):e], x]; c = np.median(r[len(r) % D:].reshape(-1, D).mean(1))
    return .5*np.interp(h, t*B+B/2, lv)+.5*(c+(x[-D:].mean()-c)*np.exp(-(h+.5)/D/1.5))+_season(start, h)


def _run(y, H, m, freq, start, name, past):
    bad = _is31(start, -len(y), 0); z = _fill(y, bad) if _frozen(y, bad) else y
    q = base.base(z, H, m, freq, start, name)
    if name in W and len(z) >= 7*D and np.ptp(z[-D:]) > 1e-6:       # 最近一天纹丝不动是传感器卡死，不拉
        lv = _temp(z, H, start, past) if name == OIL else _load(z, H, start, name, past)
        q = q+W[name]*(1-np.exp(-np.arange(1, H+1)/48))*(lv-_smooth(q.mean(0)))
    f = _is31(start, 0, H)
    if f.any() and (z is not y or not (f[0] and bad[-1])):
        a = int(np.argmax(f)); b = a+int(f[a:].sum()); q[:, a:b] = y[-1] if a == 0 else q[:, a-1:a]
    return q


def predict(y, H, m, freq, start, name, past):
    y = np.asarray(y, float)
    try:
        q = np.sort(np.asarray(_run(y, H, m, freq, start, name, past), float), 0)
        if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception: pass
    return base.base(y, H, m, freq, start, name)
