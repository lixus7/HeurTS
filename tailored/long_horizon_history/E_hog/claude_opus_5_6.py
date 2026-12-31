"""hog：明尼阿波利斯的楼，多数跟着供暖走。先调 base，再把水平拉向这栋楼自己的常年曲线。
曲线的大小从 past 里算，手写的类型只当先验；日内形状只跟着水平放大一半。"""
import numpy as np, datetime as dt, base
from scipy.optimize import nnls

# 名字: (底噪占深冬的比例, 夏季制冷强度, 供暖门槛温度)。制冷强度 -1 = 只有制冷、没有供暖。只是先验
WARM = 13.
HEAT = (.22, 0, WARM)
KIND = {**dict.fromkeys(('office_001', 'office_008'), (.35, .8, WARM)), 'public_022': (.25, -1, WARM), 'office_004': (.8, 0, WARM),
        'education_009': (.05, 0, WARM), 'education_018': (.05, 0, 5.), **dict.fromkeys(('office_002', 'office_005', 'education_014'), (.4, 0, WARM))}
SKIP = ('lodging_000',)                       # 一开一停，跟季节无关
MEAN, SWING, COLD = 8., 16.5, 18              # 当地常年日均气温：年均、上下幅度（摄氏度）、最冷的日子
LAG, TC = 10, 14.                             # 制冷比气温晚十天（潮气、开学），门槛 14 度
TAU, LEFT, SHARE = 8., .5, .6                 # 偏差：天气那部分 8 天消退；一般留一半，供暖占比越高留得越少
GAM = .5                                      # 水平变几倍，日内起伏只变几倍的平方根
MEMO = {}

def soft(x, s): return s*np.logaddexp(0, x/s)
def temp(d): return MEAN-SWING*np.cos(2*np.pi*(d-COLD)/365.25)
def feats(d, T0):                             # 底噪、供暖（最冷那天 = 1）、制冷（最热那天约 1）
    return np.stack([np.ones_like(d), soft(T0-temp(d), 3)/soft(T0-MEAN+SWING, 3), soft(temp(d-LAG)-TC, 2)/soft(MEAN+SWING-TC, 2)], -1)
def doy(t, k): return (t-dt.datetime(t.year, 1, 1)).total_seconds()/86400+k

def learn(past):                              # 同一份历史只算一次，约 0.03 秒
    f = past['first']; D = {}; U = {}
    for n, v in past['series'].items():
        if n in SKIP: continue
        v = np.asarray(v, float); y = v[:len(v)//24*24].reshape(-1, 24).mean(1); d = doy(f[n] if isinstance(f, dict) else f, np.arange(len(y))+.5)
        r, c, T0 = KIND.get(n, HEAT); b0 = np.array([r, 0, 1-r] if c < 0 else [r, 1-r, c*(1-r)])
        F = feats(d, T0); p = F@b0; g = k = np.isfinite(y)
        for _ in range(3):                    # 该有供暖却几乎为零的日子是表停了，不算
            z = y[k].sum()/p[k].sum(); k = g & ((y > .1*z*p) | (p < .5))
        D[n] = d, y, F, b0, z, k
        if b0[1] >= .5 and c == 0: U[n] = np.where(k, (y/z-r)/(1-r), np.nan)
    L = min(map(len, U.values())); W = np.array([u[-L:] for u in U.values()]); g0 = np.isfinite(W).any(0)
    x = np.zeros(L); x[g0] = np.nanmedian(W[:, g0], 0)                  # 全园共同的冷暖，替代气温：今年偏暖不会被当成楼用得少
    B = {}
    for n, (d, y, F, b0, z, k) in D.items():
        h = feats(d[-L:], HEAT[2])[:, 1]; G = F[-L:].copy(); G[:, 1] = x*h[g0].sum()/x[g0].sum(); g = g0 & k[-L:]; t = y[-L:]; b = b0*z
        s = np.sqrt(10)*np.std((t-G@b)[g])+1e-3*z                       # 日子之间有关联，十天当一天算
        B[n] = (b+nnls(np.r_[G[g]/s, np.eye(3)/(.3*z)], np.r_[t[g]/s, b0/.3])[0])/2                         # 向先验收缩，再跟先验各占一半
    return B

def adjust(q, H, start, name, past):
    if past['key'] not in MEMO: B = learn(past); MEMO.clear(); MEMO[past['key']] = B
    b = MEMO[past['key']][name]; a = feats(doy(start, np.arange(-168, H)/24), KIND.get(name, HEAT)[2])@b
    was = a[:168].mean(); share = 1-b[0]/(was+1e-9)                     # 上周常年该有的水平，其中天气占几成
    lev = np.convolve(np.pad(q.mean(0), (12, 11), 'reflect'), np.ones(24)/24, 'valid')
    left = np.clip(LEFT-SHARE*(share-.5), 0, 1); e = .05*b.sum()
    new = np.maximum(a[168:]+(left+(1-left)*np.exp(-np.arange(H)/24/TAU))*(lev-was), 0)
    return np.maximum(new+(q-lev)*((new+e)/(np.maximum(lev, 0)+e))**GAM, 0)

def predict(y, H, m, freq, start, name, past):
    q = base.base(y, H, m, freq, start, name)
    if name in SKIP: return q
    try:
        p = np.sort(adjust(q, H, start, name, past), 0)
        return p if p.shape == q.shape and np.isfinite(p).all() else q
    except Exception: return q
