"""hog：明尼阿波利斯的楼，读数冬高夏低，跟着供暖走。先调 base，再按气候常年值改水平。"""
import numpy as np, datetime as dt, base

# 名字: (底噪占深冬的比例, 夏季制冷强度, 供暖门槛温度)。制冷强度 -1 = 只有制冷、没有供暖
HEAT = (.22, 0., 13.)
KIND = {'office_001': (.35, .8, 13.), 'office_008': (.35, .8, 13.), 'public_022': (.25, -1., 13.), 'office_004': (.8, 0., 13.),
        'education_009': (.05, 0., 13.), 'education_018': (.05, 0., 5.), **dict.fromkeys(('office_002', 'office_005', 'education_014'), (.4, 0., 13.))}
SKIP = ('lodging_000',)                       # 一开一停，跟季节无关

def soft(x, s): return s*np.logaddexp(0, x/s)
def temp(d): return 8-16.5*np.cos(2*np.pi*(d-18)/365.25)          # 当地常年日均气温（摄氏度），一月中最冷
def load(d, r, c, T0):                        # 随天气走的那部分，深冬 = 1-r
    h = soft(T0-temp(d), 3)/soft(T0+8.5, 3); k = soft(temp(d)-17, 2)/soft(8., 2)
    return (1-r)*(k if c < 0 else h+c*k)

def adjust(q, y, H, start, name):
    r, c, T0 = KIND.get(name, HEAT); m = base.SCALE[name][0]      # 考前一年的均值
    d = (start-dt.datetime(start.year, 1, 1)).total_seconds()/86400+np.arange(-168, H)/24
    z = m/(r+load(np.arange(365)+.5, r, c, T0).mean()); w = z*load(d, r, c, T0); a = z*r+w
    past = a[:168].mean(); share = w[:168].mean()/past            # 上周常年该有的水平，其中天气占几成
    b = q.mean(0); lev = np.convolve(np.pad(b, (12, 11), 'reflect'), np.ones(24)/24, 'valid')
    keep = 1-(.05+.75*share)*(1-np.exp(-np.arange(H)/150))        # 天气造成的偏差会消退，楼自己的偏差会留下
    new = np.maximum(past+.9*(a[168:]-past)+keep*(lev-past), 0); e = .1*m
    return np.maximum(q, 0)*new/(lev+e)+new*e/(lev+e)

def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    if name in SKIP: return q
    try:
        p = np.sort(adjust(q, y, H, start, name), 0)
        return p if p.shape == q.shape and np.isfinite(p).all() else q
    except Exception: return q
