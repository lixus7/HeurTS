"""比利时站点气压。气压没有日历规律：头半天看势头，一两天后往气候平均退，三天后基本就是气候分布。
做法：给气压写一个均值、方差、相关都取自气候常识的高斯过程（幅度按当时的历史微调），再跟 base 七三开（base 三成）。"""
import numpy as np, base
Z = np.array([-1.2816, -.8416, -.5244, -.2533, 0., .2533, .5244, .8416, 1.2816])
# 站点海拔（米）和东南偏高的气候梯度（hPa，相对海岸）
ALT = {'6414': (25, .2), '6418': (10, 0.), '6434': (15, .2), '6438': (5, .3), '6439': (10, .4), '6447': (101, .6), '6455': (233, 1.), '6459': (157, .8), '6464': (21, .6), '6472': (296, 1.4), '6477': (39, 1.), '6484': (324, 1.7), '6494': (673, 1.7)}
O = dict(msl=1015.5, slow=4.5, syn=10.5, ls=36., sh=1., lsh=5., lslow=160., mu=1.5, K=30., skew=.08, w=.7, wid=1., tide=.4)

def clim(name, y):
    if name not in ALT: return float(np.nanmean(y)), False
    a, g = ALT[name]; return (O['msl']+g)*np.exp(-9.80665*a/(287.05*280.)), True

def m32(d, l): a = np.sqrt(3)*np.abs(d)/l; return (1+a)*np.exp(-a)

def cov(d, s):
    return s*s*(O['slow']**2*m32(d, O['lslow'])+O['syn']**2*m32(d, O['ls'])+O['sh']**2*m32(d, O['lsh']))+O['mu']**2

def scale(y, name):          # 一天的变化幅度跟气候常识比，按历史天数往 1 收
    d = y[144:]-y[:-144]; d = d[np.isfinite(d)]
    if len(d) < 144: return 1.
    N = len(d)/144; e = 2*(O['slow']**2*(1-m32(24, O['lslow']))+O['syn']**2*(1-m32(24, O['ls']))+O['sh']**2)
    return float(np.clip(np.sqrt((N*np.mean(d*d)/e+O['K']*(.9 if name == '6494' else 1.))/(N+O['K'])), .8, 1.2))

def tide(t):           # 大气半日潮：当地太阳时约 10 点、22 点最高；t 是 UTC 小时
    return O['tide']*np.cos(2*np.pi*(t+.3-9.9)/12)

def gp(y, H, name, h0=0.):
    y = np.asarray(y, float)[-144*80:]; n = len(y); mu, _ = clim(name, y); s = scale(y, name)
    k = np.unique(np.r_[np.arange(0, 36, 3), np.arange(36, 144*2, 9), np.arange(144*2, 144*10, 36), np.arange(144*10, n, 144)]); k = k[k < n]
    i = n-1-k; ok = np.isfinite(y[i]); i = i[ok]; t = (i-(n-1))/6.; x = y[i]-mu-tide(h0-1/6+t); f = np.arange(1, H+1)/6.
    A = cov(t[:, None]-t[None], s)+np.eye(len(t))*.03**2; B = cov(f[:, None]-t[None], s); W = np.linalg.solve(A, B.T).T
    m = mu+W@x+tide(h0-1/6+f); v = np.maximum(cov(0., s)-(W*B).sum(1), 1e-4); sd = np.sqrt(v)*O['wid']; r = (sd/np.sqrt(cov(0., s)))
    return m+sd*(Z[:, None]+O['skew']*r*(1-Z[:, None]**2))

def predict(y, H, m, freq, start, name):
    b = np.asarray(base.base(y, H, m, freq, start, name), float)
    try:
        g = gp(y, H, name, start.hour+start.minute/60); w = O['w']
        q = np.sort((1-w)*b+w*g, 0)
        return q if q.shape == (9, H) and np.isfinite(q).all() else b
    except Exception: return b
