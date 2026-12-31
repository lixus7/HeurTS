"""uscrn 每小时气温。base 只见过几十天历史，不知道这个站“常年这时候该几度、这时候天气一般晃多大”。
这里写一份“常年值 + 会消退的距平 + 近期日变化（随日照收窄）”的预报，再跟 base 按步数掺。"""
import math, datetime as dt, numpy as np, base
from scipy.stats import norm
# 站名: 纬度, 经度, 常年月均温 9 月到次年 1 月（凭气候常识，约 1991-2020），日均温的逐日起伏（标准差）10、11、12 月
ST = {
 '1001': (48.3, -105.1, (14.5, 6.0, -2.5, -9.0, -10.5), (5.0, 6.5, 8.0)),
 '1008': (65.0, -147.5, (6.0, -3.5, -13., -15.5, -17.), (5.0, 8.0, 9.5)),
 '1014': (40.8, -104.8, (16.0, 8.7, 2.5, -2.3, -2.0), (4.8, 5.5, 6.0)),
 '1022': (43.2, -116.8, (16.5, 9.5, 3.0, -1.5, -1.0), (4.0, 4.3, 4.5)),
 '1028': (38.1, -84.7, (20.5, 14.0, 7.5, 3.0, 0.7), (4.8, 5.3, 5.7)),
 '1035': (47.0, -67.9, (13.0, 6.3, -0.3, -7.0, -11.), (4.5, 5.0, 6.3)),
 '1041': (43.2, -70.9, (16.0, 9.7, 4.0, -1.0, -4.0), (4.2, 4.7, 5.2)),
 '1050': (37.2, -120.9, (22.0, 17.2, 11.2, 7.7, 8.0), (3.0, 2.7, 2.8)),
 '1106': (39.0, -114.2, (16.5, 10.0, 3.5, -1.2, -1.0), (4.7, 4.7, 4.7)),
 '1114': (44.1, -90.2, (16.0, 9.0, 1.5, -5.0, -8.5), (4.8, 5.5, 6.5)),
 '1120': (30.8, -81.5, (26.0, 21.7, 16.5, 13.3, 11.7), (3.3, 4.0, 4.5)),
 '1129': (35.8, -91.8, (22.0, 15.5, 9.0, 4.5, 3.0), (4.7, 5.2, 5.3)),
 '1142': (39.9, -93.1, (19.0, 12.5, 5.5, -0.5, -3.0), (5.0, 5.8, 6.2)),
 '1233': (47.5, -123.8, (14.5, 10.2, 6.5, 4.3, 4.6), (2.4, 2.8, 3.0)),
 '1346': (38.0, -78.5, (21.0, 14.8, 9.2, 4.7, 2.3), (4.3, 4.7, 5.0)),
 '1446': (45.7, -99.1, (16.0, 7.7, -0.5, -7.5, -10.), (5.0, 6.3, 7.3)),
 '1508': (37.8, -119.8, (15.5, 10.5, 5.5, 2.0, 2.3), (5.0, 4.7, 4.5)),
 '1532': (41.8, -119.6, (13.0, 6.7, 1.0, -3.0, -2.7), (5.0, 5.0, 5.0)),
 '1613': (35.8, -112.3, (17.5, 11.0, 5.0, 0.5, 0.7), (4.0, 4.2, 4.3)),
 '1787': (55.0, -131.6, (12.0, 8.2, 4.3, 2.3, 1.9), (2.3, 3.0, 3.5)),
 '1794': (64.1, -149.0, (5.5, -3.5, -11.5, -13.5, -15.), (5.5, 8.0, 9.5)),
 '1801': (59.3, -158.6, (9.0, 2.5, -4.0, -7.5, -9.0), (4.5, 6.5, 7.5)),
}
O = dict(warm=.7, n0=90., phi=.72, cold=.78, tau=.5, sun=.7, half=14., w=(.3, .8), sdmix=.2, lev=1.2)
COLD = ('1008', '1794', '1801')                                                    # 阿拉斯加内陆、西南：冬天逆温和冷空气赖着不走，消退慢
Z = norm.ppf(np.arange(1, 10)/10)

def _doy(start, a, b):                      # 以 2026-01-01 为 0 的天数
    return (start-dt.datetime(2026, 1, 1)).total_seconds()/86400+(np.arange(a, b)+.5)/24
def _clim(t, v):                            # 月均 -> 平滑日值（月中点 9/15 10/16 11/15 12/16 1/16）
    from scipy.interpolate import PchipInterpolator
    x = np.array([257.5, 288.5, 319., 349.5, 380.5]); return PchipInterpolator(x, v, extrapolate=True)(np.clip(t, 250, 385))
def _sun(t, lat, lon):                      # 太阳高度正弦（逐小时）
    d = np.deg2rad(-23.44)*np.cos(2*np.pi*(t+10)/365.25); g = 2*np.pi*(t-81)/365.25; eq = 9.87*np.sin(2*g)-7.53*np.cos(g)-1.5*np.sin(g)
    a = np.deg2rad(15*((t % 1)*24+lon/15+eq/60-12)); la = np.deg2rad(lat); return np.maximum(np.sin(la)*np.sin(d)+np.cos(la)*np.cos(d)*np.cos(a), 0)

def own(y, H, start, name, o=O):
    lat, lon, mon, sdm = ST[name]; n = len(y); t = _doy(start, -n, H)
    c = _clim(t, mon)+o['warm']; x = y-c[:n]; g = np.isfinite(x); x = np.interp(np.arange(n), np.flatnonzero(g), x[g]); hr = np.arange(-n, H) % 24
    N = n//24; D = x[n-24*N:].reshape(N, 24); dm = D.mean(1)                        # 每天（以起点为界往回数）的距平
    # 日变化：近期加权平均，再按日照的日变化幅度折算
    S = _sun(t, lat, lon); amp = lambda i: np.std(S[i:i+24])
    A = np.array([amp(n-24*(N-i)) for i in range(N)]); w = .5**(np.arange(N)[::-1]/o['half'])
    ramp = (np.arange(24)-11.5)/24; dd = np.gradient(dm) if N > 1 else np.zeros(N)
    R = D-dm[:, None]-dd[:, None]*ramp; P = (w[:, None]*R).sum(0)/w.sum(); a0 = (w*A).sum()/w.sum()
    fa = np.array([amp(min(n+24*(i//24), n+H-24)) for i in range(H)]); prof = P[np.arange(H) % 24]*((fa+.03)/(a0+.03))**o['sun']
    # 距平：慢的部分（近几周平均，往常年值收），快的部分按天消退
    ph = o['cold'] if name in COLD else o['phi']; u = .5**(np.arange(N)[::-1]/40); L = N/(N+o['n0'])*(u*dm).sum()/u.sum()   # 历史越长越信它：也顺带校正常年值记错的部分
    r24 = x[-24:]-P; e = r24.mean(); last = r24[-3:].mean(); lead = (np.arange(H)+.5)/24
    f = L+(e-L)*ph**(lead+.5)*(1-np.exp(-lead/o['tau']))+(last-L)*ph**lead*np.exp(-lead/o['tau']); mid = c[n:]+prof+f
    # 宽窄：逐日起伏取常识和历史的几何平均；同一小时在一天里的零碎误差另加
    tm = t[n:]; s0 = np.interp(tm, [288.5, 319., 349.5], sdm); sh = np.std(dm-np.polyval(np.polyfit(np.arange(N), dm, 1), np.arange(N))) if N > 6 else s0[0]
    r = sh/np.interp(t[max(0, n-24*N//2)], [288.5, 319., 349.5], sdm); r = np.clip(r, .6, 1.6)**o['sdmix']; sd = s0*r
    hs = np.std(R-P); v = (sd**2+o['lev']**2)*(1-ph**(2*lead))+hs**2*(1-np.exp(-lead/.15))
    return mid+Z[:, None]*np.sqrt(v)

def predict(y, H, m, freq, start, name, o=O):
    b = base.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, float)
        if name not in ST or freq.upper() != 'H' or np.isfinite(y[-240:]).sum() < 120: return b
        with np.errstate(all='ignore'): q = own(y, H, start, name, o)
        lead = (np.arange(H)+.5)/24; w = o['w'][0]+(o['w'][1]-o['w'][0])*np.clip(lead/3, 0, 1); q = np.sort((1-w)*b+w*q, 0)
        return q if q.shape == (9, H) and np.isfinite(q).all() else b
    except Exception: return b
