"""加拿大 21 个气候站的每小时气温：base 之上，加气候常年值的回归、昼夜幅度随季节收缩、冬季天气起伏的宽度。"""
import datetime as dt, math
import numpy as np
import base as B

# 常识：各站常年（约 1991-2020 年的气候）月平均气温 [九,十,十一,十二,一月]；天气尺度日均温标准差 [十,十一,十二,一月]；纬度；经度
N = {
 '1015630': ((14.6, 10.0, 5.9, 3.4, 3.6), (2.7, 3.3, 3.4, 3.4), 48.8, -123.7),
 '1057051': ((13.2, 9.6, 6.4, 4.6, 4.4), (2.2, 2.7, 3.0, 3.0), 53.3, -131.8),
 '1096454': ((10.4, 4.8, -1.9, -6.8, -7.2), (3.7, 5.8, 7.3, 7.6), 53.9, -122.8),
 '1128582': ((14.4, 7.9, 2.0, -2.2, -2.2), (3.2, 4.2, 4.8, 5.0), 50.2, -119.2),
 '119BLM0': ((7.2, 0.9, -8.2, -13.0, -14.8), (4.2, 7.2, 8.4, 9.0), 58.4, -130.0),
 '2202102': ((8.3, -0.8, -14.8, -21.4, -23.6), (4.3, 7.5, 8.2, 8.5), 61.8, -121.2),
 '3012209': ((12.0, 5.5, -2.9, -8.7, -9.6), (4.3, 6.5, 7.6, 7.9), 53.6, -113.5),
 '3044923': ((13.0, 6.0, -2.0, -7.9, -8.7), (4.9, 6.9, 8.2, 8.4), 49.1, -110.5),
 '4018642': ((11.8, 4.3, -5.2, -12.0, -14.0), (4.6, 6.3, 7.6, 7.8), 51.7, -105.4),
 '4057165': ((12.0, 4.4, -5.0, -11.9, -13.9), (4.5, 6.3, 7.6, 7.8), 52.2, -106.7),
 '5013117': ((10.5, 3.3, -5.8, -13.3, -16.5), (4.4, 6.0, 7.5, 7.8), 50.7, -99.9),
 '5032951': ((13.0, 5.9, -3.3, -12.3, -16.3), (4.1, 5.4, 7.0, 7.2), 50.7, -96.6),
 '6092920': ((15.1, 9.0, 3.2, -2.5, -7.0), (3.8, 4.2, 5.0, 5.6), 45.9, -82.6),
 '6137154': ((17.5, 11.3, 5.1, -0.1, -3.2), (4.3, 4.6, 5.0, 5.4), 42.4, -81.9),
 '7014160': ((14.9, 8.3, 1.9, -5.2, -10.0), (4.2, 4.9, 6.2, 7.0), 45.8, -73.4),
 '7043BP9': ((9.8, 6.3, 1.2, -4.3, -8.7), (2.7, 3.7, 5.2, 5.8), 48.1, -69.6),
 '7063370': ((12.2, 5.7, -1.3, -9.2, -14.3), (4.0, 4.9, 6.9, 7.8), 48.4, -71.2),
 '8101605': ((14.2, 7.9, 2.1, -4.3, -8.4), (4.1, 4.9, 6.2, 6.9), 45.9, -66.6),
 '8204909': ((14.2, 9.4, 4.6, -0.4, -4.0), (3.0, 3.6, 4.3, 4.8), 47.2, -60.1),
 '8401298': ((12.7, 7.4, 2.9, -1.9, -5.2), (3.6, 4.1, 4.6, 5.0), 48.95, -57.95),
 '8502799': ((8.4, 2.8, -2.9, -10.2, -15.8), (3.2, 4.4, 6.0, 6.8), 56.55, -61.7),
}
MID = np.array([258., 288.5, 319., 349.5, 380.5])
Z = np.array([-1.2816, -.8416, -.5244, -.2533, 0, .2533, .5244, .8416, 1.2816])
# w1 气候模型最多占几成；half 份额随步数上升的快慢（天）；rho 距平每天留下几成；n0 本季偏差的收缩（天）；wide 宽度听气候的份额
OPT = dict(w1=.8, half=2.5, rho=.66, n0=30., wide=.7)


def doy(start, i):
    d = (start-dt.datetime(start.year, 1, 1)).total_seconds()/86400+(np.asarray(i, float)+.5)/24
    return np.where(d < 200, d+365, d)


def curve(v, d):                                        # 过各月中点的平滑曲线（保形三次插值）
    from scipy.interpolate import PchipInterpolator
    x = MID[-len(v):]; return PchipInterpolator(x, v, extrapolate=True)(np.clip(d, x[0], x[-1]))


def noon(lat, d):                                       # 晴空日总辐射（相对值），昼夜温差部分跟着它走
    de = -.4093*np.cos(2*np.pi*(np.asarray(d)+10)/365.25); la = math.radians(lat)
    h = np.arccos(np.clip(-np.tan(la)*np.tan(de), -1, 1)); return h*np.sin(la)*np.sin(de)+np.cos(la)*np.cos(de)*np.sin(h)


def model(y, H, start, name, o=OPT):
    """气候模型：常年曲线 + 本季偏差 + 逐日衰减的当前距平 + 昼夜形状。返回 中位数、天气标准差"""
    t, s, lat, lon = N[name]; n = len(y); di = doy(start, np.arange(-n, 0)); dH = doy(start, np.arange(H))
    c, cH = curve(t, di), curve(t, dH); r = y-c
    # 昼夜形状：近 28 天，按辐射归一（65% 随辐射、35% 不变）
    f = lambda d: .35+.65*noon(lat, d)/noon(lat, 288.); hr = (np.arange(-n, 0)) % 24
    k = min(n//24, 28); R = r[n-24*k:].reshape(k, 24); g = np.isfinite(R).mean(1) > .7; R = R[g]; F = f(di[n-24*k:].reshape(k, 24)[g].mean(1))
    D = R-np.nanmean(R, 1, keepdims=True); shp = np.nansum(D*F[:, None], 0)/np.sum(np.isfinite(D)*F[:, None]**2, 0)
    ft = np.fft.rfft(shp); ft[4:] = 0; shp = np.fft.irfft(ft, 24); shp -= shp.mean()
    x = r-shp[hr]*f(di); dayH = shp[np.arange(H) % 24]*f(dH)
    # 本季偏差：全部历史的平均距平，向 0 收缩；离得越远的天越轻
    age = np.arange(n, 0, -1)/24; w = np.exp(-age/45)*np.isfinite(x); b = np.nansum(w*np.nan_to_num(x))/(w.sum()+o['n0']*24)
    a = np.nanmean(x[-24:]) if np.isfinite(x[-24:]).sum() > 5 else b
    lead = (np.arange(H)+.5)/24; med = cH+b+dayH+(a-b)*o['rho']**(lead+.5)
    sd = curve(s, dH)*np.sqrt(1-o['rho']**(2*(lead+.35))); return med, np.sqrt(sd**2+1.0**2), lead


def predict(y, H, m, freq, start, name, o=OPT, q=None):
    y = np.asarray(y, float)
    if q is None: q = np.asarray(B.base(y, H, m, freq, start, name), float)
    try:
        if name not in N or np.isfinite(y).sum() < 120: return q
        med, sd, lead = model(y, H, start, name, o)
        w = o['w1']*(1-np.exp(-lead/o['half']*1.5)); mid = q[4]*(1-w)+w*med
        z = q-q[4]; v = o['wide']*(1-np.exp(-lead/1.)); out = mid+(1-v)*z+v*sd*Z[:, None]
        out = np.sort(out, 0); return out if out.shape == (9, H) and np.isfinite(out).all() else q
    except Exception:
        return q
