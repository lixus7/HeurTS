"""瑞士气温：base 之上加三样常识——往气候值回归、昼夜起伏随日照变小、远处宽度靠天气本身的起伏。"""
import datetime as dt
import numpy as np
import base

# 各站年平均气温的常年值（约 1991-2020，凭常识，误差约半度）；月份起伏用 base 的年历卡片
ANN = dict(ABO=6.3, ARO=3.6, BIA=12.3, BOL=8.0, CDM=5.6, CHU=10.4, CRM=10.5, EGH=-1.8, FAH=9.6, GIH=9.7, GRE=10.0, HAI=8.7,
           KOP=9.5, LUZ=10.2, MOA=9.8, MVE=6.5, PAY=9.9, PSI=10.1, RUE=9.6, SCU=5.9, SPF=8.7, THU=9.2, VIO=7.2, ZER=4.6)
LAT = 46.8
Z = np.array([-1.2816, -.8416, -.5244, -.2533, 0, .2533, .5244, .8416, 1.2816])
OPT = dict(warm=.8, k=45., rho=.7, w=.6, wd=.8, ws=.5, sd=3.8)


def clim(name, day):
    return ANN[name]+base._A._season(base.CARD[name]['months'], day)


def sun(day):
    """正午太阳高度的正弦乘昼长：晴天一天能晒多少（相对值）"""
    d = np.deg2rad(-23.44*np.cos(2*np.pi*(np.asarray(day, float)+10)/365.25)); p = np.deg2rad(LAT)
    h = np.arccos(np.clip(-np.tan(p)*np.tan(d), -1, 1)); return h*np.sin(p)*np.sin(d)+np.cos(p)*np.cos(d)*np.sin(h)


def adjust(q, y, H, m, start, name, o):
    y = np.asarray(y, float); n = len(y)//m
    if name not in ANN or m != 144 or n < 5 or start.hour or start.minute: return q
    Y = y[len(y)-n*m:].reshape(n, m); ok = np.isfinite(Y).mean(1) > .7
    if ok.sum() < 5: return q
    doy = (start-dt.datetime(start.year, 1, 1)).days+1.
    hd = doy+np.arange(-n, 0)+.5; lead = (np.arange(H)+.5)/m; dl = np.arange(H)//m; D = dl.max()+1
    dm = np.where(ok, np.where(np.isfinite(Y), Y, 0).sum(1)/np.maximum(np.isfinite(Y).sum(1), 1), np.nan); a = dm-clim(name, hd)-o['warm']
    # 1. 水平：气候值 + 这一季的偏差（往零收）+ 眼下的异常（按天衰减）
    r = a[-60:]; r = r[np.isfinite(r)]; off = r.sum()/(len(r)+o['k']); last = a[np.isfinite(a)][-1]-off
    day = doy+np.arange(D)+.5; tgt = clim(name, day)+o['warm']+off+last*o['rho']**(np.arange(D)+1.)
    med = q[4]; bm = np.array([med[dl == i].mean() for i in range(D)])
    full = np.array([(dl == i).sum() == m for i in range(D)])
    d = np.where(full, tgt-bm, 0.); mid = np.arange(D)+.5
    shift = o['w']*np.interp(lead, np.r_[0, mid], np.r_[0, d])
    # 2. 昼夜：近四周平均的样子，每天按日照折算到要预测的那天，跟 base 的样子各半
    j = np.flatnonzero(ok)[-28:]; X = np.where(np.isfinite(Y[j]), Y[j], dm[j][:, None])
    sh = np.mean((X-X.mean(1, keepdims=True))*(sun(doy+3.5)/sun(hd[j]))[:, None]**o.get('p', .7), 0)
    k = 7; sh = np.convolve(np.r_[sh[-k:], sh, sh[:k]], np.ones(2*k+1)/(2*k+1), 'valid'); sh = sh-sh.mean()
    bs = med-np.interp(lead, mid, bm); dd = np.where(full[dl], sh[np.arange(H) % m]-bs, 0.)*np.clip(lead/.5, 0, 1)
    new = med+shift+o['wd']*dd
    # 3. 宽窄：base 的跟"天气异常的起伏"各半
    x = r-r.mean(); s = np.sqrt((np.sum(x**2)+20*o['sd']**2)/(len(x)+20)); s = np.sqrt(s*s+1.5**2)
    sp = s*np.sqrt(1-o['rho']**(2*(lead+.15))); g = o['ws']*np.clip(lead, 0, 1)
    return new+(q-med)*(1-g)+Z[:, None]*sp*g


def predict(y, H, m, freq, start, name, **kw):
    q = base.base(y, H, m, freq, start, name)
    try:
        with np.errstate(all='ignore'): r = np.sort(adjust(q, y, H, m, start, name, {**OPT, **kw}), 0)
        if r.shape == (9, H) and np.isfinite(r).all() and np.abs(r-q).max() < 25: return r
    except Exception: pass
    return q
