"""Berkeley 校园楼宇。base 的年历对所有教学楼用同一条曲线；这里按楼的用途写各自对校历的反应，
只缩放“底座以上”的那部分用电，节假日/寒假关门按周日处理。
消掉校历后的历史喂给 base.refined，另外配一个四周加权的周内平均，再跟 base 混合。"""
import datetime as dt, numpy as np, base
D = dt.date
# 楼对校历的反应：(放假周, 暑期) 相对上课时底座以上用电的比例
REACT = {'education_009': (.1, .4), 'lodging_010': (.3, .25), 'education_000': (.6, .5), 'assembly_018': (.6, .5), 'education_013': (.65, .7)}
for k in ('001', '004', '007', '008', '011', '014', '021'): REACT['education_'+k] = (.85, .8)
REACT['public_017'] = (.85, .8)
SOFT = ('education_004',)                                           # 公共假日只空一半的楼
HOLI = {D(2016, 1, 18), D(2016, 2, 15), D(2016, 3, 25), D(2016, 5, 30), D(2016, 7, 4), D(2016, 9, 5), D(2016, 11, 11), D(2016, 11, 24), D(2016, 11, 25),
        D(2017, 1, 16), D(2017, 2, 20), D(2017, 3, 31), D(2017, 5, 29), D(2017, 7, 4), D(2017, 9, 4), D(2017, 11, 10), D(2017, 11, 23), D(2017, 11, 24)}
OUT = .4                                                            # 寒假关门：底座以上只剩周日的四成
MIX = (.2, .6, .2)                                                  # base、校历版 refined、校历版四周平均

def closed(d):
    a = d.replace(month=12, day=24 if d.year == 2016 else 23); return d >= a or d < D(d.year, 1, 3 if d.year == 2017 else 4)

def state(d, name):
    """2 上课，1 暑期，0 放假。2016 的校历正好早 364 天，只有春假早 371 天"""
    e = d if d.year == 2017 else d+dt.timedelta(364); s = d if d.year == 2017 else d+dt.timedelta(371); early = 3 if name.startswith('lodging') else 0
    if D(2017, 3, 25) <= s <= D(2017, 4, 2) or D(2017, 11, 22) <= e <= D(2017, 11, 26): return 0
    if name == 'education_009' and (D(2017, 5, 8) <= e <= D(2017, 5, 14) or D(2017, 12, 9) <= e): return 0
    if D(2017, 1, 17-early) <= e <= D(2017, 5, 13) or D(2017, 8, 23-early) <= e <= D(2017, 12, 16-early//3): return 2
    return 1 if D(2017, 6, 19) <= e <= D(2017, 8, 11) else 0

def weekly(y, H, *_):
    return np.tile(np.array([.1, .2, .3, .4])@y[-672:].reshape(4, 168), H//168+1)[:H]+np.zeros((9, 1))

def mine(y, H, m, freq, start, name, fn=None):
    n = len(y); t0 = start-dt.timedelta(hours=n); a = t0.hour; idx = np.arange(n+H)+a; day = idx//24; slot = idx % 24
    days = [t0.date()+dt.timedelta(int(i)) for i in range(day[-1]+1)]; N = len(days); b, s = REACT.get(name, (1., 1.))
    st = np.array([state(d, name) for d in days]); r = np.array([b, s, 1.])[st]; wd = np.array([d.weekday() for d in days])
    cl = np.array([closed(d) for d in days]); ho = np.array([d in HOLI for d in days]); sp = cl | ho; hd = day[:n]
    f = np.quantile(y, .03)
    if name in ('education_000', 'lodging_010', 'assembly_018') and (st[hd] == 2).mean() > .5: f *= .75      # 放假时夜里的底座也会降
    z = f+(y-f)/np.maximum(r[hd], .3)
    T = np.full((N, 24), np.nan); T[hd, slot[:n]] = z; T0 = T.copy(); R = np.full((N, 24), np.nan); R[hd, slot[:n]] = y; last = hd[-1]+1
    for i in np.flatnonzero(sp[:last]):                             # 历史里的假日换成附近同一星期几的平常日
        c = sorted((abs(j-i), j) for j in range(last) if not sp[j] and wd[j] == wd[i] and np.isfinite(T0[j]).all())[:3]
        if not c: c = [(0, j) for j in range(last) if not sp[j] and (wd[j] > 4) == (wd[i] > 4) and np.isfinite(T0[j]).all()]
        if c: T[i] = np.mean([T0[j] for _, j in c], 0)
    q = (fn or base.refined)(T[hd, slot[:n]], H, m, freq, name); F = np.full((9, N, 24), np.nan); F[:, day[n:], slot[n:]] = q; G = F.copy()
    sun = [j for j in range(N) if wd[j] == 6 and np.isfinite(F[0, j]).all()]
    past = [j for j in range(last) if cl[j] and np.isfinite(R[j]).all()]
    for i in np.unique(day[n:]):
        k = r[i]; x = f+(G[:, i]-f)*k
        if sp[i] and sun:
            u = f+(G[:, min(sun, key=lambda j: abs(j-i))]-f)*k
            if cl[i]:
                if len(past) > 1: u = u-u.mean(0)+np.mean([R[j] for j in past], 0)
                else: u = f+(u-f)*OUT
                x = u
            else: w = .5 if name in SOFT else .85; x = (1-w)*x+w*u
        F[:, i] = x
    return np.sort(F[:, day[n:], slot[n:]], 0)

def predict(y, H, m, freq, start, name):
    q = base.base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, float); p = mine(y, H, m, freq, start, name); w = mine(y, H, m, freq, start, name, weekly)
        o = np.sort(MIX[0]*q+MIX[1]*p+MIX[2]*(p-p.mean(0)+w.mean(0)), 0)
        if o.shape == q.shape and np.isfinite(o).all(): return o
    except Exception: pass
    return q
