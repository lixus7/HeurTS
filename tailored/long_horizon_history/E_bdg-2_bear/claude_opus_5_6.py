"""Berkeley 校园楼宇。平常：到 past 里找校历位置、星期几、上课状态相同的日子拼出来。三份混合：
校历版：长历史里按楼的用途缩放“底座以上”的用电、假日按周日，再交给 refined；偏离版：refined 只预测最近 720 步对平常的偏离，再加回平常；
历史版：平常加上最近几天的水平校正。出错退回 base。"""
import datetime as dt, numpy as np, base
D = dt.date
# 楼对校历的反应：(放假周, 暑期) 相对上课时底座以上用电的比例
REACT = {'education_009': (.1, .4), 'lodging_010': (.3, .25), 'education_000': (.6, .5), 'assembly_018': (.6, .5), 'education_013': (.65, .7)}
for k in '001 004 007 008 011 014 021'.split(): REACT['education_'+k] = .85, .8
REACT['public_017'] = .85, .8
SOFT = ('education_004',)  # 公共假日只空一半的楼
HOLI = {D(2016, 1, 18), D(2016, 2, 15), D(2016, 3, 25), D(2016, 5, 30), D(2016, 7, 4), D(2016, 9, 5), D(2016, 11, 11), D(2016, 11, 24), D(2016, 11, 25),
        D(2017, 1, 16), D(2017, 2, 20), D(2017, 3, 31), D(2017, 5, 29), D(2017, 7, 4), D(2017, 9, 4), D(2017, 11, 10), D(2017, 11, 23), D(2017, 11, 24)}
OUT = .4  # 寒假关门：底座以上只剩周日的四成
TAU, HL, KAP = 60., 4., .7  # 相似日子的宽度(天)、校正的半衰期(天)、去掉多少慢漂移
AS, LS, LL = .5, .4, .3  # 份额：偏离版；历史版的形状、水平
MEM = {}

def closed(d):
    a = d.replace(month=12, day=24 if d.year == 2016 else 23); return d >= a or d < D(d.year, 1, 3 if d.year == 2017 else 4)

def state(d, name):
    """2 上课，1 暑期，0 放假。2016 的校历正好早 364 天，只有春假早 371 天"""
    e = d if d.year == 2017 else d+dt.timedelta(364); s = d if d.year == 2017 else d+dt.timedelta(371); early = 3 if name.startswith('lodging') else 0
    if D(2017, 3, 25) <= s <= D(2017, 4, 2) or D(2017, 11, 22) <= e <= D(2017, 11, 26): return 0
    if name == 'education_009' and (D(2017, 5, 8) <= e <= D(2017, 5, 14) or D(2017, 12, 9) <= e): return 0
    if D(2017, 1, 17-early) <= e <= D(2017, 5, 13) or D(2017, 8, 23-early) <= e <= D(2017, 12, 16-early//3): return 2
    return 1 if D(2017, 6, 19) <= e <= D(2017, 8, 11) else 0

def mine(y, H, m, freq, start, name):
    n = len(y); t0 = start-dt.timedelta(hours=n); a = t0.hour; idx = np.arange(n+H)+a; day = idx//24; slot = idx % 24
    days = [t0.date()+dt.timedelta(int(i)) for i in range(day[-1]+1)]; N = len(days); b, s = REACT.get(name, (1., 1.))
    st = np.array([state(d, name) for d in days]); r = np.array([b, s, 1.])[st]; wd = np.array([d.weekday() for d in days])
    cl = np.array([closed(d) for d in days]); ho = np.array([d in HOLI for d in days]); sp = cl | ho; hd = day[:n]
    f = np.quantile(y[-720:], .03)
    if name in ('education_000', 'lodging_010', 'assembly_018') and (st[hd][-720:] == 2).mean() > .5: f *= .75      # 放假时夜里的底座也会降
    z = f+(y-f)/np.maximum(r[hd], .3)
    T = np.full((N, 24), np.nan); T[hd, slot[:n]] = z; T0 = T.copy(); R = np.full((N, 24), np.nan); R[hd, slot[:n]] = y; last = hd[-1]+1; good = np.isfinite(T).all(1)[:last]; pl = np.flatnonzero(good & ~sp[:last])
    for i in np.flatnonzero(sp[:last]):  # 假日换成附近同一星期几的平常日
        c = sorted((abs(j-i), j) for j in pl if wd[j] == wd[i])[:3]
        if not c: c = [(0, j) for j in pl if (wd[j] > 4) == (wd[i] > 4)]
        if c: T[i] = np.mean([T0[j] for _, j in c], 0)
    q = base.refined(T[hd, slot[:n]], H, m, freq, name); F = np.full((9, N, 24), np.nan); F[:, day[n:], slot[n:]] = q; G = F.copy()
    sun = [j for j in range(N) if wd[j] == 6 and np.isfinite(F[0, j]).all()]
    past = [j for j in range(max(0, last-31), last) if cl[j] and good[j]]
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

def table(past, name):
    """past 整理成 天x24，每份只算一次"""
    k = (past.get('key'), name)
    if k not in MEM:
        if any(a[0] != k[0] for a in MEM): MEM.clear()  # 换了新历史
        t = past['first'][name] if isinstance(past['first'], dict) else past['first']; v = np.r_[np.full(t.hour, np.nan), np.asarray(past['series'][name], float)]
        n = len(v)//24; MEM[k] = t.date(), v[:n*24].reshape(n, 24), feats(t.date(), n, name)
    return MEM[k]

def feats(d0, n, name):
    """每天：校历位置、状态、星期几、0 平常 1 假日 2 关门"""
    o = []
    for i in range(n): d = d0+dt.timedelta(i); o.append(((d+dt.timedelta(364*(2017-d.year))).toordinal(), state(d, name), d.weekday(), 2 if closed(d) else int(d in HOLI)))
    return np.array(o)

def usual(y, H, start, name, past):
    """历史和未来每一步的平常、历史版预测、有多少可比的日子"""
    d0, X, fp = table(past, name); n = len(y); t0 = start-dt.timedelta(hours=n); a = t0.hour; N = (n+H+a+23)//24; P = len(X); X = X.copy()
    C = np.full(N*24, np.nan); C[a:a+n] = y; off = (t0.date()-d0).days; X[max(0, off):max(0, off+n//24+1)] = np.nan      # 重叠的不算“平常”
    fq = feats(t0.date(), N, name); f = np.r_[fp, fq]; ok = np.isfinite(X).all(1) & (fp[:, 3] == 0); Z = np.nan_to_num(X)
    wp = fp[:, 2]; b = (wp[:, None] == wp)*(fp[:, 1:2] == fp[:, 1])*ok*1.; i = np.arange(P)
    r = np.where(ok, (Z-b@Z/np.maximum(b.sum(1), 1)[:, None]).mean(1), 0); k = np.exp(-.5*((i[:, None]-i)/14)**2)*ok
    X = X-KAP*(k@r/np.maximum(k.sum(1), 1e-9))[:, None]; Z = np.nan_to_num(X); A = np.r_[X, C.reshape(N, 24)]
    wd = np.where(f[:, 3] > 0, 6, f[:, 2])[:, None]; g = np.abs(f[:, :1]-fp[:, 0]) % 364; g = np.minimum(g, 364-g); kind = (wd > 4) == (wp > 4)
    m = np.where(wd == wp, 1., .2*kind)*np.exp(-.5*(g/TAU)**2)*ok; same = f[:, 1:2] == fp[:, 1]; W = (m*same).sum(1)
    m = m*np.where(same, 1, .02)+1e-9*ok*kind; G = m@Z/np.maximum(m.sum(1), 1e-30)[:, None]
    idx = np.arange(n+H)+a; di = idx//24; h = idx % 24; u = G[P+di, h]; W = W[P+di]; we = (wd[P:, 0] > 4)[di]*1; sp = fq[:, 3][di]
    e = y-u[:n]; w = (sp[:n] == 0)*np.minimum(W[:n], 1)*.5**((n-1-np.arange(n))/24/HL)+1e-9; al = (w*e).sum()/w.sum(); cor = np.zeros((2, 24))
    for z in (0, 1):
        k = we[:n] == z; b = np.bincount(h[:n][k], w[k], 24)+1e-12; c = .1*b.mean(); t = (np.bincount(h[:n][k], w[k]*e[k], 24)+c*al)/(b+c)
        t = (np.roll(t, 1)+2*t+np.roll(t, -1))/4; cor[z] = t
    v = u+cor[we, h]
    for z in (1, 2):  # 假日、关门日比那时的周日差多少
        j = [i for i in range(len(f)) if f[i, 3] == z and np.isfinite(A[i]).all()]; s = sp == z
        if j and s.any(): k = np.mean([A[i]-G[i]-(cor[1] if i >= P else 0) for i in j], 0)[h[s]]; u[s] += k; v[s] += k
    return u, v[n:], W[n:]

def longer(y, start, name, past):  # y 前面接上更早的历史
    t = past['first'][name] if isinstance(past['first'], dict) else past['first']; v = past['series'][name]; b = round((start-t).total_seconds()/3600)-len(y)
    if b <= 0 or b > len(v): return y
    z = np.r_[np.asarray(v[max(0, b+len(y)-8192):b], float), y]; g = np.isfinite(z)
    return z if g.all() else np.interp(np.arange(len(z)), np.flatnonzero(g), z[g])

def predict(y, H, m, freq, start, name, past=None):
    o = None
    try:
        y = np.asarray(y, float); n = len(y); fine = lambda q: q.shape == (9, H) and np.isfinite(q).all()
        a = mine(longer(y, start, name, past), H, m, freq, start, name); o = a if fine(a) else None
        if o is not None:
            u, v, W = usual(y, H, start, name, past); g = W/(W+.5); c = y.mean()
            if g.max() > .02:
                a = o+AS*g*(base.refined(y-u[:n]+c, H, m, freq, name)-c+u[n:]-o); o = a if fine(a) else o
            d = g*(v-o.mean(0)); a = o+LS*(d-d.mean())+LL*d.mean(); o = a if fine(a) else o
    except Exception: pass
    return base.base(y, H, m, freq, start, name) if o is None else np.sort(o, 0)
