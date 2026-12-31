"""旧金山 311 各区每日工单。base 混四成“水平＋周内形状”的简单模型（收缩回归，放在同一套年历里面），再把几个大假日的跌幅改成常识值。"""
import datetime as dt, numpy as np, base
W, HL, LAM = .4, 60., 2.          # 简单模型的份额；水平的半衰期（天）；周内形状的收缩
D = dt.date
# 不当作普通日子学的假日（历史里权重为零）
OFF = {D(2026, 7, 3), D(2026, 7, 4), D(2026, 9, 7), D(2026, 11, 11), D(2026, 11, 26), D(2026, 11, 27), D(2026, 12, 24), D(2026, 12, 25)}
# 相对同一个星期几的平常日子的倍数，常识先验（不是实际数值）：市政府放假日约跌两成，感恩节、圣诞更深
DAYS = {D(2026, 11, 11): .92, D(2026, 11, 26): .65, D(2026, 11, 27): .82, D(2026, 11, 30): 1.03,
        D(2026, 12, 21): .96, D(2026, 12, 22): .94, D(2026, 12, 23): .90, D(2026, 12, 24): .75, D(2026, 12, 25): .58, D(2026, 12, 26): .86}
TRUST = .7                        # 假日上信先验几成，其余信 base 的年历
Q = np.arange(1, 10)/10


def simple(z, H, d0):
    """对数水平＋周末差＋逐日差，岭回归；分位数取自残差"""
    n = len(z); l = np.log(np.maximum(z, 1.)); d = [d0+dt.timedelta(i-n) for i in range(n+H)]; w = np.array([x.weekday() for x in d])
    r = .5**(np.arange(n)[::-1]/HL)*np.isfinite(z)*np.array([x not in OFF for x in d[:n]]); l = np.where(np.isfinite(l), l, 0.)
    X = np.c_[np.ones(n+H), (w >= 5)-2/7, np.eye(7)[w]]; P = np.diag([1e-6, LAM/2]+[4*LAM]*7); A = (X[:n]*r[:, None]).T
    b = np.linalg.solve(A@X[:n]+P, A@l); e = (l-X[:n]@b)[r > 0]
    return np.exp(X[n:]@b+np.quantile(e, Q)[:, None])


def flat(z, H, m, freq):
    """占位预测器，只为量出年历在每天乘了多少"""
    return np.full((9, H), np.nanmedian(z[-56:]))


def seen(y, d0):
    """十二月时：这条序列感恩节实际跌得比先验深还是浅（只信三成，一天的数太吵）"""
    t = D(2026, 11, 26); n = len(y); i = n-(d0-t).days
    if not 7 <= i < n: return 1.
    r = [y[j] for j in (i-28, i-21, i-14, i-7, i+7, i+14, i+21) if 0 <= j < n and np.isfinite(y[j])]
    if len(r) < 3 or not np.isfinite(y[i]): return 1.
    return 1+.3*(float(np.clip(np.log(max(y[i], 1)/np.median(r))/np.log(DAYS[t]), 0, 2))-1)


def holidays(q, y, H, m, freq, start, card):
    d = [start.date()+dt.timedelta(i) for i in range(H)]
    if not any(x in DAYS for x in d): return q
    f = lambda c: base._A.forecast(flat, y.copy(), H, m, freq, start, base.INDEX_TZ, c)[4]
    u = np.log(f(card)/f({**card, 'days': {}})); s = seen(y, start.date()); k = np.ones(H)
    for i, x in enumerate(d):
        if x in DAYS:
            p = np.log(DAYS[x])*(s if x.month == 12 else 1.); k[i] = np.exp(TRUST*(p-u[i]))
    return q*k


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float); q = base.base(y, H, m, freq, start, name); card = base.CARD.get(name)
    ok = lambda x: x.shape == (9, H) and np.isfinite(x).all() and (x >= 0).all()
    try:
        s = np.asarray(base._A.forecast(lambda z, h, m_, f_: simple(np.asarray(z, float), h, start.date()), y.copy(), H, m, freq, start, base.INDEX_TZ, card), float)
        if ok(s): q = (1-W)*q+W*np.sort(s, 0)
    except Exception: pass
    try:
        r = holidays(q, y, H, m, freq, start, card)
        if ok(r): q = r
    except Exception: pass
    return np.sort(q, 0)
