"""只用当条历史。四个开关可独立关闭。内部数值以历史标准差为单位。
gate 是线性渐变。1e-6、1e-8、1e-9 只为常值列、近零分母留余量。
"""
import numpy as np

CLOCK = True
MOTION = True
LIGHT = True
REVERT = True
PROBS = np.arange(1, 10)*.1


def gate(z):
    return np.clip(z, 0., 1.)


def clock(x, q, m):
    """用同钟点附近的历史，预测相对过去一周平均曲线的偏离。"""
    n = len(x)
    cycles = n/m
    # 至少留 7 天做样板、2 天训练、1 天验证，额外十天逐渐给足权重。
    if cycles <= 10:
        return
    k = 7
    L = min(m//4, 24, q.shape[1])
    h = np.arange(1, L+1)
    # 只改最初六小时，最多 24 步以免远期噪声左右稳健权重。
    a = np.mean([x[(k-i)*m:n-i*m+L] for i in range(1, k+1)], axis=0)
    d = x[k*m:]-a[:-L]
    N = len(d)
    # 16 是两个最长的 8 步均值所需历史。钟点标准差 2 小时，忽略不足 5% 的权重。
    t = np.arange(16, N-L+1)
    off = (t-N+m//2) % m-m//2
    w = np.exp(-.5*(off/(m/12))**2)
    t, w = t[w > .05], w[w > .05]
    j = np.r_[t, N]
    # 原值和偏离都取倍增尺度的斜率，兼顾突变与缓慢漂移。
    features = [d[j-1], a[j-1]]
    for r in (d, x[k*m:]):
        c = np.r_[0., r.cumsum()]
        for i in (1, 2, 4, 8):
            features.append((c[j]-2*c[j-i]+c[j-2*i])/i)
    X = np.stack(features, 1)
    Y = d[t[:, None]+h-1]-d[t-1, None]

    def fit(train, test):
        A, W, Z = X[:-1][train], w[train], Y[train]
        scale = A.std(0)+1e-6
        A = np.c_[np.ones(len(A)), A/scale]
        # 岭惩罚相当于加一个样本和 3% 的独立噪声。初解后两次降权，
        # 超过平均误差的行用 1.5 次幂，介于绝对误差和剔除异常之间。
        for _ in range(3):
            G = A.T*W
            B = np.linalg.solve(G@A+np.eye(A.shape[1])*(W.sum()*.03+1), G@Z)
            err = abs(Z-A@B)
            W = w[train]/np.maximum(1, np.mean(err/(1e-9+err.mean(0)), 1))**1.5
        return X[test]/scale@B[1:]+B[0]

    # 末三分之一留出，训练目标不得越过切点。定好置信度再全量重拟合。
    cut = t[len(t)*2//3]
    valid = t >= cut
    err = Y[valid]-fit(t <= cut-L, np.where(valid)[0])
    def mae(z):
        return np.average(abs(z), axis=0, weights=w[valid])+1e-9
    # 对照取“保留偏离”和“回到样板”中较好的那个。
    skill = 1-mae(err)/np.minimum(mae(Y[valid]), mae(Y[valid]+d[t[valid]-1, None]))
    width = q[8, :L]-q[0, :L]
    ratio = width/(3.2*mae(err))
    # 正态 10–90% 宽约为 MAE 的 3.2 倍。宽度比 0.5–1.5 逐步信任新中心，
    # 留出相对增益 ±1/6 从零到满。最多掺四成，单次提议限半个带宽。
    fade = gate((cycles-10)/10)
    size = .4*gate(ratio-.5)*gate(.5+3*skill)*fade
    pred = d[-1]+a[-L:]+fit(slice(None), -1)
    part = q[:, :L]
    part += np.clip(pred-part[4], -width/2, width/2)*size
    part += (part[4]-part)*.4*gate(ratio-1)*fade


def motion(x, q, m, step, dm):
    """以实际末值为起点，接上相似历史的增量。"""
    n = len(x)
    # 最多一圈、历史的一成、两段 48 步，保证有足够回看起点并限制计算量。
    L = min(q.shape[1], m, n//10, 96)
    lag = m//4
    inc = x[lag:]-x[:-lag]
    # 平均一步 0.05–0.1 个标准差退场。跨圈差超过单步差 2–3 倍，
    # 且四分之一圈的走势隔天不能重现（相对差 0.75–1.25），才听近邻。
    ratio = np.mean(abs(inc[m:]-inc[:-m]))/(np.mean(abs(inc))+1e-9)
    weight = gate(2-step/.05)*gate((ratio-.75)/.5)*gate(dm/step-2)
    if weight == 0:
        return
    h = np.arange(1, L+1)
    c = np.r_[0., np.cumsum(x)]
    a = np.r_[0., 0., np.cumsum(abs(np.diff(x)))]
    # 留一个末值和前 64 步。24 步估局部波动，便于与 48 步预测对照。
    t = np.arange(65, n+1)
    v = x[t-1]
    vol = (a[t]-a[t-24])/24
    slopes = np.stack([v-(c[t-1]-c[t-1-k])/k for k in (1, 2, 4, 8, 16, 32, 64)], 0)

    def predict(j):
        # 起点之前估尺度。加 1/8 平均步幅避免平段除零，asinh 压住尖峰。
        # 八个动态特征各给水平项 1/4 权重，合起来约占两份。
        end = t[j]
        sig = x[:end].std()+1e-9
        s = vol[:j+1]+a[end]/end/8+1e-9
        u = slopes[:, :j+1]/s
        F = np.arcsinh(u/(np.mean(abs(u), 1, keepdims=True)+1e-8))
        dist = ((v[:j+1]-v[j])/sig)**2 + .25*(np.log(s/s[-1])**2
                       + np.sum((F-F[:, -1:])**2, 0))
        dist = dist[:-L]
        # 64 条使每端尾部各有约 6 条，短历史不超过候选的 1/3。
        # 波动比开方并限在半倍到两倍，防止把噪声当成涨速。
        b = min(64, len(dist)//3)
        r = np.argpartition(dist, b)[:b]
        paths = x[t[r, None]+h-1]-v[r, None]
        return paths*np.clip((s[-1]/s[r, None])**.5, .5, 2)

    N = len(t)-1
    back = np.linspace(N-L, N//2, 16, dtype=int)
    base = x[t[back, None]+h-1]-v[back, None]
    err = base-np.stack([np.median(predict(i), 0) for i in back])
    speed = np.mean(abs(base), 0)
    skill = 1-(np.mean(abs(err), 0)+1e-9)/(speed+1e-9)
    # 后半段 16 个起点对照末值，胜负各 25% 映射到满权和零权。
    # 超过半圈或留出位移达 1/4 个标准差开始淡出，至一圈或 1/2 清零。
    w = weight*gate(.5+skill.mean()*2)*gate(2-2*h/m)*gate(2-4*speed)
    cand = np.quantile(predict(N), PROBS, axis=0)+x[-1]
    # 近邻发散时优先保留原来的窄区间。
    span = (q[8, :L]-q[0, :L])/(cand[8]-cand[0]+1e-9)
    w *= gate(span)
    q[:, :L] += w*(cand-q[:, :L])


def daylight(x, q, m):
    """每天有连续活跃区间和固定底部，才考虑日照形状。"""
    lo = x.min()
    scale = x.max()-lo
    x = (x-lo)/scale
    a = x[-(len(x)//m)*m:].reshape(-1, m)
    # 千分之一滤读数底噪。全天 20–40% 固定贴底，10–25% 多数天活跃。
    active = a > .001
    w = gate(((a.max(0)==0).mean()-.2)/.2)*gate(((active.mean(0)>.5).mean()-.1)/.15)
    if w == 0:
        return
    mid = round(-np.angle(np.fft.rfft(active.mean(0))[1])*m/(2*np.pi))
    off = (mid-m//2) % m
    r = x[:len(x)-(m-off)%m]
    # 近六周内日长近似线性。活跃段至少占一天两成，内部 60–90% 在动。
    r = r[-min(len(r)//m, 42)*m:].reshape(-1, m)
    on = r > .001
    edges = np.stack([np.argmax(on, 1), m-1-np.argmax(on[:, ::-1], 1)], 1)
    width = edges[:, 1]-edges[:, 0]
    w *= gate((np.mean(on.sum(1)/(width+1))-.6)/.3)
    start, stop = np.median(edges, 0)
    if stop-start < m/5 or w == 0:
        return
    t = np.arange(q.shape[1])
    idx = (t-off) % m
    p = np.arange(m)
    z = (q-lo)/scale
    if len(r) < 14:
        # 不到两周，正弦 1.5 次幂介于半波与平方半波之间，保留原形四成。
        env = np.sin(np.pi*gate((p-start)/(stop-start)))**1.5
        # 开方平均防单日过亮。边缘留一格，样板从 6 天到两周退出。
        amp = np.mean(np.sqrt(a.sum(1)))**2/env.sum()
        pred = np.maximum(0, z+.6*(env[idx]*amp-z.mean(0)))
        pred[:, (idx < start-1) | (idx > stop+1)] = 0
        w *= gate((14-len(r))/8)
    else:
        # 两周起可比较前后两半日总量。外推到未来一周中心，防远期失控。
        n = len(r)
        days = np.arange(n)-(n-1)/2
        slope = days@edges/(days@days)
        fit = edges.mean(0)+days[:, None]*slope
        future = edges.mean(0)+(n/2+3.5)*slope
        dur = future[1]-future[0]
        if min(dur, np.min(fit[:, 1]-fit[:, 0])) < m/5:
            return
        # 边界漂移须超过残差（加一格分辨率）的半倍；总量同向差两成给足。
        signal = np.mean(abs(slope))*n
        w *= gate(signal/(np.mean(abs(fit-edges))+1)-.5)
        a0, a1 = r[:n//2].mean(), r[n//2:].mean()
        w *= gate(np.sign(slope[1]-slope[0])*(a1-a0)/(.1*(a1+a0)+1e-9))
        if w == 0:
            return
        # 近似抛物线在曲率不变时峰高随日长平方变。缩放限半倍至 1.5 倍，
        # 原版至少留 1/4，给最近状态六小时过渡。
        phase = (p-future[0])/dur
        paths = [np.interp(phase*(b-c)+c, p, row)*np.clip(dur/(b-c), .5, 1.5)**2
                 for row, (c, b) in zip(r, fit)]
        pred = np.quantile(paths, PROBS, axis=0)[:, idx]
        w *= .75
    q += w*gate((t+1)/(m/4))*(lo+scale*pred-q)


def revert(x, q, m, change):
    """弱周期：记忆消退后，向不分钟点的经验分布收缩。"""
    n = len(x)
    # 跨圈差接近无条件波动（0.9–1.3 倍），贴底少于 10–25%，
    # 仅有几次重复时样板容易学到噪声，8 到 16 圈逐步退出。
    w = gate((change-.9)/.4)*gate((.25-np.mean(x==x.min()))/.15)*gate(2-n/m/8)
    if w == 0:
        return
    # 零填充避免首尾相接。相关低于 1/4 且至少过半圈才算遗忘，
    # 若遗忘已花去历史的 1/3 到 1/2，则有效样本不足。
    ac = np.fft.irfft(abs(np.fft.rfft(x, n*2))**2)[:n//2]/n
    k = max(np.argmax(np.r_[ac < .25, True]), m//2)
    w *= gate(2-3*k/n)
    t = gate(np.arange(1, q.shape[1]+1)/k-1.)
    # 对半留出。钟点中位数比全局好一成则不改，差一成则再过 k 步掺一半。
    cycles = x[-(n//m)*m:].reshape(-1, m)
    cut = (len(cycles)+1)//2
    past, hold = cycles[:cut], cycles[cut:]
    err = np.mean(abs(hold-np.median(past)))
    phase = np.mean(abs(hold-np.median(past, 0)))
    w *= gate((phase/(err+1e-9)-.9)*5)
    q += .5*w*t*(np.quantile(x, PROBS)[:, None]-q)


def adjust(y, q, H, m, freq):
    y = np.asarray(y, float)
    good = np.isfinite(y)
    q = np.asarray(q, float)
    if not np.isfinite(q).all():
        fill = y[good][-1] if good.any() else 0.
        q = np.sort(np.where(np.isfinite(q), q, fill), axis=0)
    # 至少每圈 24 格，两圈、四段 64 步，缺测不超过一成。只在末值可靠时动。
    if H < 1 or m < 24 or len(y) < max(256, 2*m) or not good[-1] or good.mean() < .9:
        return q
    code = str(freq).upper().split('-')[0]
    unit = code.lstrip('0123456789')
    num = code[:len(code)-len(unit)]
    daily = (int(num or 1)*m == {'H':24, 'T':1440, 'MIN':1440, 'S':86400}.get(unit))
    with np.errstate(all='ignore'):
        raw = np.interp(np.arange(len(y)), np.where(good)[0], y[good])
        s = raw.std()
        if not np.isfinite(s) or s <= 1e-12*max(abs(raw).max(), 1e-10):
            return q
        mean = raw.mean()
        x = (raw-mean)/s
        orig = (q-mean)/s
        r = orig.copy()
        step = np.mean(abs(np.diff(x)))
        dm = np.mean(abs(x[m:]-x[:-m]))
        change = dm/(np.mean(abs(x))+1e-9)
        if step < 1e-9:
            return q
        # 跨日差小于一步差（已高度可重复），或不低于无条件波动时停用。
        # 跨日差达到一步差两倍、低于无条件波动八成时给足。
        if CLOCK and daily and change < 1.:
            w = gate(2-2*step/(dm+1e-9))*gate((1-change)*5)
            if w > 0:
                clock(x, r, m)
                r = orig+w*(r-orig)
        if MOTION and step < .1 and dm > 2*step:
            motion(x, r, m, step, dm)
        if good.all() and daily:
            if REVERT:
                revert(x, r, m, change)
            if LIGHT:
                daylight(x, r, m)
        touched = np.any(r != orig, axis=0)
        if not touched.any() or not np.isfinite(r).all():
            return q
        p = r[:, touched]*s+mean
        low, high = raw.min(), raw.max()
        # 与上游同样把至少重复 10 次的极值当作硬界。
        if np.sum(raw == low) >= 10:
            p = np.maximum(p, low)
        elif low >= 0:
            p = np.maximum(p, 0)
        if np.sum(raw == high) >= 10:
            p = np.minimum(p, high)
        out = q.copy()
        if np.isfinite(p).all():
            out[:, touched] = np.sort(p, axis=0)
        return out
