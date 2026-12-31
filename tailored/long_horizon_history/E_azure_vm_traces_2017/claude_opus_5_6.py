import numpy as np, base
from datetime import datetime
from scipy.ndimage import median_filter, gaussian_filter1d
from scipy.special import ndtr
PS = np.arange(11.94, 12.8, .006)          # “每小时一次”的任务：跑完再等一小时，实际 12.0~12.7 步
O = dict(mix=.5, w=.4, lev=.6, flat=.5, s0=.18, s1=.25, ga=.9, hit=.75, cn=3., big=.8, noi=3., disp=.1, ln=.8, lc=.35, bu=.5, off=.4)
K = np.arange(1, 6); G = np.arange(60)/60; TB = np.arange(-720, 0)+.5
EX = np.exp(-2j*np.pi*(K[:, None]/PS).reshape(-1, 1)*TB); SY = np.exp(2j*np.pi*np.outer(K, G))

def comb(r, W):
    """最近 W 步里找一个非整数周期的脉冲串，返回 (下一个脉冲的时刻, 周期, 幅度, 近期命中率)"""
    n = len(r); x = r[n-W:]; cap = max(np.quantile(x, .97), .05); x = np.clip(x, -cap, cap); x = x-x.mean()
    f = np.real((EX[:, 720-W:]@x).reshape(5, -1).T@SY); i, j = np.unravel_index(f.argmax(), f.shape); P = PS[i]; c = n+G[j]*P
    rp = np.clip(r, 0, None)
    for _ in range(3):                      # 逐个脉冲量时刻，再用直线修正周期和相位
        J = np.arange(np.ceil((n-W+2-c)/P), np.floor((n-2-c)/P)+1); T = c+J*P; b = np.floor(T).astype(int)
        w = np.stack([rp[b+d] for d in (-1, 0, 1)], 1); m = w.sum(1); A = np.median(m); ce = (w*(b[:, None]+np.array([-.5, .5, 1.5]))).sum(1)/np.maximum(m, 1e-9)
        ok = (m > .5*A) & (m < 1.7*A) & (np.abs(ce-T) < 1.2)
        if ok.sum() < 8: return None
        v = np.exp((T[ok]-n)/400); P2, c2 = np.polyfit(J[ok], ce[ok], 1, w=np.sqrt(v))
        if abs(P2-P) > .1: return None
        P, c = P2, c2
    T = c+J*P; near = T > n-200; hit = np.mean(((m > .5*A) & (np.abs(ce-T) < 1.))[near])
    # 最近两个该来的脉冲都没来：多半刚重启，旧相位作废
    if len(T) > 3 and not ((m > .4*A) & (np.abs(ce-T) < 1.3))[-2:].any(): return None
    side = np.median(np.r_[rp[np.clip(b-4, 0, n-1)], rp[np.clip(b+4, 0, n-1)]]); A = np.median(m[near][m[near] > .4*A]) if (near & (m > .4*A)).any() else A
    return c, P, A-2*side, hit

def pulses(c, P, A, n, i, s):
    """第 i 格（可为数组）里期望的脉冲高度，s 是时刻的不确定度"""
    d = c+np.round((i+.5-c)/P)*P; return A*(ndtr((i+1-d)/s)-ndtr((i-d)/s))

def line(r, H):
    """跑完再等一刻钟之类的细周期：前三分之二定频率，后三分之一验过才续。返回 (往后续的样子, 验证相关)"""
    n = len(r); c = np.quantile(np.abs(r), .97); x = np.clip(r, -c, c); x = x-x.mean(); t = np.arange(-n, H); m = n*2//3
    B = lambda f, a, b: np.stack([np.cos(2*np.pi*f*t[a:b]), np.sin(2*np.pi*f*t[a:b])], 1)
    fit = lambda f, e: np.linalg.lstsq(B(f, 0, e), x[:e], rcond=None)[0]
    f = (429+np.abs(np.fft.rfft(x[:m], 6000)[429:2400]).argmax())/6000; z = B(f, m, n)@fit(f, m); w = x[m:]; g = z@w/(z@z+1e-9); c2 = z@w/np.sqrt((z@z)*(w@w)+1e-9)
    if c2 < O['lc']: return None, 0.
    F = f+np.arange(-9, 10)/9000; f = F[np.abs(np.exp(-2j*np.pi*np.outer(F, t[:n]))@x).argmax()]; return min(g, 1)*(B(f, n, n+H)@fit(f, n))*np.exp(-np.arange(H)/1500), c2

def point(y, q, H, bs=None):
    n = len(y); r = y-median_filter(y, 41, mode='nearest'); h = np.arange(H); best = None; sp = np.quantile(np.abs(r), .8)
    for W in (720, 264):                    # 每小时一次的脉冲
        try: o = comb(r, min(W, n))
        except Exception: o = None
        if o and o[3] >= O['hit'] and o[2] > max(.08, O['cn']*sp) and (best is None or o[3] > best[3]+.08): best = o
    ln = None
    for W in (720, 330):
        if ln is None: ln, c2 = line(r[-W:], H)
    if best:
        c, P, A, _ = best; pu = pulses(c, P, A, n, np.arange(n), .2); cl = np.quantile(np.abs(r), .97)
        if ln is not None and c2 > np.corrcoef(pu[-330:], np.clip(r, -cl, cl)[-330:])[0, 1]: best = None
        else: r = r-pu; add = O['ga']*pulses(c, P, A, n, n+h, O['s0']+O['s1']*h/720); ln = None
    if not best: add = O['ln']*ln if ln is not None else np.zeros(H)
    V = np.stack([r[n-96*(k+1):n-96*k] for k in range(min(5, n//96))]); a = np.median(V, 0); lo = np.maximum(V[:2].min(0), a)     # 每 96 步一次的大尖峰
    b = np.where(lo > max(O['big'], O['noi']*np.quantile(np.abs(r), .9)), np.minimum(a, V[0]*1.3), 0.); add2 = np.tile(b, H//96+1)[:H]
    p = q[4] if best else O['w']*q[4]+(1-O['w'])*q.mean(0)
    if best or np.quantile(r, .99) > 6*np.quantile(np.abs(r), .8):      # 有尖峰的机器背景是平的
        st = 1/(1+(np.std(np.median(y[n%6:].reshape(6, -1), 1))/O['disp'])**2); d = O['lev']*st*(np.median(y)-np.median(p)); f = O['flat']*st; p = (1-f)*(p+d)+f*np.median(y)
    s = median_filter(p, 25, mode='nearest'); p = (s if best or ln is not None else p)+add
    p = np.where(add2 > 0, np.maximum(p, s+add2), p)
    return p+O['bu']*burst(bs, H) if bs else p

# ---- 从 past 现算 ----
def bursts(v):
    """隔一天多一次的成串爆发：间隔够稳才算。返回（最近一次离末尾多远，间隔，间隔的散度，平均样子）"""
    r = v-median_filter(v, 41); e = np.convolve(np.clip(r, 0, 3), np.ones(18)/18, 'same'); w = e.copy(); a = []; th = max(.5, 5*np.median(e))
    while w.max() > th and len(a) < 40: i = int(w.argmax()); a.append(i); w[max(0, i-100):i+100] = 0
    a = np.array([i for i in sorted(a) if e[i] > .6*np.median(e[a]) and np.sort(r[max(0, i-9):i+9])[-5] > .5])
    if len(a) < 4: return None
    d = np.diff(a); P = np.median(d); k = np.round(d/P); u = d/np.maximum(k, 1); ok = (k > 0) & (np.abs(u/P-1) < .1)
    if ok.mean() < .75 or not ok[-2:].any() or np.std(u[ok]) > .06*P: return None
    return a[-1]-len(v), np.median(u[ok][-5:]), max(np.std(u[ok]), 2.), np.mean([np.clip(r[i-20:i+21], -1, 4) for i in a if 20 <= i < len(v)-20], 0)

def burst(b, H):
    a, P, s, T = b; o = np.zeros(H+200)
    for k in range(1, 9):
        c = round(a+k*P)
        if -20 <= c < H+20: z = np.zeros(H+200); z[c+80:c+121] = T; o += gaussian_filter1d(z, s*np.sqrt(k))
    return np.clip(o[100:H+100], 0, None)

MEM = {}
def curves(past, name):
    """平日 / 周末各一条一天的曲线；没开工的平日不算"""
    if MEM.get('key') != past['key']:
        v = np.asarray(past['series'][name], float); s = int((past['first'][name]-datetime(1970, 1, 1)).total_seconds()//300); A = []
        for wk in (0, 1):
            D = [v[i:i+288] for i in range((-s) % 288, len(v)-287, 288) if (((s+i)//288 % 7 in (0, 6)) == wk)]
            if not wk: hi = max(np.median(x[96:192]) for x in D); D = [x for x in D if np.median(x[96:192]) > hi/2]
            A.append(gaussian_filter1d(np.median(D, 0), 5, mode='wrap'))
        MEM.clear(); MEM.update(key=past['key'], w=A)
    return MEM['w']

# machine_16 是上班时间的业务：五天高、两天低（第 6、0 天是周末）
def office(y, H, start, W):
    n = len(y); s = (start-datetime(1970, 1, 1)).total_seconds()/300; t = (s+np.arange(-n, H)).astype(int); d = (t//288) % 7
    f = np.where((d != 6) & (d != 0), W[0][t % 288], W[1][t % 288]); e = y-f[:n]; a = np.median(e[-288:])
    return None if np.mean(np.abs(e-a)) > .6 else f[n:]+O['off']*a

def predict(y, H, m, freq, start, name, past):
    y = np.asarray(y, float); q = base.base(y, H, m, freq, start, name); p = None
    if name == 'machine_14': return q       # 忽高忽低、没有定时规律，底子最好
    try:
        if name == 'machine_16':
            p = office(y, H, start, curves(past, name))
    except Exception: pass
    try:
        if p is None:
            q = (1-O['mix'])*q+O['mix']*base.refined(y, H, m, freq, name)      # 看得远的和只看 720 步的各一半
            bs = None
            try:
                v = np.asarray(past['series'][name], float); k = round((start-past['first'][name]).total_seconds()/300)-len(y)
                if 0 < k <= len(v): bs = bursts(np.r_[v[:k], y])
            except Exception: pass
            p = point(y, q, H, bs)
        z = np.sort(q-q.mean(0)+p, 0)
        return z if np.isfinite(z).all() else q
    except Exception: return q
