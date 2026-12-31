import numpy as np, base
# 周末某一格 = 系数 × 中午水平 × (平日同一格 / 中午水平)^0.7：周末各站的形状比平日更像，早晚高峰和深夜都往中间靠。
# 每两小时一个系数，从 0 点起，中间连直线。
SAT = [.95, .70, .45, .70, .90, 1.10, 1.10, 1.00, .95, .95, 1.00, 1.15]
SUN = [1.00, .60, .25, .40, .70, 1.00, 1.05, 1.00, .90, .95, 1.00, .90]
P = .7
FRI, EVE, WEEK = .06, .35, .03      # 周五白天多 6%；周五晚上越晚越多，到半夜多 35%；周一到周四晚上一天比一天多 3%


def week():                         # 一周 84 个两小时，相对周三
    h = np.arange(12)*2+1.; late = np.clip((h-18)/6, 0, 1); C = np.ones((7, 12))
    for d in range(4): C[d] += WEEK*(d-2)*(late > 0)
    C[4] += FRI*((h > 9) & (h < 15))+EVE*late; C[5] = SAT; C[6] = SUN
    return C.ravel()


def smooth(v, k):
    return np.convolve(np.pad(v, k, 'edge'), np.ones(2*k+1)/(2*k+1), 'valid')


def turn(u, a, b, day):             # u：除过系数和中午水平的车流；a、b：来源、目标是不是周末
    e = np.where(a == b, 1., np.where(b, P, np.where(day, P, 1/P)))      # 周末推平日，白天也往中间收，不放大
    return np.minimum(np.maximum(u, .005)**e, np.where(a == b, 3., 1.1))      # 换算出来的不许比中午高太多：没有通勤高峰的站，周末早上本来就不低


def profile(y, H, c, we, day, mid):  # 往前几天同一格的加权平均；同类日子为主，跨类的只在没有同类时才管用
    n = len(y); s = smooth(y, 3); T = np.arange(n-6, n+H); f = np.zeros(len(T)); g = f+1e-9
    for d in range(1, 6):
        j = T-288*d; ok = (j >= 0) & (j < n); j = np.clip(j, 0, n-1)
        w = ok*np.where(we[T] == we[j], 1., .1)*.9**((n-1-j)//288)
        f += w*mid*c[T]*turn(s[j]/c[j]/mid, we[j], we[T], day[T]); g += w
    f /= g
    return f[6:]+.8*np.mean(y[-6:]-f[:6])*np.exp(-np.arange(H)/60)      # 眼下偏高偏低，几小时内慢慢退掉


def mine(y, H, m, freq, start, name):
    n = len(y); t = (start.weekday()*24+start.hour+start.minute/60+np.arange(-n, H)/12) % 168; hr = t % 24
    c = np.interp(t, np.arange(84)*2+1., week(), period=168); we = t >= 120; day = (hr >= 5) & (hr < 20)
    mid = max(np.median(y[(hr[:n] >= 10) & (hr[:n] < 15)]), 1.); f = profile(y, H, c, we, day, mid)
    s = np.maximum(smooth(y, 6), .02*mid); z = y*mid*turn(s/mid/c[:n], we[:n], np.zeros(n, bool), day[:n])/s     # 历史折成平日，给底子看
    q = base.refined(z, H, m, freq, name); s = np.maximum(smooth(q.mean(0), 6), .01*mid)
    q = np.maximum(q*c[n:]*np.where(we[n:], (s/mid)**(P-1), 1.), 0)                                              # 再折回来
    return np.sort(np.maximum(q+.6*(f-q.mean(0)), 0), 0)


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float)
    try:
        if m == 288 and len(y) >= 576:
            q = mine(y, H, m, freq, start, name)
            if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception: pass
    return base.base(y, H, m, freq, start, name)
