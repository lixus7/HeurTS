"""底子 + 这一家往年同期的走势。
base 给所有客户戴的是同一条年历曲线，可每家的季节不一样：有的夏天高（空调、旅游），有的冬天高，有的八月停工。
所以拿这一家 52 周前（有的话再加 104 周前）那 8 周相对当时水平的走势，跟 base 画的走势比，差的部分补三分之一左右。
只补“整体高低”和“一路往上还是往下”两样；逐周的小起伏多半是当年的天气，不会重来，不补。"""
import numpy as np
from base import base

B = 8          # 水平：最近几周的中位数
PULL = .35     # 差的部分补几成
CAP = .3       # 差得太远（换设备、搬家）不全信：对数差最多算这么多


def shift(y, H, b):
    """对数中位数该挪多少；看不到去年就返回 None"""
    n = len(y); l = np.log(np.where(y > 0, y, np.nan)); D = []
    for Y in (52, 104):
        i = n-Y
        if i-B >= 0 and np.isfinite(l[i-B:i+H]).all(): D.append(l[i:i+H]-np.median(l[i-B:i]))
    if not D or not np.isfinite(l[-B:]).any(): return None
    r = np.clip(np.mean(D, 0)-(np.log(b[4])-np.nanmedian(l[-B:])), -CAP, CAP)
    t = np.arange(H)-(H-1)/2
    return PULL*(r.mean()+t*(r*t).sum()/max((t*t).sum(), 1.))


def predict(y, H, m, freq, start, name):
    b = base(y, H, m, freq, start, name)
    try:
        y = np.asarray(y, float); last = y[-60:]; last = last[np.isfinite(last)]
        if not (b[4] > 0).all() or not len(last) or last.min() <= 0: return b      # 近一年停过电的，照抄 base
        r = shift(y, H, b)
        if r is None: return b
        q = np.sort(b*np.exp(r), 0)
        return q if q.shape == (9, H) and np.isfinite(q).all() else b
    except Exception: return b
