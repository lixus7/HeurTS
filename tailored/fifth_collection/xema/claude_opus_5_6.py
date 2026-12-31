"""加泰罗尼亚各站日均相对湿度：base 的后几天往“去掉年历季节后的近期均值”收，第一天略贴最后读数，略放宽，封顶 100。"""
import numpy as np, base

PULL, LAST, WIDE = .5, .1, 1.05


def _season(name, start, n, H):
    """年历里的季节曲线：历史 n 天和未来 H 天（没有卡就是零）"""
    card = base.CARD.get(name)
    if card is None or card.get('scale') != 'add': return np.zeros(n+H)
    return base._A._season(card['months'], base._A._doy(start, 86400, np.arange(-n, H)))


def _adjust(q, y, H, start, name):
    n = len(y); s = _season(name, start, n, H); z = y-s[:n]
    a, b = z[-14:], z[-60:]
    if np.isfinite(a).sum() < 5 or np.isfinite(b).sum() < 20: return np.clip(q, 0, 100)
    goal = .5*np.nanmean(a)+.5*np.nanmean(b)+s[n:]                      # 湿度的记忆约三天，之后回到这个水平
    h = np.arange(H); d = PULL*np.minimum((h+1)/7, 1)*(goal-q[4])
    if np.isfinite(y[-1]): d = d+LAST*np.where(h == 0, 1., np.where(h == 1, .4, 0.))*(y[-1]-q[4])
    c = q[4]+d
    return np.clip(c+WIDE*(q-q[4]), 0, 100)


def predict(y, H, m, freq, start, name):
    y = np.asarray(y, float); b = base.base(y, H, m, freq, start, name)
    try:
        q = np.sort(_adjust(b.copy(), y, H, start, name), 0)
        if q.shape == (9, H) and np.isfinite(q).all(): return q
    except Exception: pass
    return b
