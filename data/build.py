# 原始下载 -> fresh.npz；每份 (时间, 变量)，每个变量按整段的均值方差标准化，让各变量在 MSE 里分量相同；_first 是 11 月 1 日的下标
import json, io, os, csv, re, numpy as np, datetime as d
D='./'; T0=d.datetime(2026,10,1); T1=d.datetime(2026,12,28); Z={}
def grid(rec, step):   # rec: {名字: {时刻: 值}} -> 规则网格，时刻取整，缺的往前填
    n=int((T1-T0).total_seconds()//step); X={}
    for k,v in rec.items():
        a=np.full(n,np.nan)
        for t,x in v.items():
            i=int(round((t-T0).total_seconds()/step))
            if 0<=i<n: a[i]=x
        X[k]=a
    last=max(np.nonzero(np.isfinite(a))[0].max() for a in X.values() if np.isfinite(a).any()); return X,last+1
def put(name, rec, step, day):
    X,L=grid(rec,step); keep=[]
    for k,a in X.items():
        a=a[:L]; m=np.isfinite(a)
        if m.mean()<.95: continue
        i=np.where(m,np.arange(L),0); np.maximum.accumulate(i,out=i); a=np.nan_to_num(a[i]); f=int(31*86400//step)
        if a[:f].std()<1e-6 or (np.diff(a)==0).mean()>.9: continue
        keep.append((k,(a-a.mean())/a.std()))
    Z[name]=np.stack([a for _,a in keep],1).astype('float32'); Z[name+'_day']=day; Z[name+'_first']=int(31*86400//step); print(name,Z[name].shape,'留下',len(keep),'/',len(X),[k for k,_ in keep][:6])
f=lambda s:d.datetime.fromisoformat(s.replace('Z','').split('+')[0].split('.')[0])
raw=lambda n:json.load(open(D+'raw/'+n+'.json'))
if os.path.exists(D+'raw/elexon.json'):
    R={}
    for r in raw('elexon'):
        for q in json.loads(r):
            for g in q['data']: R.setdefault(g['fuelType'],{})[f(q['startTime'])]=g['generation']
    put('F_gbgen',R,1800,48)
if os.path.exists(D+'raw/aemo.json'):
    R={}
    for k,v in raw('aemo').items():
        for q in csv.DictReader(io.StringIO(v)): R.setdefault(k.split('_')[0],{})[d.datetime.strptime(q['SETTLEMENTDATE'],'%Y/%m/%d %H:%M:%S')]=float(q['TOTALDEMAND'])
    put('F_aemo',R,300,288)
if os.path.exists(D+'raw/usgs.json'):
    R={}
    for k,v in raw('usgs').items():
        if v.startswith('ERR'): continue
        for s in json.loads(v)['value']['timeSeries'][:1]:
            for q in s['values'][0]['value']:
                t=d.datetime.fromisoformat(q['dateTime']).astimezone(d.timezone.utc).replace(tzinfo=None); x=float(q['value'])
                if x>-1e5: R.setdefault(k,{})[t]=x
    put('F_river',R,900,96)
if os.path.exists(D+'raw/iem.json'):
    R={}
    for k,v in raw('iem').items():
        for q in v.strip().split('\n')[1:]:
            a=q.split(',')
            if len(a)==3 and a[2]!='M': t=d.datetime.strptime(a[1],'%Y-%m-%d %H:%M'); R.setdefault(k,{})[(t+d.timedelta(minutes=30)).replace(minute=0)]=float(a[2])
    put('F_temp',R,3600,24)
if os.path.exists(D+'raw/wiki.json'):
    R={}
    for k,v in raw('wiki').items():
        for p in v:
            for q in json.loads(p).get('items',[]) if p.startswith('{') else []: R.setdefault(k,{})[d.datetime.strptime(q['timestamp'],'%Y%m%d%H')]=q['views']
    put('F_wiki',R,3600,24)
np.savez(D+'fresh.npz',**Z)
