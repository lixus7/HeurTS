# 第三套新数据：只下载、清洗、冻结，不跑任何预测。
# 顺序：get3.py names（只取站点名录，按机械规则定名单）-> get3.py down 来源 -> get3.py build（冻结）-> get3.py check（对照接口）
import sys,os,io,re,csv,json,time,zipfile,hashlib,datetime as d,urllib.request as u,urllib.parse as q,numpy as np
from concurrent.futures import ThreadPoolExecutor as P
from zoneinfo import ZoneInfo
R='./';D=R+'raw3/';UTC=d.timezone.utc
T0=d.datetime(2026,10,1);T0D=d.datetime(2026,7,1);END=d.datetime(2026,12,28);EXAM=d.datetime(2026,11,1);WEEKS=8
SRC=dict(dkpow=('5T',288,300),firoad=('5T',288,300),dewind=('10T',144,600),uklevel=('15T',96,900),msbike=('15T',96,900),parking=('H',24,3600),o3=('H',24,3600),hkborder=('D',7,86400),edvisit=('D',7,86400),webuse=('D',7,86400))
def get(url,t=180,n=4,raw=False):
    e=None
    for k in range(n):
        try:
            r=u.urlopen(u.Request(url,headers={'User-Agent':'ts-research-client/1.0','Accept':'*/*','Accept-Encoding':'gzip'}),timeout=t);b=r.read()
            if r.headers.get('Content-Encoding')=='gzip':
                import gzip;b=gzip.decompress(b)
            return b if raw else b.decode('utf-8-sig','replace')
        except Exception as x:
            e=x
            if getattr(x,'code',0)==403:break   # 没有这个文件或不让取，都不重试
            time.sleep(max(5*(k+1),int((getattr(x,'headers',None) or {}).get('Retry-After') or 0)+2))
    return (b'ERR ' if raw else 'ERR ')+(repr(e).encode() if raw else repr(e))
def pick(L,k=24):   # 编号排序后等距取 k 个
    L=sorted(L);return L if len(L)<=30 else [L[i] for i in np.round(np.linspace(0,len(L)-1,k)).astype(int)]
def save(n,items):  # 一个来源一个压缩包
    with zipfile.ZipFile(D+n+'.zip.part','w',zipfile.ZIP_DEFLATED) as z:
        for k,v in items: z.writestr(k,v)
    os.replace(D+n+'.zip.part',D+n+'.zip')
    bad=[k for k,v in items if (v[:4]==b'ERR ' if isinstance(v,bytes) else v[:4]=='ERR ')];print(n,len(items),'个文件，失败',len(bad),bad[:12],os.path.getsize(D+n+'.zip'),'字节',flush=True)
def Z(n):
    z=zipfile.ZipFile(D+n+'.zip');return {k:z.read(k) for k in z.namelist()}
MS='https://raw.githubusercontent.com/od-ms/radverkehr-zaehlstellen/main/';UBA='https://luftdaten.umweltbundesamt.de/api/air-data/v4/';EA='https://environment.data.gov.uk/hydrology/id/'
DWD='https://opendata.dwd.de/climate_environment/CDC/observations_germany/climate/10_minutes/wind/recent/';BS='https://data.bs.ch/api/explore/v2.1/catalog/datasets/100014/';BL='https://data.bl.ch/api/explore/v2.1/catalog/datasets/12610/'
HK='https://www.immd.gov.hk/opendata/eng/transport/immigration_clearance/statistics_on_daily_passenger_traffic.csv';RKI='https://raw.githubusercontent.com/robert-koch-institut/Daten_der_Notaufnahmesurveillance/main/Notaufnahmesurveillance_Zeitreihen_Syndrome.tsv'
DK='https://api.energidataservice.dk/dataset/ElectricityProdex5MinRealtime';FI='https://tie.digitraffic.fi/api/tms/v1/'
def names():
    N={};n={}
    r=json.loads(get(DK+'?limit=2'))['records'];L=[f"{x['PriceArea']}_{c}" for x in r for c,v in x.items() if v is not None and c not in('Minutes5UTC','Minutes5DK','PriceArea')];N['dkpow']=sorted(x for x in L if x!='DK2_ExchangeGreatBelt');n['dkpow']=len(L)
    L=[x['properties']['tmsNumber'] for x in json.loads(get(FI+'stations'))['features'] if x['properties']['collectionStatus']=='GATHERING'];N['firoad']=[str(x) for x in pick(L,20)];n['firoad']=len(L)
    S={l.split()[0]:l.split()[1:3] for l in get(DWD+'zehn_min_ff_Beschreibung_Stationen.txt').splitlines()[2:] if l.strip()};L=[x for x in sorted(set(re.findall(r'wind_(\d{5})_akt',get(DWD)))) if x in S and S[x][0]<'20261001' and S[x][1]>='20261227'];N['dewind']=pick(L);n['dewind']=len(L)
    A={x['stationGuid']:x for x in csv.DictReader(io.StringIO(get(EA+'stations.csv?observedProperty=waterLevel&_limit=20000')))}
    L=[x['notation'] for x in csv.DictReader(io.StringIO(get(EA+'measures.csv?observedProperty=waterLevel&periodName=15min&_limit=20000'))) if x['hasTelemetry']=='true' and x['notation'].endswith('level-i-900-m-qualified') and A.get(x['station'].split('/')[-1],{}).get('status.label')=='Active'];N['uklevel']=pick(L);n['uklevel']=len(L)
    L=[str(x['directory']) for x in json.loads(get(MS+'site_min.json'))];N['msbike']=pick(L);n['msbike']=len(L)
    L=[x['id'] for x in json.loads(get(BS+'records?group_by=id&limit=100&where='+q.quote("published>=date'2026-10-01'")))['results']];N['parking']=pick(L);n['parking']=len(L)
    t=json.loads(get(UBA+'measures/limits?lang=en'))['data'];L=[int(x[2]) for x in t.values() if x[0]=='2' and x[1]=='3' and x[3]<'2026-10-01' and x[4]>='2026-12-27'];N['o3']=[str(x) for x in pick(L)];n['o3']=len(L)
    c=[x for x in csv.reader(io.StringIO(get(HK))) if len(x)>6][1:];L={}
    for x in c:
        if x[0][6:]+x[0][3:5]>='202607':L[x[1]+'_'+x[2]]=L.get(x[1]+'_'+x[2],0)+1
    N['hkborder']=pick([k for k,v in L.items() if v>=.95*max(L.values())]);n['hkborder']=len(L)
    L={}
    for l in get(RKI).splitlines()[1:]:
        x=l.split('\t')
        if x[0]>='2026-07-01' and x[1]=='all':L[x[3]+'_'+x[2]]=L.get(x[3]+'_'+x[2],0)+1
    N['edvisit']=pick([k for k,v in L.items() if v>=.95*max(L.values())]);n['edvisit']=len(L)
    L={}  # 这个接口的字段名和内容错了一位：dataset_id 里是日期，date 里是标题，dataset_title 里是编号
    for x in csv.reader(io.StringIO(get(BL+'exports/csv?select=dataset_id,dataset_title,visitors')),delimiter=';'):
        if '2026-07-01'<=x[0]<='2026-12-27':L.setdefault(x[1],set()).add(x[0])
    N['webuse']=pick([k for k,v in L.items() if len(v)>=.95*180]);n['webuse']=len(L)
    json.dump({'名录总数':n,'名单':N,'取名录时间':d.datetime.now(UTC).isoformat()},open(D+'names.json','w'),ensure_ascii=False,indent=1);[print(k,n[k],'->',len(v),v) for k,v in N.items()]
def down(s):
    N=json.load(open(D+'names.json'))['名单'][s]
    if s=='dkpow':
        J=[('2026-09-30','2026-10-16'),('2026-10-16','2026-11-01'),('2026-11-01','2026-11-16'),('2026-11-16','2026-12-01'),('2026-12-01','2026-12-16'),('2026-12-16','2026-12-29')];save(s,[(a+'.json',(time.sleep(20),get(f'{DK}?start={a}T00:00&end={b}T00:00&limit=0&sort=Minutes5UTC'))[1]) for a,b in J])
    if s=='firoad':
        J=[(k,x) for k in N for x in range(273,362)]   # 当地日 9-30 到 12-27
        def f(a): time.sleep(.6);return (f'{a[0]}_{a[1]}.csv',get(f'{FI}history/raw/lamraw_{a[0]}_26_{a[1]}.csv',60,3))
        with P(2) as x:save(s,list(x.map(f,J)))
    if s=='dewind':save(s,[(k+'.zip',get(f'{DWD}10minutenwerte_wind_{k}_akt.zip',raw=True)) for k in N])
    if s=='uklevel':save(s,[(k+'.json',(time.sleep(1),get(f'{EA}measures/{k}/readings.json?mineq-date=2026-10-01&max-date=2026-12-28&_limit=20000'))[1]) for k in N])
    if s=='msbike':save(s,[(f'{k}_{m}.csv',(time.sleep(.3),get(f'{MS}{k}/2026-{m}.csv'))[1]) for k in N for m in(10,11,12)])
    if s=='parking':save(s,[(k+'.csv',(time.sleep(1),get(BS+'exports/csv?select=published,id,free,total&where='+q.quote(f"id='{k}' and published>=date'2026-10-01'")))[1]) for k in N])
    if s=='o3':save(s,[(k+'.json',(time.sleep(1),get(f'{UBA}measures/json?date_from=2026-10-01&time_from=1&date_to=2026-12-28&time_to=9&station={k}&component=3&scope=2&lang=en'))[1]) for k in N])
    if s=='hkborder':save(s,[('all.csv',get(HK))])
    if s=='edvisit':save(s,[('all.tsv',get(RKI))])
    if s=='webuse':save(s,[('all.csv',get(BL+'exports/csv?select=dataset_id,dataset_title,visitors,interactions'))])
def loc(t,z):   # 当地时间 -> UTC；夏令时结束时重叠的那一小时分不清，返回 None
    a,b=[t.replace(tzinfo=z,fold=f).astimezone(UTC).replace(tzinfo=None) for f in(0,1)];return a if a==b else None
def grid(rec,step,t0,end=END):   # 同一格有多个读数取平均，没有就是缺失
    n=int((end-t0).total_seconds()//step);s=np.zeros(n);c=np.zeros(n)
    for t,x in rec:
        if t is None or x is None:continue
        i=int((t-t0).total_seconds()//step)
        if 0<=i<n:s[i]+=x;c[i]+=1
    return np.where(c>0,s/np.maximum(c,1),np.nan)
iso=lambda t:d.datetime.fromisoformat(t[:19]);LOG={}
def parse(s):
    N=json.load(open(D+'names.json'))['名单'][s];F=Z(s);step=SRC[s][2];X={}
    if s=='dkpow':
        r={}
        for v in F.values():
            for x in json.loads(v)['records']:
                for c,y in x.items():
                    if y is not None and c not in('Minutes5UTC','Minutes5DK','PriceArea'):r.setdefault(f"{x['PriceArea']}_{c}",{})[iso(x['Minutes5UTC'])]=y
        X={k:grid(r.get(k,{}).items(),step,T0) for k in N}
    if s=='firoad':
        z=ZoneInfo('Europe/Helsinki');n=int((END-T0).total_seconds()//step)
        for k in N:
            a=np.full(n,np.nan);miss=[];bad=tot=0
            for x in range(273,362):
                v=F[f'{k}_{x}.csv'].decode();day=d.datetime(2026,1,1)+d.timedelta(x-1)
                if v[:4]=='ERR ' or not v.strip():miss.append(day.date().isoformat());continue
                lo,hi=[int(((day+d.timedelta(j)).replace(tzinfo=z).astimezone(UTC).replace(tzinfo=None)-T0).total_seconds()//step) for j in(0,1)];a[max(lo,0):max(min(hi,n),0)]=0
                H={}
                for l in v.splitlines():
                    c=l.split(';');tot+=1
                    if len(c)<13 or c[12]!='0':bad+=1;continue
                    h=(int(c[3]),int(c[4])//5);H[h]=H.get(h,0)+1
                for (h,m),y in H.items():
                    t=loc(day+d.timedelta(hours=h,minutes=5*m),z)
                    if t is None:continue
                    i=int((t-T0).total_seconds()//step)
                    if 0<=i<n:a[i]+=y
            i=int((d.datetime(2026,10,25)-T0).total_seconds()//step);a[i:i+24]=np.nan   # 10-25 当地 3 点出现两次
            X[k]=a;LOG.setdefault(s,{})[k]=dict(缺文件的日子=miss,错误记录=bad,总记录=tot)
    if s=='dewind':
        for k in N:
            y=zipfile.ZipFile(io.BytesIO(F[k+'.zip']));r=[]
            for l in y.read([q for q in y.namelist() if q.startswith('produkt')][0]).decode('latin1').splitlines()[1:]:
                c=l.split(';')
                if c[1].strip()>='202610010000':x=float(c[3]);r.append((d.datetime.strptime(c[1].strip(),'%Y%m%d%H%M'),None if x==-999 else x))
            X[k]=grid(r,step,T0)
    if s=='uklevel':
        for k in N:
            I=json.loads(F[k+'.json'])['items'];Q={}
            for x in I:Q[x.get('quality')]=Q.get(x.get('quality'),0)+1
            X[k[:36]]=grid([(iso(x['dateTime']),x.get('value') if x.get('quality') not in('Missing','Suspect') else None) for x in I if int(x['dateTime'][14:16])%15==0 and x['dateTime'][17:19]=='00'],step,T0);LOG.setdefault(s,{})[k[:36]]=Q
    if s=='msbike':
        z=ZoneInfo('Europe/Berlin')
        for k in N:
            r=[]
            for m in(10,11,12):
                L=list(csv.reader(io.StringIO(F[f'{k}_{m}.csv'].decode('utf-8-sig'))));assert L[0][1].startswith(k),L[0]
                r+=[(loc(d.datetime.fromisoformat(c[0]),z),float(c[1]) if c[1]!='' else None) for c in L[1:] if len(c)>1]
            X[k]=grid(r,step,T0)
    if s=='parking':
        for k in N:X[k.replace('baselparkhaus','')]=grid([(d.datetime.fromisoformat(c['published']).astimezone(UTC).replace(tzinfo=None),float(c['free']) if c['free'] else None) for c in csv.DictReader(io.StringIO(F[k+'.csv'].decode('utf-8-sig')),delimiter=';')],step,T0)
    if s=='o3':   # 时间标的是小时起点，全年固定 UTC+1（2026-03-29 当地不存在的 2 点也有读数，已核）
        for k in N:X[k]=grid([(iso(t)-d.timedelta(hours=1),v[2]) for t,v in json.loads(F[k+'.json'])['data'][k].items()],step,T0)
    if s=='hkborder':
        r={}
        for c in list(csv.reader(io.StringIO(F['all.csv'].decode('utf-8-sig'))))[1:]:
            if len(c)>6 and c[0][6:]=='2026':r.setdefault(c[1]+'_'+c[2],[]).append((d.datetime.strptime(c[0],'%d-%m-%Y'),float(c[6])))
        X={k:grid(r[k],step,T0D) for k in N}
    if s=='edvisit':
        r={}
        for l in F['all.tsv'].decode().splitlines()[1:]:
            c=l.split('\t')
            if c[0]>='2026-07-01' and c[1]=='all':r.setdefault(c[3]+'_'+c[2],[]).append((iso(c[0]),None if c[4]=='NA' else float(c[4])))
        X={k:grid(r[k],step,T0D) for k in N}
    if s=='webuse':
        r={}
        for c in csv.reader(io.StringIO(F['all.csv'].decode('utf-8-sig')),delimiter=';'):
            if c[0][:5]=='2026-':r.setdefault(c[1],[]).append((iso(c[0]),float(c[2])))
        X={k:grid(r[k],step,T0D) for k in N}
    if s not in('hkborder','edvisit','webuse'):   # 连续 24 小时一动不动 = 停摆，记缺失；丹麦的零保留
        for k,x in X.items():
            w=SRC[s][1];b=np.flatnonzero(np.r_[True,~(x[1:]==x[:-1]),True]);c=0
            for i,j in zip(b[:-1],b[1:]):
                if j-i>=w and np.isfinite(x[i]) and not(s=='dkpow' and x[i]==0):x[i:j]=np.nan;c+=j-i
            if c:LOG.setdefault('停摆',{}).setdefault(s,{})[k]=int(c)
    L=max(np.flatnonzero(np.isfinite(x)).max()+1 for x in X.values() if np.isfinite(x).any());return {k:x[:L] for k,x in X.items()}   # 末尾全都没有数据的几步去掉
def build(out=R+'set3.npz'):
    O={};M={};B={}
    for s,(f,m,step) in SRC.items():
        X=parse(s);t0=T0D if f=='D' else T0;i=int((EXAM-t0).total_seconds()//step);H=7*86400//step;K=[];C={};W=0;V=0
        for k,x in sorted(X.items()):
            a,b=np.isfinite(x[i:]).mean(),np.isfinite(x[:i]).mean();sd=np.nanstd(x[i:]) if a>0 else 0
            if k in('DK1_SolarPower','DK2_SolarPower'):C[k]='来源写明光伏夜间数值有误，核对属实（夜里报出几到几十兆瓦，DK2 到 12-04 才归零）';continue
            if a>=.95 and b>=.9 and sd>0:
                O[f'{s}|{k}']=x;K.append(k);V+=np.isnan(x).mean()
                W+=sum(len(x[i+w*H:i+(w+1)*H])==H and np.isfinite(x[:i+w*H]).mean()>.9 and np.isfinite(x[i+w*H:i+(w+1)*H]).mean()>.9 for w in range(WEEKS))
            else:C[k]=f'考试段有效 {a:.1%}，之前有效 {b:.1%}'+('' if sd>0 else '，考试段不变')
        M[s]=dict(m=m,freq=f,H=H,first=i,weeks=WEEKS,series=K);B[s]=dict(条数=len(K),步数=len(X[next(iter(X))]),窗口=W,应有窗口=8*len(K),平均缺失=V/max(len(K),1),剔除=C);print(s,B[s],flush=True)
    O['meta']=np.array(json.dumps(M));np.savez_compressed(out,**O);h=hashlib.sha256(open(out,'rb').read()).hexdigest();json.dump(dict(统计=B,记录=LOG,sha256=h),open(D+'build.json','w'),ensure_ascii=False,indent=1,default=float);print(h)
def again(s,k,day):   # 重新向接口要一天的数，换算写得跟 parse 分开，用来对账。返回 {UTC 时刻: 值}
    e=day+d.timedelta(1);a=day.date().isoformat();b=e.date().isoformat();O={};h=d.timedelta(hours=1)
    if s=='dkpow':
        A,c=k.split('_');J=json.loads(get(f"{DK}?start={a}T00:00&end={(e+h*24).date()}T00:00&limit=0&filter="+q.quote(json.dumps({'PriceArea':[A]}))))['records'];O={iso(x['Minutes5UTC']):x[c] for x in J}
    if s=='firoad':   # 11 月以后芬兰当地 = UTC+2
        for j in(0,1):
            x=day+d.timedelta(j)
            for i in range(288):O.setdefault(x-2*h+d.timedelta(minutes=5*i),0)
            v=get(f'{FI}history/raw/lamraw_{k}_26_{x.timetuple().tm_yday}.csv',60,8);assert v[:4]!='ERR ',v
            for l in v.splitlines():
                c=l.split(';')
                if len(c)>12 and c[12]=='0':t=x-2*h+d.timedelta(hours=int(c[3]),minutes=int(c[4])//5*5);O[t]=O[t]+1
    if s=='dewind':
        y=zipfile.ZipFile(io.BytesIO(get(f'{DWD}10minutenwerte_wind_{k}_akt.zip',raw=True)));L=y.read([n for n in y.namelist() if 'produkt' in n][0]).decode('latin1').splitlines()
        for l in L[1:]:
            c=l.split(';')
            if c[1].startswith(a.replace('-','')):O[d.datetime.strptime(c[1],'%Y%m%d%H%M')]=float(c[3])
    if s=='uklevel':O={iso(x['dateTime']):x.get('value') for x in json.loads(get(f'{EA}measures/{k}-level-i-900-m-qualified/readings.json?date={a}'))['items']}
    if s=='msbike':
        for y in {a[5:7],b[5:7]}:
            for l in get(f'{MS}{k}/2026-{y}.csv').splitlines()[1:]:c=l.split(',');O[d.datetime.fromisoformat(c[0])-h]=float(c[1])
    if s=='parking':
        for x in json.loads(get(BS+'records?limit=100&where='+q.quote(f"id='baselparkhaus{k}' and published>=date'{a}' and published<date'{b}'")))['results']:t=d.datetime.fromisoformat(x['published']).astimezone(UTC).replace(tzinfo=None);O[t.replace(minute=0,second=0)]=x['free']
    if s=='o3':O={iso(t)-h:v[2] for t,v in json.loads(get(f'{UBA}measures/json?date_from={a}&time_from=1&date_to={b}&time_to=2&station={k}&component=3&scope=2&lang=en'))['data'][k].items()}
    if s=='hkborder':
        for l in get(HK).splitlines():
            c=l.split(',')
            if c[0]==day.strftime('%d-%m-%Y') and c[1]+'_'+c[2]==k:O[day]=float(c[6])
    if s=='edvisit':
        y,g=k.split('_')
        for l in get(RKI).splitlines():
            c=l.split('\t')
            if c[:4]==[a,'all',g,y]:O[day]=float(c[4])
    if s=='webuse':
        for x in json.loads(get(BL+'records?limit=100&where='+q.quote(f'dataset_title="{k}"')+'&order_by='+q.quote('dataset_id desc')))['results']:O[iso(x['dataset_id']+'T00:00:00')]=x['visitors']
    return O
def check(f=R+'set3.npz',n=5,seed=20261228):
    A=np.load(R+'set2.npz');B=np.load(f);a,b=json.loads(str(A['meta'])),json.loads(str(B['meta']));sig=lambda M:{(k,type(v).__name__) for m in M.values() for k,v in m.items()}
    print('meta 字段和类型一致',sig(a)==sig(b),sorted(sig(b)));print('meta 存法一致',A['meta'].dtype.kind==B['meta'].dtype.kind and A['meta'].shape==B['meta'].shape)
    print('键名都是 名字|序列 且和 meta 对得上',{f'{s}|{k}' for s in b for k in b[s]['series']}|{'meta'}==set(B.files),{f'{s}|{k}' for s in a for k in a[s]['series']}|{'meta'}==set(A.files));print('数组类型和维数一致',{(A[k].dtype.str,A[k].ndim) for k in A.files if k!='meta'}=={(B[k].dtype.str,B[k].ndim) for k in B.files if k!='meta'})
    for s,m in b.items():
        t0=T0D if m['freq']=='D' else T0;st=SRC[s][2];X=[B[f'{s}|{k}'] for k in m['series']];L={len(x) for x in X};ok=t0+d.timedelta(seconds=m['first']*st)==EXAM and len(L)==1 and min(L)>=m['first']+8*m['H'] and m['H']*st==7*86400;w=7*86400//st;J=[]
        for k,x in zip(m['series'],X):   # 单位突变：相邻两周的中位绝对值差十倍以上
            v=[np.nanmedian(abs(x[i:i+w])) if np.isfinite(x[i:i+w]).any() else np.nan for i in range(0,len(x)-w+1,w)];r=[max(p,q_)/max(min(p,q_),1e-9) for p,q_ in zip(v,v[1:]) if np.isfinite(p+q_) and max(p,q_)>0]
            if r and max(r)>10:J.append((k,[float(f'{y:.3g}') for y in v]))
        rep=0
        for x in X:c=np.flatnonzero(np.r_[True,~(x[1:]==x[:-1]),True]);g=np.diff(c);rep=max(rep,max([int(y) for y,i in zip(g,c) if np.isfinite(x[i]) and x[i]!=0] or [0]))
        print(s,'起点、长度、步数对得上',ok,'长度',L,'最长非零不变',rep,'步；相邻两周中位差十倍以上的',J)
    r=np.random.default_rng(seed);K=sorted(k for k in B.files if k!='meta')
    for k in r.choice(K,n,replace=False):
        s,x=k.split('|',1);m=b[s];t0=T0D if m['freq']=='D' else T0;st=SRC[s][2];day=EXAM+d.timedelta(int(r.integers(0,56)));G=again(s,x,day);i=int((day-t0).total_seconds()//st);H=86400//st;v=B[k][i:i+H];g=np.array([np.nan if G.get(day+d.timedelta(seconds=j*st)) is None else G[day+d.timedelta(seconds=j*st)] for j in range(H)],float);print('重取',k,day.date(),'点数',H,'完全一致',int((np.isclose(v,g)|(np.isnan(v)&np.isnan(g))).sum()),'库里前三个',v[:3],'接口前三个',g[:3],flush=True);time.sleep(3)
def rescue():   # 半截的 firoad.zip：逐条按校验和捞回，缺的记成 ERR 等 refill 重下
    import struct,zlib
    B=open(D+'firoad.zip','rb').read();i=0;F={}
    while B[i:i+4]==b'PK\x03\x04':
        crc,c,_,a,x=struct.unpack('<IIIHH',B[i+14:i+30]);k=B[i+30:i+30+a].decode();j=i+30+a+x
        try:
            v=zlib.decompress(B[j:j+c],-15)
            if zlib.crc32(v)!=crc:break
        except zlib.error:break
        F[k]=v;i=j+c
    N=json.load(open(D+'names.json'))['名单']['firoad'];K=[f'{a}_{x}.csv' for a in N for x in range(273,362)];print('捞回',len(F),'缺',len([k for k in K if k not in F]),[k for k in K if k not in F][:3]);save('firoad',[(k,F.get(k,b'ERR lost')) for k in K])
def refill():   # 只补芬兰失败的文件，403 是那天没有这个文件，不补；单线程，每次隔 1.5 秒（接口每分钟约限 60 次）
    F=Z('firoad');b=[k for k,v in F.items() if v[:4]==b'ERR ' and b'403' not in v];print('要补',len(b),{x:sum(F[k].decode().startswith('ERR') and x in F[k].decode() for k in b) for x in('429','503','404')},flush=True)
    for k in b:time.sleep(1.5);a,x=k[:-4].split('_');F[k]=get(f'{FI}history/raw/lamraw_{a}_26_{x}.csv',60,3)
    save('firoad',F.items())
if __name__=='__main__':
    if sys.argv[1]=='names':names()
    if sys.argv[1]=='down':[down(s) for s in (sys.argv[2:] or SRC)]
    if sys.argv[1]=='build':build(*sys.argv[2:])
    if sys.argv[1]=='check':check(*sys.argv[2:])
    if sys.argv[1]=='refill':refill()
    if sys.argv[1]=='rescue':rescue()
