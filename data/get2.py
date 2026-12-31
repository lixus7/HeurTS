# 第二套新数据：2026-10-01 到 12-28，只下载，不打分。每个来源并发不超过 3
import json,sys,time,datetime as d,urllib.request as u,urllib.parse as q
from concurrent.futures import ThreadPoolExecutor as P
D='./raw2/'
def get(url,t=90):
    e=None
    for k in range(4):
        try: return u.urlopen(u.Request(url,headers={'User-Agent':'ts-research-client/1.0','Accept':'*/*'}),timeout=t).read().decode('utf-8','replace')
        except Exception as x: e=x;time.sleep(6*(k+1))
    return 'ERR '+repr(e)
M=[('2026-10-01','2026-10-31'),('2026-11-01','2026-11-30'),('2026-12-01','2026-12-28')]
def run(name,J,n=2):
    with P(n) as x:R=dict(zip(['|'.join(k) for k,_ in J],x.map(lambda a:get(a[1]),J)))
    json.dump(R,open(D+name+'.json','w'));print(name,len(R),'失败',{k:v[:90] for k,v in R.items() if v.startswith('ERR') or len(v)<200},'总字节',sum(map(len,R.values())),flush=True)
s=sys.argv[1]
if s=='euload': run(s,[((c,a),f'https://api.energy-charts.info/public_power?country={c}&start={a}&end={b}') for c in 'de fr es it nl be at pl cz se no fi dk pt gr ro hu ch'.split() for a,b in M],1)
if s=='euprice': run(s,[((c,a),f'https://api.energy-charts.info/price?bzn={c}&start={a}&end={b}') for c in 'DE-LU FR ES IT-North NL BE AT PL CZ SE3 NO2 FI DK1 PT GR RO HU CH'.split() for a,b in M],1)
if s=='tide': run(s,[((c,a),f'https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?begin_date={a.replace("-","")}&end_date={b.replace("-","")}&station={c}&product=water_level&datum=MSL&time_zone=gmt&units=metric&format=json') for c in '9414290 8518750 8443970 8454000 8534720 8638610 8665530 8720218 8724580 8726520 8729840 8761724 8771450 8775870 9410170 9410660 9432780 9447130 9455920 1612340'.split() for a,b in M],3)
if s=='melb':
    R=[];off=0
    w=q.quote("sensing_date >= date'2026-10-01'");t=get(f'https://data.melbourne.vic.gov.au/api/explore/v2.1/catalog/datasets/pedestrian-counting-system-monthly-counts-per-hour/exports/csv?select=location_id%2Csensing_date%2Chourday%2Cpedestriancount&where={w}',240)
    json.dump({'csv':t},open(D+'melb.json','w'));print('melb',len(t),t[:120].replace('\n','|'))
if s=='pypi': run(s,[((c,),f'https://pypistats.org/api/packages/{c}/overall?mirrors=false') for c in 'numpy pandas requests scipy torch django flask fastapi matplotlib scikit-learn transformers pytest pillow sqlalchemy pydantic boto3 click jinja2 rich polars'.split()],1)
if s=='nlair': run(s,[((c,f,a),f'https://api.luchtmeetnet.nl/open_api/measurements?station_number={c}&formula={f}&start={a}T00:00:00Z&end={(d.date.fromisoformat(a)+d.timedelta(7)).isoformat()}T00:00:00Z&page=1') for c in 'NL49014 NL10404 NL01485 NL10636 NL10742 NL49012 NL10938 NL10241'.split() for f in('NO2','PM10') for a in [(d.date(2026,10,1)+d.timedelta(7*i)).isoformat() for i in range(13)]],2)
if s=='ukroad':
    t=json.loads(get('https://webtris.nationalhighways.co.uk/api/v1.0/sites'));S=[str(x['Id']) for x in t['sites'] if x['Status']=='Active'];S=S[::max(1,len(S)//40)][:40];f=lambda a:''.join(reversed(a.split('-')))
    run(s,[((c,a,p),f'https://webtris.nationalhighways.co.uk/api/v1.0/reports/{f(a)}/to/{f(b)}/daily?sites={c}&page={p}&page_size=3000') for c in S for a,b in M for p in('1',)],3)
