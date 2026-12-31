"""Run with python get.py. Cached raw files pin the original samples."""
import os, sys, time, json, zipfile, io, re, requests
from pathlib import Path
import pandas as pd
import numpy as np
from collections import Counter
A,M,stats,excluded={},{},{},{}

def pick(ids):
    # Evenly spaced ranks, including both endpoints. No resampling after QC.
    s=sorted(set(ids))
    return [s[i] for i in np.linspace(0,len(s)-1,min(24,len(s))).round().astype(int)]

def start(name):
    global src,path,used,blocked
    src=name;path=Path('raw_'+name+'.zip');blocked=False
    used=sum(i.file_size for i in zipfile.ZipFile(path).infolist()) if path.exists() else 0

def get(key,url,params=None,fresh=False):
    global used,blocked
    if path.exists() and not fresh:
        with zipfile.ZipFile(path) as z:
            if key in z.namelist(): return z.read(key)
    assert not blocked and "--offline" not in sys.argv, "Missing ZIP member in offline mode"
    time.sleep(.65)
    with requests.get(url,params=params,headers={'User-Agent':'ts-research-client/1.0'},timeout=(15,180),stream=True) as r:
        if r.status_code in (401,403,429): blocked=True
        r.raise_for_status()
        b=bytearray()
        for part in r.iter_content(65536):
            used+=len(part)
            if used>295000000: raise ValueError('size limit')
            b.extend(part)
    if not fresh:
        with zipfile.ZipFile(path,'a',8) as z:z.writestr(key,b)
    return bytes(b)

def js(*a,**k):return json.loads(get(*a,**k))

def pack(df,freq,tz,labels,desc,unit,agency,url,licence,licence_quote,licence_url,kind='count',integer=True):
    d=freq=='D'; n={'D':1,'H':24,'15T':96,'5T':288,'30T':48,'10T':144}[freq]
    H=n*7;first=(123 if d else 31)*n
    grid=pd.date_range('2026-07-01' if d else '2026-10-01',periods=first+8*H,freq=pd.Timedelta(days=1)/n,tz=None if d else 'UTC')
    assert (df.index.tz is None)==d
    df=df.reindex(grid).astype('float64')
    if not d and not integer:
        for k,x in df.items():
            df.loc[x.ne(0)&(x.groupby(x.ne(x.shift()).cumsum()).transform('size')>=n),k]=np.nan
    series=[];w=0;missing=[];excluded[src]=[]
    for k,x in df.items():
        a=x.to_numpy();weeks=a[first:].reshape(8,H)
        ok=(np.isnan(weeks).mean(1)<=.1).sum()
        if np.isnan(a[:first]).mean()>.1 or ok<6 or x.nunique()<2:
            excluded[src].append(str(k));continue
        valid=a[np.isfinite(a)]
        assert not np.isinf(a).any() and (valid % 1 == 0).all()
        assert all(not np.array_equal(a,b,equal_nan=True) for b in A.values())
        if any(np.isfinite(b).any() and np.array_equal(b,a[first+(j-1)*H:first+j*H],equal_nan=True) for j,b in enumerate(weeks)):
            print("repeat",src,k);excluded[src].append(str(k));continue
        series.append(str(k));w+=int(ok);missing.append(x.isna().mean())
        A[src+'|'+str(k)]=a
    print(src,len(series),w,np.mean(missing) if missing else '-',excluded[src],flush=True)
    if len(series)<6:
        for k in series:del A[src+'|'+k]
        return
    stats[src]=(w,np.mean(missing))
    M[src]=dict(m=7 if d else n,H=H,first=first,weeks=8,freq=freq,tz=tz,series=series,desc=desc,labels={str(k):labels[k] for k in df if str(k) in series},unit=unit,agency=agency,url=url,licence=licence,licence_quote=licence_quote,licence_url=licence_url,kind=kind)
    np.savez_compressed('saving.npz',meta=np.array(json.dumps(M)),**A)
    os.replace('saving.npz','set5.npz')
cc='CC BY 4.0','Share — copy and redistribute the material in any medium or format for any purpose, even commercially.','https://creativecommons.org/licenses/by/4.0/'
odbl='ODbL 1.0','These rights explicitly include commercial use, and do not exclude any field of endeavour.','https://opendatacommons.org/licenses/odbl/1-0/'

def bologna():
    start('bologna')
    url='https://opendata.comune.bologna.it/api/explore/v2.1/catalog/datasets/colonnine-conta-bici/'
    ids=pick(x['colonnina'] for x in js('stations.json',url+'records?group_by=colonnina&limit=100')['results'])
    t=pd.read_csv(io.BytesIO(get('counts.csv',url+'exports/csv',dict(select='data,colonnina,totale',where="data >= date'2026-10-01' and data < date'2026-12-28'",timezone='UTC'))),sep=';')
    t.data=pd.to_datetime(t.data,utc=True)
    df=t.drop_duplicates(['data','colonnina'],keep=False).pivot(index='data',columns='colonnina',values='totale').reindex(columns=ids)
    pack(df,'H','Europe/Rome',{k:'Bicycle counter at '+k.replace('_',' ') for k in ids},'Hourly bicycle counts at fixed counting stations in Bologna, using the reported total across directions.','bicycles','Comune di Bologna',url,*cc)

def bike(city):
    start(city)
    host=city+'bysykkel.no'
    s=js('stations.json',f'https://gbfs.urbansharing.com/{host}/station_information.json')['data']['stations']
    labs={int(x['station_id']):'Bike station at '+x['name'] for x in s}
    ids=pick(labs)
    url=f'https://data.urbansharing.com/{host}/trips/v1/2026/'
    rows=[]
    for m in range(7,13):
        k=f'{m:02}.csv'
        t=pd.read_csv(io.BytesIO(get(k,url+k)),usecols=['started_at','start_station_id'])
        t=t[t.start_station_id.isin(ids)].copy()
        t['day']=pd.to_datetime(t.started_at,utc=True,format='mixed').dt.tz_convert('Europe/Oslo').dt.tz_localize(None).dt.normalize()
        rows.append(t)
    df=pd.concat(rows).groupby(['day','start_station_id']).size().unstack().reindex(columns=ids)
    pack(df,'D','Europe/Oslo',labs,f'Daily counts of bike share trips by departure station in {city.title()}, grouped by local start date.','trips',city.title()+' Bysykkel',url,'NLOD 2.0','The licensee may share the information with others, change the information and use the information in the way he or she wants to.','https://data.norge.no/nlod/en/2.0')
cc0='CC0 1.0','You can copy, modify, distribute and perform the work, even for commercial purposes, all without asking permission.','https://creativecommons.org/publicdomain/zero/1.0/'

def district(t,ids):
    t=pd.DataFrame(t)
    t['id']=t.id.astype(str);t.day=pd.to_datetime(t.day);t.n=t.n.astype(float)
    return t.groupby(['day','id']).n.sum().unstack().reindex(columns=ids)

def council(n):return {str(i):f'City Council District {i}' for i in range(1,n+1)}
cities={
'kcmo':('kcmo.org','d4px-6rwg','open_date_time','council_district','America/Chicago',council(6),'City of Kansas City, Missouri','Daily MyKCMO call center issues by opening date and council district in Kansas City, Missouri.'),
'la':('lacity.org','2cy6-i7zn','createddate','locator_council_district','America/Los_Angeles',council(15),'City of Los Angeles - Information Technology Agency','Daily municipal service requests in Los Angeles by council district and local creation date.'),
'austin':('austintexas.gov','xwdj-i9he','sr_created_date','sr_location_council_district','America/Chicago',council(10),'City of Austin','Daily public service requests submitted to Austin’s municipal service system, grouped by creation date and council district.'),
'nola':('nola.gov','es9j-6y5d','timecreate','policedistrict','America/Chicago',{str(i):f'Police District {i}' for i in range(1,9)},'City of New Orleans / Orleans Parish Communication District','Hourly counts of published calls for service in New Orleans, grouped by police district and call creation time.'),
'moco':('montgomerycountymd.gov','98cc-bc7d','start_time','police_district_number','America/New_York',{f'{i}D':f'Police District {i}' for i in range(1,7)},'Montgomery County, Maryland','Daily police dispatch incidents in Montgomery County, Maryland, grouped by start date and police district.')}

def soc(name):
    start(name)
    host,code,dt,zone,tz,labels,agency,desc=cities[name]
    url=f'https://data.{host}/resource/{code}.json'
    lic=cc0 if name in ('la','nola') else ('Public Domain','"name" : "Public Domain"',f'https://data.{host}/api/views/{code}')
    def counts(key,group,a,b,fresh=False):
        p={'$select':f'{group},{zone} as id,count(*) as n','$where':f"{dt} >= '{a}' and {dt} < '{b}'",'$group':re.sub(' as (day|hr)','',group)+','+zone,'$limit':50000}
        t=js(key,url,p,fresh)
        assert len(t)<50000
        return t
    # Fewer than six districts with enough hourly history triggers daily aggregation.
    if name in ('la','austin'):
        h=counts('history.json',f'date_trunc_ymd({dt}) as day,date_extract_hh({dt}) as hr','2026-09-30','2026-11-01')
        for x in h:x['day']=x['day'][:10]+'T'+x['hr'].zfill(2)
        u=district(h,labels);u.index=u.index.tz_localize(tz).tz_convert('UTC')
        miss=u.reindex(pd.date_range('2026-10-01',periods=744,freq='h',tz='UTC')).isna().mean()
        print(name,'hourly history passed',sum(miss<=.1))
        assert sum(miss<=.1)<6
    def read(a='2026-07-01',b='2026-12-27',fresh=False):
        return district(counts('daily.json',f'date_trunc_ymd({dt}) as day',a,b,fresh),labels)
    # Local timestamps have no offset in the source. Discard ambiguous wall times.
    if name=='nola':
        df=district(counts('hourly.json','substring(timecreate,1,13) as day','2026-09-30','2026-12-27'),labels)
        df.index=df.index.tz_localize(tz,ambiguous='NaT').tz_convert('UTC')
        pack(df[df.index.notna()],'H',tz,labels,desc,'calls',agency,url,*lic)
    else:
        pack(read(),'D',tz,labels,desc,'incidents' if name=='moco' else 'requests',agency,url,*lic)
    return read

def boston():
    start('boston')
    url='https://data.boston.gov/api/3/action/datastore_search_sql'
    records=[]
    for field,code in [('open_dt','1a0b420d-99f1-4887-9851-990b2a5a6e17'),('open_date','254adca6-64ab-4c5c-9fc0-a6da622be185')]:
        sql=f'SELECT CAST({field} AS date) AS day,city_council_district AS id,count(*) AS n FROM "{code}" GROUP BY 1,2'
        records+=js(field+'.json',url,dict(sql=sql))['result']['records']
    labels=council(9)
    pack(district(records,labels),'D','America/New_York',labels,'Daily counts of Boston municipal service requests by council district and opening date, combining the legacy and new case systems.','requests','City of Boston','https://data.boston.gov/dataset/311-service-requests','ODC PDDL 1.0','The PDDL imposes no restrictions on your use of the PDDL licensed database.','https://opendatacommons.org/licenses/pddl/summary/')

def verify(live=True):
    assert len(M)==9
    with np.load('set5.npz',allow_pickle=False) as z:
        meta=json.loads(z['meta'].item())
        keys={s+'|'+k for s,m in meta.items() for k in m['series']}
        assert set(z.files)==keys|{'meta'} and meta==M
        seen=set()
        for name,m in meta.items():
            assert 6<=len(m['series'])<=24 and set(m['labels'])==set(m['series'])
            d=m['freq']=='D'
            assert (m['first'],m['H'],m['m'],m['weeks'])==((123,7,7,8) if d else (744,168,24,8))
            for k in m['series']:
                assert '|' not in k
                a=z[name+'|'+k];i=m['first'];h=m['H']
                assert a.dtype==np.float64 and a.shape==(i+8*h,)
                assert np.isnan(a[:i]).mean()<=.1 and np.unique(a[np.isfinite(a)]).size>1
                assert (np.isnan(a[i:].reshape(8,h)).mean(axis=1)<=.1).sum()>=6
                key=np.nan_to_num(a,nan=-np.inf).tobytes()
                assert key not in seen
                seen.add(key)
                # Check every possible full week, even when it straddles a window boundary.
                same = (a[h:] == a[:-h]) | (np.isnan(a[h:]) & np.isnan(a[:-h]))
                assert not np.any(np.convolve(same,np.ones(h),'valid') == h), (name,k)
        print('verified',len(meta),len(keys))
        if live:
            hourly_check(z)
            for name,day,k in [('la','2026-10-07','1'),('austin','2026-11-11','5'),('moco','2026-12-09','6D')]:
                start(name)
                end=str((pd.Timestamp(day)+pd.Timedelta(days=1)).date())
                host,code,dt,zone,*_=cities[name]
                url=f'https://data.{host}/resource/{code}.json'
                t=js('',url,{'$select':'count(*) as n','$where':f"{dt} >= '{day}' and {dt} < '{end}' and {zone} = '{k}'"},True)
                assert float(t[0]['n'])==z[name+'|'+k][(pd.Timestamp(day)-pd.Timestamp('2026-07-01')).days]
                print('fresh OK',name,k,day,flush=True)

def nantes():
    start('nantes')
    url = 'https://data.nantesmetropole.fr/api/explore/v2.1/catalog/datasets/244400404_comptages-velo-nantes-metropole/'

    def csv(key, **params):
        raw = get(key+'.csv', url+'exports/csv', params)
        return pd.read_csv(io.BytesIO(raw), sep=';')

    ids = pick(csv('stations',select='boucle_num',group_by='boucle_num').boucle_num)
    where = ("jour >= date'2026-10-01' and jour < date'2026-12-28' and boucle_num in ("
             + ','.join(map(str, ids)) + ")")
    t = csv('hourly', select='*', where=where, timezone='UTC')
    directions = dict(nord='northbound', sud='southbound', est='eastbound', ouest='westbound')
    labels = {}
    for k,v in zip(t.boucle_num, t.boucle_libelle):
        street, _, way = v.split(' - ',1)[-1].replace(' Vers ', ' vers ').partition(' vers ')
        labels[k] = 'Bicycle loop at '+street+', '+directions.get(way.lower(), 'toward '+way)
    t = t.melt(id_vars=['boucle_num','jour'], value_vars=[f'{i:02d}' for i in range(24)],
               var_name='hour',value_name='count')
    # Wall-clock columns cannot distinguish the two occurrences of the autumn hour.
    local = pd.to_datetime(t.jour+'T'+t.hour)
    t['date'] = local.dt.tz_localize('Europe/Paris', ambiguous='NaT').dt.tz_convert('UTC')
    t = t.dropna(subset=['date']).drop_duplicates(['date','boucle_num'], keep=False)
    df = t.pivot(index='date',columns='boucle_num',values='count').reindex(columns=ids)
    pack(df, 'H', 'Europe/Paris', labels,
         'Hourly bicycle passages recorded by counting loops in Nantes Métropole.',
         'bicycles', 'Nantes Métropole', url, *odbl)



def hourly_check(z):
    """Bypass ZIP caches. Compare each UTC slot, including missing observations."""
    for name, k, date in [('bologna', 'Laura_Bassi', '2026-10-25'),
                          ('nola', '3', '2026-11-18'), ('nantes', '664', '2026-12-02')]:
        start(name)
        hours = pd.date_range(date, periods=24, freq='h', tz='UTC')
        url = M[name]['url']
        if name == 'bologna':
            params = dict(where=f"colonnina='{k}' and data >= date'{date}' and data < date'2026-10-26'",
                          select='data,totale', timezone='UTC', limit=100)
            rows = js('', url+'records', params, True)['results']
            values = {pd.Timestamp(r['data']): r['totale'] for r in rows}
        elif name == 'nola':
            params = {'$select': 'timecreate', '$limit': 50000,
                      '$where': f"policedistrict='{k}' and timecreate >= '{date}T00' and timecreate < '2026-11-19T00'"}
            rows = js('', url, params, True)
            assert len(rows)<50000
            values = Counter(pd.Timestamp(r['timecreate'][:13],tz='America/Chicago').tz_convert('UTC') for r in rows)
            hours = pd.date_range(date, periods=24, freq='h', tz='America/Chicago').tz_convert('UTC')
        else:
            params = dict(where=f"boucle_num={k} and jour=date'{date}'",limit=1)
            row = js('', url+'records', params, True)['results'][0]
            hours = pd.date_range(date, periods=24, freq='h', tz='Europe/Paris').tz_convert('UTC')
            values = {t:row[f'{i:02}'] for i,t in enumerate(hours)}
        points = np.array([values.get(t, np.nan) for t in hours], dtype=float)
        lo = int((hours[0]-pd.Timestamp('2026-10-01',tz='UTC'))/pd.Timedelta(hours=1))
        assert np.isfinite(points).any() and np.array_equal(points,z[name+'|'+k][lo:lo+24],equal_nan=True), name
        print('24 hourly slots OK',name,k,date,flush=True)


if __name__ == '__main__':
    os.chdir(Path(__file__).resolve().parent)
    bologna()
    bike('oslo')
    soc('la')
    soc('austin')
    boston()
    soc('nola')
    soc('moco')
    nantes()
    soc('kcmo')
    verify(live='--offline' not in sys.argv)
