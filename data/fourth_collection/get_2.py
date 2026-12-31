#!/usr/bin/env python3
"""Rebuild set4 from the fixed collection of nine sources.

Run with the supplied archives for exact replay. Missing archive members are
fetched sequentially unless --offline is given. See REPORT.md for exclusions.
"""
import argparse
import json, time, zipfile, datetime, re, io, os, hashlib
from pathlib import Path
import requests
import numpy as np
import pandas as pd

OFFLINE=False
SCREENING=False
UA='ts-research-client/1.0'
NOR='https://trafikkdata-api.atlas.vegvesen.no/'
def fetch(src,key,url,params=None,body=None,*,byte_range=None):
    archive=Path('raw_'+src+'.zip')
    if archive.exists():
        with zipfile.ZipFile(archive) as z:
            if key in z.namelist():
                return z.read(key)
    if OFFLINE:
        raise FileNotFoundError(f'{archive}: {key}')
    with zipfile.ZipFile(archive,'a',compression=zipfile.ZIP_DEFLATED) as z:
        used=sum(i.file_size for i in z.infolist() if not i.filename.endswith('.request'))
        time.sleep(.65)
        r=requests.request('POST' if body else 'GET',url,params=params,json=body,
          headers={'User-Agent':UA,**({'Range':'bytes='+byte_range,'Accept-Encoding':'identity'} if byte_range else {'Accept-Encoding':'gzip'})},timeout=(18,135),stream=True)
        with r:
            data=bytearray()
            for chunk in r.iter_content(65536):
                used+=len(chunk)
                if used>299000000: raise RuntimeError('size ceiling')
                data.extend(chunk)
        print(src,key,r.status_code,len(data),flush=True)
        if not r.ok:
            r.raise_for_status()
        z.writestr(key,data)
        z.writestr(key+'.request',json.dumps(dict(url=r.url.split('?')[0] if 'X-Amz-' in r.url else r.url,body=body,at=datetime.datetime.now(datetime.timezone.utc).isoformat(),ua=UA,byte_range=byte_range)))
        return bytes(data)

def gql(key,q):
    r=json.loads(fetch('norway',key+'.json',NOR,body={'query':q}))
    if r.get('errors'): raise ValueError(r['errors'][:2])
    return r['data']

def sample(names):
    # Numeric identifiers stay numeric. Composite codes are sorted as strings.
    a=sorted(set(names))
    if len(a)>30:return [a[i] for i in np.linspace(0,len(a)-1,24).round().astype(int)]
    return a[:24]

def nor_sites():
    d=gql('stations','{trafficRegistrationPoints(searchQuery:{isOperational:true,trafficType:VEHICLE,registrationFrequency:CONTINUOUS}){id name}}')
    labels={x['id']:x['name'] for x in d['trafficRegistrationPoints']}
    return {i:labels[i] for i in sample(labels)}
START='2026-10-01'
END='2026-12-27'
def nor_batch(i,start=START,end=END,step=5,tag='batch'):
    blocks=pd.date_range(start,end,freq='4D').union(pd.DatetimeIndex([end]))
    parts=['''h%d:byHour(from:"%sT00:00:00Z",to:"%sT00:00:00Z"){pageInfo{hasNextPage} edges{node{from to total{volumeNumbers{volume} coverage{percentage}}}}}'''%(j,a.date(),b.date()) for j,(a,b) in enumerate(zip(blocks,blocks[1:]))]
    vals={}
    for k in range(0,len(parts),step):
        q='{trafficData(trafficRegistrationPointId:"%s"){volume{%s}}}'%(i,' '.join(parts[k:k+step]))
        resp=gql(i+'_'+tag+str(k),q)['trafficData']['volume']
        for page in resp.values():
            assert not page['pageInfo']['hasNextPage']
            for edge in page['edges']:
                row=edge['node']
                t=pd.Timestamp(row['from'])
                assert pd.Timestamp(row['to'])-t==pd.Timedelta(hours=1)
                assert t.utcoffset()==t.tz_convert('Europe/Oslo').utcoffset()
                t=t.tz_convert('UTC')
                assert t not in vals
                total=row['total']
                vals[t]=(total['volumeNumbers'] or {}).get('volume') if (total['coverage'] or {}).get('percentage') else None
    return pd.Series(vals,dtype=float)

def info(freq,tz,desc,unit,agency,url,licence,licence_quote,licence_url,kind='count'):
    return locals()

NOR_INFO=info('H','Europe/Oslo',
  'Hourly counts of motor vehicles passing traffic registration points on public roads in Norway.',
  'vehicles','Norwegian Public Roads Administration (Statens vegvesen)',
  'https://dataut.vegvesen.no/en/dataset/trafikkdata/resource/968a10a7-f704-4cd7-9795-de69e8cad2bc',
  'Norwegian Licence for Open Government Data (NLOD) 2.0',
  'The licensee may share the information with others, change the information and use the information in the way he or she wants to.',
  'https://data.norge.no/nlod/en/2.0')

def grid(freq):
    if freq=='D': return pd.date_range('2026-07-01', END, inclusive='left')
    return pd.date_range(START,END,freq={'H':'h','15T':'15min','5T':'5min','10T':'10min','30T':'30min'}[freq],tz='UTC',inclusive='left')

def clean(s,idx,mask_stuck):
    assert s.index.is_unique and s.index.isin(idx).all(), s.index.difference(idx)[:4]
    a=s.reindex(idx).to_numpy(dtype='float64',copy=True,na_value=np.nan)
    assert not np.isinf(a).any()
    if mask_stuck:
        n=int(pd.Timedelta('1D')/(idx[1]-idx[0]))
        edges=np.r_[0,np.flatnonzero(a[1:]!=a[:-1])+1,len(a)]
        for lo,hi in zip(edges,edges[1:]):
            if hi-lo>=n and a[lo]!=0: a[lo:hi]=np.nan
    return a

def quality(a,first,H):
    assert len(a)==first+8*H
    history=np.isnan(a[:first]).mean()
    weeks=int((np.isnan(a[first:]).reshape(8,H).mean(axis=1)<=.1).sum())
    variable=np.unique(a[np.isfinite(a)]).size>1
    return history,weeks,variable

def repeats(a,H):
    # Check every possible adjacent pair of weeks, including the history.
    eq=(a[H:]==a[:-H])|(np.isnan(a[H:])&np.isnan(a[:-H]))
    breaks=np.r_[-1,np.flatnonzero(~eq),len(eq)]
    return [int(i+1) for i,j in zip(breaks,breaks[1:]) if j-i>H and np.isfinite(a[i+1:j]).any()]

def validate(d,M):
    from zoneinfo import ZoneInfo
    expected={src+'|'+i for src,m in M.items() for i in m['series']}
    assert set(d)==expected
    seen=set()
    for src,m in M.items():
        assert re.fullmatch('[a-z]+',src)
        ZoneInfo(m['tz'])
        assert all(m[k] for k in ('desc','unit','agency','url','licence','licence_quote','licence_url'))
        assert m['kind'] in ('count','flow','level','rate','price','share')
        assert m['m']=={'H':24,'D':7,'15T':96,'30T':48,'10T':144,'5T':288}[m['freq']]
        assert len(m['series'])==len(set(m['series']))
        assert 6<=len(m['series'])<=24 and list(m['labels'])==m['series']
        idx=grid(m['freq'])
        assert m['first']==idx.get_loc(pd.Timestamp('2026-11-01',tz=idx.tz))
        assert m['weeks']==8 and m['H']==(7 if m['freq']=='D' else m['m']*7)
        assert not re.search('[0-9]',m['desc'])
        for i in m['series']:
            assert '|' not in i and m['labels'][i]
            k=src+'|'+i
            a=d[k]
            assert a.dtype==np.float64 and a.shape==(len(idx),)
            h,w,v=quality(a,m['first'],m['H'])
            assert h<=.1 and w>=6 and v
            digest=hashlib.sha256(np.where(np.isnan(a),np.nan,a+0.).tobytes()).digest()
            assert digest not in seen,k
            seen.add(digest)
            assert not repeats(a,m['H']),(k,repeats(a,m['H']))

def read_pack(path='set4.npz'):
    with np.load(path,allow_pickle=False) as z:
        assert len(z.files)==len(set(z.files)) and z['meta'].shape==()
        M=json.loads(z['meta'].item())
        d={k:z[k] for k in z.files if k!='meta'}
    validate(d,M)
    return d,M

def accept(src,meta,labels,frame):
    idx=grid(meta['freq'])
    steps=int(pd.Timedelta('1D')/(idx[1]-idx[0]))
    first=idx.get_loc(pd.Timestamp('2026-11-01',tz=idx.tz))
    H=steps*7
    keep={}
    failed={}
    assert len(labels)<=24
    for i in labels:
        s=frame[i] if i in frame else pd.Series(dtype=float)
        a=clean(s,idx,steps!=1 and meta['kind']!='count')
        h,w,v=quality(a,first,H)
        if h>.1 or w<6 or not v:
            failed[i]=f'{h:.2%}/{w}/'+('variable' if v else 'constant or empty')
            continue
        if repeats(a,H):
            failed[i]="identical consecutive weeks"
            continue
        keep[i]=a
    print(src,len(keep),'excluded',failed,flush=True)
    if SCREENING or len(keep)<6:return False
    # The publication must cover both ends, independently of per-series gaps.
    if not all(any(np.isfinite(a[j]) for a in keep.values()) for j in (0,-1)):
        return False
    d,M=read_pack() if Path('set4.npz').exists() else ({},{})
    d={k:a for k,a in d.items() if not k.startswith(src+'|')}
    d.update({src+'|'+k:a for k,a in keep.items()})
    M[src]=dict(meta,m=7 if steps==1 else steps,H=H,first=first,weeks=8,
                series=list(keep),labels={i:labels[i] for i in keep})
    validate(d,M)
    temp='set4.next.npz'
    np.savez_compressed(temp,meta=np.array(json.dumps(M)),**d)
    read_pack(temp)
    os.replace(temp,'set4.npz')
    return True

def norway():
    labels=nor_sites()
    return accept('norway',NOR_INFO,labels,{i:nor_batch(i) for i in labels})

ODBL=('Open Database License (ODbL) 1.0',
      'These rights explicitly include commercial use, and do not exclude any field of endeavour.',
      'https://opendatacommons.org/licenses/odbl/1-0/')
PARIS='https://opendata.paris.fr/api/explore/v2.1/catalog/datasets/'
def paris_api(dataset,suffix='',key='meta.json',**params):
    return fetch('paris',key,PARIS+'comptage-velo-'+dataset+suffix,params)

def socrata(src,host,code,key,select,where=None,group=None,order=None,limit=50000):
    params={'$'+k:v for k,v in dict(select=select,where=where,group=group,order=order,limit=limit).items() if v}
    data=json.loads(fetch(src,key+'.json','https://'+host+'/resource/'+code+'.json',params))
    assert len(data)<limit, 'possible truncation'
    return pd.DataFrame(data)

def soc_meta(src,host,code):
    return json.loads(fetch(src,'metadata.json','https://'+host+'/api/views/'+code))

def literal(s):
    return "'"+s.replace("'","''")+"'"

def in_list(col,ids):
    return col+' in ('+','.join(map(literal,ids))+')'

def local_bounds(datecol,freq,tz,start=None,end=None):
    idx=grid(freq)
    a=pd.to_datetime(start,utc=bool(idx.tz)) if start else idx[0]
    b=pd.to_datetime(end or END,utc=bool(idx.tz))
    def fmt(t):
        if t.tz: t=t.tz_convert(tz)
        return literal(t.strftime('%Y-%m-%dT%H:%M:%S'))
    return f'{datecol} >= {fmt(a)} AND {datecol} < {fmt(b)}'

def grouped_frame(df,freq,tz):
    # Socrata floating local timestamps do not distinguish autumn folds.
    df=df.copy()
    dt=pd.to_datetime(df['t'],format='ISO8601')
    if freq!='D':
        dt=dt.dt.tz_localize(tz,ambiguous='NaT',nonexistent='raise').dt.tz_convert('UTC')
    df['t']=dt
    df['v']=pd.to_numeric(df['v'])
    return df.dropna(subset=['t','id']).pivot(index='t',columns='id',values='v')

CC0=('CC0 1.0 Universal','You can copy, modify, distribute and perform the work, even for commercial purposes, all without asking permission.',
    'https://creativecommons.org/publicdomain/zero/1.0/deed.en')
BRU_API='https://data.mobility.brussels/bike/api/counts/'
BRU_INFO=info('15T','Europe/Brussels',
    'Counts of cyclists at automatic counters in the Brussels-Capital Region for each quarter hour.',
    'cyclists','Brussels Mobility','https://data.mobility.brussels/en/info/rt_counting/',*CC0)

def check_day(src,i,date,s):
    d,M=read_pack()
    idx=grid(M[src]['freq'])
    use=(idx.strftime('%Y-%m-%d')==date)
    expected=d[src+'|'+i][use]
    actual=s.reindex(idx[use]).to_numpy(dtype=float,na_value=np.nan)
    assert len(expected) and np.isfinite(expected).any()
    assert np.array_equal(actual,expected,equal_nan=True),(src,i,date)
    print('verified',src,i,date,len(expected),flush=True)

def results():
    d,M=read_pack()
    for src,m in M.items():
        a=np.array([d[src+'|'+k] for k in m['series']])
        good=(np.isnan(a[:,m['first']:]).reshape(len(a),8,m['H']).mean(axis=2)<=.1).sum()
        print(src,len(a),good,'%.4f%%'%(100*np.isnan(a).mean()),m['first'],m['H'])
    print(len(M),'sources',len(d),'series')

PAR_INFO=info('H','Europe/Paris',
  'Hourly counts of bicycles by direction at bicycle counters in Paris.',
  'bicycles','City of Paris','https://opendata.paris.fr/explore/assets/comptage-velo-donnees-compteurs/',*ODBL)
def paris_sites():
    meta=json.loads(paris_api('donnees-compteurs'))
    assert 'ODbL' in meta['metas']['default']['license']
    b=paris_api('compteurs','/exports/csv','stations.csv')
    df=pd.read_csv(io.BytesIO(b),sep=';',dtype=str)
    labels=dict(zip(df.id_compteur,df.nom_compteur))
    return {i:labels[i] for i in sample(labels)}

def paris_read(ids,start=START,end=END,key='counts'):
    where=in_list('id_compteur',ids)+f" AND date >= date'{start}T00:00:00Z' AND date < date'{end}T00:00:00Z'"
    b=paris_api('donnees-compteurs','/exports/csv',key+'.csv',select='id_compteur,date,sum_counts',where=where,timezone='UTC')
    df=pd.read_csv(io.BytesIO(b),sep=';',dtype={'id_compteur':str})
    df['date']=pd.to_datetime(df['date'],utc=True)
    return df.pivot(index='date',columns='id_compteur',values='sum_counts')

def paris():
    labels=paris_sites()
    return accept('paris',PAR_INFO,labels,paris_read(labels))

def mta():
    spec=('mta','data.ny.gov','5wq4-mkjj')
    soc_meta(*spec)
    last=socrata(*spec,'span','max(transit_timestamp) as last_date').last_date.iloc[0]
    print('MTA local publication endpoint',last)
    if pd.Timestamp(last)>=pd.Timestamp('2026-12-26 18:00'):
        raise RuntimeError('MTA has been updated, re-evaluate source before sampling')

def bru_devices():
    return json.loads(fetch('brussels','devices.json',BRU_API,{'request':'devices'}))
def bru_sites():
    devices=[x['properties'] for x in bru_devices()['features']]
    return {x['device_name']:x['road_en'] for x in devices}
def bru_data(i,start='20261001',end='20261227',tag=''):
    return fetch('brussels',i+tag+'.csv',BRU_API,dict(request='history',featureID=i,startDate=start,endDate=end,outputFormat='csv'))
def bru_times():
    return fetch('brussels','time_gaps.csv',BRU_API,dict(request='time_gaps',outputFormat='csv'))
def bru_series(i,start='20261001',end='20261227',tag=''):
    gaps=pd.read_csv(io.BytesIO(bru_times())).set_index('ID')['Start time']
    df=pd.read_csv(io.BytesIO(bru_data(i,start,end,tag)))
    t=pd.to_datetime(df.Date+' '+df['Time gap'].map(gaps),utc=True)
    assert t.notna().all()
    s=pd.Series(df.Count.values,index=t,dtype=float)
    return s.loc[s.index.isin(grid('15T'))]

def brussels():
    labels=bru_sites()
    return accept('brussels',BRU_INFO,labels,{i:bru_series(i) for i in labels})

SGAPI='https://api.data.gov.sg/v1/transport/carpark-availability'
def sg_inventory():
    return json.loads(fetch('singapore','inventory.json',SGAPI,dict(date_time='2026-10-01T07:00:00')))
def singapore():
    data=sg_inventory()['items'][0]['carpark_data']
    ids=sample([r['carpark_number'] for r in data])
    assert len(ids)==24
    sizes=[]
    for t in grid('H')[[0,-1]]:
        when=t.tz_convert('Asia/Singapore').strftime('%Y-%m-%dT%H:%M:%S')
        key=t.strftime('%Y%m%d%H')+'.json'
        b=fetch('singapore',key,SGAPI,dict(date_time=when))
        sizes.append(len(b))
    print('SG hourly body sizes',sizes,'estimated bytes',min(sizes)*len(grid('H')))

NYC=('nyc','data.cityofnewyork.us','erm2-nwe9')
def metadata_summary(spec):
    m=soc_meta(*spec)
    print(m.get('name'),m.get('license'),m.get('licenseId'),m.get('attribution'),m.get('description','')[:400])
    print([(x['fieldName'],x.get('cachedContents',{}).get('largest','') if 'date' in x['fieldName'] or 'time' in x['fieldName'] else '') for x in m['columns']][:45])
def nyc_sites():
    soc_meta(*NYC)
    print(socrata(*NYC,'endpoints','max(created_date) as last_date'))
    ref="created_date >= '2026-09-30T00:00:00' and created_date < '2026-10-01T00:00:00'"
    df=socrata(*NYC,'department_list','agency,open_data_channel_type',ref)
    return sample(df.loc[df.open_data_channel_type=='PHONE','agency'].dropna())

NY_INFO=info('H','America/New_York',
    'Hourly counts of telephone service requests directed to city agencies in New York City, grouped by agency and creation time.',
    'service requests','City of New York (NYC311)','https://data.cityofnewyork.us/d/erm2-nwe9',
    'NYC Open Data Terms of Use',
    'Upon publication to NYC Open Data, datasets become a public resource available to anyone, without restriction or licensing requirements (see NYC Open Data’s Terms of Use for more information).',
    'https://opendata.cityofnewyork.us/wp-content/uploads/NYC_OpenData_TechnicalStandardsManual.pdf#page=6')

def aggregate(spec,key,col,ts,freq,tz,extra='',start=None,end=None):
    assert freq=='D'
    t='date_trunc_ymd('+ts+')'
    where=local_bounds(ts,freq,tz,start,end)
    if extra:where+=' AND '+extra
    return socrata(*spec,key,f'{col} as id,{t} as t,count(*) as v',where,f'{col},{t}',limit=100000)

def nyc():
    ids=nyc_sites()
    bounds=grid('H')[::168].union(pd.DatetimeIndex([pd.Timestamp(END,tz='UTC')]))
    frames=[]
    for j,(a,b) in enumerate(zip(bounds,bounds[1:])):
        df=socrata(*NYC,'phone'+str(j),'agency,created_date',
          local_bounds('created_date','H',NY_INFO['tz'],a,b)+" AND open_data_channel_type='PHONE'",limit=100000)
        df['t']=pd.to_datetime(df.created_date,format='ISO8601').dt.floor('h')
        frames.append(df.groupby(['agency','t']).size().rename('v').reset_index().rename(columns={'agency':'id'}))
    frame=grouped_frame(pd.concat(frames),'H',NY_INFO['tz'])
    return accept('nyc',NY_INFO,{i:'NYC '+i for i in ids},frame)

SEA=('seattle','data.seattle.gov','kzjm-xkqj')
SF=('sf','data.sfgov.org','vw6y-z8j6')
DISTRICT='`:@computed_region_cyqu_gs94`'
def sea_sites():
    m=soc_meta(*SEA)
    assert m['licenseId']=='PUBLIC_DOMAIN'
    ids=socrata(*SEA,'districts',DISTRICT+' as id',"datetime >= '2026-06-01' AND datetime < '2026-07-01'",DISTRICT)
    return sample(ids.id.dropna())
ZIPREG='`:@computed_region_q256_3sug`'
def sea_zips():
    sea_sites()
    ids=socrata(*SEA,'regions',DISTRICT+' as district,'+ZIPREG+' as region',
        "datetime >= '2026-06-01' AND datetime < '2026-07-01'",DISTRICT+','+ZIPREG)
    return {i:'Seattle ZIP code area (region ID '+i+')' for i in sample(ids.region.dropna())}
SEA_POLICY='https://www.seattle.gov/Documents/Departments/Tech/OpenData/COS_OpenDataPolicy.pdf'
def seattle():
    labels=sea_zips()
    fetch('seattle','policy.pdf',SEA_POLICY)
    tz='America/Los_Angeles'
    df=socrata(*SEA,'dispatch',ZIPREG+' as id,datetime as t',local_bounds('datetime','D',tz)+' AND '+ZIPREG+' in ('+','.join(labels)+')',limit=100000)
    for freq in ('H','D'):
        f=df.copy()
        f['t']=pd.to_datetime(f.t,format='ISO8601').dt.floor(freq.lower())
        f=grouped_frame(f.groupby(['t','id']).size().rename('v').reset_index(),freq,tz)
        label='Hourly' if freq=='H' else 'Daily'
        meta=info(freq,tz,label+' counts of Seattle Fire Department emergency dispatches by ZIP code area, based on call time.',
            'dispatches','City of Seattle (Seattle Fire Department)','https://data.seattle.gov/d/kzjm-xkqj',
            'Public Domain (City of Seattle Open Data Policy)',
            'An open license on a dataset signifies there are no restrictions on copying, publishing, further distributing, modifying or using the data for a noncommercial or commercial purpose.',SEA_POLICY)
        if accept('seattle',meta,labels,f.loc[f.index.isin(grid(freq))]):return True
    return False

def sf_sites():
    m=soc_meta(*SF)
    assert m['licenseId']=='PDDL'
    return {str(i):'Supervisor District '+str(i) for i in range(1,12)}
def sf_read(start=None,end=None,key='calls'):
    labels=sf_sites()
    df=aggregate(SF,key,'supervisor_district','requested_datetime','D','America/Los_Angeles',
                 'supervisor_district in ('+','.join(labels)+')',start,end)
    df['id']=pd.to_numeric(df.id).astype(int).astype(str)
    return grouped_frame(df,'D','America/Los_Angeles')
SF_INFO=info('D','America/Los_Angeles',
    'Daily counts of municipal service requests in San Francisco by supervisor district and request date.',
    'cases','San Francisco 311','https://data.sfgov.org/d/vw6y-z8j6',
    'Open Data Commons Public Domain Dedication and License (PDDL) v1.0',
    'These rights explicitly include commercial use, and do not exclude any field of endeavour.',
    'https://opendatacommons.org/licenses/pddl/1-0/')
def sf():
    return accept('sf',SF_INFO,sf_sites(),sf_read())
def zh_meta():
    data=json.loads(fetch('zurich','catalog.json','https://data.stadt-zuerich.ch/api/3/action/package_search',{'q':'motorisierten Individualverkehr','rows':30}))['result']['results']
    return {x['name']:x for x in data}
ZH_NAME='sid_dav_verkehrszaehlung_miv_od2031'
def zh_inventory():
    m=zh_meta()[ZH_NAME]
    r=next(r for r in m['resources'] if '2026' in r['name'])
    p=dict(resource_id=r['id'],fields='MSID,MSName,Achse,Richtung',distinct='true',limit=10000)
    d=json.loads(fetch('zurich','sensors.json','https://data.stadt-zuerich.ch/api/3/action/datastore_search',p))['result']
    assert len(d['records'])<10000
    return pd.DataFrame(d['records'])
def zh_resource():
    return next(x for x in zh_meta()[ZH_NAME]['resources'] if x['name'].endswith('.parquet'))
def zh_range(key,r):
    return fetch('zurich',key,zh_resource()['url'],byte_range=r)
def zh_walk_meta():
    return json.loads(fetch('zurich','walk.json','https://data.stadt-zuerich.ch/api/3/action/package_search',{'q':'Bahnhofstrasse','rows':50}))['result']['results']
def zh_walk_data(ext):
    m=next(m for m in zh_walk_meta() if m['name']=='hystreet_fussgaengerfrequenzen')
    r=next(r for r in m['resources'] if r['name'].endswith('.'+ext))
    return fetch('zurich',r['name'],r['url'])
def zh_zones():
    loc=json.loads(zh_walk_data('json'))['features']
    def label(x):
        return x['properties']['name'].replace('Süd','South').replace('Mitte','Central').replace('Nord','North')
    return {f"{x['id']}_{z}":f"{label(x)}, zone {z}" for x in loc
            if 'Bahnhofstrasse' in label(x) for z in (1,2,3)}
def zh_table():
    return pd.read_parquet(io.BytesIO(zh_walk_data('parquet')),use_threads=False)

CCBY=('Creative Commons Attribution','Share — copy and redistribute the material in any medium or format for any purpose, even commercially.',
      'https://creativecommons.org/licenses/by/4.0/deed.en')
def zurich():
    labels=zh_zones()
    assert next(m for m in zh_walk_meta() if m['name']=='hystreet_fussgaengerfrequenzen')['license_id']=='cc-by'
    df=zh_table()
    df=df[df.timestamp.isin(grid('H')) & df.collection_type.eq('measured')].set_index('timestamp')
    data={}
    for key in labels:
        location,z=key.split('_')
        data[key]=df.loc[df.location_id==int(location),f'zone_{z}_pedestrians_count']
    return accept('zurich',info('H','Europe/Zurich',
        'Hourly counts of pedestrians recorded by laser scanners along Bahnhofstrasse in Zurich, by measurement area and zone.',
        'pedestrians','City of Zurich, Urban Development (hystreet measurements)',
        'https://data.stadt-zuerich.ch/dataset/hystreet_fussgaengerfrequenzen',*CCBY),labels,data)

NANTES='https://data.nantesmetropole.fr/api/explore/v2.1/catalog/datasets/244400404_comptages-velo-nantes-metropole'
def nantes_meta():
    return json.loads(fetch('nantes','meta.json',NANTES))
def nantes_sites():
    assert 'ODBL' in nantes_meta()['metas']['default']['license']
    cols='boucle_num,boucle_libelle'
    b=fetch('nantes','loops.csv',NANTES+'/exports/csv',dict(select=cols,group_by=cols,
            where="jour >= date'2026-09-01' AND jour < date'2026-10-01'"))
    df=pd.read_csv(io.BytesIO(b),sep=';').dropna().sort_values('boucle_libelle')
    ids=dict(zip(df.boucle_num,df.boucle_libelle))
    return {str(i):ids[i] for i in sample(ids)}
def nantes_read(ids,start='2026-10-01',end='2026-12-27',tag='counts'):
    where=f"jour >= date'{start}' AND jour <= date'{end}' AND boucle_num in ("+','.join(ids)+')'
    b=fetch('nantes',tag+'.csv',NANTES+'/exports/csv',dict(where=where))
    df=pd.read_csv(io.BytesIO(b),sep=';',dtype={'boucle_num':str})
    df=df.melt(id_vars=['boucle_num','jour'],value_vars=[f'{i:02}' for i in range(24)],var_name='hour',value_name='v')
    df['t']=df.jour+'T'+df.hour+':00:00'
    return grouped_frame(df.rename(columns={'boucle_num':'id'}),'H','Europe/Paris')
def nantes():
    ids=nantes_sites()
    df=nantes_read(ids)
    last=json.loads(fetch("nantes","last.json",NANTES+"/records",dict(select="max(jour) as lastdate",limit=1)))["results"][0]["lastdate"]
    if last[:10]<END: print('Nantes local end date',last); return False
    return accept('nantes',info('H','Europe/Paris',
        'Hourly bicycle passages recorded by counting loops in Nantes Métropole.',
        'bicycle passages','Nantes Métropole','https://data.nantesmetropole.fr/explore/dataset/244400404_comptages-velo-nantes-metropole/',*ODBL),ids,df.loc[df.index.isin(grid('H'))])

RENNES='https://data.rennesmetropole.fr/api/explore/v2.1/catalog/datasets/eco-counter-data'
def rennes_meta():
    return json.loads(fetch('rennes','meta.json',RENNES))
BORD='https://opendata.bordeaux-metropole.fr/api/explore/v2.1/catalog/datasets/pc_velo_p'
def bord_meta():
    return json.loads(fetch('bordeaux','meta.json',BORD))
def ods_range(src,u,col):
    b=fetch(src,'range.json',u+'/records',dict(select=f'min({col}) as oldest,max({col}) as newest',limit=1,timezone='UTC'))
    return json.loads(b)['results'][0]
def bord_sites():
    assert bord_meta()['metas']['default']['license']=='Licence Ouverte'
    cols='ident,libelle'
    b=fetch('bordeaux','sites.csv',BORD+'/exports/csv',dict(select=cols,group_by=cols,
            where="datedebut >= date'2026-09-01T00:00:00Z' AND datedebut < date'2026-10-01T00:00:00Z'"))
    df=pd.read_csv(io.BytesIO(b),sep=';',dtype=str).dropna().sort_values('libelle')
    ids=dict(zip(df.ident,df.libelle))
    return {i:ids[i] for i in sample(ids)}
def bord_read(ids,start=START,end=END,key='data'):
    where=in_list('ident',ids)+f" AND datedebut >= date'{start}T00:00:00Z' AND datedebut < date'{end}T00:00:00Z'"
    b=fetch('bordeaux',key+'.csv',BORD+'/exports/csv',dict(select='ident,datedebut,datefin,comptage_1h',where=where,timezone='UTC'))
    df=pd.read_csv(io.BytesIO(b),sep=';',dtype={'ident':str})
    for k in ('datedebut','datefin'):df[k]=pd.to_datetime(df[k],utc=True)
    return df
BORD_INFO=info('H','Europe/Paris',
    'Hourly counts of bicycles at Bordeaux Métropole counting sites equipped with loop or wireless sensors.',
    'bicycles','Bordeaux Métropole','https://opendata.bordeaux-metropole.fr/explore/dataset/pc_velo_p/',
    'Licence Ouverte / Open Licence (Etalab)',
    'Vous pouvez réutiliser « l’Information » rendue disponible par le « Producteur » dans les libertés et les conditions prévues par la présente licence.',
    'https://www.etalab.gouv.fr/wp-content/uploads/2014/05/Licence_Ouverte.pdf')
def bord_frame(df):
    ok=(df.datefin-df.datedebut==pd.Timedelta('1h'))
    return df.loc[ok & ~df.duplicated(['ident','datedebut'],keep=False)].pivot(index='datedebut',columns='ident',values='comptage_1h')
def bordeaux():
    ods_range('bordeaux',BORD,'datedebut')
    labels=bord_sites()
    def english(s):
        s=re.sub(r' (vers|sens) ',' toward ',s)
        for a,b in [('entrant Nord','northbound inbound'),('sortant Sud','southbound outbound'),('toward sortant','outbound'),('Aéroport','airport')]:
            s=s.replace(a,b)
        return s
    labels={i:english(s) for i,s in labels.items()}
    fetch('bordeaux','terms.pdf',BORD_INFO['licence_url'])
    return accept('bordeaux',BORD_INFO,labels,bord_frame(bord_read(labels)))

CHI=('chicago','data.cityofchicago.org','v6vf-nfxy')
CHI_URL='https://www.chicago.gov/city/en/narr/foia/data_disclaimer.html'
def chi_terms():
    return fetch('chicago','terms.html',CHI_URL)
def ckan(src,base,name):
    return json.loads(fetch(src,'catalog.json',base+'/api/3/action/package_show',dict(id=name)))['result']
def dublin():
    return ckan('dublin','https://data.smartdublin.ie','dublin-city-centre-footfall-counters')
def ckan_search(src,base,q):
    return json.loads(fetch(src,'search.json',base+'/api/3/action/package_search',dict(q=q,rows=40)))['result']['results']
MTL='https://donnees.montreal.ca'
TOR='https://ckan0.cf.opendata.inter.prod-toronto.ca'
def mtl_meta():
    return next(m for m in ckan_search('montreal',MTL,'comptage vélo') if m['name']=='cyclistes')
def mtl_fetch(name):
    r=next(r for r in mtl_meta()['resources'] if name in r['name'])
    return fetch('montreal',r['url'].split('/')[-1],r['url'])
def mtl_sites():
    df=pd.read_csv(io.BytesIO(mtl_fetch('Localisation')),sep=';',dtype=str)
    df=df.loc[df.Source=='ECO-Compteur']
    labels=dict(zip(df.instance,df['Nom Rue Global']))
    return {k:labels[k] for k in sample(labels)}

def mtl_selected(ids):
    df=pd.read_csv(io.BytesIO(mtl_fetch('2026 - Eco-Compteur')),dtype={'id_compteur':str},
                        usecols=['date','heure','id_compteur','nb_passages'])
    return df.loc[df.id_compteur.isin(ids) & (df.date>='2026-09-30') & (df.date<'2026-12-27')].copy()
def montreal():
    ids=mtl_sites()
    assert 'by/4.0' in mtl_meta()['license_url']
    df=mtl_selected(ids)
    df['t']=df.date+'T'+df.heure
    df=grouped_frame(df.rename(columns={'id_compteur':'id','nb_passages':'v'}),'15T','America/Toronto')
    ids={i:s.replace('dir nord','northbound').replace('dir sud','southbound') for i,s in ids.items()}
    return accept('montreal',info('15T','America/Toronto',
       'Bicycle passages recorded at Eco-Counter sites in Montréal, aggregated by quarter hour.',
       'bicycle passages','Ville de Montréal','https://donnees.montreal.ca/dataset/cyclistes',
       'Creative Commons Attribution 4.0 International',*CCBY[1:]),ids,df.loc[df.index.isin(grid('15T'))])

CAL=('calgary','data.calgary.ca','iahh-g8bj')
CAL_WARD='`:@computed_region_4b54_tmc4`'
LEGAL='Copy, modify, publish, translate, adapt, distribute or otherwise use the Information in any medium, mode or format for any lawful purpose.'
CAL_INFO=info('D','America/Edmonton',
    'Daily counts of public service requests submitted in Calgary, grouped by the ward containing the request location.',
    'service requests','The City of Calgary','https://data.calgary.ca/d/iahh-g8bj',
    'Open Government Licence – City of Calgary',LEGAL,'https://data.calgary.ca/stories/s/u45n-7awa/')
def districts(spec,col,datecol):
    soc_meta(*spec)
    last=socrata(*spec,'last','max('+datecol+') as last').iloc[0,0]
    assert last[:10]>='2026-12-26'
    d=socrata(*spec,'wards',col+' as id',datecol+" >= '2026-06-01' AND "+datecol+" < '2026-07-01'",col)
    return sample(d.id.dropna())
def calgary():
    fetch('calgary','terms.html',CAL_INFO['licence_url'])
    ids=districts(CAL,CAL_WARD,'requested_date')
    if len(ids)<6:return False
    df=cal_parts()
    return accept('calgary',CAL_INFO,{i:'Calgary ward (region ID '+i+')' for i in ids},grouped_frame(df,'D',CAL_INFO['tz']))

def audit(tag='verify'):
    d,M=read_pack()
    # Independent day requests. Choose sites deterministically, by position.
    i=M['norway']['series'][0]
    date='2026-10-25'
    s=nor_batch(i,date,'2026-10-26',tag=tag)
    check_day('norway',i,date,s)
    i=M['sf']['series'][len(M['sf']['series'])//2]
    date='2026-11-01'
    check_day('sf',i,date,sf_read(date,'2026-11-02',tag)[i])
    i=M['seattle']['series'][-1]
    date='2026-12-12'
    b=aggregate(SEA,tag,ZIPREG,'datetime','D','America/Los_Angeles',ZIPREG+'='+i,date,'2026-12-13')
    check_day('seattle',i,date,grouped_frame(b,'D','America/Los_Angeles')[i])

VAN='https://opendata.vancouver.ca/api/explore/v2.1/catalog/datasets/3-1-1-service-requests'
def van_meta():
    return json.loads(fetch('vancouver','meta.json',VAN))
EDM=('edmonton','data.edmonton.ca','q7ua-agfg')

def cal_parts():
    # Fallback when a single grouped query exceeds the server's time budget.
    bounds=list(pd.date_range('2026-07-01',END,freq='MS').strftime('%Y-%m-%d'))+[END]
    pieces=[]
    for start,end in zip(bounds,bounds[1:]):
        part=socrata(*CAL,start,CAL_WARD+' as id,requested_date as t',
             local_bounds('requested_date','D',CAL_INFO['tz'],start,end),limit=100000)
        pieces.append(part.groupby(['id','t']).size().rename('v').reset_index())
    return pd.concat(pieces)

VAN_DATE='service_request_open_timestamp'
VAN_TZ='America/Vancouver'
VAN_INFO=info('D',VAN_TZ,
    'Daily counts of customer service requests received by the City of Vancouver contact centre, grouped by local area and opening date.',
    'service requests','City of Vancouver','https://opendata.vancouver.ca/explore/dataset/3-1-1-service-requests/',
    'Open Government Licence – Vancouver',LEGAL,'https://opendata.vancouver.ca/pages/licence/')
def van_sites():
    assert van_meta()['metas']['default']['license_url']==VAN_INFO['licence_url']
    p=dict(select='local_area',group_by='local_area',where=VAN_DATE+" >= date'2026-06-01' AND "+VAN_DATE+" < date'2026-07-01'",timezone=VAN_TZ)
    b=fetch('vancouver','areas.csv',VAN+'/exports/csv',p)
    return sample(pd.read_csv(io.BytesIO(b),sep=';').local_area.dropna())
def van_data(ids):
    p=dict(select='local_area,'+VAN_DATE,timezone=VAN_TZ,
           where=VAN_DATE+" >= date'2026-06-30T00:00:00Z' AND "+VAN_DATE+" < date'2026-12-28T00:00:00Z'")
    b=fetch('vancouver','cases.csv',VAN+'/exports/csv',p)
    df=pd.read_csv(io.BytesIO(b),sep=';')
    return df.loc[df.local_area.isin(ids)].copy()

def vancouver():
    fetch('vancouver','terms.html',VAN_INFO['licence_url'])
    ids=van_sites()
    df=van_data(ids)
    # British Columbia retained UTC-07 after March 2026. Use the explicit local dates.
    assert df[VAN_DATE].str.endswith('-07:00').all()
    df['day']=pd.to_datetime(df[VAN_DATE].str[:10])
    a=df.loc[df.day.isin(grid('D'))].groupby(['day','local_area']).size().unstack()
    return accept('vancouver',VAN_INFO,{i:i for i in ids},a)
EDM_TERMS='https://data.edmonton.ca/stories/s/msh8-if28'
def ed_terms():
    return fetch('edmonton','terms.html',EDM_TERMS).decode()
def ed_licence():
    data=json.loads(re.search(r'window.STORY_DATA = (.+);',ed_terms())[1])
    u=next(x['value']['url'] for b in data['blocks'] for x in b['components'] if x['type']=='embeddedHtml')
    return fetch('edmonton','licence.html',u)

ED_INFO=info('D','America/Edmonton',
    'Daily counts of service request tickets created in Edmonton, grouped by electoral ward.',
    'service requests','City of Edmonton','https://data.edmonton.ca/d/q7ua-agfg',
    'Open Government Licence – Edmonton v1.0',LEGAL,EDM_TERMS)
def edmonton():
    ids=districts(EDM,'ward','date_created')
    assert LEGAL in ed_licence().decode()
    df=aggregate(EDM,'counts','ward','date_created','D',ED_INFO['tz'],'ward is not null')
    return accept('edmonton',ED_INFO,{i:i+' ward' for i in ids},grouped_frame(df,'D',ED_INFO['tz']))

def review():
    """Recheck rejected candidates from this collection's archives only."""
    global OFFLINE,SCREENING
    OFFLINE=SCREENING=True
    paris()
    mta()
    singapore()
    nyc()
    for src,key in [('eurocontrol','terms.html'),('tfl','demand.xml'),('chicago','terms.html')]:
        with zipfile.ZipFile(f'raw_{src}.zip') as z:
            print(src,key,len(z.read(key)),'bytes; rationale in REPORT.md')
    import pyarrow.parquet as pq
    footer=pq.ParquetFile(io.BytesIO(zh_range('footer','-131072')))
    print('Zurich motor traffic end',max(footer.metadata.row_group(j).column(17).statistics.max for j in range(footer.num_row_groups)))
    nantes()
    rennes_meta()
    print('Rennes',ods_range('rennes',RENNES,'date'))
    bordeaux()
    print('Dublin',dublin()['resources'][0]['name'])
    tor=next(m for m in ckan_search('toronto',TOR,'cycling volumes') if m['name']=='permanent-bicycle-counters')
    print('Toronto',[(r['name'],r.get('last_modified')) for r in tor['resources'] if '15min_2026' in r['name']])

def main():
    global OFFLINE
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--offline',action='store_true',help='use cached files only')
    parser.add_argument('--review',action='store_true',help='inspect archived exclusions without changing the pack')
    parser.add_argument('--verify-only',action='store_true',help='verify existing set4.npz without rebuilding')
    parser.add_argument('--live-audit',action='store_true',help='request the three audit days again')
    args=parser.parse_args()
    if not __debug__:
        raise RuntimeError('Run without -O to enable all checks.')
    if args.review:
        return review()
    if args.live_audit and args.offline:
        parser.error('live audit needs the network')
    OFFLINE=args.offline
    builders=(norway,brussels,seattle,sf,zurich,montreal,calgary,vancouver,edmonton)
    if not args.verify_only:
        for build in builders:
            if not build():
                raise RuntimeError(f'{build.__name__}: no longer passes the source checks')
    _,M=read_pack()
    assert list(M)==[f.__name__ for f in builders]
    results()
    audit('verify'+str(time.time_ns()) if args.live_audit else 'verify')

if __name__=='__main__':
    main()
