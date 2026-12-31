#!/usr/bin/env python3
"""Run here with the specified interpreter. Reuses raw archives. Use an empty
working directory for a fresh download. No secrets, retries or interpolation."""
import argparse, gzip, io, json, os, re, struct, time, zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urljoin
from zoneinfo import ZoneInfo
import requests
import numpy as np
import pandas as pd


CLIENT=requests.Session()
CLIENT.headers.update({'User-Agent':'ts-research-client/1.0'})

CLIENT.trust_env=False

OFFLINE=False


class Raw:

    def __init__(self,name):
        self.name=name
        self.path=Path('raw_'+name+'.zip')
        self.spent=0
        if self.path.exists():
            with zipfile.ZipFile(self.path) as z:
                self.spent=sum(x.file_size for x in z.infolist())

    def put(self,key,b,url=''):
        with zipfile.ZipFile(self.path,'a',zipfile.ZIP_DEFLATED) as z:
            info=zipfile.ZipInfo(key,time.gmtime()[:6])
            info.comment=url.encode()
            z.writestr(info,b,compress_type=zipfile.ZIP_DEFLATED)

    def read(self,key):
        if self.path.exists():
            with zipfile.ZipFile(self.path) as z:
                if key in z.namelist():return z.read(key)

    def get(self,key,url,params=None):
        cached=self.read(key)
        if cached is not None:return cached
        if OFFLINE:raise FileNotFoundError(f"{self.path}: {key}")
        for _ in range(6):
            time.sleep(.8)
            print(self.name,key,self.spent,flush=True)
            with CLIENT.get(url,params=params,stream=True,timeout=(20,75),allow_redirects=False) as r:
                if r.is_redirect:
                    url=urljoin(r.url,r.headers['Location'])
                    params=None
                    continue
                r.raise_for_status()
                chunks=[]
                for b in r.iter_content(65536):
                    self.spent+=len(b)
                    if self.spent>288_000_000:raise ValueError('download budget')
                    chunks.append(b)
                b=b''.join(chunks)
                if not b:raise ValueError('empty')
                self.put(key,b,r.url)
                return b
        raise ValueError('redirect limit')

    def select(self,ids):
        ids=list(map(str,ids))
        assert len(ids)==len(set(ids))
        if len(ids)>24:ids=[ids[i] for i in np.rint(np.linspace(0,len(ids)-1,24)).astype(int)]
        key='selection.json'
        old=self.read(key)
        if old is None:self.put(key,json.dumps(ids).encode())
        else:assert json.loads(old)==ids
        return ids


PV='https://api.pvlive.uk/pvlive/api/v4/'


def pvget(r,i,start='2026-10-01T00:00',end='2026-12-27T00:00',prefix=''):
    return r.get(prefix+i+'.json',PV+'pes/'+i,dict(start=start,end=end))

SM='https://opendata-download-metobs.smhi.se/api/version/latest/parameter/6'


def smdata(r):
    j=json.loads(r.get('stations.json',SM+'.json'))
    labels={x['key']:x['name'] for x in j['station'] if x['active'] and x['owner']=='SMHI'}
    ids=r.select(sorted(labels,key=int))
    data={}
    for i in ids:
        a=json.loads(r.get(i+'.json',SM+'/station/'+i+'/period/latest-months/data.json'))
        v=pd.DataFrame(a['value'])
        data[i]=pd.Series(v.value.to_numpy(float),index=pd.to_datetime(v.date,unit='ms',utc=True))
    return labels,data


def pvparse(b):
    j=json.loads(b)
    f=pd.DataFrame(j['data'],columns=j['meta'])
    return pd.Series(f.generation_mw.to_numpy(float),index=pd.to_datetime(f.datetime_gmt,utc=True))


def pvdata(r):
    labels={str(i):name for i,_,name in json.loads(r.get('pes.json',PV+'pes_list'))['data'] if i}
    return labels,{i:pvparse(pvget(r,i)) for i in r.select(sorted(labels,key=int))}


def axis(freq):
    daily=freq=='D'
    m={'D':7,'H':24,'5T':288,'10T':144,'15T':96,'30T':48}[freq]
    h=7 if daily else m*7
    g=pd.date_range('2026-07-01' if daily else '2026-10-01','2026-12-26' if daily else '2026-12-27',
         freq='D' if daily else pd.Timedelta(days=1)/m,tz=None if daily else 'UTC')
    return g,dict(freq=freq,m=m,H=h,first=g.get_loc('2026-11-01 00:00:00'),weeks=8)


def runs(a,m):
    edges=np.r_[0,np.flatnonzero(a[1:]!=a[:-1])+1,len(a)]
    for l,u in zip(edges[:-1],edges[1:]):
        if u-l>=m and a[l]!=0 and np.isfinite(a[l]):yield l,u


def qc(a,first,H,**kw):
    hist=np.isnan(a[:first]).mean()
    ok=int((np.isnan(a[first:first+8*H]).reshape(8,H).mean(axis=1)<=.10).sum())
    return hist,ok


def pack(name,loader,freq,tz,agency,unit,kind,desc,url,licence,licence_quote,licence_url,**extra):
    g,am=axis(freq)
    labels,data=loader(Raw(name))
    meta=dict(**am,tz=tz,agency=agency,unit=unit,kind=kind,desc=desc,url=url,licence=licence,
               licence_quote=licence_quote,licence_url=licence_url,**extra)
    out={}
    windows=masked=0
    for i,s in data.items():
        assert s.index.is_unique and not s.index.hasnans
        subset=s.index[(s.index>=g[0]) & (s.index<=g[-1])]
        assert subset.isin(g).all(), (name,i,'off grid')
        a=s.reindex(g).to_numpy(dtype=np.float64,copy=True)
        assert not np.isinf(a).any()
        # Standardise R NA_real_ signalling payloads as quiet NaNs.
        a[np.isnan(a)]=np.nan
        if freq!='D' and kind!='count':
            for l,u in runs(a,am['m']):
                masked+=u-l
                a[l:u]=np.nan
        hist,ok=qc(a,**am)
        if hist>.10 or ok<6 or np.nanmin(a)==np.nanmax(a) or repeated(a,am['H']):
            print('excluded',i,hist,ok)
            continue
        if any(np.array_equal(a,v,equal_nan=True) for v in [*out.values(),*A.values()]):continue
        out[i]=a
        windows+=ok
    print(name,len(out),windows,'masked',masked,'missing',np.isnan(list(out.values())).mean(),flush=True)
    if len(out)<6:raise ValueError('insufficient series')
    meta.update(series=list(out),labels={i:labels[i] for i in out})
    if 'tz_series' in meta:meta['tz_series']={i:meta['tz_series'][i] for i in out}
    M[name]=meta
    A.update({name+'|'+i:a for i,a in out.items()})
    np.savez_compressed('pending.npz',meta=np.array(json.dumps(M)),**A)
    os.replace('pending.npz','set4.npz')

M,A={},{}


def pvlive():
    pack('pvlive',pvdata,'30T','Europe/London','Sheffield Solar, University of Sheffield','MW','flow',
         'Estimated solar photovoltaic power generation in megawatts aggregated by PES region in Great Britain.',
         'https://api.pvlive.uk/pvlive/docs','CC BY 4.0','PV_Live by Sheffield Solar is licensed under CC BY 4.0','https://api.pvlive.uk/tandc')


def smhi():
    pack('smhi',smdata,'H','Europe/Stockholm','Swedish Meteorological and Hydrological Institute (SMHI)','%','share',
         'Instantaneous relative humidity in percent at Swedish weather stations, observed hourly.',
    SM+'.json','CC BY 4.0','Licensvillkoren innebär att du har tillstånd att kopiera och distribuera våra öppna data samt skapa bearbetningar.',
         'https://www.smhi.se/data/om-smhis-data/villkor-for-anvandning')

CH='https://data.geo.admin.ch/ch.meteoschweiz.ogd-smn/'


def chmeta(r,k):
    return pd.read_csv(io.BytesIO(r.get(k+'.csv',CH+'ogd-smn_meta_'+k+'.csv')),sep=';',encoding='latin1',low_memory=False)


def chids(r):
    st=chmeta(r,'stations')
    chmeta(r,'parameters')
    d=chmeta(r,'datainventory')
    ids=r.select(sorted(set(d.loc[(d.parameter_shortname=='gre000z0')&d.data_till.isna(),'station_abbr'])))
    return dict(zip(st.station_abbr,st.station_name)),ids


def chget(r,i):
    return r.get(i+'.csv',CH+i.lower()+'/ogd-smn_'+i.lower()+'_t_recent.csv')


def chdata(r):
    labels,ids=chids(r)
    data={}
    for i in ids:
        f=pd.read_csv(io.BytesIO(chget(r,i)),sep=';',usecols=['reference_timestamp','gre000z0'])
        f=f[f.reference_timestamp.str[3:10].isin(['10.2026','11.2026','12.2026'])]
        data[i]=pd.Series(f.gre000z0.to_numpy(float),index=pd.to_datetime(f.reference_timestamp,format='%d.%m.%Y %H:%M',utc=True))
    return labels,data


def swiss():
    pack('swiss',chdata,'10T','Europe/Zurich','Federal Office of Meteorology and Climatology MeteoSwiss','W/m²','rate',
         'Mean global radiation in watts per square metre over the preceding ten minutes at Swiss automatic weather stations.',
         'https://data.geo.admin.ch/api/stac/v1/collections/ch.meteoschweiz.ogd-smn','MeteoSwiss Open Data (STAC: CC-BY)',
         """The 'Open Data' from MeteoSwiss may be used without restriction; the source must be cited when reproducing or redistributing ("Source: MeteoSwiss").""",
         'https://opendatadocs.meteoswiss.ch/')

SE='https://timeseries.sepa.org.uk/KiWIS/KiWIS'


def seget(r,key,op,**kw):
    return r.get(key+'.json',SE,dict(service='kisters',type='queryServices',datasource=0,request=op,format='json',**kw))


def selist(r):
    return seget(r,'stations','getTimeseriesList',stationparameter_name='Level',ts_name='15*',
        returnfields='station_no,station_name,ts_id,ts_name,ts_unitsymbol,ts_path')


def seids(r):
    j=json.loads(selist(r))[1:]
    seget(r,'sites','getStationList',stationparameter_name='Level')
    riv=json.loads(seget(r,'rivers','getStationList',stationparameter_name='Level',returnfields='station_no,station_name,river_name'))[1:]
    labels={i:n+' ('+w+')' for i,n,w in riv if w and (not re.match(r'Loch( |indorb)',w) or w=='Loch Ard Burn')}
    ts={i:t for i,n,t,k,u,p in j if k=='15minute' and u=='m' and i in labels}
    return labels,{i:ts[i] for i in r.select(sorted(ts,key=int))}


def seval(r,i,t):
    return seget(r,i,'getTimeseriesValues',ts_id=t,**{'from':'2026-10-01T00:00:00Z','to':'2026-12-27T00:00:00Z'},returnfields='Timestamp,Value,Quality Code')


def sedata(r):
    labels,ts=seids(r)
    data={}
    for i,t in ts.items():
        j=json.loads(seval(r,i,t))[0]
        assert j['ts_id']==t
        f=pd.DataFrame(j['data'],columns=['timestamp','value','quality'])
        data[i]=pd.Series(f.value.to_numpy(float),index=pd.to_datetime(f.timestamp,utc=True))
    return labels,data


def sepa():
    pack('sepa',sedata,'15T','Europe/London','Scottish Environment Protection Agency (SEPA)','m','level',
         'River level in metres at gauging stations in Scotland, reported at quarter-hour intervals.',
         'https://timeseriesdoc.sepa.org.uk/api-documentation/api-function-reference/','Open Government Licence v3.0',
         'This data can be used under the Open Government Licence 3.0.',
         'https://www.sepa.org.uk/data/a-guide-to-our-hydrometric-data/')

UK='https://uk-air.defra.gov.uk/'


def ukmeta(r):
    return r.get('AURN_metadata.RData',UK+'openair/R_data/AURN_metadata.RData')


def rframe(b):
    """Read the simple column vectors in Defra's gzip RDX file without running R."""
    f=io.BytesIO(gzip.decompress(b))
    read=f.read
    assert read(7) in (b'RDX3\nX\n',b'RDX2\nX\n')

    def num():return struct.unpack('>i',read(4))[0]
    version=num()
    read(8)
    if version==3:read(num())
    syms=[]

    def obj():
        bits=num()
        k=bits&255
        if k==254:return {}
        if k==255:return syms[(bits>>8)-1]
        if k==1:
            v=obj()
            syms.append(v)
            return v
        if k==2:
            assert bits&1024
            key=obj()
            value=obj()
            return {key:value,**obj()}
        n=num()
        if k==9:return None if n<0 else read(n).decode('latin1' if bits & (4<<12) else 'utf8')
        if k in (16,19):v=[obj() for _ in range(n)]
        elif k in (13,14,10):
            v=np.frombuffer(read(n*(8 if k==14 else 4)),dtype='>f8' if k==14 else '>i4').astype(float)
            if k!=14:v[v==-2147483648]=np.nan
        else:raise ValueError((bits,k,n,f.tell()))
        if bits&512:
            a=obj()
            if k==19:return pd.DataFrame(dict(zip(a['names'],v)))
        return v
    return next(iter(obj().values()))


def ukids(r):
    f=rframe(ukmeta(r))
    f=f[(f.parameter=='PM2.5')&(f.end_date=='ongoing')]
    labs=dict(zip(f.site_id,f.site_name))
    return labs,r.select(sorted(labs))


def ukget(r,i):
    k=i+'_2026.RData'
    return r.get(k,UK+'openair/R_data/'+k)


def ukdata(r):
    labels,ids=ukids(r)
    data={}
    for i in ids:
        f=rframe(ukget(r,i))
        assert f.code.eq(i).all()
        if 'PM2.5' in f:
            data[i]=pd.Series(f['PM2.5'].to_numpy(float),index=pd.to_datetime(f.date,unit='s',utc=True))
    return labels,data


def aurn():
    pack('aurn',ukdata,'H','Europe/London','Department for Environment, Food & Rural Affairs (Defra), UK','µg/m³','level',
         'Hourly fine particulate matter mass concentration in micrograms per cubic metre at UK Automatic Urban and Rural Network stations.',
    UK+'data/openair','Open Government Licence (OGL)',
         'Information on uk-air.defra.gov.uk is published by Defra and the Devolved Governments under the Open Government Licence (OGL) and subject to the terms described in the "licence" or "constraints" of the OGL, except where otherwise noted.',
    UK+'about-these-pages#licence')

NO='https://www.ndbc.noaa.gov/'


def nost(r):
    return ET.fromstring(r.get('activestations.xml',NO+'activestations.xml'))


def noids(r):
    stations={x.get('id'):x.attrib for x in nost(r) if x.get('owner')=='NDBC' and x.get('type')=='buoy' and x.get('met')=='y'}
    return {i:stations[i] for i in r.select(sorted(stations))}


def nobytes(r):
    ids=noids(r)
    for month,c in [('Oct','a'),('Nov','b')]:
        base=NO+'data/stdmet/'+month+'/'
        page=r.get(month.lower()+'.html',base)
        for i in ids:
            k=i+c+'2026.txt.gz'
            if k.encode() in page:yield i,month,gzip.decompress(r.get(k,base+k))
            elif (i+".txt").encode() in page:yield i,month,r.get(month+"_"+i+".txt",base+i+".txt")
    page=r.get('real.html',NO+'data/realtime2/')
    for i in ids:
        k=i+'.txt'
        if k.encode() in page:yield i,'Dec',r.get(k,NO+'data/realtime2/'+k)


def nodata(r):
    ids=noids(r)
    data={i:[] for i in ids}
    for i,m,b in nobytes(r):
        f=pd.read_csv(io.BytesIO(b),sep=r'\s+',comment='#',header=None,usecols=[0,1,2,3,4,8],na_values=['MM','99.00'])
        f.columns=['year','month','day','hour','minute','wave']
        f=f[f.month=={'Oct':10,'Nov':11,'Dec':12}[m]]
        dt=pd.to_datetime(f.iloc[:,:5],utc=True)
        # Use each month once even where the realtime feed overlaps November.
        x=pd.Series(f.wave.to_numpy(float),index=dt)
        data[i].append(x.groupby(dt.dt.floor('h').array).mean())
    return {i:x['name'].strip() for i,x in ids.items()},{i:pd.concat(v) for i,v in data.items() if v}


def ndbc():
    zones={}
    for z,ids in [('America/New_York','41004 41010 44007 44011 44020'),('Etc/GMT+3','41041'),('Etc/GMT+5','41047'),('America/Chicago','42001 42035'),('America/Cancun','42056'),('America/Los_Angeles','46005 46014 46025 46028 46042 46053 46069 46088'),('America/Anchorage','46060 46077 46083'),('America/Adak','46073'),('Pacific/Honolulu','51002 51101')]:
        zones.update(dict.fromkeys(ids.split(),z))
    pack('ndbc',nodata,'H','America/Los_Angeles','NOAA National Weather Service, National Data Buoy Center (NDBC)','m','level',
         'Significant wave height in metres at NDBC moored buoys in the Atlantic and Pacific basins, averaged within each UTC hour.',
    NO+'faq/measdes.shtml','US public domain (NWS)',
         'The information on National Weather Service Web servers and Web sites is in the public domain, unless specifically annotated otherwise, and may be used freely by the public.',
         'https://www.weather.gov/disclaimer',tz_series=zones)

IO='https://reports-public.ieso.ca/public/DemandZonal/'

COPY='Copyright © 2004-2026 Independent Electricity System Operator, all rights reserved. This information is subject to the Terms of Use set out in the IESO’s website (www.ieso.ca)'


def iofile(r):
    ids=r.select('Bruce East Essa Niagara Northeast Northwest Ottawa Southwest Toronto West'.split())
    if not r.read('NOTICE.txt'):r.put('NOTICE.txt',COPY.encode())
    k='PUB_DemandZonal_2026.csv'
    return ids,r.get(k,IO+k)


def iodata(r):
    ids,b=iofile(r)
    f=pd.read_csv(io.BytesIO(b),skiprows=3)
    # Market hour 1 starts at 00:00 fixed EST, including summer.
    t=pd.to_datetime(f.Date)+pd.to_timedelta(f.Hour-1,unit='h')
    dt=t.dt.tz_localize('Etc/GMT+5').dt.tz_convert('UTC')
    assert (dt.diff().dropna()==pd.Timedelta(hours=1)).all()
    return {i:i+' zone' for i in ids},{i:pd.Series(f[i].to_numpy(float),index=dt) for i in ids}


def ieso():
    pack('ieso',iodata,'H','America/Toronto','Independent Electricity System Operator (IESO)','MW','flow',
         'Hourly electricity demand in megawatts by electrical zone in Ontario, Canada.',IO,'IESO Terms of Use',
         'Subject to these Terms of Use and provided that the following is included on all reproductions, “'+COPY+'”, you are granted a limited, non-exclusive, non-sublicensable, non-transferrable licence to use and reproduce the Content.',
         'https://www.ieso.ca/terms-of-use',attribution=COPY,report_clock='Etc/GMT+5')

BA='https://data.bafu.admin.ch/download/'


def balist(r,folder):
    b=r.get('index-'+folder.replace('/','_')+'.xml',BA,{'list-type':2,'prefix':'water/observations/'+folder,'delimiter':'/'})
    return [x.text for x in ET.fromstring(b).iter() if x.tag.split('}')[-1] in ('Key','Prefix')]


def bacsv(r,key):
    return gzip.decompress(r.get(key.split('/')[-1],BA+key))


def bast(r):
    k=balist(r,'live/stations/')[-1]
    return bacsv(r,k)


def baids(r):
    f=pd.read_csv(io.BytesIO(bast(r)),dtype=str)
    f=f[(f.status=='Aufgebaut')&f.river_name.notna()]
    labs=dict(zip(f.no,f.river_name+' – '+f.name))
    return labs,r.select(sorted(labs,key=int))


def bafiles(r):
    keys=balist(r,'live/data/2026/')
    for key in keys:
        if re.search('_1hour_mean_20261[012]',key):yield bacsv(r,key)


def badata(r):
    labs,ids=baids(r)
    parts=[]
    for b in bafiles(r):
        f=pd.read_csv(io.BytesIO(b),usecols=['parameter_name','unit_symbol','station_no','timestamp','value'],dtype={'station_no':str})
        f=f[f.station_no.isin(ids)&f.parameter_name.eq('Q')]
        assert f.unit_symbol.isin(['m3/s','m³/s']).all()
        parts.append(f)
    f=pd.concat(parts)
    f.index=pd.to_datetime(f.timestamp,utc=True)
    return labs,{i:f.loc[f.station_no==i,'value'] for i in ids}


def bafu():
    pack('bafu',badata,'H','Europe/Zurich','Swiss Federal Office for the Environment (FOEN / BAFU)','m³/s','flow',
         'Hourly mean discharge in cubic metres per second at gauging stations of the Swiss hydrological monitoring network.',
         'https://data.bafu.admin.ch/en/dataproduct-water-observations','opendata.swiss – Freie Nutzung. Quellenangabe ist Pflicht.',
         'Die über die Plattform bereitgestellten Daten werden unter der Lizenz «Freie Nutzung. Quellenangabe ist Pflicht.» des Schweizer Portals für offene Behördendaten opendata.swiss veröffentlicht.',
         'https://data.bafu.admin.ch/lizenz-und-quelle')

OP='https://waterlevel.ie/hydro-data/data/internet/stations/'


def opst(r):
    return json.loads(r.get('stations.json',OP+'stations.json'))


def opgeo(r):
    return json.loads(r.get('geo.json','https://waterlevel.ie/geojson/'))['features']


def opids(r):
    live={int(x['properties']['ref']) for x in opgeo(r) if x['properties']['ref'].isdigit()}
    labels={x['station_no']:x['station_name'] for x in opst(r)
             if x['site_no']=='0' and x['station_no'].isdigit() and 1<=int(x['station_no'])<=41000 and int(x['station_no']) in live}
    return labels,r.select(sorted(labels,key=int))


def opget(r,i):
    return r.get(i+'.zip',OP+'0/'+i+'/S/Waterlevel_complete.zip')


def opdata(r):
    labels,ids=opids(r)
    data={}
    for i in ids:
        if r.read(i+'-404.txt') is not None:continue
        try:b=opget(r,i)
        except requests.HTTPError as e:
            if e.response.status_code!=404:raise
            r.put(i+'-404.txt',e.response.content,e.response.url)
            continue
        with zipfile.ZipFile(io.BytesIO(b)) as z:s=z.read('tsvalues.csv')
        assert b'#station_no;'+i.encode() in s[:800] and b'#ts_unitsymbol;m' in s[:800]
        # Only parse records in the target period. OPW exports ascending UTC.
        start=s.find(b'\n2026-10-')
        if start<0:continue
        f=pd.read_csv(io.BytesIO(s[start+1:]),header=None,sep=';',names=['dt','water','quality'])
        dt=pd.to_datetime(f.dt,utc=True)
        assert dt.is_monotonic_increasing and dt.is_unique
        x=pd.Series(f.water.to_numpy(float),index=dt)
        if not dt.eq(dt.dt.floor('15min')).all():
            assert dt.eq(dt.dt.floor('5min')).all()
            print('OPW averaged to quarter hour',i,flush=True)
            x=x.resample('15min',label='left',closed='left').mean()
        data[i]=x
    return labels,data


def opw():
    pack('opw',opdata,'15T','Europe/Dublin','Office of Public Works (OPW), Ireland','m','level',
         'Water levels in metres at Irish hydrometric stations, with finer observations averaged within each quarter hour.',
         'https://waterlevel.ie/hydro-data/','CC BY 4.0','Data is licensed under the Creative Commons By Attribution (CC-BY) version 4.0 license - see here for a summary.',
         'https://waterlevel.ie/page/api/')


def repeated(a,h):
    """Catch a copy at any offset, including identical gaps."""
    eq=(a[h:]==a[:-h]) | (np.isnan(a[h:]) & np.isnan(a[:-h]))
    return bool((np.diff(np.flatnonzero(np.r_[True,~eq,True]))>h).any())


def verify():
    """Re-open the file. Independently check dimensions and local clocks."""
    with np.load('set4.npz',allow_pickle=False) as z:
        assert z['meta'].shape==()
        meta=json.loads(z['meta'].item())
        arrays={key:z[key] for key in z.files if key!='meta'}
        assert len(z.files)==1+len(arrays)
    keys=set()
    for name,d in meta.items():
        assert re.fullmatch('[a-z]+',name)
        assert 6<=len(d['series'])<=24
        assert set(d['series'])==set(d['labels'])
        assert d['kind'] in ('price','count','flow','level','share','rate')
        assert all(d[x] for x in ('unit','agency','url','licence','licence_quote','licence_url','desc'))
        assert not re.search('[0-9]',d['desc'])
        g,am=axis(d['freq'])
        assert all(d[k]==v for k,v in am.items())
        assert len(g)==d['first']+8*d['H']+int(d['freq']!='D')
        for zone in {d['tz'],*d.get('tz_series',{}).values()}:
            local=ZoneInfo(zone)
            if d['freq']=='D':continue
            times=g.tz_convert(local)
            assert times.tz_convert('UTC').equals(g)
            # Check the local fall-back date and both occurrences of the repeated hour.
            if zone.startswith(('America/','Europe/')) and zone!='America/Cancun':
                day='2026-10-25' if zone.startswith('Europe/') else '2026-11-01'
                dup=times.tz_localize(None).duplicated()
                assert dup.sum()==d['m']//24
                assert (times[dup].strftime('%Y-%m-%d')==day).all()
        passed=0
        for i in d['series']:
            k=name+'|'+i
            assert '|' not in i and i and k not in keys and d['labels'][i]
            if 'tz_series' in d:assert i in d['tz_series']
            a=arrays[k]
            assert a.dtype==np.float64 and a.shape==(len(g),) and not np.isinf(a).any()
            assert np.nanmin(a)!=np.nanmax(a)
            if d['freq']!='D' and d['kind']!='count':assert not list(runs(a,d['m']))
            hist,ok=qc(a,**d)
            assert hist<=.10 and ok>=6
            assert not repeated(a,d['H']),k
            assert not any(np.array_equal(a,arrays[j],equal_nan=True) for j in keys),k
            keys.add(k)
            passed+=ok
        miss=np.isnan([arrays[name+'|'+i] for i in d['series']]).mean()
        print(name,len(d['series']),passed,format(miss,'.4%'),len(g),flush=True)
    assert keys==set(arrays) and len(meta)==9
    print('Total',len(meta),len(keys))
    return arrays,meta


CHECKS=[('pvlive','10','2026-10-25'),('sepa','635','2026-11-01'),('pvlive','23','2026-12-15')]


def recheck(arrays,meta,fresh=False):
    """Request one UTC day per series and compare values in chronological order."""
    for name,i,day in CHECKS:
        d=meta[name]
        r=Raw(name)
        prefix='checks/'+day+'-'
        if fresh:prefix+=str(time.time_ns())+'-'
        base=pd.Timestamp(day,tz='UTC')
        idx=pd.date_range(base,periods=d['m'],freq=pd.Timedelta(days=1)/d['m'])
        if name=='pvlive':
            b=pvget(r,i,idx[0].strftime('%Y-%m-%dT%H:%M'),idx[-1].strftime('%Y-%m-%dT%H:%M'),prefix)
            rows=json.loads(b)['data']
            assert all(str(row[0])==i for row in rows)
            pairs=[(pd.Timestamp(t),v) for _,t,v in rows]
        elif name=='sepa':
            ts=seids(r)[1][i]
            b=seget(r,prefix+i,'getTimeseriesValues',ts_id=ts,
                    **{'from':idx[0].isoformat().replace('+00:00','Z'),'to':idx[-1].isoformat().replace('+00:00','Z')},
                    returnfields='Timestamp,Value,Quality Code')
            rows=json.loads(b)[0]
            assert rows['ts_id']==ts
            pairs=[(pd.Timestamp(t),v) for t,v,q in rows['data']]
        t,v=zip(*sorted(pairs))
        assert pd.DatetimeIndex(t).equals(idx)
        start=(base-pd.Timestamp('2026-10-01',tz='UTC')).days*d['m']
        assert np.array_equal(np.asarray(v,float),arrays[name+'|'+i][start:start+d['m']],equal_nan=True)
        print('Matched',name,i,day,len(idx),flush=True)

def main():
    global OFFLINE
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only',action='store_true',help='Check the existing NPZ without rebuilding it.')
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument('--offline',action='store_true',help='Use only saved responses, including the three independent daily downloads.')
    mode.add_argument('--refresh-checks',action='store_true',help='Repeat the three day requests even when already cached.')
    args=parser.parse_args()
    if not __debug__:raise RuntimeError('Do not disable assertions.')
    OFFLINE=args.offline
    if not args.check_only:
        for source in (pvlive,smhi,swiss,sepa,aurn,ndbc,ieso,bafu,opw):
            source()
    recheck(*verify(),fresh=args.refresh_checks)

if __name__=='__main__':
    main()
