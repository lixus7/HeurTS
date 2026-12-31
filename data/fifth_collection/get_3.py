"""Build set5 from per-source ZIP caches or public data. Use --spot for live checks."""
import os,time,json,zipfile,io,sys,requests,re
import numpy as np,pandas as pd
from pathlib import Path
UA='ts-research-client/1.0'


def fetch(url):
    time.sleep(.65)
    with requests.get(url,headers={'User-Agent':UA},timeout=(14,90),stream=True) as r:
        r.raise_for_status()
        b=bytearray()
        for part in r.iter_content(65536):
            b.extend(part)
            if len(b)+used>299000000: raise ValueError('size')
        return bytes(b)
used=0


def start(name):
    global src,z,used
    src=name
    z=zipfile.ZipFile('raw_'+name+'.zip','a',zipfile.ZIP_DEFLATED)
    used=sum(i.file_size for i in z.infolist())


def get(key,url):
    global used
    if key in z.namelist(): return z.read(key)
    for attempt in range(3):
        try:
            b=fetch(url)
            break
        except requests.ConnectTimeout:
            if attempt==2:raise
            time.sleep(3)
    used+=len(b)
    z.writestr(key,b)
    print(src,key,len(b),flush=True)
    return b


def neso():
    start('neso')
    base='https://api.carbonintensity.org.uk/regional/intensity/'
    ids=range(1,18)
    rows={}; labels={}
    for a in pd.date_range('2026-10-01','2026-12-26',freq='7D'):
        b=min(a+pd.Timedelta(days=7),pd.Timestamp('2026-12-27'))
        data=json.loads(get(str(a.date())+'.json',base+f'{a:%Y-%m-%d}T00:00Z/{b:%Y-%m-%d}T00:00Z'))['data']
        for t in data:
            rows[t['from']]={str(i['regionid']):i['intensity']['forecast'] for i in t['regions'] if i['regionid'] in ids}
            labels.update({str(i['regionid']):i['shortname'] for i in t['regions'] if i['regionid'] in ids})
    t=json.loads(get('endpoint.json',base+'2026-12-27T00:00Z/2026-12-27T00:30Z'))['data'][-1]
    assert t['from']=='2026-12-27T00:00Z'
    rows[t['from']]={str(i['regionid']):i['intensity']['forecast'] for i in t['regions'] if i['regionid'] in ids}
    save(pd.DataFrame.from_dict(rows,orient='index'),labels,'30T','Europe/London','Regional forecasts of electricity carbon intensity in Great Britain, in grams of carbon dioxide per kilowatt-hour.','gCO2/kWh','National Energy System Operator',base,'CC BY 4.0','Our API is licensed under the CC BY 4.0 license.','https://carbonintensity.org.uk/','rate')


def save(df,labels,freq,tz,desc,unit,agency,url,licence,licence_quote,licence_url,kind,tz_series=None,integer=False):
    global z
    z.close()
    daily=freq=='D'
    m={'D':7,'H':24,'30T':48,'15T':96,'10T':144,'5T':288}[freq]
    H=7 if daily else m*7
    first=123 if daily else 31*m
    weeks=8
    grid=pd.date_range('2026-07-01' if daily else '2026-10-01', '2026-12-27',freq=pd.Timedelta(days=7)/H,tz=None if daily else 'UTC',inclusive='left' if daily else 'both')
    df.index=pd.to_datetime(df.index,utc=not daily,format='mixed')
    assert df.index.is_unique
    df=df.reindex(grid).astype(float)
    arrays={}; series=[]
    for k in df:
        x=df[k].copy()
        if not daily and not integer:
            x[(x!=0)&(x.groupby(x.ne(x.shift()).cumsum()).transform('size')>=m)]=np.nan
        v=x.to_numpy()
        if repeated(v,first,H):continue
        if np.isnan(v[:first]).mean()>.1 or (np.isnan(v[first:first+8*H].reshape(8,H)).mean(1)<=.1).sum()<6 or x.nunique()<2:continue
        if any(np.array_equal(v,w,equal_nan=True) for w in arrays.values()): print('duplicate',k);continue
        arrays[src+'|'+k]=v
        series.append(k)
    print(src,len(series),len(df.columns),flush=True)
    if len(series)<6:return
    assert len(series)<=24
    labels={k:labels[k] for k in series}
    info=locals().copy()
    meta={k:info[k] for k in 'm freq H first weeks series tz desc labels unit agency url licence licence_quote licence_url kind'.split()}
    if tz_series:meta['tz_series']={k:tz_series[k] for k in series}
    old=dict(np.load('set5.npz')) if Path('set5.npz').exists() else {}
    M=json.loads(str(old.pop('meta','{}')))
    M[src]=meta
    arrays.update({k:v for k,v in old.items() if not k.startswith(src+'|')})
    np.savez_compressed('stage.npz',meta=np.array(json.dumps(M)),**arrays)
    os.replace('stage.npz','set5.npz')


def select(keys):
    keys=sorted(set(keys))
    return [keys[i] for i in np.linspace(0,len(keys)-1,min(24,len(keys))).round().astype(int)]


def elhub():
    start('elhub')
    base='https://api.elhub.no/energy-data/v0/price-areas?dataset=CONSUMPTION_PER_GROUP_MBA_HOUR'
    keys=select(f'NO{i}_{g}' for i in range(1,6) for g in 'primary household secondary tertiary cabin'.split())
    rows=[]
    for a,b in [('10-01','11-01'),('11-01','12-01'),('12-01','12-28')]:
        d=json.loads(get(a+'.json',base+f'&startDate=2026-{a}&endDate=2026-{b}'))
        for area in d['data']:
            for r in area['attributes']['consumptionPerGroupMbaHour']:
                rows.append((r['startTime'],r['priceArea']+'_'+r['consumptionGroup'],r['quantityKwh']))
    df=pd.DataFrame(rows).drop_duplicates().pivot(index=0,columns=1,values=2).reindex(columns=keys)
    save(df,{k:k.replace('_',' ') for k in keys},'H','Europe/Oslo','Hourly electricity consumption in kilowatt-hours by Norwegian price area and consumption group.','kWh','Elhub',base,'CC BY 4.0','Our APIs and datasets are licenced by CC BY 4.0.','https://api.elhub.no/','flow')


def france():
    start('france')
    keys=select(f'{i:02}' for i in range(1,96) if i!=20) # mainland
    url='https://donnees.roulez-eco.fr/opendata/annee/2026'
    archive=zipfile.ZipFile(io.BytesIO(get('annual.zip',url)))
    f=archive.open(archive.namelist()[0])
    import xml.etree.ElementTree as ET
    rows=[]
    for _,s in ET.iterparse(f):
        if s.tag!='pdv':continue
        k=s.get('cp')[:2]
        if k in keys:
            latest={}
            for r in s.findall('prix'):
                t=r.get('maj')
                if r.get('id')=='1' and t>='2026-07-01' and t>=latest.get(t[:10],('',))[0]:
                    latest[t[:10]]=(t,float(r.get('valeur')))
            rows.extend((d,k,v) for d,(_,v) in latest.items())
        s.clear()
    df=pd.DataFrame(rows).pivot_table(index=0,columns=1,values=2,aggfunc='mean')
    save(df,{k:'French department '+k for k in keys},'D','Europe/Paris','Daily mean of the last diesel price reported by each reporting station in each French department, in euros per litre.','EUR/L','French Ministry of the Economy and Finance',url,'Licence Ouverte','Ces données sont référencées sur la plate-forme des données publiques de l’État (www.data.gouv.fr) et sont fournies sous la "Licence ouverte / Open licence".','https://www.prix-carburants.gouv.fr/rubrique/opendata/','price')


def fuelwatch():
    start('fuelwatch')
    url='https://www.fuelwatch.wa.gov.au/api/report/monthly-retail-prices'
    files={r['fileDate'][:7]:r for r in json.loads(get('list.json',url))}
    def month(i):
        r=files[f'2026-{i:02}']
        return get(r['fileName'],r['url'])
    def read(i):
        d=pd.read_csv(io.BytesIO(month(i)),encoding='latin1',dtype=str)
        d=d[d.PRODUCT_DESCRIPTION=='ULP'].copy()
        d['site']=d.POSTCODE+' '+d.LOCATION+' '+d.ADDRESS
        return d
    keys=select(read(6).site.dropna())
    labels={k:f'Station at {k}' for k in keys}
    d=pd.concat([read(i) for i in range(7,13)])
    d=d[d.site.isin(keys)].drop_duplicates(['PUBLISH_DATE','site','PRODUCT_PRICE'])
    df=d.pivot(index='PUBLISH_DATE',columns='site',values='PRODUCT_PRICE')
    df.index=pd.to_datetime(df.index,format='%d/%m/%Y')
    save(df,labels,'D','Australia/Perth','Daily unleaded petrol prices reported by Western Australian fuel retailers, in cents per litre.','AUD cents/L','Department of Energy, Mines, Industry Regulation and Safety (Western Australia)',url,'CC BY 4.0','Creative Commons Attribution 4.0','https://catalogue.data.wa.gov.au/dataset/fuelwatch-historic-fuel-prices','price')


def usbr():
    start('usbr')
    base='https://www.usbr.gov/uc/water/hydrodata/'
    s=get('nav.html',base+'nav.html').decode()
    ids=select(map(int,re.findall(r'href="reservoir_data/(\d+)/csv/42.csv">TOTAL RELEASE',s)))
    labels=dict(re.findall(r'href="reservoir_data/(\d+)">&bull; ([^<]+)',s))
    columns={}
    for i in ids:
        b=get(f'{i}.csv',base+f'reservoir_data/{i}/csv/42.csv')
        columns[str(i)]=pd.read_csv(io.BytesIO(b),index_col=0).iloc[:,0]
    df=pd.DataFrame(columns)
    zones={k:'America/Phoenix' if k in ('919','922') else 'America/Denver' for k in columns}
    save(df.mask(df<0),labels,'D','America/Denver','Daily total release from reservoirs in the western United States, in cubic feet per second.','ft³/s','US Bureau of Reclamation',base,'US federal public domain','Generally, materials produced by federal agencies are in the public domain and may be reproduced without permission.','https://www.doi.gov/copyright','flow',zones)


def jma():
    start('jma')
    d=json.loads(get('stations.json','https://www.jma.go.jp/bosai/amedas/const/amedastable.json'))
    keys=select(k for k in d if d[k]['type']=='A')
    rows={}
    url='https://www.data.jma.go.jp/stats/etrn/view/daily_s1.php'
    for k in keys:
        p='91' if k in ('92011','94081') else k[:2]
        key='pref'+p+'.html'
        if key not in z.namelist(): time.sleep(2)
        h=get(key,'https://www.data.jma.go.jp/stats/etrn/select/prefecture.php?prec_no='+p).decode()
        ids=re.findall('alt="'+re.escape('南大東（南大東島）' if k=='92011' else d[k]['kjName'])+'"[^>]*block_no=(47[0-9]{3})',h)
        if not ids:
            print('no match',k);continue
        for m in range(7,13):
            key=f'{k}-{m}.html'
            if key not in z.namelist(): time.sleep(2)
            s=get(key,url+f'?prec_no={p}&block_no={ids[0]}&year=2026&month={m}&day=&view=').decode()
            assert d[k]['kjName'] in s and '気温(℃)' in s
            for tr in s.split('</tr>'):
                cells=[re.sub('<[^>]+>','',x).strip() for x in re.findall('<td[^>]*>(.*?)</td>',tr,re.S)]
                if len(cells)>=20 and cells[0].isdigit() and re.fullmatch(r'-?\d+\.\d+(?: *\))?',cells[6]):
                    rows.setdefault(f'2026-{m:02}-{int(cells[0]):02}',{})[k]=float(cells[6].rstrip(' )'))
    save(pd.DataFrame.from_dict(rows,orient='index'),{k:d[k]['enName'] for k in keys},'D','Asia/Tokyo','Daily mean air temperature in degrees Celsius at meteorological stations in Japan.','degC','Japan Meteorological Agency',url,'Public Data License 1.0','Information made available on the Japan Meteorological Agency website (hereinafter referred to as “Content”) may be used in accordance with the terms and conditions of use stipulated in Public Data License (Version 1.0), unless otherwise indicated by a specific rights notice.','https://www.jma.go.jp/jma/en/copyright.html','level')


def repeated(v,first,H):
    return any(np.array_equal(v[i-H:i],v[i:i+H],equal_nan=True)
               for i in range(first%H+H,len(v)-H+1,H))



def verify():
    data=dict(np.load('set5.npz',allow_pickle=False))
    M=json.loads(str(data.pop('meta')))
    assert set(data)=={s+'|'+k for s,d in M.items() for k in d['series']}
    checked=[]
    counts={}
    for s,d in M.items():
        H=d['H']; first=d['first']; daily=d['freq']=='D'
        assert first==(123 if daily else 31*d['m'])
        assert H==(7 if daily else 7*d['m'])
        assert set(d['series'])==set(d['labels']) and 6<=len(d['series'])<=24
        missing=[]; windows=0
        for k in d['series']:
            assert '|' not in k
            v=data[s+'|'+k]
            assert v.dtype==np.float64 and v.shape==(first+8*H+int(not daily),)
            assert np.isnan(v[:first]).mean()<=.1 and not np.isinf(v).any()
            assert np.unique(v[np.isfinite(v)]).size>=2
            assert not repeated(v,first,H)
            assert not any(np.array_equal(v,w,equal_nan=True) for w in checked)
            checked.append(v)
            ok=(np.isnan(v[first:first+8*H].reshape(8,H)).mean(1)<=.1).sum()
            assert ok>=6
            windows+=ok
            missing.append(np.isnan(v).mean())
        counts[s]=(len(missing),windows,np.mean(missing))
    print(counts)
    return M,counts


def uscrn():
    start('uscrn')
    base='https://www.ncei.noaa.gov/pub/data/uscrn/products/'
    url=base+'hourly02/2026/'
    names=re.findall('href="(CRNH[^"]+txt)"',get('products_hourly02_2026_',url).decode())
    norm=lambda x:re.sub('[^a-z0-9]','',x.lower())
    files={norm(x[14:-4]):x for x in names}
    d=pd.read_csv(io.BytesIO(get('products_stations.tsv',base+'stations.tsv')),sep='\t',dtype=str)
    d=d[(d.COUNTRY=='US')&(d.NETWORK=='USCRN')&(d.STATUS=='Commissioned')]
    stations={int(i.STATION_ID):i.STATE+' '+i.LOCATION+' '+i.VECTOR for i in d.itertuples()}
    ids=select(stations)
    s=get('README.txt',base+'hourly02/README.txt').decode()
    zones='Denver Anchorage Denver Boise New_York New_York New_York Los_Angeles Los_Angeles Chicago New_York Chicago Chicago Los_Angeles New_York Chicago Los_Angeles Los_Angeles Phoenix Metlakatla Anchorage Anchorage Anchorage Anchorage'.split()
    tz_series={str(i):'America/'+zone for i,zone in zip(ids,zones)}
    cols={}
    for i in ids:
        name=files[norm(stations[i])]
        t=pd.read_csv(io.BytesIO(get(name,url+name)),sep=r'\s+',header=None,usecols=[1,2,9],dtype=str)
        idx=pd.to_datetime(t[1]+t[2],format='%Y%m%d%H%M',utc=True)-pd.Timedelta(hours=1)
        cols[str(i)]=pd.Series(t[9].astype(float).values,index=idx).replace(-9999,np.nan)
    save(pd.DataFrame(cols),{str(i):stations[i] for i in ids},'H','America/New_York','Hourly mean air temperature in degrees Celsius at United States Climate Reference Network stations.','degC','NOAA National Centers for Environmental Information (USCRN)',url,'US public domain','NOAA data is in the public domain, and outside organizations are allowed to use NOAA data to create their own apps.','https://www.noaa.gov/office-education/outreach-communication/faq','level',tz_series)


def spot():
    # Re-request independent daily slices. Do not use cached responses.
    with np.load('set5.npz') as data:
        M=json.loads(str(data['meta']))
        for s,k,day in [('neso','2','2026-10-25'),('elhub','NO1_household','2026-10-25'),('elhub','NO4_secondary','2026-12-12')]:
            start(s)
            base=M[s]['url']
            a=pd.Timestamp(day,tz='UTC')
            b=a+pd.Timedelta(days=1)
            m=M[s]['m']
            if s=='neso':
                url=base+f'{a:%Y-%m-%d}T00:00Z/{b:%Y-%m-%d}T00:00Z'
                raw=fetch(url)
                pairs=[(pd.Timestamp(t['from']),r['intensity']['forecast']) for t in json.loads(raw)['data'] for r in t['regions'] if str(r['regionid'])==k]
            else:
                url=base+f'&startDate={a:%Y-%m-%d}&endDate={(b+pd.Timedelta(days=1)):%Y-%m-%d}'
                raw=fetch(url)
                pairs=[(pd.Timestamp(r['startTime']),r['quantityKwh']) for area in json.loads(raw)['data'] for r in area['attributes']['consumptionPerGroupMbaHour'] if r['priceArea']+'_'+r['consumptionGroup']==k]
            pairs=sorted((t,v) for t,v in pairs if a<=t<b)
            assert [t for t,v in pairs]==list(pd.date_range(a,b,periods=m+1)[:-1])
            offset=(a-pd.Timestamp('2026-10-01',tz='UTC')).days*m
            assert np.array_equal(data[s+'|'+k][offset:offset+m],[v for t,v in pairs],equal_nan=True)
            key=f'check-{day}-{k}.json'
            if key not in z.namelist():z.writestr(key,raw)
            z.close()
            print(s,k,day,m,'OK')
    for zone in ['Europe/London','Europe/Oslo','Europe/Lisbon']:
        local=pd.date_range('2026-10-25','2026-10-26',freq='h',inclusive='left',tz=zone)
        assert len(local)==25 and local.tz_convert('UTC').is_unique


def eredes():
    start('eredes')
    base='https://e-redes.opendatasoft.com/api/explore/v2.1/catalog/datasets'
    groups={'injection':'energia-injetada-na-rede-de-distribuicao','consumption':'consumo-total-nacional','production':'energia-produzida-total-nacional'}
    catalog=json.loads(get('index.json',base+'?limit=100'))['results']
    dfs=[];labels={}
    for prefix,name in groups.items():
        entry=next(r for r in catalog if r['dataset_id']==name)
        cols={f['name']:prefix+'_'+f['name'] for f in entry['fields'][6:]}
        labels.update({cols[f['name']]:prefix.title()+' '+f['label'].strip() for f in entry['fields'][6:]})
        b=get(prefix+'.csv',base+'/'+name+'/exports/csv?where=ano%3D2026&timezone=UTC')
        d=pd.read_csv(io.BytesIO(b),sep=';').dropna(subset=['datahora'])
        d.index=pd.to_datetime(d.datahora,utc=True)
        d=d[~d.index.duplicated(keep=False)]
        assert (d.index.tz_convert('Europe/Lisbon').strftime('%Y-%m-%d %H:%M')==(d.date+' '+d.time).values).all()
        dfs.append(d[list(cols)].rename(columns=cols))
    save(pd.concat(dfs,axis=1),labels,'15T','Europe/Lisbon','Electricity consumption by voltage level, generation by regime and energy injected into the Portuguese distribution network by technology, in kilowatt-hours per quarter hour.','kWh','E-REDES – Distribuição de Eletricidade',base,'CC BY 4.0','The data provided by the E-REDES Open Data Portal is covered by open licenses (CC BY 4.0).','https://e-redes.opendatasoft.com/explore/dataset/consumo-total-nacional/information/?flg=en','flow')


def imo():
    start('imo')
    base='https://api.vedur.is/weather'
    get('openapi.json',base+'/openapi.json')
    names={r['station']:r['name'] for r in json.loads(get('stations.json',base+'/stations')) if r['type']=='sj' and r['ending'] is None}
    ids=select(names)
    get('parameters.json',base+'/parameters?url=/observations/aws/hour')
    url=base+'/observations/aws/hour'
    cols={}
    for i in ids:
        if f'{i}.status' in z.namelist():
            assert z.read(f'{i}.status')==b'404'
            continue
        try:
            rows=json.loads(get(f'{i}.json',url+f'?station_id={i}&day_from=2026-10-01&day_to=2026-12-27'))
        except requests.HTTPError as error:
            if error.response.status_code!=404:raise
            z.writestr(f'{i}.status','404')
            continue
        cols[str(i)]={r['time']:r['f'] for r in rows if r['station']==i}
    save(pd.DataFrame(cols),{str(i):names[i] for i in ids},'H','Atlantic/Reykjavik','Wind speed in metres per second at automatic weather stations in Iceland, averaged over ten minutes on the hour.','m/s','Icelandic Meteorological Office',url,'CC BY 4.0','Opin gögn Veðurstofu Íslands eru, nema annað sé sérstaklega tekið fram, gefin út samkvæmt Creative Commons afnotaleyfi, CC BY 4.0 (Attribution 4.0 International Public License), í samræmi við lög nr. 45/2018 um endurnot opinberra upplýsinga.','https://athuganir.vedur.is/disclaimer','rate')


SOURCES=(neso,elhub,france,fuelwatch,usbr,jma,uscrn,eredes,imo)

if __name__=='__main__':
    # Reuse original snapshots. A clean directory downloads fresh copies.
    if '--verify-only' not in sys.argv:
        for build in SOURCES:
            build()
    M,counts=verify()
    assert set(M)=={build.__name__ for build in SOURCES}
    for s in M:
        with zipfile.ZipFile('raw_'+s+'.zip') as archive:
            assert archive.testzip() is None
            assert sum(r.file_size for r in archive.infolist())<300000000
    if '--spot' in sys.argv:
        spot()
