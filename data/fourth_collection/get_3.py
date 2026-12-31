"""Build set4.npz from this directory. No network needed if the raw ZIPs are present.
Without cached responses the same URLs are requested, subject to provider revisions
and rolling archive retention. --recheck requests the three validation days again.
Each ZIP member is keyed by URL hash. Its JSON comment contains the source URL,
retrieval time (UTC) and, where applicable, the HTTP gzip encoding flag.
"""
import gzip, os, sys, time, json, io, zipfile, hashlib, re, html
from pathlib import Path
from zoneinfo import ZoneInfo
from urllib.parse import urlencode
from datetime import datetime, timezone
import requests
import pandas as pd
import numpy as np


UA = 'ts-research-client/1.0'
session = requests.Session()
session.headers.clear()
session.headers.update({'User-Agent':UA, 'Accept-Encoding':'gzip', 'Accept':'*/*'})


def fetch(src, url, *, fresh=False, post=None):
    path = Path(f'raw_{src}.zip')
    key = hashlib.sha256((url+str(post)).encode()).hexdigest()[:24]
    if path.exists():
        with zipfile.ZipFile(path) as z:
            if not fresh and key not in z.namelist():
                copies = [name for name in z.namelist() if name.startswith(key+'_check_')]
                if copies:
                    key=copies[-1]
            if key in z.namelist() and not fresh:
                raw = z.read(key)
                return gzip.decompress(raw) if json.loads(z.getinfo(key).comment).get("gzip") else raw
            used = sum(i.file_size for i in z.infolist())
    else:
        used=0
    time.sleep(.65)
    if src=="smhi":
        session.close()  # archive server expires idle HTTP connections
    with session.request('POST' if post else 'GET', url, data=post, timeout=(20, 150), stream=True) as r:
        r.raise_for_status()
        buf = io.BytesIO()
        # Keep long hydrology archives in their original HTTP gzip encoding.
        compressed = (src == "smhi" and r.headers.get('Content-Encoding') == 'gzip')
        parts = r.raw.stream(65536, decode_content=False) if compressed else r.iter_content(65536)
        for part in parts:
            used += len(part)
            if used>290000000:
                raise ValueError('size cap')
            buf.write(part)
        b = buf.getvalue()
        info = zipfile.ZipInfo(key+('_check_'+str(time.time_ns()) if fresh else ''), time.gmtime()[:6])
        info.compress_type = zipfile.ZIP_DEFLATED
        info.comment = json.dumps(dict(url=url, gzip=compressed, post=post, final=r.url.split('?')[0] if r.history else url, utc=datetime.now(timezone.utc).isoformat())).encode()
        with zipfile.ZipFile(path,'a') as z:
            z.writestr(info,b)
    return gzip.decompress(b) if compressed else b


def page(src, url):
    b = fetch(src, url).decode(errors='replace')
    b = re.sub(r'(?is)<(script|style).*?</\1>', ' ', b)
    return ' '.join(html.unescape(re.sub('<[^>]+>', ' ', b)).split())


NPM = 'axios chalk commander debug dotenv eslint express glob jest lodash moment next prettier react react-dom rollup semver tslib typescript uuid vite vue webpack yargs'.split()
NURL = 'https://api.npmjs.org/downloads/range/'


def npmquery(names, start='2026-07-01', end='2026-12-26', fresh=False):
    u = NURL+start+':'+end+'/'+','.join(names)
    j = json.loads(fetch('npm', u, fresh=fresh))
    if len(names)==1:
        j={names[0]:j}
    return {k:pd.Series({r['day']:r['downloads'] for r in v['downloads']}) for k, v in j.items() if v and 'downloads' in v}


M, A, stats = {}, {}, {}


def sample(ids):
    ids = sorted(ids)
    if len(ids) <= 24:
        return ids
    ranks = np.linspace(0, len(ids)-1, 24).round().astype(int)
    return [ids[i] for i in ranks]


def grid(freq):
    if freq=='D':
        return pd.date_range('2026-07-01','2026-12-26')
    return pd.date_range('2026-10-01', '2026-12-27', freq=freq.replace('T', 'min').replace('H', 'h'), tz='UTC', inclusive='left')


def clean(x, m, counter):
    x = np.array(x, dtype=np.float64, copy=True)
    x[~np.isfinite(x)] = np.nan
    # m=7 is the daily seasonal period, not the number of daily readings.
    if m != 7 and not counter:
        bounds = np.flatnonzero(np.r_[True, x[1:] != x[:-1], True])
        for i in np.where(np.diff(bounds) >= m)[0]:
            a, b = bounds[i:i+2]
            if x[a]!=0:
                x[a:b]=np.nan
    return x


def inspect(x, first, H):
    hist = np.isnan(x[:first]).mean()
    weeks = np.isnan(x[first:].reshape(8, H)).mean(axis=1)
    usable = int((weeks <= .1).sum())
    # Detect even an unaligned repeated week. Entirely missing pairs carry no readings.
    eq = (x[H:] == x[:-H])|(np.isnan(x[H:])&np.isnan(x[:-H]))
    b = np.flatnonzero(np.r_[True, eq[1:] != eq[:-1], True])
    copied = any(eq[i] and np.isfinite(x[i:j]).any() for i, j in zip(b[:-1], b[1:]) if j-i >= H)
    why = []
    if hist>.1:
        why.append('history')
    if usable<6:
        why.append('weeks')
    if np.unique(x[np.isfinite(x)]).size<2:
        why.append('constant')
    if copied:
        why.append('repeat')
    return usable, why


def add(src, data, labels, tz, desc, unit, agency, url, licence, licence_quote, licence_url, kind, freq='D', counter=False, **extra):
    g = grid(freq)
    first = int(g.searchsorted(pd.Timestamp('2026-11-01', tz=g.tz)))
    H = (len(g)-first)//8
    m = 7 if freq == 'D' else H//7
    good = {}
    dropped = {}
    windows = 0
    assert len(labels) <= 24 and src not in M and len(M) < 9
    for k in labels:
        assert '|' not in k
        s = data.get(k, pd.Series(dtype=float)).copy()
        if freq != 'D' and len(s):
            assert s.index.tz is not None
        s.index = pd.to_datetime(s.index, utc=freq != 'D')
        assert s.index.is_unique and s.index.tz == g.tz, (src, k)
        x = clean(s.reindex(g).to_numpy(dtype='float64', na_value=np.nan), m, counter)
        w, why = inspect(x, first, H)
        if any(np.array_equal(x,y,equal_nan=True) for group in (A,good) for y in group.values()):
            why.append('duplicate')
        if why:
            dropped[k] = why
        else:
            good[k] = x
            windows += w
    info = (len(good), windows, round(np.isnan(list(good.values())).mean()*100, 5) if good else None, dropped)
    print(src, info, flush=True)
    stats[src] = info
    if len(good)<6:
        raise ValueError(f"{src} no longer meets minimum series count")
    if 'tz_series' in extra:
        extra['tz_series']={k:extra['tz_series'][k] for k in good}
    M[src] = dict(
        m=m, freq=freq, H=H, first=first, weeks=8, series=list(good),
        tz=tz, desc=desc, labels={k:labels[k] for k in good},
        unit=unit, agency=agency, url=url, licence=licence,
        licence_quote=licence_quote, licence_url=licence_url, kind=kind, **extra
    )
    A.update({src+'|'+k:x for k, x in good.items()})
    # Atomic checkpoint after each accepted source.
    with open('set4.part','wb') as out:
        np.savez_compressed(out,meta=np.array(json.dumps(M)),**A)
    os.replace('set4.part', 'set4.npz')


def npm():
    lic = 'https://docs.npmjs.com/policies/open-source-terms/'
    quote = 'You may replicate data from the Public Registry using the Public APIs per this Agreement.'
    assert quote in page('npm', lic)
    add('npm', npmquery(NPM), {k:k for k in NPM}, 'Etc/UTC',
        'Daily download counts for individual packages in the public npm registry, grouped by UTC date.',
        'downloads', 'npm, Inc.', NURL+'2026-07-01:2026-12-26/'+','.join(NPM), 'npm Open-Source Terms (Public APIs)', quote, lic, 'count')


NZ = 'Pacific/Auckland'
SOUTH = [30, 37, 38, 39, 40, 41, 42, 43, 49]
BANDS = list(zip(SOUTH, SOUTH[1:]))
GEO = 'https://wfs.geonet.org.nz/geonet/ows?'


def georaw(start='2026-07-01', end='2026-12-27', fresh=False):
    # Local midnights can have different UTC offsets.
    a, b = [pd.Timestamp(t, tz=NZ).tz_convert('UTC').strftime('%Y-%m-%dT%H:%M:%SZ') for t in [start, end]]
    url = GEO+urlencode(dict(service='WFS', version='1.0.0', request='GetFeature', typeName='geonet:quake_search_v1', maxFeatures=30000, outputFormat='csv', cql_filter=f"origintime>='{a}' AND origintime<'{b}'"))
    return pd.read_csv(io.BytesIO(fetch('geonet', url, fresh=fresh)))


def geocount(df):
    assert len(df) < 30000 and df.publicid.is_unique
    df = df.loc[(df.eventtype == 'earthquake') & (df.longitude%360).between(165, 185)]
    day = pd.to_datetime(df.origintime, format='ISO8601', utc=True).dt.tz_convert(NZ).dt.strftime('%Y-%m-%d')
    # No entry for a day with no matching rows. Reindexing leaves it NaN.
    return {f'S{a}_{b}':day[(-df.latitude >= a)&(-df.latitude < b)].value_counts() for a, b in BANDS}


def geonet():
    lic = 'https://www.geonet.org.nz/policy'
    q = 'GeoNet content is copyright Earth Sciences New Zealand and is licensed under a Creative Commons Attribution 3.0 New Zealand License'
    assert q in page('geonet', lic)
    add('geonet', geocount(georaw()), {f'S{a}_{b}':f'New Zealand region, {a} to {b} degrees south' for a, b in BANDS}, NZ,
        'Earthquakes in the GeoNet catalogue for the New Zealand region, counted by latitude band and local date of origin.',
        'earthquakes', 'GeoNet / Earth Sciences New Zealand', 'https://wfs.geonet.org.nz/', 'CC BY 3.0 NZ', q, lic, 'count')


BF = 'https://www.imis.bfs.de/ogc/opendata/ows?'


def bfsget(layer, **params):
    url = BF+urlencode(dict(service='WFS', version='2.0.0', request='GetFeature', typeNames='opendata:'+layer, outputFormat='application/json', **params))
    b = fetch('bfs', url)
    if b.startswith(b'<'):
        raise ValueError(b[:600])
    j = json.loads(b)
    return pd.DataFrame([f['properties'] for f in j['features']])


def bfs_sites():
    sites = bfsget('odlinfo_sitelist').set_index('kenn')
    keys = sample(sites.index)
    names = {k:sites.at[k, 'name'] for k in keys}
    return names


def bfs():
    lic = 'https://www.imis.bfs.de/geoportal/resources/sitepolicy.html'
    q = 'Sämtliche im Geoportal verfügbaren Daten des BfS werden dementsprechend unter freien Datenlizenzen veröffentlicht.'
    assert q in page('bfs', lic)
    labels = bfs_sites()
    data = {}
    # The WFS layer selects a station through its view parameter.
    for k in labels:
        d = bfsget('odlinfo_timeseries_odl_24h', viewparams='kenn:'+k, count=400)
        if d.empty:
            continue
        assert d.kenn.eq(k).all() and d.unit.eq('µSv/h').all() and d.duration.eq('1d').all()
        start = pd.to_datetime(d.start_measure, utc=True)
        assert (start.dt.hour == 0).all() and (pd.to_datetime(d.end_measure, utc=True)-start == pd.Timedelta(days=1)).all()
        local = start.dt.tz_convert('Europe/Berlin').dt.strftime('%Y-%m-%d')
        assert local.eq(d.start_measure.str[:10]).all()
        data[k] = pd.Series(d.value.where(d.validated == 1).values, index=local)
    add('bfs', data, labels, 'Europe/Berlin',
        'Daily mean ambient gamma dose rates at monitoring stations in Germany, in microsieverts per hour.',
        'µSv/h', 'Bundesamt für Strahlenschutz (BfS)', BF+'service=WFS&request=GetCapabilities&version=2.0.0',
        'BfS OpenData (GeoNutzV or DL-DE BY 2.0, see portal policy)', q, lic, 'rate')


GFZ = {'Ap':1, 'Cp':1, 'C9':1, 'Kp':8, 'Hp30':48, 'Hp60':24, 'ap30':48, 'ap60':24}
GFURL = 'https://kp.gfz.de/app/json/?'


def gfquery(k, start='2026-07-01', end='2026-12-26', fresh=False):
    url = GFURL+f'start={start}T00:00:00Z&end={end}T23:59:59Z&index={k}'
    return json.loads(fetch('gfz', url, fresh=fresh))


def gfdaily(k, j):
    n = GFZ[k]
    assert j['meta']['license'] == 'CC BY 4.0'
    t = pd.to_datetime(j['datetime'], utc=True).tz_localize(None)
    assert t.is_unique and (t.floor(f'{1440//n}min') == t).all()
    s = pd.Series(j[k], index=t, dtype=float)
    s = s.where(s >= 0)
    groups = s.groupby(t.normalize())
    return groups.mean().where(groups.count() == n)


def gfz():
    lic = 'https://kp.gfz.de/en/about-kp'
    q = 'All index data and graphs on this website are subject to the Creative Commons Attribution 4.0 International (CC BY 4.0) license.'
    assert q in page('gfz', lic)
    add('gfz', {k:gfdaily(k, gfquery(k)) for k in GFZ}, {k:('Daily ' if n == 1 else 'Daily mean of ')+k+' geomagnetic index' for k, n in GFZ.items()},
        'Etc/UTC', 'Planetary geomagnetic activity indices from GFZ. Daily indices are used as published and subdaily indices are averaged over each UTC day.',
        'index units', 'GFZ Helmholtz Centre for Geosciences', 'https://kp.gfz.de/en/data', 'CC BY 4.0', q, lic, 'level')


NY = 'https://data.ny.gov/'
NYLIC = NY+'download/77gx-ii52/application/pdf'
NYURL = NY+'resource/sayj-mze2.json?'

MTALABEL = dict(zip(['AAR', 'BT', 'Bus', 'CBD Entries', 'CRZ Entries', 'LIRR', 'MNR', 'SIR', 'Subway'],
    ['Access-A-Ride', 'Bridges and Tunnels', 'Buses', 'Central Business District entries', 'Congestion Relief Zone entries', 'Long Island Rail Road', 'Metro-North Railroad', 'Staten Island Railway', 'Subway']))


def mtaraw(start='2026-07-01', end='2026-12-26', fresh=False):
    u = NYURL+urlencode({'$where':f"date between '{start}T00:00:00' and '{end}T00:00:00'", '$limit':5000, '$order':'date,mode'})
    d = pd.DataFrame(json.loads(fetch('mta', u, fresh=fresh)))
    return d.pivot(index='date', columns='mode', values='count').astype(float)


def mta():
    fetch('mta', NYLIC)
    d = mtaraw()
    assert d.index[-1].startswith('2026-12-26')
    add('mta', dict(d.items()), MTALABEL, 'America/New_York',
        'Daily estimates of ridership and vehicle traffic by mode and entry area in the New York metropolitan region.',
        'riders or vehicles', 'Metropolitan Transportation Authority', NY+'Transportation/MTA-Daily-Ridership-and-Traffic-Beginning-2020/sayj-mze2',
        'OPEN-NY Terms of Use', 'So long as you are not doing anything malicious with NYS data, you may use it as you wish, subject to no other requirements.', NYLIC, 'count')


SWID = 'ch.meteoschweiz.ogd-smn'
SW = 'https://data.geo.admin.ch/'+SWID+'/'
SMD = 'https://data.geo.admin.ch/api/stac/v1/collections/'+SWID


def smmeta(typ):
    b = fetch('swiss', SW+'ogd-smn_meta_'+typ+'.csv')
    return pd.read_csv(io.BytesIO(b), sep=';', encoding='latin1')
SLIC = 'https://opendatadocs.meteoswiss.ch/general/terms-of-use'


def sfile(key, period='recent'):
    k = key.lower()
    return SW+k+'/ogd-smn_'+k+'_t_'+period+'.csv'


def swiss():
    q = "The 'Open Data' of MeteoSwiss are published accordingly under the Creative Commons Licence CC BY 4.0."
    assert q in page('swiss', SLIC).replace('4.0 .', '4.0.')
    stations = smmeta('stations').set_index('station_abbr')
    keys = sample(stations.index)
    data = {}
    for k in keys:
        d = pd.read_csv(io.BytesIO(fetch('swiss', sfile(k))), sep=';', na_values=['-'], usecols=lambda c:c in ('station_abbr', 'reference_timestamp', 'tre200s0'))
        if 'tre200s0' not in d:
            continue
        assert d.station_abbr.eq(k).all()
        t = pd.to_datetime(d.reference_timestamp, format='%d.%m.%Y %H:%M', utc=True)
        data[k] = pd.Series(d.tre200s0.values, index=t)
    add('swiss', data, stations.loc[keys, 'station_name'].to_dict(), 'Europe/Zurich',
        'Air temperature in degrees Celsius at automatic SwissMetNet weather stations in Switzerland. Each reading is the current value at the observation time.',
        '°C', 'Federal Office of Meteorology and Climatology MeteoSwiss', SMD, 'CC BY 4.0', q, SLIC, 'level', freq='10T')


NYC = 'https://data.cityofnewyork.us/resource/erm2-nwe9.json?'
NCLIC = 'https://www.nyc.gov/opendata/get-started/FAQs'


def ncget(params, fresh=False):
    return json.loads(fetch('nyc', NYC+urlencode(params), fresh=fresh))

BORO = ['Manhattan', 'Bronx', 'Brooklyn', 'Queens', 'Staten Island']
NCD = sample([i*100+j for i, n in enumerate([12, 12, 18, 14, 3], 1) for j in range(1, n+1)])


def ncboard(k):
    return f'{k%100:02d} {BORO[k//100-1].upper()}'


def ncdaily(start='2026-07-01', end='2026-12-27', fresh=False):
    codes = ','.join("'"+ncboard(k)+"'" for k in NCD)
    j = ncget({'$select':'date_trunc_ymd(created_date) as day,community_board,count(*) as n',
        '$where':f"created_date >= '{start}T00:00:00' AND created_date < '{end}T00:00:00' AND community_board in ({codes})",
        '$group':'date_trunc_ymd(created_date),community_board', '$limit':5000}, fresh)
    d = pd.DataFrame(j).pivot(index='day', columns='community_board', values='n')
    assert len(j) < 5000
    return d.astype(float)


def nyc():
    q = 'There are no restrictions on the use of Open Data.'
    assert q in page('nyc', NCLIC)
    d = ncmonths()
    assert d.index[-1].startswith('2026-12-26')
    add('nyc', {str(k):d[ncboard(k)] for k in NCD if ncboard(k) in d}, {str(k):f'{BORO[k//100-1]} Community District {k%100}' for k in NCD},
        'America/New_York', 'New York City service requests directed to agencies, counted by community board and local creation date.',
        'service requests', 'City of New York / NYC311', 'https://data.cityofnewyork.us/d/erm2-nwe9', 'NYC Open Data', q, NCLIC, 'count')


def ncmonths():
    # Reuse July's full response. Smaller batches avoid long-running queries.
    starts = ['2026-07-01']+list(pd.date_range('2026-08-01', '2026-12-26', freq='10D').strftime('%Y-%m-%d'))+['2026-12-27']
    return pd.concat([ncdaily(a, b) for a, b in zip(starts, starts[1:])])


EL = 'https://opendata.elia.be/api/explore/v2.1/catalog/datasets/'
ELIC = 'https://opendata.elia.be/pages/licence/'
ELMAP = {'Antwerp':'Antwerpen', 'Brussels':'Brussel', 'East-Flanders':'OostVlaanderen', 'Flemish-Brabant':'VlaamsBrabant', 'Hainaut':'Hainaut', 'Liège':'Liege', 'Limburg':'Limburg', 'Luxembourg':'Luxembourg', 'Namur':'Namur', 'Walloon-Brabant':'BrabantWallon', 'West-Flanders':'WestVlaanderen'}


def elraw(i, start='2026-10-01', end='2026-12-27', fresh=False):
    old = i == 'ods032'
    field = 'measured' if old else 'measured_upscaled'
    cond = f"datetime >= date'{start}T00:00:00Z' AND datetime < date'{end}T00:00:00Z'"
    # The schema change introduced overlapping Total, DSO and TSO categories.
    if not old:
        cond+=" AND gridconnectiontype='Total'"
    url = EL+i+'/exports/csv?'+urlencode({'select':'datetime,region,'+field, 'where':cond, 'timezone':'UTC'})
    d = pd.read_csv(io.BytesIO(fetch('elia', url, fresh=fresh)), sep=';')
    d.datetime = pd.to_datetime(d.datetime, utc=True)
    df = d.pivot(index='datetime', columns='region', values=field)
    if old:
        df=df.rename(columns=ELMAP)
    return df[list(ELMAP.values())]


def elia():
    q = 'The data provided for are governed by Creative Commons Attribution 4.0 International Public License ("Public License" or “CC BY 4.0”).'
    assert 'Creative Commons Attribution 4.0 International Public License' in fetch('elia', ELIC).decode()
    d = pd.concat([elraw(i) for i in ['ods032', 'ods209']]).sort_index()
    assert d.index.equals(grid('15T'))
    labels = {v:k.replace('-', ' ') for k, v in ELMAP.items()}
    labels.update(Brussel='Brussels', Liege='Liege')
    add('elia', dict(d.items()), labels, 'Europe/Brussels',
        'Measured and upscaled photovoltaic generation on the Belgian grid by province and in Brussels. Power is reported in megawatts.',
        'MW', 'Elia Transmission Belgium', 'https://opendata.elia.be/explore/dataset/ods209/', 'Elia Open Data Licence (CC BY 4.0)', q, ELIC, 'level', freq='15T', historical_url='https://opendata.elia.be/explore/dataset/ods032/')


SH = 'https://opendata-download-hydroobs.smhi.se/api/version/latest/'
SHLIC = 'https://www.smhi.se/data/om-smhis-data/villkor-for-anvandning'


def shlist():
    return json.loads(fetch('smhi', SH+'parameter/2.json'))


def shurl(i):
    return SH.replace('latest', '1.0')+f'parameter/2/station/{i}/period/corrected-archive/data.csv'


def shseries(i):
    b = fetch("smhi", shurl(i))
    header = 'Datum Tid (UTC);'.encode()
    assert header in b[:2000] and b"starttidpunkten" in b[:2200]
    pos = b.index(b'\n', b.index(header))+1
    # Full archive is ordered. Keep only lines in the requested window.
    first = b.find(b'\n2026-10-', pos)
    last = b.find(b'\n2026-12-27 ', pos)
    if first>=0:
        pos=first+1
    d = pd.read_csv(
        io.BytesIO(b[pos:last if last >= pos else None]), sep=';', header=None,
        names=['stamp', 'flow', 'quality'], usecols=[0, 1, 2], index_col=False
    )
    t = pd.to_datetime(d.stamp, utc=True)
    valid = d.quality.isin(['G', 'Y', 'O'])
    values = pd.to_numeric(d.flow.where(valid), errors='coerce')
    return pd.Series(values.values, index=t).loc['2026-10-01':'2026-12-26']


def smhi():
    q = 'Licensvillkoren innebär att du har tillstånd att kopiera och distribuera våra öppna data samt skapa bearbetningar.'
    assert q in page('smhi', SHLIC)
    # Sample from the complete station catalogue, including retired stations.
    j = shlist()
    table = {int(r['key']):r for r in j['station']}
    chosen = sample(table)
    labels = {str(i):table[i]['name'].title() for i in chosen}
    data = {}
    for i in chosen:
        if table[i]['to']<pd.Timestamp('2026-10-01',tz='UTC').timestamp()*1000:
            continue
        data[str(i)] = shseries(i)
    add('smhi', data, labels, 'Europe/Stockholm',
        'Water discharge in cubic metres per second at Swedish hydrological monitoring stations. Timestamps mark the start of each interval.',
        j['unit'], 'Swedish Meteorological and Hydrological Institute (SMHI)', SH+'parameter/2.json', 'CC BY 4.0', q, SHLIC, 'flow', freq='15T')


def verify():
    """Reopen the saved file. Check axes, values, repeats and all thresholds."""
    found = {}
    windows = 0
    with np.load('set4.npz', allow_pickle=False) as z:
        assert z['meta'].ndim == 0
        meta = json.loads(z['meta'].item())
        assert len(meta) == 9 and len({d['agency'] for d in meta.values()}) == 9
        assert set(z.files) == {'meta'}|{s+'|'+k for s, d in meta.items() for k in d['series']}
        for src, d in meta.items():
            assert re.fullmatch('[a-z]+', src)
            assert 6 <= len(d['series']) <= 24 and set(d['labels']) == set(d['series'])
            assert all(d.get(k) for k in ['desc', 'unit', 'kind', 'agency', 'url', 'licence', 'licence_quote', 'licence_url'])
            assert not re.search(r'[0-9]', d['desc'])
            assert d['kind'] in ['count', 'flow', 'level', 'rate', 'price', 'share']
            zone = ZoneInfo(d['tz'])
            axis = grid(d['freq'])
            daily = d['freq'] == 'D'
            step = 1 if daily else int(pd.Timedelta(days=1)/(axis[1]-axis[0]))
            assert (d['first'], d['m'], d['H'], d['weeks']) == ((123 if daily else 31*step), 7 if daily else step, 7*step, 8)
            assert len(axis) == d['first']+8*d['H']
            assert axis[d['first']].strftime('%F %T') == '2026-11-01 00:00:00'
            if not daily:
                local = axis.tz_convert(zone)
                assert local.tz_convert('UTC').equals(axis)
                wall = local.tz_localize(None)
                assert (wall.normalize() == pd.Timestamp('2026-10-25')).sum() == 25*step//24
                assert wall.duplicated().sum() == step//24
            for k in d['series']:
                key = src+'|'+k
                x = z[key]
                assert key.count('|') == 1 and d['labels'][k]
                assert x.dtype == np.float64 and x.shape == (len(axis),) and not np.isinf(x).any()
                start, H = d['first'], d['H']
                assert np.isnan(x[:start]).sum()*10 <= start
                ok = sum(np.isnan(x[i:i+H]).sum()*10 <= H for i in range(start, len(x), H))
                assert ok >= 6 and np.nanmin(x) != np.nanmax(x)
                assert np.array_equal(x, clean(x, d['m'], d['kind'] == 'count'), equal_nan=True)
                if d['kind'] == 'count':
                    vals = x[np.isfinite(x)]
                    assert (vals >= 0).all() and (vals == np.floor(vals)).all()
                # Cumulative counts of mismatches in every pair of adjacent weeks.
                diff = (x[H:] != x[:-H]) & ~(np.isnan(x[H:])&np.isnan(x[:-H]))
                cum = np.r_[0, diff.cumsum()]
                assert (cum[H:] > cum[:-H]).all(), key
                assert not any(np.array_equal(x, y, equal_nan=True) for y in found.values()), key
                found[key] = x
                windows += ok
    print('Verified', len(meta), 'sources,', len(found), 'series,', windows, 'usable windows')
    return found


def validate_days(found, fresh):
    """One local spring clock change, one UTC day across an autumn change, one daily aggregate."""
    day = '2026-09-27'
    assert pd.Timestamp('2026-09-28', tz=NZ)-pd.Timestamp(day, tz=NZ) == pd.Timedelta(hours=23)
    k = 'S39_40'
    one = geocount(georaw(day, '2026-09-28', fresh))[k]
    assert one[day] == found['geonet|'+k][grid('D').get_loc(day)]
    print('GeoNet', k, day, 'local day OK')
    day = '2026-10-25'
    k = 'Antwerpen'
    one = pd.concat([elraw(i, day, '2026-10-26', fresh) for i in ['ods032', 'ods209']]).sort_index()
    mask = grid('15T').strftime('%Y-%m-%d') == day
    assert one.index.equals(grid('15T')[mask]) and len(one) == 96
    assert np.array_equal(one[k].values, found['elia|'+k][mask], equal_nan=True)
    print('Elia', k, day, '96 intervals OK')
    day = '2026-11-18'
    k = 'ap30'
    one = gfquery(k, day, day, fresh)
    full = gfquery(k)
    assert len(one[k]) == 48
    assert list(zip(one['datetime'], one[k])) == [(t, v) for t, v in zip(full['datetime'], full[k]) if t.startswith(day)]
    assert gfdaily(k, one).iloc[0] == found['gfz|'+k][grid('D').get_loc(day)]
    print('GFZ', k, day, '48 intervals and daily mean OK')


if __name__ == '__main__':
    if not __debug__ or sys.argv[1:] not in ([], ['--recheck']):
        raise SystemExit('Use python get.py [--recheck] with assertions enabled')
    for build in (npm, geonet, bfs, gfz, mta, swiss, nyc, elia, smhi):
        build()
    validate_days(verify(), '--recheck' in sys.argv)
