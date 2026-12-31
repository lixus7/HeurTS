#!/usr/bin/env python3
"""Build Set 5 from official endpoints or the local response archives.
Run in the delivery directory. Use --check to validate only, --live to
repeat the three one-day comparisons without reading cached responses.
"""
import io, json, time, zipfile, os, re, sys, requests
import numpy as np, pandas as pd
from pathlib import Path
os.environ['TMPDIR'] = os.getcwd()
s = requests.Session()
s.headers.update({'User-Agent': 'ts-research-client/1.0', 'Accept-Encoding': 'gzip'})
used = {}
ORDER = ['geo','fmi','vmm','nea','lt','eccc','mf','rmi','xema']


def fetch(url, source=None, **kw):
    time.sleep(0.32 if source == 'lt' else 0.5)
    with s.request('POST' if 'json' in kw else 'GET', url, timeout=(12, 210), stream=True, **kw) as r:
        print(r.status_code, r.url[:90], flush=True)
        if r.status_code in (400, 500):
            print(r.text[:900])
        r.raise_for_status()
        buf = bytearray()
        for b in r.iter_content(65536):
            used[source] = used.get(source, 0) + len(b)
            if used[source] > 285000000:
                raise ValueError('source size limit')
            buf.extend(b)
        print(len(buf), flush=True)
        return bytes(buf)


def raw(name, file, url, **kw):
    z = Path('raw_' + name + '.zip')
    check_file = (name in ('geo', 'fmi') and file.startswith('2026-10-25')) or file == 'audit.json'
    if check_file and '--live' in sys.argv and z.exists():
        with zipfile.ZipFile(z) as f:
            if file in f.namelist():
                return fetch(url, source=name, **kw)
    if z.exists():
        with zipfile.ZipFile(z) as f:
            if file in f.namelist():
                return f.read(file)
    data = fetch(url, source=name, **kw)
    with zipfile.ZipFile(z, 'a', 8) as f:
        f.writestr(file, data)
    return data


def choose(seq):
    a = sorted(set(seq))
    return [a[i] for i in np.linspace(0, len(a) - 1, min(24, len(a))).round().astype(int)]


geo = 'https://dataset.api.hub.geosphere.at/v1/station/historical/klima-v2-10min'


def geometa():
    return json.loads(raw('geo', 'meta.json', geo + '/metadata'))


def geolist():
    a = {x['id']: x['name'] for x in geometa()['stations'] if x['is_active']}
    return {str(i): a[i] for i in choose(a)}


def geodata(ids, start='2026-10-01', end='2026-12-27'):
    return json.loads(raw('geo', f'{start}_{ids[0]}.json', geo, params=dict(parameters='tl', station_ids=','.join(ids), start=start + 'T00:00', end=end + 'T00:00')))


def frame(d):
    return pd.DataFrame({str(f['properties']['station']): f['properties']['parameters']['tl']['data'] for f in d['features']}, index=pd.to_datetime(d['timestamps'], utc=True))


def grid(freq):
    step = {'H': '1h', 'D': '1D'}.get(freq, freq.replace('T', 'min'))
    return pd.date_range('2026-07-01' if freq == 'D' else '2026-10-01', '2026-12-27', freq=step, tz=None if freq == 'D' else 'UTC', inclusive='left' if freq == 'D' else 'both')


def clean(a, day, count=False):
    a = np.array(a, dtype=float, copy=True)
    a[~np.isfinite(a)] = np.nan
    if day > 1 and (not count):
        k = np.r_[0, np.flatnonzero(a[1:] != a[:-1]) + 1, len(a)]
        for i, j in zip(k[:-1], k[1:]):
            if j - i >= day and a[i] != 0:
                a[i:j] = np.nan
    return a


def validweeks(a, first, H):
    return np.isfinite(a[first:first + 8 * H].reshape(8, H)).mean(1) >= 0.9


def read():
    if not Path('set5.npz').exists():
        return ({}, {})
    with np.load('set5.npz') as z:
        return (json.loads(z['meta'].item()), {k: z[k] for k in z if k != 'meta'})


def pack(name, df, labels, freq, tz, desc, unit, agency, url, licence, licence_quote, licence_url, kind='level', **extra):
    M, A = read()
    idx = grid(freq)
    day = 1 if freq == 'D' else int(pd.Timedelta(days=1) / idx.freq)
    first = idx.get_loc(pd.Timestamp('2026-11-01', tz=idx.tz))
    H = 7 * day
    series = []
    data = {}
    for key in labels:
        if key not in df:
            continue
        a = clean(df[key].reindex(idx), day, kind == 'count')
        if np.isfinite(a[:first]).mean() < 0.9 or validweeks(a, first, H).sum() < 6 or np.unique(a[np.isfinite(a)]).size < 2:
            continue
        if any((np.array_equal(a, b, equal_nan=True) for b in data.values())):
            continue
        series.append(key)
        data[name + '|' + key] = a
    print(name, len(series), series, flush=True)
    if len(series) < 6:
        raise ValueError(f'{name}: insufficient passing series')
    if 'tz_series' in extra:
        zones = extra['tz_series'] = {k: extra['tz_series'][k] for k in series}
        tz = max(zones.values(), key=list(zones.values()).count)
    M[name] = dict(m=7 if freq == 'D' else day, freq=freq, H=H, first=int(first), weeks=8, series=series, tz=tz, desc=desc, labels={k: labels[k] for k in series}, unit=unit, agency=agency, url=url, licence=licence, licence_quote=licence_quote, licence_url=licence_url, kind=kind, **extra)
    A = {k: v for k, v in A.items() if not k.startswith(name + '|')}
    M = {k:M[k] for k in ORDER if k in M}
    np.savez_compressed('partial.npz', meta=np.array(json.dumps(M)), **A, **data)
    os.replace('partial.npz', 'set5.npz')


def austria():
    labels = geolist()
    ids = list(labels)
    df = pd.concat([frame(geodata(ids[i:i + 6])) for i in range(0, 24, 6)], axis=1)
    url = 'https://data.hub.geosphere.at/dataset/klima-v2-10min'
    pack(
        'geo', df, labels, '10T', 'Europe/Vienna',
        'Air temperature in degrees Celsius measured at Austrian weather stations.',
        '°C',
        'GeoSphere Austria',
        url,
        'CC BY 4.0',
        'Creative Commons Namensnennung 4.0 International',
        url
    )


fmi = 'https://opendata.fmi.fi/wfs'


def fmilist():
    b = raw('fmi', 'stations.xml', fmi, params=dict(service='WFS', version='2.0.0', request='GetFeature', storedquery_id='fmi::ef::stations', stationgroup='weather'))
    a = {re.search('fmisid">(.*?)<', x)[1]: re.search('<ef:name>(.*?)<', x)[1] for x in b.decode().split('<wfs:member>') if 'Automaattinen sääasema' in x and 'indeterminatePosition="now"' in x}
    return {i: a[i] for i in choose(a)}


def fmiget(ids, start, end):
    return raw('fmi', start + '.xml', fmi, params=dict(service='WFS', version='2.0.0', request='GetFeature', storedquery_id='fmi::observations::weather::hourly::multipointcoverage', fmisid=ids, parameters='WS_PT1H_AVG', starttime=start + 'T00:00:00Z', endtime=end + 'T00:00:00Z'))


def fmiall():
    ids = list(fmilist())
    dates = list(pd.date_range('2026-10-01', '2026-12-27', freq='7D').strftime('%Y-%m-%d')) + ['2026-12-27']
    return [fmiget(ids, a, b) for a, b in zip(dates, dates[1:])]


def fmiframe(b):
    t = b.decode()
    pts = {tuple(pos.split()): k for k, pos in re.findall('<gml:Point gml:id="point-(\\d+)"[^>]*>\\s*<gml:name>.*?</gml:name>\\s*<gml:pos>(.*?)<', t)}
    p = t.split('<gmlcov:positions>')[1].split('<')[0].split()
    v = t.split('<gml:doubleOrNilReasonTupleList>')[1].split('<')[0].split()
    assert len(v) * 3 == len(p)
    return pd.DataFrame(dict(id=[pts[x] for x in zip(p[::3], p[1::3])], t=pd.to_datetime(np.array(p[2::3], int), unit='s', utc=True), v=np.array(v, float))).pivot(index='t', columns='id', values='v')


def finland():
    df = pd.concat([fmiframe(b) for b in fmiall()])
    assert not df.reset_index().drop_duplicates().t.duplicated().any()
    df = df[~df.index.duplicated()]
    pack(
        'fmi', df, fmilist(), 'H', 'Europe/Helsinki',
        'Hourly mean wind speed in metres per second at automatic weather stations in Finland.',
        'm/s',
        'Finnish Meteorological Institute',
        fmi,
        'CC BY 4.0',
        "The Creative Commons Attribution 4.0 International license (CC BY 4.0) shall be used by the Finnish Meteorological Institute's open data service.",
        'https://en.ilmatieteenlaitos.fi/open-data-licence',
        'rate'
    )


vmm = 'https://download.waterinfo.be/tsmdownload/KiWIS/KiWIS'


def kiwi(file, request, **kw):
    return json.loads(raw('vmm', file + '.json', vmm, params=dict(service='kisters', type='queryServices', request=request, format='json', datasource=1, **kw)))


def river():
    a = kiwi('river', 'getTimeseriesList', parametertype_name='H', ts_name='Pv.15', returnfields='station_no,station_name,ts_id,ts_name,ts_unitname,ts_path')
    d = pd.DataFrame(a[1:], columns=a[0])
    d = d[d.ts_path.str.fullmatch('AOW_LIMNIGRAFEN/[^/]+/H/15m.Cmd.Pv.RelAbs') & (d.ts_unitname == 'meter')].set_index('station_no')
    return d.loc[choose(d.index)]


def water(ids):
    return kiwi(ids[0], 'getTimeseriesValues', ts_id=','.join(ids), **{'from': '2026-10-01T00:00:00Z', 'to': '2026-12-27T00:00:00Z'})


def rivers():
    ids = river().ts_id.tolist()
    return [a for i in range(0, len(ids), 3) for a in water(ids[i:i + 3])]


def belgium():
    d = river()
    names = dict(zip(d.ts_id, d.index))
    out = {}
    for a in rivers():
        if not a['data']:
            continue
        t, v = zip(*a['data'])
        idx = pd.to_datetime(t, utc=True)
        assert all((x.utcoffset() == pd.Timestamp(y).utcoffset() for x, y in zip(idx.tz_convert('Europe/Brussels'), t)))
        out[names[a['ts_id']]] = pd.Series(v, index=idx)
    pack(
        'vmm', pd.DataFrame(out), d.station_name.to_dict(), '15T', 'Europe/Brussels',
        'Water levels in metres at stream gauges in Flanders, Belgium.',
        'm',
        'Vlaamse Milieumaatschappij',
        'https://waterinfo.vlaanderen.be/',
        'Modellicentie voor gratis hergebruik',
        'Alle datasets van de Vlaamse Milieumaatschappij worden ter beschikking gesteld onder de modellicentie voor gratis hergebruik.',
        'https://vmm.vlaanderen.be/disclaimer'
    )


def verify():
    M, A = read()
    assert set(M)==set(ORDER)
    assert set(A) == {n + '|' + k for n, d in M.items() for k in d['series']}
    for n, d in M.items():
        from zoneinfo import ZoneInfo
        ZoneInfo(d['tz'])
        if 'tz_series' in d:
            assert set(d['tz_series'])==set(d['series'])
            for zone in d['tz_series'].values():
                ZoneInfo(zone)
        assert d['weeks']==8 and d['H']==(7 if d['freq']=='D' else d['m']*7)
        idx = grid(d['freq'])
        f, h = (d['first'], d['H'])
        assert idx[f].strftime('%F %T') == '2026-11-01 00:00:00'
        assert 6 <= len(d['series']) <= 24 and set(d['labels']) == set(d['series'])
        total = 0
        rates = []
        for k in d['series']:
            assert '|' not in k
            a = A[n + '|' + k]
            assert a.dtype == np.float64 and a.shape == (len(idx),) and (len(a) >= f + h * 8)
            assert np.isfinite(a[:f]).mean() >= 0.9 and np.nanmin(a) < np.nanmax(a)
            assert np.array_equal(a, clean(a, h // 7, d['kind'] == 'count'), equal_nan=True)
            w = validweeks(a, f, h).sum()
            assert w >= 6
            total += w
            rates.append(np.isnan(a).mean())
            # Compare all adjacent seven-day windows, including across the history boundary.
            equal = (a[h:] == a[:-h]) | np.isnan(a[h:]) & np.isnan(a[:-h])
            cuts = np.r_[-1, np.flatnonzero(~equal), len(equal)]
            for i, j in zip(cuts[:-1], cuts[1:]):
                if j - i > h and np.isfinite(a[i + 1:j]).any():
                    raise ValueError((n, k, i + 1))
        print(n, len(rates), total, format(np.mean(rates), '.4%'))
    for i, (k, a) in enumerate(A.items()):
        for l, b in list(A.items())[:i]:
            assert not np.array_equal(a, b, equal_nan=True), (k, l)


def audit():
    M, A = read()
    start, end = ('2026-10-25', '2026-10-26')
    for name in ['geo', 'fmi', 'vmm']:
        k = M[name]['series'][0]
        if name == 'geo':
            d = frame(geodata([k], start, end))[k]
        elif name == 'fmi':
            d = fmiframe(fmiget([k], start, end))[k]
        else:
            a = kiwi('audit', 'getTimeseriesValues', ts_id=river().loc[k, 'ts_id'], **{'from': start + 'T00:00:00Z', 'to': end + 'T00:00:00Z'})[0]
            t, v = zip(*a['data'])
            d = pd.Series(v, index=pd.to_datetime(t, utc=True))
        idx = grid(M[name]['freq'])
        day = idx[idx.strftime('%F') == start]
        x = A[name + '|' + k][idx.get_indexer(day)]
        assert np.array_equal(x, d.reindex(day).to_numpy(float), equal_nan=True)
        print('matched', name, k, len(x))


sg = 'https://api.data.gov.sg/v1/environment/air-temperature'


def neaday(day):
    return json.loads(raw('nea', day + '.json', sg, params={'date': day}))


def singapore():
    a = {x['id']: x['name'] for x in neaday('2026-09-30')['metadata']['stations']}
    labels = {i: a[i] for i in choose(a)}
    frames = []
    for dt in pd.date_range('2026-10-01', '2026-12-27'):
        data = neaday(str(dt.date()))
        rows = {x['timestamp']: {y['station_id']: y['value'] for y in x['readings'] if y['station_id'] in labels} for x in data['items']}
        assert len(rows) == len(data['items'])
        d = pd.DataFrame.from_dict(rows, orient='index')
        d.index = pd.to_datetime(d.index, utc=True)
        frames.append(d)
    df = pd.concat(frames).sort_index()
    assert df.index.is_unique
    pack(
        'nea', df.resample('15min').mean(), labels, '15T', 'Asia/Singapore',
        'Air temperature in degrees Celsius at Singapore weather stations, averaged over each quarter hour.',
        '°C',
        'National Environment Agency',
        'https://data.gov.sg/datasets/d_66b77726bbae1b33f218db60ff5861f0/view',
        'Singapore Open Data Licence',
        'The Agency grants you a worldwide, perpetual, royalty-free, non-exclusive licence to Use the datasets, subject to the terms of this Licence.',
        'https://data.gov.sg/open-data-licence'
    )


lt = 'https://api.meteo.lt/v1/stations'


def ltlabels():
    a = {x['code']: x['name'] for x in json.loads(raw('lt', 'stations.json', lt))}
    return {k: a[k] for k in choose(a)}


def lithuania():
    labels = ltlabels()
    out = {}
    with zipfile.ZipFile('raw_lt.zip', 'a', 8) as z:
        for k in labels:
            rows = {}
            for day in pd.date_range('2026-10-01', '2026-12-27').strftime('%Y-%m-%d'):
                path = k + '/' + day + '.json'
                if path not in z.NameToInfo:
                    try:
                        b = fetch(lt + '/' + k + '/observations/' + day, source='lt', headers={'Accept-Encoding': 'gzip'})
                    except requests.HTTPError as e:
                        if e.response.status_code == 404:
                            continue
                        raise
                    z.writestr(path, b)
                d = json.loads(z.read(path))
                assert d['station']['code'] == k
                for obs in d['observations']:
                    rows[obs['observationTimeUtc']] = obs['airTemperature']
            out[k] = pd.Series(rows)
    df = pd.DataFrame(out)
    df.index = pd.to_datetime(df.index, utc=True)
    pack(
        'lt', df, labels, 'H', 'Europe/Vilnius',
        'Hourly air temperature in degrees Celsius at Lithuanian meteorological stations.',
        '°C',
        'Lithuanian Hydrometeorological Service',
        lt,
        'CC BY-SA 4.0',
        'duomenys, jeigu nenustatyta kitaip, teikiami pagal Creative Commons Attribution-ShareAlike 4.0 (CC BY-SA 4.0) tarptautinę duomenų naudojimo licenciją, būtina susipažinti su licencijos sąlygomis;',
        'https://api.meteo.lt/'
    )


ca = 'https://api.weather.gc.ca/collections/'


def ca_data(file, coll='climate-stations', **kw):
    return json.loads(raw('eccc', file + '.json', ca + coll + '/items', params={'f': 'json', **kw}))


def cacat():
    d = ca_data('stations', limit=10000, HAS_HOURLY_DATA='Y')
    assert d['numberMatched'] == d['numberReturned']
    return pd.DataFrame([x['properties'] for x in d['features']])


def calist():
    a = cacat()
    d = a[(a.HLY_LAST_DATE >= '2026-10-01') & a.ENG_STN_OPERATOR_NAME.str.startswith('Environment and Climate Change Canada', na=False)].set_index('CLIMATE_IDENTIFIER')
    return d.loc[choose(d.index)]


def cahour(k):
    return ca_data('utc' + k, 'climate-hourly', CLIMATE_IDENTIFIER=k, datetime='2026-09-30T00:00:00Z/2026-12-27T00:00:00Z', limit=2500)


def canada():
    d = calist()
    zones = dict(BC='Vancouver', NT='Edmonton', NU='Cambridge_Bay', AB='Edmonton', SK='Regina', MB='Winnipeg', ON='Toronto', QC='Toronto', NB='Moncton', NS='Halifax', NL='St_Johns')
    exceptions = {'2402353': 'Iqaluit', '6037800': 'Winnipeg', '8502799': 'Goose_Bay'}
    tzs = {k: 'America/' + exceptions.get(k, zones[r.PROV_STATE_TERR_CODE]) for k, r in d.iterrows()}
    out = {}
    for k in d.index:
        a = cahour(k)
        assert a['numberMatched'] == a['numberReturned']
        f = pd.DataFrame([x['properties'] for x in a['features']])
        if f.empty:
            continue
        assert (f.CLIMATE_IDENTIFIER == k).all()
        f.index = pd.to_datetime(f.UTC_DATE, utc=True)
        out[k] = f.TEMP[~f.index.duplicated(keep=False)]
    pack(
        'eccc', pd.DataFrame(out), d.STATION_NAME.to_dict(), 'H', 'America/Toronto',
        'Hourly air temperature in degrees Celsius at Canadian climate stations.',
        '°C',
        'Environment and Climate Change Canada',
        ca + 'climate-hourly',
        'Open Government Licence – Canada',
        'Copy, modify, publish, translate, adapt, distribute or otherwise use the Information in any medium, mode or format for any lawful purpose.',
        'https://open.canada.ca/en/open-government-licence-canada',
        tz_series=tzs
    )


mf = 'https://www.data.gouv.fr/api/1/datasets/'


def mfmeta():
    return json.loads(raw('mf', 'catalog.json', mf + 'donnees-climatologiques-de-base-quotidiennes/'))


def mfinfo():
    return json.loads(raw('mf', 'stations.json', mf + 'informations-sur-les-stations-metadonnees/'))['resources']


def mflabels():
    c = pd.read_csv(io.BytesIO(raw('mf', 'roster.csv', mfinfo()[0]['url'])), sep=';', dtype=str, encoding='latin1')
    labels = {k: v for k, v in zip(c.Id_station, c.Nom_usuel) if '01' <= k[:2] <= '95'}
    return {k: labels[k] for k in choose(labels)}


def mfday(dep):
    u = next((x['url'] for x in mfmeta()['resources'] if x['title'] == f'QUOT_departement_{dep}_periode_2025-2026_RR-T-Vent'))
    b = raw('mf', dep + '.csv.gz', u)
    return pd.read_csv(io.BytesIO(b), sep=';', compression='gzip', dtype=str, encoding='latin1')


def france():
    labels = mflabels()
    out = {}
    for k in labels:
        d = mfday(k[:2])
        f = d[d.NUM_POSTE == k]
        out[k] = pd.Series(pd.to_numeric(f.TX, errors='coerce').to_numpy(), index=pd.to_datetime(f.AAAAMMJJ, format='%Y%m%d'))
    pack(
        'mf', pd.DataFrame(out), labels, 'D', 'Europe/Paris',
        'Daily maximum air temperature under shelter in degrees Celsius at stations in metropolitan France.',
        '°C',
        'Météo-France',
        mfmeta()['page'],
        'Licence Ouverte 2.0',
        'Le « Concédant » concède au « Réutilisateur » un droit non exclusif et gratuit de libre « Réutilisation » de l’« Information » objet de la présente licence, à des fins commerciales ou non, dans le monde entier et pour une durée illimitée, dans les conditions exprimées ci-dessous.',
        'https://www.etalab.gouv.fr/wp-content/uploads/2017/04/ETALAB-Licence-Ouverte-v2.0.pdf'
    )


rmi = 'https://opendata.meteo.be/'


def rmiwfs(file, typ, **params):
    return pd.read_csv(io.BytesIO(raw('rmi', file + '.csv', rmi + 'service/ows', params=dict(service='wfs', version='2.0.0', request='getFeature', typenames='aws:' + typ, outputformat='csv', **params))), dtype=str)


def rmilabels():
    d = rmiwfs('stations', 'aws_station').set_index('code')
    return d.loc[choose(d.index)].name.to_dict()


def rmiday(start, end):
    return rmiwfs(start, 'aws_10min', propertyName='code,timestamp,pressure', CQL_FILTER=f'timestamp BETWEEN {start}T00:00:00Z AND {end}T00:00:00Z')


def rmiweather():
    labels = rmilabels()
    dates = list(pd.date_range('2026-10-01', '2026-12-27', freq='4D').strftime('%Y-%m-%d')) + ['2026-12-27']
    blocks = []
    for a, b in zip(dates, dates[1:]):
        df = rmiday(a, b)
        assert len(df) < 10000 and 'pressure' in df
        blocks.append(df[['timestamp', 'code', 'pressure']])
    f = pd.concat(blocks).drop_duplicates()
    f['timestamp'] = pd.to_datetime(f.timestamp, utc=True)
    df = f.pivot(index='timestamp', columns='code', values='pressure')
    pack(
        'rmi', df, labels, '10T', 'Europe/Brussels',
        'Atmospheric pressure at station level in hectopascals, averaged over the last minute at Belgian automatic weather stations.',
        'hPa',
        'Royal Meteorological Institute of Belgium',
        rmi + 'documentation/?dataset=aws&lang=en',
        'RMI Open Data Terms and Conditions',
        'All content published on the open data platform of the Royal Meteorological Institute of Belgium (RMI), are protected by law, remain the intellectual property of the RMI and may be re-used, distributed or presented publicly, midst the user explicitly refers to the RMI as the official source of the raw data.',
        rmi + 'termsandconditions'
    )


cat = 'https://analisi.transparenciacatalunya.cat/'


def xema(file, dataset, **kwargs):
    url = cat + ('resource/' + dataset + '.json' if kwargs else 'api/views/' + dataset + '.json')
    return json.loads(raw('xema', file + '.json', url, params={'$' + k: v for k, v in kwargs.items()}))


def xlabels():
    a = {x['codi_estacio']: x['nom_estacio'] for x in xema('stations', 'yqwd-vj5e', limit=5000) if x['nom_xarxa'] == 'XEMA' and x['nom_estat_ema'] == 'Operativa'}
    return {k: a[k] for k in choose(a)}


def xdaily():
    ids = ','.join(("'" + k + "'" for k in xlabels()))
    return xema('humidity', '7bvh-jvq2', where=f"codi_estacio in ({ids}) and codi_variable='1100' and data_lectura >= '2026-07-01T00:00:00' and data_lectura < '2026-12-27T00:00:00'", limit=5000)


def catalonia():
    labels = xlabels()
    f = pd.DataFrame(xdaily())
    assert len(f) < 5000 and (f.unitat == '%').all()
    f['day'] = pd.to_datetime(f.data_lectura)
    df = f.pivot(index='day', columns='codi_estacio', values='valor')
    pack(
        'xema', df, labels, 'D', 'Europe/Madrid',
        'Daily mean relative humidity in percent at automatic weather stations in Catalonia.',
        '%',
        'Servei Meteorològic de Catalunya',
        cat + 'd/7bvh-jvq2',
        'Llicència oberta d’ús d’informació - Catalunya',
        'La distribució i la comunicació pública de la informació.',
        'https://web.gencat.cat/ca/generalitat/dades-indicadors/dades-obertes/llicencies',
        'share'
    )


if __name__ == '__main__':
    if '--check' not in sys.argv:
        for build in (austria, finland, belgium, singapore, lithuania, canada,
                      france, rmiweather, catalonia):
            build()
    verify()
    audit()
    meta, arrays = read()
    print(len(meta), 'sources,', len(arrays), 'series')
