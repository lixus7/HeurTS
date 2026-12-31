# 下载 2026-10-01 到 2026-12-27 的公开数据，每个来源并发不超过 4
import json, sys, time, urllib.request as u
from concurrent.futures import ThreadPoolExecutor as P
D='./raw/'
def get(url, t=60):
    for k in range(3):
        try: return u.urlopen(u.Request(url, headers={'User-Agent':'ts-research-client/1.0','Accept':'*/*'}), timeout=t).read()
        except Exception as e: err=e; time.sleep(3*(k+1))
    return ('ERR '+repr(err)).encode()
s=sys.argv[1]
if s=='elexon':
    import datetime as d
    a=d.date(2026,10,1); J=[a+d.timedelta(i) for i in range(0,88,7)]
    f=lambda q: get(f'https://data.elexon.co.uk/bmrs/api/v1/generation/outturn/summary?startTime={q}T00:00Z&endTime={min(q+d.timedelta(7),d.date(2026,12,28))}T00:00Z&format=json').decode()
    with P(4) as x: R=list(x.map(f,J))
    print([len(r) for r in R], [r[:120] for r in R if r.startswith('ERR')]); json.dump(R,open(D+'elexon.json','w'))
if s=='usgs':
    S='01646500 01463500 02037500 03086000 03294500 05331000 05420500 06934500 07010000 07374000 08158000 09380000 11447650 12472800 14105700 13317000 04213500 01570500 02089000 06610000 09402500 11303500 08313000 07022000'.split()
    f=lambda q: get(f'https://waterservices.usgs.gov/nwis/iv/?format=json&sites={q}&startDT=2026-10-01&endDT=2026-12-27&parameterCd=00060').decode()
    with P(4) as x: R=dict(zip(S,x.map(f,S)))
    print({k:len(v) for k,v in R.items()}); json.dump(R,open(D+'usgs.json','w'))
if s=='iem':
    S='DSM ORD JFK LAX SEA DEN MIA ATL DFW MSP BOS PHX SLC MCI STL IAH MSY PDX SFO LAS ABQ BNA CLT DTW'.split()
    f=lambda q: get(f'https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?station={q}&data=tmpf&year1=2026&month1=10&day1=1&year2=2026&month2=12&day2=28&tz=Etc/UTC&format=onlycomma&latlon=no&missing=M&trace=T&report_type=3',90).decode()
    with P(2) as x: R=dict(zip(S,x.map(f,S)))
    print({k:len(v) for k,v in R.items()}); json.dump(R,open(D+'iem.json','w'))
if s=='aemo':
    J=[(r,m) for r in ('NSW1','QLD1','VIC1','SA1','TAS1') for m in ('202610','202611','202612')]
    f=lambda q: get(f'https://www.aemo.com.au/aemo/data/nem/priceanddemand/PRICE_AND_DEMAND_{q[1]}_{q[0]}.csv').decode()
    with P(3) as x: R={f'{a}_{b}':v for (a,b),v in zip(J,x.map(f,J))}
    print({k:len(v) for k,v in R.items()}, [v[:200] for v in R.values() if len(v)<2000][:2]); json.dump(R,open(D+'aemo.json','w'))
if s=='wiki':
    S='en de fr es ja ru it zh pt pl nl ar fa tr sv id ko vi uk cs he fi hu el'.split()
    def f(q): return [get(f'https://wikimedia.org/api/rest_v1/metrics/pageviews/aggregate/{q}.wikipedia/all-access/user/hourly/{a}/{b}').decode() for a,b in (('2026100100','2026103123'),('2026110100','2026113023'),('2026120100','2026122723'))]
    with P(3) as x: R=dict(zip(S,x.map(f,S)))
    print({k:[len(q) for q in v] for k,v in R.items()}, [q[:200] for v in R.values() for q in v if len(q)<3000][:2]); json.dump(R,open(D+'wiki.json','w'))
