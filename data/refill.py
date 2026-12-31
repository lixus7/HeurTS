import json,time,urllib.request as u
p='./raw/wiki.json'; R=json.load(open(p)); D=(('2026100100','2026103123'),('2026110100','2026113023'),('2026120100','2026122723'))
for t in range(4):
    M=[(k,i) for k,v in R.items() for i in range(3) if not v[i].startswith('{')]; print('还缺',len(M),flush=True)
    for k,i in M:
        try: R[k][i]=u.urlopen(u.Request(f'https://wikimedia.org/api/rest_v1/metrics/pageviews/aggregate/{k}.wikipedia/all-access/user/hourly/{D[i][0]}/{D[i][1]}',headers={'User-Agent':'ts-research-client/1.0'}),timeout=60).read().decode()
        except Exception as e: print(k,i,repr(e)[:80],flush=True); time.sleep(15)
        time.sleep(3)
    json.dump(R,open(p,'w'))
    if not M: break
