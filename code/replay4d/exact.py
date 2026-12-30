"""write unrounded model scores into the day files (rounding to 4 decimals creates ties and changes a few moves)"""
import json
s=open('sim5.py').read();exec(s[:s.index('# triggers matched')])
hh=pd.DatetimeIndex(hours); R=json.load(open('site/data/replay.json')); assert [g['name'] for g in R['grounds']]==list(grounds) or print('ORDER', [ (a['name'],b) for a,b in zip(R['grounds'],grounds) if a['name']!=b][:4])
for d in('2026-06-23','2026-05-12'):
    p=f's4/site/d_{d}.json';D=json.load(open(p));a=pd.Timestamp(d);hs=np.where((hh>=a)&(hh<a+pd.Timedelta('1D')))[0]
    for k,n in(('P','full'),('K','calendar_gbm')):
        new=S[n][hs]; print(d,k,np.abs(new-np.array(D['ai'][k])).max()); D['ai'][k]=[[float(f'{v:.7g}') for v in r] for r in new]
    json.dump(D,open(p,'w'),separators=(',',':'),ensure_ascii=False)
