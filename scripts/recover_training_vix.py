"""Recover missing training VIX from official daily NSE snapshots; never impute."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import csv,io,json,hashlib,time
import pandas as pd
import requests
ROOT=Path(__file__).resolve().parents[1]
RAW=ROOT/'data/raw/nse_daily'; REPORT=ROOT/'data/reports'

def main():
    RAW.mkdir(exist_ok=True,parents=True)
    d=pd.read_csv(ROOT/'data/processed/India_Final.csv')
    dates=d.loc[d.VIX.isna() & d.Date.ge('2013-01-01'),'Date'].tolist()
    path=REPORT/'nse_gap_sources.json'
    existing=json.loads(path.read_text()) if path.exists() else []
    records={r['Date']:r for r in existing};fail=[]
    def fetch(date):
        fn='ind_close_all_'+pd.Timestamp(date).strftime('%d%m%Y')+'.csv'
        u='https://archives.nseindia.com/content/indices/'+fn
        for attempt in range(2):
            try:
                r=requests.get(u,timeout=(5,20))
                if r.status_code==404:return date,None,'404'
                r.raise_for_status()
                rows=list(csv.DictReader(io.StringIO(r.text)))
                rows=[{k.strip():v for k,v in row.items() if k is not None} for row in rows]
                vix=[row for row in rows if row.get('Index Name','').strip().lower()=='india vix']
                if len(vix)!=1:return date,None,'no_unique_vix_row'
                v=float(vix[0]['Closing Index Value'].replace(',',''))
                if v<=0:raise ValueError('Invalid VIX')
                (RAW/fn).write_bytes(r.content)
                return date,{'Date':date,'VIX':v,'url':u,'file':str((RAW/fn).relative_to(ROOT)),
                             'downloaded_at_utc':datetime.now(timezone.utc).isoformat(),
                             'sha256':hashlib.sha256(r.content).hexdigest()},None
            except Exception as e:
                if attempt: return date,None,str(e)
    with ThreadPoolExecutor(max_workers=8) as pool:
        fs=[pool.submit(fetch,date) for date in dates if date not in records]
        for j,f in enumerate(as_completed(fs),1):
            date,record,error=f.result()
            if record:records[date]=record
            else:fail.append({'Date':date,'reason':error})
            if j%100==0 or j==len(fs):
                path.write_text(json.dumps(sorted(records.values(),key=lambda r:r['Date']),indent=2)+'\n')
                pd.DataFrame(fail).to_csv(REPORT/'training_vix_archive_failures.csv',index=False)
                print('attempted',j,'/',len(fs),'recovered total',len(records),'failures',len(fail),flush=True)
    print('Earliest recovered',min(records),flush=True)
if __name__=='__main__':main()
