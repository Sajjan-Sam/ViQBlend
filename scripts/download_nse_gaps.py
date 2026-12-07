"""Fetch official daily NSE archive files for post-2018 VIX gaps, without imputation."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import csv, io, json, hashlib
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/nse_daily'

def main():
    RAW.mkdir(parents=True, exist_ok=True)
    with (ROOT / 'data/reports/India_unmatched_dates.csv').open() as f:
        dates = [r['Date'] for r in csv.DictReader(f) if r['Date'] >= '2018-01-01']
    if not dates:
        print('No post-2018 VIX gaps to recover; existing snapshots retained.')
        return
    def fetch(date):
        suffix = datetime.strptime(date, '%Y-%m-%d').strftime('%d%m%Y')
        url = f'https://archives.nseindia.com/content/indices/ind_close_all_{suffix}.csv'
        response = requests.get(url, timeout=(5, 20))
        response.raise_for_status()
        rows = list(csv.DictReader(io.StringIO(response.text)))
        vix = [r for r in rows if r['Index Name'].strip().lower() == 'india vix']
        if len(vix) != 1:
            raise ValueError(f'{date}: no unique India VIX row')
        filename = RAW / f'ind_close_all_{suffix}.csv'
        filename.write_bytes(response.content)
        return {'Date': date, 'VIX': float(vix[0]['Closing Index Value']), 'url': url,
                'file': str(filename.relative_to(ROOT)),
                'downloaded_at_utc': datetime.now(timezone.utc).isoformat(),
                'sha256': hashlib.sha256(response.content).hexdigest()}
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(fetch, dates))
    (ROOT / 'data/reports/nse_gap_sources.json').write_text(json.dumps(records, indent=2)+'\n')
    print('Recovered official VIX closes:', len(records))

if __name__ == '__main__':
    main()
