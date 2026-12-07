"""Download the four official-source snapshots. Run with PYTHONNOUSERSITE=1 python."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw'
END = '27-Nov-2026'
URL = 'https://www.niftyindices.com/BackPage/getHistoricaldatatabletoString'


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    jobs = [
        ('nifty50.json', URL, 'NIFTY 50'),
        ('india_vix.json', URL, 'INDIA VIX'),
        ('sp500.csv', 'https://fred.stlouisfed.org/graph/fredgraph.csv?id=SP500', None),
        ('cboe_vix.csv', 'https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv', None),
    ]
    manifest = []
    for filename, url, index in jobs:
        payload = None
        if index:
            payload = {'cinfo': json.dumps({'name': index, 'startDate': '01-Jan-2010',
                                           'endDate': END, 'indexName': index})}
        response = requests.post(url, json=payload, timeout=(10, 60)) if index else requests.get(url, timeout=(10, 60))
        response.raise_for_status()
        if index:
            records = response.json()
            if not isinstance(records, list) or not records:
                raise ValueError(f'{filename}: expected a nonempty JSON list')
        elif not response.text.startswith(('observation_date,SP500', 'DATE,OPEN,HIGH,LOW,CLOSE')):
            raise ValueError(f'{filename}: unexpected CSV response')
        (RAW / filename).write_bytes(response.content)
        manifest.append({'file': 'data/raw/' + filename, 'url': url, 'method': 'POST' if index else 'GET',
                         'payload': payload, 'downloaded_at_utc': datetime.now(timezone.utc).isoformat(),
                         'sha256': hashlib.sha256(response.content).hexdigest(), 'bytes': len(response.content)})
        print(filename, len(response.content), flush=True)
    (ROOT / 'data/reports/source_manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
