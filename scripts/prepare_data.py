"""Prepare the paired index and implied-volatility series; no models are fitted."""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW, REPORT = (ROOT / 'data' / x for x in ('raw', 'reports'))
END = pd.Timestamp('2026-11-27')


def normalise(frame, date, value, name, date_format, start):
    frame = frame[[date, value]].rename(columns={date: 'Date', value: name}).copy()
    frame['Date'] = pd.to_datetime(frame['Date'], format=date_format, errors='raise')
    frame[name] = pd.to_numeric(frame[name].astype(str).str.replace(',', '', regex=False), errors='coerce')
    frame = frame.loc[frame.Date.between(pd.Timestamp(start), END)].sort_values('Date')
    conflicts = frame.groupby('Date')[name].nunique().gt(1)
    if conflicts.any():
        raise ValueError(f'Conflicting duplicate closes: {name}, {conflicts[conflicts].index.tolist()}')
    audit = {'input_rows_in_period': len(frame), 'duplicate_rows_removed': int(frame.duplicated('Date').sum()),
             'missing_close_rows': int(frame[name].isna().sum())}
    frame = frame.drop_duplicates('Date')
    assert (frame[name].dropna() > 0).all(), f'Nonpositive {name}'
    return frame, audit


def main(*, additional_vix=(), output_root=ROOT / "data"):
    out, report = output_root / "processed", output_root / "reports"
    out.mkdir(parents=True, exist_ok=True)
    report.mkdir(parents=True, exist_ok=True)
    nifty = pd.DataFrame(json.loads((RAW / 'nifty50.json').read_text()))
    ivix = pd.DataFrame(json.loads((RAW / 'india_vix.json').read_text()))
    gap_path = REPORT / 'nse_gap_sources.json'
    official_recovery = json.loads(gap_path.read_text()) if gap_path.exists() else []
    if official_recovery or additional_vix:
        additions = [{'HistoricalDate': pd.Timestamp(r['Date']).strftime('%d %b %Y'), 'CLOSE': r['VIX']}
                     for r in [*official_recovery, *additional_vix]]
        ivix = pd.concat([ivix, pd.DataFrame(additions)], ignore_index=True)
    sp = pd.read_csv(RAW / 'sp500.csv')
    vix = pd.read_csv(RAW / 'cboe_vix.csv')
    jobs = [
        ('India', '2010-01-01', nifty, 'HistoricalDate', 'CLOSE', '%d %b %Y', ivix, 'HistoricalDate', 'CLOSE', '%d %b %Y'),
        ('US', '2017-01-01', sp, 'observation_date', 'SP500', '%Y-%m-%d', vix, 'DATE', 'CLOSE', '%m/%d/%Y'),
    ]
    summaries, audits, split_counts = [], {}, []
    for market, start, idx, idate, iclose, ifmt, vol, vdate, vclose, vfmt in jobs:
        index, iaudit = normalise(idx, idate, iclose, 'Close', ifmt, start)
        volatility, vaudit = normalise(vol, vdate, vclose, 'VIX', vfmt, start)
        series_dir = output_root / 'source_series'
        series_dir.mkdir(exist_ok=True)
        index.to_csv(series_dir / f'{market}_Index_Close.csv', index=False, date_format='%Y-%m-%d')
        volatility.to_csv(series_dir / f'{market}_VIX_Close.csv', index=False, date_format='%Y-%m-%d')
        # Blank index closes (e.g. FRED holiday rows) are not trading observations.
        index.loc[index.Close.isna()].to_csv(report / f'{market}_index_missing_close.csv', index=False, date_format='%Y-%m-%d')
        index = index.dropna(subset=['Close'])
        union = index.merge(volatility, on='Date', how='outer', indicator=True).sort_values('Date')
        union.loc[union['_merge'].ne('both') | union.VIX.isna()].to_csv(
            REPORT / f'{market}_unmatched_dates.csv', index=False, date_format='%Y-%m-%d')
        # Keep the index calendar; missing VIX must never turn adjacent returns into multi-session returns.
        df = index.merge(volatility, on='Date', how='left', validate='one_to_one').sort_values('Date').reset_index(drop=True)
        df['Return'] = 100 * np.log(df.Close / df.Close.shift(1))
        df['Loss'] = -df.Return
        for window in (5, 21, 63):
            df[f'RV_{window}'] = df.Return.shift(1).rolling(window, min_periods=window).std(ddof=1)
        # Empirical CDF, ties included: fraction of all 252 values <= current value.
        df['VIX_Percentile'] = df.VIX.rolling(252, min_periods=252).apply(lambda a: np.mean(a <= a[-1]), raw=True)
        df['VIX_Change'] = df.VIX.diff()
        df['Market_Regime'] = pd.Series(pd.NA, index=df.index, dtype='string')
        u = df.VIX_Percentile
        df.loc[u.lt(.3), 'Market_Regime'] = 'Calm'
        df.loc[u.between(.3, .8), 'Market_Regime'] = 'Normal'
        df.loc[u.gt(.8), 'Market_Regime'] = 'Highly uncertain'
        df['VIX_Lag1'] = df.VIX.shift(1)
        df['VIX_Percentile_Lag1'] = u.shift(1)
        df['Forecast_Origin_Date'] = df.Date.shift(1)
        df['Forecast_Origin_Regime'] = df.Market_Regime.shift(1)
        if market == 'India':
            df['Split'] = np.select([df.Date.le('2017-12-31'), df.Date.le('2019-12-31')], ['Train', 'Validation'], default='Test')
        else:
            df['Split'] = np.select([df.Date.le('2020-06-30'), df.Date.le('2020-12-31')], ['Train', 'Validation'], default='Test')
        df['Common_Test_Period'] = df.Date.ge('2021-01-01') & df.Split.eq('Test')
        df.to_csv(out / f'{market}_Final.csv', index=False, date_format='%Y-%m-%d', float_format='%.12g')
        for split, part in df.groupby('Split', sort=False):
            part.to_csv(out / f'{market}_{split}.csv', index=False, date_format='%Y-%m-%d', float_format='%.12g')
            split_counts.append({'Market': market, 'Split': split, 'Start': part.Date.min().strftime('%Y-%m-%d'),
                                 'End': part.Date.max().strftime('%Y-%m-%d'), 'Observations': len(part),
                                 'Missing_VIX': int(part.VIX.isna().sum()),
                                 'Rows_with_lagged_VIX_percentile': int(part.VIX_Percentile_Lag1.notna().sum())})
        df.loc[df.Common_Test_Period].to_csv(out / f'{market}_Common_Test.csv', index=False, date_format='%Y-%m-%d', float_format='%.12g')
        # Weekday absences are candidates, not confirmed missing sessions: holidays need calendar review.
        absent = pd.bdate_range(start, END).difference(df.Date)
        pd.DataFrame({'Date': absent, 'Status': 'weekday absent; holiday versus data gap not independently verified'}).to_csv(
            REPORT / f'{market}_weekday_absences.csv', index=False, date_format='%Y-%m-%d')
        missing = df.isna().sum().rename_axis('Column').reset_index(name='Missing_Values')
        missing.to_csv(report / f'{market}_missing_values.csv', index=False)
        returns = df.Return.dropna()
        summaries.append({'Market': market, 'Starting_date': df.Date.min().strftime('%Y-%m-%d'),
                          'Ending_date': df.Date.max().strftime('%Y-%m-%d'), 'Total_observations': len(df),
                          'Missing_Close': int(df.Close.isna().sum()), 'Missing_VIX': int(df.VIX.isna().sum()),
                          'Complete_close_VIX_pairs': int(df[['Close', 'VIX']].notna().all(axis=1).sum()),
                          'Return_observations': len(returns), 'Average_daily_return_pct': returns.mean(),
                          'Standard_deviation_pct': returns.std(ddof=1), 'Minimum_return_pct': returns.min(),
                          'Maximum_return_pct': returns.max(), 'Skewness': returns.skew(), 'Excess_kurtosis': returns.kurt(),
                          'Pearson_kurtosis': returns.kurt() + 3})
        audits[market] = {'index': iaudit, 'vix': vaudit, 'first_index_date': df.Date.min().strftime('%Y-%m-%d'),
                          'last_index_date': df.Date.max().strftime('%Y-%m-%d'),
                          'first_vix_date': volatility.loc[volatility.VIX.notna(), 'Date'].min().strftime('%Y-%m-%d'),
                          'last_vix_date': volatility.loc[volatility.VIX.notna(), 'Date'].max().strftime('%Y-%m-%d'),
                          'index_dates_without_valid_vix': int(df.VIX.isna().sum()),
                          'vix_dates_without_valid_index': int(union['_merge'].eq('right_only').sum()),
                          'weekday_absences_not_classified_as_missing': len(absent),
                          'calendar_completeness': 'not independently verified against official session calendar',
                          'status': 'INCOMPLETE: missing VIX in planned training period' if df.VIX.isna().any() else 'paired series prepared; calendar review remains'}
        assert df.Date.is_unique and df.Date.is_monotonic_increasing
        assert np.isfinite(df[['Close', 'VIX']].dropna().to_numpy()).all()
        assert df.VIX_Percentile.dropna().between(0, 1).all()
        print(market, len(df), df.Date.min().date(), df.Date.max().date(), 'missing VIX:', int(df.VIX.isna().sum()))
    pd.DataFrame(summaries).set_index('Market').T.to_csv(report / 'dataset_statistics.csv', index_label='Statistic')
    pd.DataFrame(split_counts).to_csv(report / 'split_counts.csv', index=False)
    (report / 'quality_report.json').write_text(json.dumps(audits, indent=2) + '\n')


if __name__ == '__main__':
    main()
