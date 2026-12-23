"""
build_web_data.py — Build data/web/pom.json, the only data file the web page charts read.

Run from the repo root (after process_all.py and generate_miguel_bravo.py):
    python src/build_web_data.py

The page (assets/charts.js + assets/main.js) draws every chart in SVG from this
file, so no plotting library is needed, neither here nor in the browser.

Contents of pom.json:
    summary   latest measurement, anomaly, historical reference, counts
    obs       every observation (map and charts): time, temp, anomaly, month axis, lat, lon, in_box
    trend     smoothed daily curve of the time series (since 2025)
    clim      1970–78 Sardinero + Magdalena monthly climatology (P10, P25, P50, P75, P90)
              on the month axis used by fractional_time
    years     smoothed curve per year (2025 onwards) on the same month axis
    stations  fixed stations shown on the map (series for the popups)
"""

import json
import pathlib
import datetime as dt

import numpy as np
import pandas as pd
from scipy.interpolate import UnivariateSpline

ROOT     = pathlib.Path(__file__).parent.parent
DATA     = ROOT / 'data' / 'individual_data.csv'
DATA_XLS = ROOT / 'data' / 'muestreoCubo1970_78.xlsx'
MB_CSV   = ROOT / 'data' / 'miguel_bravo.csv'
IEO_CSV  = ROOT / 'data' / 'IEO_station.csv'
OUT      = ROOT / 'data' / 'web' / 'pom.json'

# Observations inside this box are used in the charts (Santander coast)
LON_MIN, LON_MAX = -5.0, -3.0
LAT_MIN, LAT_MAX = 43.2, 43.9

TREND_START  = '2025-01-01'   # 2024 has too few points for a trend
MAX_GAP_DAYS = 21             # do not draw smoothed curves farther than this from data


def r(x, d=2):
    """Round for JSON; NaN → None."""
    if x is None or not np.isfinite(x):
        return None
    return round(float(x), d)


def smooth_spline(x, y, x_out, s_factor):
    """Smoothing spline of y(x) evaluated at x_out (duplicated x are averaged)."""
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    ux, inv = np.unique(x, return_inverse=True)
    if len(ux) < 6:
        return np.full(len(x_out), np.nan)
    uy = np.bincount(inv, weights=y) / np.bincount(inv)
    spl = UnivariateSpline(ux, uy, s=len(ux) * s_factor, k=3)
    out = spl(x_out)
    # hide the curve where there is no data nearby
    dist = np.min(np.abs(x_out[:, None] - ux[None, :]), axis=1)
    out[dist > MAX_GAP_DAYS] = np.nan
    out[(x_out < ux.min()) | (x_out > ux.max())] = np.nan
    return out


def load_obs():
    df = pd.read_csv(DATA, parse_dates=['Date']).sort_values('Date').reset_index(drop=True)
    df['in_box'] = (
        df['Longitude'].between(LON_MIN, LON_MAX) & df['Latitude'].between(LAT_MIN, LAT_MAX)
    )
    return df


def load_historical():
    df = pd.read_excel(DATA_XLS).rename(columns={
        'Numero estacion': 'station', 'año': 'year', 'mes': 'month', 'dia': 'day',
        'temperatura agua': 'temp',
    })
    df['Date'] = pd.to_datetime(df[['year', 'month', 'day']])
    return df.dropna(subset=['temp'])


def climatology(hist):
    """Monthly percentiles of 1970–78, on a fine month axis (0 = 1 Jan … 12 = 31 Dec).

    Same convention as process_all.py (the month's value sits at fractional_time = month - 1,
    clamped after December), so the median here is exactly the reference used for
    Temperature_Anomaly in individual_data.csv. The bands are lightly smoothed.
    """
    g = hist.groupby('month')['temp']
    x_m = np.arange(12)
    x = np.round(np.linspace(0, 12, 121), 2)
    out = {'x': x.tolist()}
    kernel = np.ones(5) / 5
    for k, q in (('p10', .10), ('p25', .25), ('p50', .50), ('p75', .75), ('p90', .90)):
        vals = g.quantile(q).values
        if k == 'p50':
            v = np.interp(x, x_m, vals)      # exactly the anomaly reference
        else:
            # bands only: wrap December → January so there is no step at New Year
            v = np.interp(x, np.append(x_m, 12), np.append(vals, vals[0]))
            v = np.convolve(np.concatenate([v[-3:-1], v, v[1:3]]), kernel, 'valid')
        out[k] = [r(z) for z in v]
    return out


def trend(obs):
    df = obs[obs['in_box'] & (obs['Date'] >= TREND_START)]
    t0 = df['Date'].min().normalize()
    days = (df['Date'] - t0).dt.total_seconds().values / 86400
    grid = np.arange(0, np.ceil(days.max()) + 1)
    v = smooth_spline(days, df['Temperature'].values, grid, s_factor=0.4)
    dates = [(t0 + pd.Timedelta(days=int(g))).strftime('%Y-%m-%d') for g in grid]
    return {'t': dates, 'v': [r(x) for x in v]}


def year_curves(obs):
    df = obs[obs['in_box'] & (obs['Date'].dt.year >= 2025)]
    out = {}
    for year, g in df.groupby(df['Date'].dt.year):
        # spline in days, drawn on the month axis (fractional_time)
        days = g['fractional_time'].values * 365 / 12
        grid = np.arange(0, 366, 2.0)
        v = smooth_spline(days, g['Temperature'].values, grid, s_factor=0.3)
        out[str(year)] = {'x': [r(d * 12 / 365, 3) for d in grid], 'v': [r(z) for z in v]}
    return out


def series(df, date_col, val_col):
    df = df.dropna(subset=[val_col]).sort_values(date_col)
    return {
        't': df[date_col].dt.strftime('%Y-%m-%dT%H:%M').tolist(),
        'v': [r(x) for x in df[val_col]],
    }


def stations(hist):
    out = []
    for sid, name, lat, lon in (('sardinero', 'El Sardinero', 43.4756, -3.7847),
                                ('magdalena', 'La Magdalena', 43.4704, -3.7653)):
        s = series(hist[hist['station'] == name.split()[-1]], 'Date', 'temp')
        out.append({'id': sid, 'name': name, 'lat': lat, 'lon': lon,
                    'note': 'Muestreo con cubo, 1970–1978', **s})
    if MB_CSV.exists():
        mb = pd.read_csv(MB_CSV, parse_dates=['Date'])
        out.append({'id': 'miguel', 'name': 'Colegio Miguel Bravo', 'lat': 43.4508, 'lon': -3.8215,
                    'note': 'Sensor del colegio', **series(mb, 'Date', 'Temperature')})
    if IEO_CSV.exists():
        ieo = pd.read_csv(IEO_CSV, parse_dates=['Date'])
        out.append({'id': 'ieo', 'name': 'Centro Oceanográfico de Santander', 'lat': 43.4634, 'lon': -3.7827,
                    'note': 'Medidas en el pantalán del IEO', **series(ieo, 'Date', 'Temperature')})
    return out


def summary(obs, clim):
    df = obs[obs['in_box']]
    last_day = df['Date'].dt.date.max()
    last = df[df['Date'].dt.date == last_day]
    ft = last['fractional_time'].mean()
    return {
        'last_date': last_day.isoformat(),
        'last_temp': r(last['Temperature'].mean(), 1),
        'last_anom': r(last['Temperature_Anomaly'].mean(), 1),
        'last_clim': r(last['climatology_temp'].mean(), 1),
        'clim_p10': r(np.interp(ft, clim['x'], clim['p10'])),
        'clim_p90': r(np.interp(ft, clim['x'], clim['p90'])),
        'n_obs': int(len(df)),
        'first_date': df['Date'].min().date().isoformat(),
    }


def main():
    obs = load_obs()
    hist = load_historical()
    clim = climatology(hist)

    data = {
        'updated': dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%dT%H:%MZ'),
        'summary': summary(obs, clim),
        'obs': {
            't':      obs['Date'].dt.strftime('%Y-%m-%dT%H:%M').tolist(),
            'temp':   [r(x) for x in obs['Temperature']],
            'anom':   [r(x) for x in obs['Temperature_Anomaly']],
            'ft':     [r(x, 3) for x in obs['fractional_time']],
            'lat':    [r(x, 5) for x in obs['Latitude']],
            'lon':    [r(x, 5) for x in obs['Longitude']],
            'in_box': [int(x) for x in obs['in_box']],
        },
        'trend': trend(obs),
        'clim': clim,
        'years': year_curves(obs),
        'stations': stations(hist),
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False, separators=(',', ':')), encoding='utf-8')
    s = data['summary']
    print(f"✓ {OUT.relative_to(ROOT)}  ({OUT.stat().st_size / 1024:.0f} KB)")
    print(f"  {s['n_obs']} obs · last {s['last_date']} {s['last_temp']} °C "
          f"(anomaly {s['last_anom']:+.1f}, P10–P90 {s['clim_p10']}–{s['clim_p90']})")


if __name__ == '__main__':
    main()
