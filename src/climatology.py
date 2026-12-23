"""
climatology.py — Reference climatology 1970–78 (El Sardinero + La Magdalena, bucket sampling).

One value per day of the year: percentiles of every 1970–78 measurement taken within
±WINDOW days of that date (circular, so late December and early January are neighbours),
then smoothed with a SMOOTH-day running mean. The median (p50) is the reference used for
Temperature_Anomaly; the other percentiles draw the bands on the web.

Why not monthly medians: anchoring each month's median on one day of the month shifts
the seasonal cycle. With the previous convention (value on the 1st of the month) the
reference ran about half a month early, so anomalies came out ~1 °C too warm in autumn
and ~1 °C too cold in spring and summer.

Days are counted on a 365-day calendar: 29 February counts as 28 February.
"""

import numpy as np
import pandas as pd

WINDOW = 15                       # ± days around each day of the year
SMOOTH = 15                       # running mean (days) applied to each percentile
PERCENTILES = (10, 25, 50, 75, 90)


def load_historical(path):
    """1970–78 measurements: Date, station, temp."""
    df = pd.read_excel(path).rename(columns={
        'Numero estacion': 'station', 'año': 'year', 'mes': 'month', 'dia': 'day',
        'temperatura agua': 'temp',
    })
    df['Date'] = pd.to_datetime(df[['year', 'month', 'day']])
    return df.dropna(subset=['temp'])[['Date', 'station', 'temp']]


def day365(dates):
    """Day of year 1..365 (29 Feb → 59, the same day as 28 Feb)."""
    d = pd.DatetimeIndex(pd.to_datetime(dates))
    doy = d.dayofyear.values
    return doy - (d.is_leap_year & (doy > 59)).astype(int)


def daily_climatology(hist):
    """DataFrame indexed by day 1..365 with columns p10, p25, p50, p75, p90."""
    doy = day365(hist['Date'])
    temp = hist['temp'].values
    days = np.arange(1, 366)
    out = {}
    for q in PERCENTILES:
        vals = np.empty(365)
        for i, d in enumerate(days):
            dist = np.abs(doy - d)
            dist = np.minimum(dist, 365 - dist)
            vals[i] = np.percentile(temp[dist <= WINDOW], q)
        # circular running mean
        k, half = np.ones(SMOOTH) / SMOOTH, SMOOTH // 2
        vals = np.convolve(np.concatenate([vals[-half:], vals, vals[:half]]), k, 'valid')
        out[f'p{q}'] = vals
    return pd.DataFrame(out, index=pd.Index(days, name='doy'))


def reference(dates, clim):
    """1970–78 median for each date."""
    return clim['p50'].values[day365(dates) - 1]
