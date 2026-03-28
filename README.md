\
# Daily Verification Dashboard

This mini-project gives you two pieces:

1. `compute_verification.py`  
   Computes a daily anomaly-correlation score from a forecast field, verifying analysis, and climatology.

2. `app.py`  
   A Streamlit dashboard that reads `verification_history.csv` and plots daily skill, rolling means, and model summaries.

## Install

```bash
pip install streamlit pandas xarray numpy altair netcdf4 cfgrib eccodes
```

## 1) Build or update the history CSV

Example for one model/day:

```bash
python compute_verification.py \
  --forecast data/ecmwf_2026032312_f120.nc \
  --analysis data/analysis_2026032812.nc \
  --climatology data/climo_0328.nc \
  --variable z \
  --model ECMWF \
  --valid-date 2026-03-28 \
  --lead-hours 120 \
  --domain NH20-80N \
  --output-csv verification_history.csv
```

Run it once per model per valid day.

## 2) Launch the dashboard

```bash
streamlit run app.py
```

## 3) Make it update daily

Use cron (Linux/macOS) or Task Scheduler (Windows) to run `compute_verification.py` every day after the verifying analysis is available.

Example cron entry:

```cron
30 12 * * * cd /path/to/project && /usr/bin/python compute_verification.py ...
```

## Expected CSV schema

```text
valid_date,model,metric,value,lead_hours,variable,domain
2026-03-28,ECMWF,anomaly_correlation,0.932,120,z500,NH20-80N
2026-03-28,GFS,anomaly_correlation,0.900,120,z500,NH20-80N
```

## Notes

- The computation uses cosine(latitude) weighting.
- It subsets to 20N-80N for the default domain.
- If your geopotential is stored in m^2 s^-2, the script converts it to meters automatically.
- Forecast, analysis, and climatology are interpolated to the climatology grid before scoring.


## 4) Auto-download latest GFS from NOAA AWS and append the score

The updater script uses NOAA's public AWS GFS bucket and looks for files with the standard operational naming convention:

- `gfs.YYYYMMDD/CC/atmos/gfs.tCCz.pgrb2.0p25.fFFF`
- Example: `gfs.20260328/00/atmos/gfs.t00z.pgrb2.0p25.f120`

It downloads:
- the forecast file at the requested lead
- the verifying GFS analysis file (`f000`) for the valid cycle
- your local climatology file for that valid day-of-year

### Install the extra downloader dependencies

```bash
pip install boto3 botocore
```

### Run once manually

```bash
python auto_update_gfs.py \
  --lead-hours 120 \
  --valid-cycle 00 \
  --climo-dir climo \
  --output-csv verification_history.csv
```

### Expected climatology layout

```text
climo/
  climo_0101.nc
  climo_0102.nc
  ...
  climo_1231.nc
```

Each daily climatology file should contain the matching Z500 climatology field on a lat/lon grid.

### Schedule it daily

Linux/macOS cron example:

```cron
45 6 * * * cd /path/to/verification_dashboard && /usr/bin/python auto_update_gfs.py --lead-hours 120 --valid-cycle 00 --climo-dir climo --output-csv verification_history.csv >> updater.log 2>&1
```

That appends one fresh GFS row to the CSV every day once the verifying analysis is available.
