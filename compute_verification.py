\
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr


G = 9.80665


@dataclass(frozen=True)
class Domain:
    name: str
    lat_min: float
    lat_max: float


DOMAINS = {
    "NH20-80N": Domain(name="NH20-80N", lat_min=20.0, lat_max=80.0),
}


def open_field(path: Path, variable: str) -> xr.DataArray:
    suffix = path.suffix.lower()
    if suffix in {".nc", ".nc4"}:
        ds = xr.open_dataset(path)
    elif suffix in {".grib", ".grb", ".grib2"}:
        ds = xr.open_dataset(path, engine="cfgrib")
    else:
        raise ValueError(f"Unsupported file type: {path}")

    if variable not in ds:
        raise KeyError(f"{variable!r} not found in {path}")

    da = ds[variable].squeeze()

    rename_map = {}
    if "latitude" in da.coords:
        rename_map["latitude"] = "lat"
    if "longitude" in da.coords:
        rename_map["longitude"] = "lon"
    if rename_map:
        da = da.rename(rename_map)

    if "lat" not in da.coords or "lon" not in da.coords:
        raise ValueError(f"{path} must have lat/lon coordinates")

    return da


def maybe_convert_geopotential_to_height(da: xr.DataArray, variable: str) -> xr.DataArray:
    units = str(da.attrs.get("units", "")).strip().lower()
    if variable.lower() in {"z", "gh"} and units in {"m**2 s**-2", "m2 s-2", "m^2 s^-2", "m2/s2"}:
        da = da / G
        da.attrs["units"] = "m"
    return da


def align_on_climo_grid(
    forecast: xr.DataArray, analysis: xr.DataArray, climatology: xr.DataArray
) -> tuple[xr.DataArray, xr.DataArray, xr.DataArray]:
    forecast = forecast.interp(lat=climatology["lat"], lon=climatology["lon"])
    analysis = analysis.interp(lat=climatology["lat"], lon=climatology["lon"])
    return forecast, analysis, climatology


def subset_domain(da: xr.DataArray, domain: Domain) -> xr.DataArray:
    lat = da["lat"]
    if lat[0] > lat[-1]:
        da = da.sortby("lat")
    return da.sel(lat=slice(domain.lat_min, domain.lat_max))


def anomaly_correlation(
    forecast: xr.DataArray, analysis: xr.DataArray, climatology: xr.DataArray, domain: Domain
) -> float:
    forecast, analysis, climatology = align_on_climo_grid(forecast, analysis, climatology)

    forecast = subset_domain(forecast, domain)
    analysis = subset_domain(analysis, domain)
    climatology = subset_domain(climatology, domain)

    f_anom = forecast - climatology
    a_anom = analysis - climatology

    weights = np.cos(np.deg2rad(f_anom["lat"]))
    weights_2d = xr.broadcast(weights, f_anom)[0]

    numerator = (weights_2d * f_anom * a_anom).sum(skipna=True)
    denominator = np.sqrt(
        (weights_2d * f_anom ** 2).sum(skipna=True)
        * (weights_2d * a_anom ** 2).sum(skipna=True)
    )

    if float(denominator) == 0.0:
        return np.nan

    return float(numerator / denominator)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compute one daily anomaly-correlation verification value and append it to a CSV."
    )
    parser.add_argument("--forecast", required=True, help="Forecast file path (.nc or .grib2)")
    parser.add_argument("--analysis", required=True, help="Analysis file path (.nc or .grib2)")
    parser.add_argument("--climatology", required=True, help="Climatology file path (.nc or .grib2)")
    parser.add_argument("--variable", default="z", help="Variable name in each file, default: z")
    parser.add_argument("--model", required=True, help="Model name, e.g. ECMWF or GFS")
    parser.add_argument("--valid-date", required=True, help="Verification date, e.g. 2026-03-28")
    parser.add_argument("--lead-hours", type=int, default=120, help="Lead time in hours")
    parser.add_argument("--domain", choices=sorted(DOMAINS.keys()), default="NH20-80N")
    parser.add_argument("--metric", default="anomaly_correlation")
    parser.add_argument("--output-csv", default="verification_history.csv")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    forecast = maybe_convert_geopotential_to_height(
        open_field(Path(args.forecast), args.variable), args.variable
    )
    analysis = maybe_convert_geopotential_to_height(
        open_field(Path(args.analysis), args.variable), args.variable
    )
    climatology = maybe_convert_geopotential_to_height(
        open_field(Path(args.climatology), args.variable), args.variable
    )

    domain = DOMAINS[args.domain]
    value = anomaly_correlation(forecast, analysis, climatology, domain=domain)

    row = pd.DataFrame(
        [
            {
                "valid_date": args.valid_date,
                "model": args.model,
                "metric": args.metric,
                "value": value,
                "lead_hours": args.lead_hours,
                "variable": "z500",
                "domain": args.domain,
            }
        ]
    )

    output = Path(args.output_csv)
    if output.exists():
        existing = pd.read_csv(output)
        combined = pd.concat([existing, row], ignore_index=True)
        combined = combined.drop_duplicates(
            subset=["valid_date", "model", "metric", "lead_hours", "variable", "domain"],
            keep="last",
        )
    else:
        combined = row

    combined = combined.sort_values(["valid_date", "model"]).reset_index(drop=True)
    combined.to_csv(output, index=False)
    print(f"Wrote {output} with {len(combined)} rows.")


if __name__ == "__main__":
    main()
