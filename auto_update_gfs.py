\
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urljoin

import boto3
from botocore import UNSIGNED
from botocore.client import Config
import pandas as pd

from compute_verification import (
    DOMAINS,
    anomaly_correlation,
    maybe_convert_geopotential_to_height,
    open_field,
)

AWS_BUCKET = "noaa-gfs-bdp-pds"
AWS_PREFIX_TEMPLATE = "gfs.{ymd}/{cycle:02d}/atmos/gfs.t{cycle:02d}z.pgrb2.0p25.f{fhr:03d}"


def s3_client():
    return boto3.client("s3", config=Config(signature_version=UNSIGNED))


def object_exists(bucket: str, key: str) -> bool:
    client = s3_client()
    try:
        client.head_object(Bucket=bucket, Key=key)
        return True
    except Exception:
        return False


def download_object(bucket: str, key: str, target: Path) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    client = s3_client()
    client.download_file(bucket, key, str(target))
    return target


def build_key(run_dt: datetime, fhr: int) -> str:
    return AWS_PREFIX_TEMPLATE.format(
        ymd=run_dt.strftime("%Y%m%d"),
        cycle=run_dt.hour,
        fhr=fhr,
    )


def latest_available_run(
    desired_fhr: int,
    search_back_hours: int = 48,
    cycles: tuple[int, ...] = (18, 12, 6, 0),
) -> datetime:
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    base_day = now.date()

    candidates: list[datetime] = []
    for back in range(0, (search_back_hours // 6) + 3):
        dt = now - timedelta(hours=6 * back)
        cycle_hour = max(c for c in cycles if c <= dt.hour)
        candidates.append(
            datetime(dt.year, dt.month, dt.day, cycle_hour, tzinfo=timezone.utc)
        )
    # add previous-day cycles in case the current day is sparse
    for extra_day in range(1, 4):
        for cycle in cycles:
            candidates.append(
                datetime.combine(
                    base_day - timedelta(days=extra_day),
                    datetime.min.time(),
                    tzinfo=timezone.utc,
                ).replace(hour=cycle)
            )

    seen = set()
    unique = []
    for c in candidates:
        if c not in seen:
            unique.append(c)
            seen.add(c)

    for run_dt in sorted(unique, reverse=True):
        key = build_key(run_dt, desired_fhr)
        if object_exists(AWS_BUCKET, key):
            return run_dt

    raise RuntimeError(f"No GFS run found with f{desired_fhr:03d} in the search window.")


def latest_available_analysis_cycle(valid_dt: datetime) -> datetime:
    analysis_key = build_key(valid_dt, 0)
    if object_exists(AWS_BUCKET, analysis_key):
        return valid_dt
    raise RuntimeError(f"No GFS analysis found for {valid_dt:%Y-%m-%d %HZ}.")


def pick_climatology_file(climo_dir: Path, valid_dt: datetime, pattern: str = "climo_%m%d.nc") -> Path:
    name = valid_dt.strftime(pattern)
    path = climo_dir / name
    if not path.exists():
        raise FileNotFoundError(
            f"Expected climatology file {path}. Create one file per day-of-year, e.g. climo_0328.nc"
        )
    return path


def append_score(
    *,
    forecast_path: Path,
    analysis_path: Path,
    climatology_path: Path,
    variable: str,
    output_csv: Path,
    valid_dt: datetime,
    lead_hours: int,
    domain_name: str,
    model_name: str = "GFS",
    metric: str = "anomaly_correlation",
) -> float:
    forecast = maybe_convert_geopotential_to_height(
        open_field(forecast_path, variable), variable
    )
    analysis = maybe_convert_geopotential_to_height(
        open_field(analysis_path, variable), variable
    )
    climatology = maybe_convert_geopotential_to_height(
        open_field(climatology_path, variable), variable
    )

    domain = DOMAINS[domain_name]
    value = anomaly_correlation(forecast, analysis, climatology, domain)

    row = pd.DataFrame(
        [
            {
                "valid_date": valid_dt.strftime("%Y-%m-%d"),
                "model": model_name,
                "metric": metric,
                "value": value,
                "lead_hours": lead_hours,
                "variable": "z500",
                "domain": domain_name,
            }
        ]
    )

    if output_csv.exists():
        existing = pd.read_csv(output_csv)
        merged = pd.concat([existing, row], ignore_index=True)
        merged = merged.drop_duplicates(
            subset=["valid_date", "model", "metric", "lead_hours", "variable", "domain"],
            keep="last",
        )
    else:
        merged = row

    merged = merged.sort_values(["valid_date", "model"]).reset_index(drop=True)
    merged.to_csv(output_csv, index=False)
    return float(value)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download the latest verifiable GFS forecast from NOAA AWS and append a daily AC score."
    )
    parser.add_argument("--lead-hours", type=int, default=120, help="Forecast lead hour to verify.")
    parser.add_argument(
        "--valid-cycle",
        type=int,
        choices=[0, 6, 12, 18],
        default=0,
        help="Verification cycle hour to score each day.",
    )
    parser.add_argument(
        "--valid-date",
        help="UTC verification date in YYYY-MM-DD format. Default: most recent date that can verify the requested lead.",
    )
    parser.add_argument("--download-dir", default="downloads")
    parser.add_argument("--climo-dir", default="climo")
    parser.add_argument("--climo-pattern", default="climo_%m%d.nc")
    parser.add_argument("--variable", default="z")
    parser.add_argument("--domain", choices=sorted(DOMAINS.keys()), default="NH20-80N")
    parser.add_argument("--output-csv", default="verification_history.csv")
    parser.add_argument("--model-name", default="GFS")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if args.valid_date:
        valid_dt = datetime.strptime(args.valid_date, "%Y-%m-%d").replace(
            hour=args.valid_cycle, tzinfo=timezone.utc
        )
    else:
        # Use the most recent day whose verifying analysis should already exist.
        now = datetime.now(timezone.utc)
        valid_candidate = now - timedelta(hours=6)
        valid_dt = valid_candidate.replace(
            hour=args.valid_cycle, minute=0, second=0, microsecond=0
        )
        if valid_dt > valid_candidate:
            valid_dt -= timedelta(days=1)

    forecast_run_dt = valid_dt - timedelta(hours=args.lead_hours)

    forecast_key = build_key(forecast_run_dt, args.lead_hours)
    analysis_key = build_key(valid_dt, 0)

    if not object_exists(AWS_BUCKET, forecast_key):
        found_run = latest_available_run(args.lead_hours)
        raise RuntimeError(
            "Requested forecast file not found on AWS.\n"
            f"Expected: s3://{AWS_BUCKET}/{forecast_key}\n"
            f"Latest available run with f{args.lead_hours:03d}: {found_run:%Y-%m-%d %HZ}"
        )

    latest_available_analysis_cycle(valid_dt)

    download_dir = Path(args.download_dir)
    forecast_path = download_object(
        AWS_BUCKET,
        forecast_key,
        download_dir / f"gfs_{forecast_run_dt:%Y%m%d%H}_f{args.lead_hours:03d}.grib2",
    )
    analysis_path = download_object(
        AWS_BUCKET,
        analysis_key,
        download_dir / f"gfs_analysis_{valid_dt:%Y%m%d%H}.grib2",
    )

    climo_path = pick_climatology_file(
        Path(args.climo_dir), valid_dt, pattern=args.climo_pattern
    )

    value = append_score(
        forecast_path=forecast_path,
        analysis_path=analysis_path,
        climatology_path=climo_path,
        variable=args.variable,
        output_csv=Path(args.output_csv),
        valid_dt=valid_dt,
        lead_hours=args.lead_hours,
        domain_name=args.domain,
        model_name=args.model_name,
    )

    print("Downloaded forecast :", forecast_path)
    print("Downloaded analysis :", analysis_path)
    print("Used climatology    :", climo_path)
    print(f"Appended {args.model_name} {args.lead_hours:03d}h score for {valid_dt:%Y-%m-%d %HZ}: {value:.3f}")


if __name__ == "__main__":
    main()
