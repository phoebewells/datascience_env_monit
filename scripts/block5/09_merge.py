
"""09_merge.py — merge FLUXNET, MODIS and WorldClim data.

Environmental Monitoring and Data Analysis · Block 5 · University of Freiburg

Outputs:
    data/processed/site_static.csv
        One row per tower: WorldClim bioclimatic variables.

    data/processed/site_daily.csv
        One row per tower and day:
        FLUXNET daily measurements + MODIS NDVI/EVI
        + WorldClim monthly temperature and precipitation.

Join keys:
    Static: site_id
    Daily:  site_id + date
    Monthly climate: site_id + calendar month

Packages: pip install pandas numpy

Run: python scripts/block5/09_merge.py --student 33
"""

import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from block5_sites import get_my_sites, parse_args, say  # noqa: E402


args = parse_args("Merge FLUXNET, MODIS and WorldClim data")
sites = get_my_sites(args.student, args.sites)

EXT = Path("data") / "external"
OUT = Path("data") / "processed"
OUT.mkdir(parents=True, exist_ok=True)


def read_if(path):
    return pd.read_csv(path) if Path(path).exists() else None


# ---- 1. Static table: WorldClim bioclimatic variables -------------------------

static = sites.copy()

wc = read_if(EXT / "worldclim" / "worldclim_bio_my_sites.csv")

if wc is not None:
    static = static.merge(
        wc[["site_id", "BIO1", "BIO4", "BIO12", "BIO15"]],
        on="site_id",
        how="left",
        validate="one_to_one"
    )
else:
    say("WorldClim BIO file not found; static table contains site information only.")

static.to_csv(OUT / "site_static.csv", index=False)

say(f"site_static.csv: {len(static)} towers x {static.shape[1]} columns")


# ---- 2. Daily table: FLUXNET --------------------------------------------------

KEEP = [
    "TIMESTAMP",
    "TA_F",
    "SW_IN_F",
    "VPD_F",
    "P_F",
    "LE_F_MDS",
    "NEE_VUT_REF",
    "GPP_NT_VUT_REF",
    "RECO_NT_VUT_REF",
    "NEE_VUT_REF_QC"
]

parts = []

for zf in sorted(Path("data/raw").glob("*FLUXNET*.zip")):

    site = re.match(r"^[A-Z]+_([A-Z]{2}-[A-Za-z0-9]{3})_", zf.name)

    if not site or site.group(1) not in set(sites["site_id"]):
        continue

    with zipfile.ZipFile(zf) as z:

        dd = [n for n in z.namelist() if "FLUXMET_DD" in n]

        if not dd:
            say(f"No FLUXMET_DD file found in {zf.name}")
            continue

        with z.open(dd[0]) as f:
            df = pd.read_csv(
                f,
                na_values=[-9999],
                usecols=lambda c: c in KEEP,
                dtype={"TIMESTAMP": str}
            )

    df["date"] = pd.to_datetime(df.pop("TIMESTAMP"), format="%Y%m%d")
    df["site_id"] = site.group(1)

    parts.append(df)

if not parts:
    raise SystemExit("No FLUXMET_DD files found in data/raw.")

daily = pd.concat(parts, ignore_index=True)


# ---- 3. MODIS: interpolate 16-day observations to daily -----------------------

vi = read_if(EXT / "modis" / "modis_vi_my_sites.csv")

if vi is not None:

    vi["date"] = pd.to_datetime(vi["date"])

    vi_daily = (
        vi.set_index("date")
          .groupby("site_id")[["ndvi", "evi"]]
          .apply(lambda g: g.resample("D").mean().interpolate("time"))
          .reset_index()
    )

    daily = daily.merge(
        vi_daily,
        on=["site_id", "date"],
        how="left",
        validate="one_to_one"
    )

else:
    say("MODIS file not found; daily table will not contain NDVI/EVI.")


# ---- 4. Monthly WorldClim climate normals ------------------------------------

monthly_climate = read_if(
    EXT / "worldclim" / "worldclim_monthly_normals_my_sites.csv"
)

if monthly_climate is not None:

    # Check that there is only one row per tower and month
    monthly_climate["month"] = monthly_climate["month"].astype(int)

    if monthly_climate.duplicated(["site_id", "month"]).any():
        raise ValueError("Duplicate site_id/month combinations in WorldClim data.")

    # Extract calendar month from daily dates
    daily["month"] = daily["date"].dt.month

    # Join long-term monthly temperature and precipitation normals
    daily = daily.merge(
        monthly_climate[["site_id", "month", "tavg", "prec"]],
        on=["site_id", "month"],
        how="left",
        validate="many_to_one"
    )

    daily = daily.drop(columns="month")

else:
    say("WorldClim monthly climate file not found; tavg and prec not added.")


# ---- 5. Save ------------------------------------------------------------------

daily = daily.sort_values(["site_id", "date"])

daily.to_csv(OUT / "site_daily.csv", index=False)

say(
    f"site_daily.csv: {len(daily)} tower-days x {daily.shape[1]} columns\n"
    "    GPP/NEE/RECO: g C m-2 d-1; LE: W m-2.\n"
    "    MODIS NDVI/EVI: interpolated from 16-day composites.\n"
    "    WorldClim tavg: long-term monthly temperature normals (°C).\n"
    "    WorldClim prec: long-term monthly precipitation normals (mm/month)."
)
