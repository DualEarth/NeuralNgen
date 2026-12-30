# Thirty additional CAMELS watersheds have unassigned NGIAB cases

The [station registry](../../../configs/ngiab_additional/stations.csv) covers 17 states and 13 two-digit hydrologic regions. The 30 watersheds contain 3,345 contributing catchments, ranging from 2 to 280 per watershed. Each case uses the same four model inputs as the [original 80](../ngiab_regional/README.md). The original 60 training and 20 reserve assignments remain fixed. The source manifest labels the 30 new cases `unassigned`. The [expanded experiment](../../../configs/ngiab_regional_v2/split.json) assigns all 30 to training for that run.

## Station selection preserves the contributing area

Screening used the full 671-station CAMELS inventory. It excluded existing OWP, coastal and regional networks, including their upstream divides, flowpaths and nexus IDs. The search allowed 2 to 600 divides, positive terminal bed slopes and complete upstream branches free of mapped waterbodies. The [selection table](selection.csv) gives the preliminary minimum discharge coverage from local USGS quarter-hour files and the area from `camels_owp.txt`. Final acceptance used the USGS continuous records. Read gauge and hydrologic region codes as strings.

At each tagged junction, the [collector](../../../scripts/prepare_additional_ngiab.py) sums the area of the complete upstream network on each incoming reach. A unique set of branches must match the CAMELS OWP area within a relative tolerance of 10⁻⁶ or an absolute tolerance of 10⁻⁶ km². The selected outlet represents one incoming reach or the whole junction. The USGS station must lie inside its mapped watershed and the mapped area must be within 5% of the reported USGS area. The geometry checks use CONUS Albers (EPSG 5070) with an overlap tolerance of 0.001 m².

For 25 stations, the contributing network includes the hydrofabric gauge tag. At five junctions the tag lies on another tributary. The [spatial registry](../../../configs/ngiab_additional/spatial.csv) records both reach IDs for 02016000, 02108000, 09505200, 12040500 and 14222500. The [coastal spatial check](../../../scripts/check_coastal_geometry.py) requires the USGS point inside the selected terminal divide and within 110 m of its reach. Each of these five single-reach cuts matched the OWP area. The five distances range from 1.37 to 68.08 m. Across all 30 stations, the largest absolute difference from the USGS area was 3.989%. The registered outlet identifies the point where discharge is evaluated. The underlying national hydrofabric and its tags remain unchanged.

## Every gauge has at least 84% complete hours in each evaluation period

The [inventory](inventory.csv) reports each network, outlet, area and coverage. Each watershed has 50,400 hourly timestamps from September 1, 2018 through May 31, 2024 UTC. September 2018 provides 720 hours for initialization. The dates below label parts of the record using the original experiment calendar. The minimum refers to the lowest coverage among the 30 gauges in that period.

| Period | First UTC date | Last UTC date | Hours per gauge | Minimum coverage |
|---|---|---|---:|---:|
| Fitting dates | 2018-10-01 | 2022-09-30 | 35,064 | 88.430% |
| Validation dates | 2022-10-01 | 2023-09-30 | 8,760 | 85.559% |
| Test dates | 2023-10-01 | 2024-05-31 | 5,856 | 84.392% |

The [discharge check](discharge_check.csv) reconstructs hourly flow from 212 archived USGS responses. A complete hour requires approved, unqualified, finite, nonnegative discharge at UTC minutes 00, 15, 30 and 45. The mean in ft³/s is multiplied by 0.028316846592 to obtain m³/s. The resulting records contain 1,471,182 complete gauge hours out of 1,512,000 (97.30%). The other 40,818 hours remain missing. The independent calculation reproduced every missing hour. Its maximum absolute difference from the hourly files was 4.55 × 10⁻¹³ m³/s.

Each period requires at least 80% coverage and two distinct hourly discharges. Candidate 03213700 had 78.69% coverage on the test dates. Candidate 09480000 had one discharge value during those dates. The local records at 08202700 also showed constant discharge. These three gauges are outside the collection.

## The weather represents individual catchments

The NGIAB data preprocessor at revision `684e173` supplied the GeoPackage subset routines and fractional cell weights. The [Carmel workflow](../../../scripts/prepare_carmel.py) extracts elevation and slope from the national v2.2 hydrofabric and averages NOAA AORC v1.1 precipitation and air temperature over each divide. For each UTC hour starting at time *t*, precipitation comes from the accumulation ending one hour later and air temperature comes from *t*.

The [weather audit](weather.csv) covers 168,588,000 divide hours per field. The smallest number of hours with differences among divides was 3,726 for precipitation and 50,379 for temperature. The [offline checks](AUDIT.md) compare every aligned value to the archived divide series and reconstruct the discharge series independently.

## The collection has its own manifest

The local root is `/data/ngen/regional_additional/`. Use `manifest.json` to look up the case path by USGS ID under `unassigned`. Each `<gauge>/inputs/` contains the subset GeoPackage, original and aligned weather files and `case.json`. The gauge directory contains the observed discharge, metadata and raw responses. Files under `sites/` preserve the USGS location records used in selection. The [storage inventory](storage.csv) charges shared hard-linked AORC chunks to the first directory visited, so the additional row measures incremental disk use.

Run the offline checks from the repository root on the GB10. The first command checks the original national network, geometry, timestamps, observations, production reader and published inventory. The second rebuilds the three verification tables in this directory.

```sh
export PYTHONPATH="$PWD/src:$HOME/NGIAB_data_preprocess/modules"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
PREP=runs/carmel/prep-env/bin/python
"$PREP" scripts/prepare_additional_ngiab.py verify
"$PREP" development_logs_and_review/verification/ngiab_additional/audit.py
```

To populate a missing case from the registered inputs on this workstation, use `"$PREP" scripts/prepare_additional_ngiab.py all`. It stages each new case before publication and rechecks the complete registry before writing the collection manifest. It requires the original 80 regional cases, national fabric, CAMELS OWP area table and preparation environment. Retrieval of missing source files requires network access.
