# The initial regional queue contains 60 training and 20 reserve watersheds

27 December 2026 · Selection snapshot before final data verification

The [station registry](../../../configs/ngiab_regional/stations.csv) governs collection and assignments. The [selection ledger](selection.csv) records the initial decision for every gauge in `/data/CAMELS_US/basin_lists/list_507_OWP.txt`. Read `gauge` and `huc_02` as text to preserve leading zeros. Blank cells mean a value was unavailable or the check did not apply. A queue assignment records a plan. Publication of the inputs requires the [regional verification checks](../../../scripts/prepare_regional_ngiab.py).

## Screening retained 84 candidates for 80 places

The decision column records the first exclusion under the following rules. The coverage estimate was calculated in parallel for all 426 new gauges.

| Decision | Reason | Removed | Remaining |
|---|---|---|---|
| `prior_owp` | Existing OWP snow inventory, including earlier exclusions | 77 | 430 |
| `prior_coastal` | Earlier coastal registry | 4 | 426 |
| `owp_area` | No unique combination of complete tributaries matched the OWP area | 1 | 425 |
| `tag_outside` | Matched branches excluded the reach tagged by the gauge crosswalk | 170 | 255 |
| `partial_nexus` | Matched branches required a partial junction with multiple incoming reaches | 59 | 196 |
| `waterbody` | An upstream reach carried a waterbody identifier | 13 | 183 |
| `outside_size_band` | Fewer than 2 or more than 150 contributing divides | 23 | 160 |
| `polygon_area` | Polygon sum, polygon union and recorded area disagreed beyond tolerance | 2 | 158 |
| `coverage` | Lowest preliminary period coverage at or below 0.79 | 41 | 117 |
| `usgs_area` | Absolute drainage area difference above 5% | 20 | 97 |
| `off_terminal` | USGS point outside all selected terminal divides | 13 | 84 |
| `backup` | Four lowest coverage ranks among those 84 | 4 | 80 |

The upstream search used the national v2.2 fabric and [OWP branch matching](../../../src/neuralngen/distributed/camels.py) with relative tolerance 10⁻⁶ and absolute tolerance 10⁻⁶ km². A cut retained one reach or the whole junction. No retained networks shared a divide, reach or nexus ID with one another or with the 77 OWP and 23 coastal reference networks, including Carmel and Arroyo Seco. The polygon check used CONUS Albers and a tolerance of 0.001 m². Historical GAGES-II discrepancies flagged cases for review. The area decision used current USGS station metadata and the signed difference `100 × (fabric km² / (USGS mi² × 1.609344²) − 1)` before rounding.

## Preliminary coverage ranks candidates for retrieval

The local 15-minute USGS archive supplied discharge parameter 00060. Each hourly label needed exactly four nonempty, approved quarter-hour readings. The screen used the source clock and skipped unavailable or ambiguous annual records. It rounded each fraction to four decimals before taking the minimum.

| Coverage field | Start inclusive | End exclusive | Hours |
|---|---|---|---|
| `rough_train` | 2018-10-01 | 2022-10-01 | 35,064 |
| `rough_validation` | 2022-10-01 | 2023-10-01 | 8,760 |
| `rough_test` | 2023-10-01 | 2024-06-01 | 5,856 |

The lowest selected minimum was 0.8509. The highest backup minimum was 0.8459. The final UTC records must independently meet at least 80% coverage and have at least two distinct discharge values per period. The full collection starts 1 September 2018 for warm-up.

## Climate groups determine the reserve draw

Use the first matching CAMELS climate rule in table order. The selected networks span 24 states and 14 two-digit hydrologic regions. The training assignments cover 2,707 divides and the reserve assignments cover 951.

| Group | Rule | Train | Reserve | Backup |
|---|---|---|---|---|
| snow | `frac_snow` ≥ 0.40 | 7 | 3 | 1 |
| transition | `frac_snow` ≥ 0.20 | 9 | 3 | 0 |
| dry | `aridity` > 1.5 | 1 | 1 | 0 |
| winter_wet | `p_seasonality` < −0.5 | 8 | 3 | 1 |
| other | All remaining stations | 35 | 10 | 2 |

## Seed 101 reproduces the initial roles

The workstation records in `runs/ngiab_expansion/` follow `screen2.py`, `precheck.py`, cached monitoring locations, `plan.py`, `pick.py` and `queue.csv`. The initial screen assigned provisional roles. The final draw used every eligible site, ordered by descending minimum coverage across all climate groups. The ledger preserves the exact ordering of tied values in `coverage_rank`. The separate `queue_position` records the original processing order.

Run from the repository root to reconstruct the draw offline with Python's standard library.

```python
import csv
import random
from pathlib import Path

folder = Path("development_logs_and_review/verification/ngiab_regional")
with (folder / "selection.csv").open() as stream:
    rows = list(csv.DictReader(stream))
assert len({r["gauge"] for r in rows}) == len(rows) == 507
pool = sorted((r for r in rows if r["coverage_rank"]),
              key=lambda r: int(r["coverage_rank"]))
assert len(pool) == 84
rng = random.Random(101)
reserve = set()
for group, n in [("snow", 3), ("transition", 3), ("dry", 1),
                 ("winter_wet", 3), ("other", 10)]:
    ids = [r["gauge"] for r in pool[:80] if r["regime"] == group]
    reserve.update(rng.sample(ids, n))
for i, row in enumerate(pool):
    role = "backup" if i >= 80 else "reserve" if row["gauge"] in reserve else "train"
    assert row["decision"] == role
```

## Polygon intersections changed two training assignments

The initial draw used hydraulic connectivity and internal polygon closure. A second check intersected the full footprints in EPSG 5070. It found small areas where independent networks share part of a mapped polygon. The Virginia pair crossed the training and reserve boundary. The replacements below preserve all 20 reserve assignments and the relative order of the other training stations. The two highest ranked backups entered the training group before fitting or evaluation.

| Excluded training gauge | Intersecting gauge | Shared area (m²) | Training replacement |
|---|---|---:|---|
| 02178400, Tallulah River | 03500000 | 21,357.23 | 03180500, Greenbrier River |
| 02178400, Tallulah River | 03504000 | 32,199.09 | Same replacement |
| 03170000, Little River | 02056900, reserve | 28,409.02 | 14187000, Wiley Creek |

After the two polygon replacements, the proposed training group contained 2,662 divides and the reserve contained 951. The training group gains one winter wet watershed and loses one from the other category. The earlier screening lists contain 99 distinct identifiers across 77 OWP and 23 California networks because both include 11151300. The new polygons were also checked against those prior networks. Seven pairs within the updated registry share a boundary. All intersections have zero area. The two excluded weather subsets remain in their original staging directories and count toward storage.

## The production reader identified one flat outlet

Mad River above Ruth Reservoir (11480390) has zero channel bed slope at terminal reach `wb-3321940`. The production free-outfall condition requires positive bed slope at every terminal face. The source fabric and slope remain unchanged. Both remaining backups had a preliminary minimum coverage below 80%. We expanded the initial size screen for one replacement in the same state and snow fraction class. Salmon River at Somes Bar (11522500) has 258 divides, preliminary coverage of 99.87% or higher in each period, and positive slopes at all four outlet reaches. The [station registry](../../../configs/ngiab_regional/stations.csv) includes its USGS metadata and the original selection ledger preserves its earlier size exclusion.

The updated training set contains 2,888 divides. The 20 reserve stations and their 951 divides retain their initial assignments. We repeated the polygon and network checks against the earlier inventories. All 80 networks passed the terminal slope, area and intersection checks. Mad River retains its observations and weather cache for review outside the model manifest.

Redwood Creek at Orick (11482500) has two point-of-interest identifiers, 77978 and 18305, for `nex-3321733`. The geometry reader checks that all other fields including geometry, downstream reach, type and processing unit are identical before treating them as one junction. Both records remain in the national and subset files.

The [weather audit](weather.csv) lists the maximum and minimum over all divides and hours in each network. Each spatial column counts hours with a nonzero range across the divides in that watershed for the named variable. Each record has 50,400 hours. All 80 networks show spatial differences for both variables. There are 53 outlets with one terminal reach and 27 with two or more. The [collection procedure](../../../docs/distributed.md#each-ngiab-case-represents-one-upstream-network) defines the independent discharge checks required for publication.
