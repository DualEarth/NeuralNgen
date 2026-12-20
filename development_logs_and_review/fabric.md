# NextGen data interfaces and review

The first distributed trainer uses a connected network, a pair of land attributes per divide and an hourly forcing grid. The code lives in [fabric.py](../src/neuralngen/distributed/fabric.py), [attributes.py](../src/neuralngen/distributed/attributes.py), [forcings.py](../src/neuralngen/distributed/forcings.py) and [terrain.py](../src/neuralngen/distributed/terrain.py). [data.py](../src/neuralngen/distributed/data.py) assembles these inputs for training and inference. The examples below assume a NeuralNgen installation. Install the `distributed` extra to read NetCDF. The separate `terrain` extra is needed only to calculate attributes from rasters.

## Development record

Times are UTC on 20 December 2026. Local checkouts and the national hydrofabric were read in place. Test writes used disposable files. No downloader, training run, hydrofabric table, reference repository or installed environment was modified for these checks.

### 19:56–20:00 — Review of the upstream code

| Checkout and revision | Files and behavior checked |
|---|---|
| NGIAB_data_preprocess `684e173f88b5478ad7b0a16d432227896919e801` | `modules/data_processing/graph_utils.py` builds directed connectivity and walks upstream. `gpkg_utils.py` selects related rows, including relationships between gauges, divides and flowpaths. `subset.py` controls the outlet cut. Multiple source records can represent one aggregate reach. |
| Same checkout | `modules/data_processing/create_configs.py` loads the v2.2 attributes and generates the LSTM configuration. `create_realization.py` and `modules/data_sources/config/catchment/lstm.yml` connect these inputs to the runoff component. `forcings.py` lines 124–145 and 545–618 establish the precipitation conversions and the final NGIAB file layout. |
| ngen `8ccd19bf26c7bfa12e8bae7d2b4996d5b2c3fa94` | `src/hydrofabric/GeoPackageHydrofabricSchema.cpp` and `GeoPackageHydrofabricReader.cpp` distinguish v2.2, v4 and the beta layout. `include/forcing/AorcForcing.hpp` lines 68–87 and `src/forcing/NetCDFPerFeatureDataProvider.cpp` lines 120–178, 314–378 and 558–618 specify the AORC naming conventions, time and data access. |
| Local HydroSHEDS technical documentation | `/data/hydrosheds/HydroSHEDS_TechDoc_v2_0_0.pdf`, July 2026, pp. 5–7 describes the v2 grid and vector products. ACA is upstream contributing area in km², ACC counts cells and DIR encodes the downstream direction. |

The local `/data/hydrofabric/conus_nextgen.gpkg` is a 4,596,146,176-byte v2.2 file with a projected divides layer in EPSG:5070. The inspection counted 831,777 divides, 828,288 flowpaths, 409,122 nexus records with 408,413 distinct IDs, 828,689 records in `flowpath-attributes` and 3,461,367 rows in `network`. Unfiltered joins against the latter can count a divide or a flux several times. Two sampled VPU files under `/data/hydrofabric/4/` contained divide polygons. The training adapter needs a complete reach network with channel properties.

### 20:00–20:05 — Network selection and validation

Use `flowpaths → nexus → flowpaths` as the directed graph. Accept `id/toid` in v2.2 and `flowpath_id/flowpath_toid` and `nexus_id/nexus_toid` in v4. Join the local divide on the actual `divide_id`. A numeric suffix carries no linking authority. Obtain the routing length in m from `Length_m` or `lengthm`, bottom width in m from `BtmWdth`, hydraulic bed slope in m/m from `So` and Manning's roughness from `n`. Both the hyphenated and legacy underscore forms of the flowpath attribute table occur in the checked data.

```python
from neuralngen.distributed.fabric import load_network

fabric = "/data/hydrofabric/conus_nextgen.gpkg"
network = load_network(fabric, outlet="wb-18913")
print(network.reach_ids)
print(network.downstream)
print(network.upstream_area_km2[-1])
```

The original outlet argument identified an observed **reach end**. The 20:29–20:34 extension below also supports a **nexus**. A recursive SQL query includes all of the selected ancestors. It uses a deduplicating union so that cycles terminate and the graph check can report them. A deterministic upstream-first traversal assigns an integer destination to every reach. Each destination lies later in the array except the terminal sentinel `-1`. For a standalone subset with a unique outlet one may omit `outlet`. A cut may retain the receiving nexus and an external downstream reach ID, which is how some NGIAB subsets represent the edge of their domain.

NGIAB can select by a receiving nexus. Several tributaries may enter that nexus. A reach-end observation can exclude a sibling that would be included by a nexus observation. Check the modeled location, observed drainage area and gauge metadata before training. A downstream junction gauge needs its own correct aggregation. Assigning its value to an arbitrary incoming reach biases training.

Incremental `divides.areasqkm` converts local runoff to lateral discharge. The upstream total is recomputed by summation along the graph. Using stored cumulative area at each divide would double-count upstream water. For instance, a fixture with two upstream local areas 10 and 20 km² and one downstream local area 15 km² drains 45 km². Its downstream lateral source still covers only 15 km². For a single terminal reach the stored outlet total is checked at relative tolerance 10⁻⁶. Disagreement emits a warning to investigate, with no implicit correction of area or discharge.

The loader opens a SQLite read-only URI, disables trusted schemas and reads in a transaction. Selection tables are connection-local. No SQL extension is loaded. Only projected fields, identifiers and selected relationships enter the Python graph. Identical repeated hydraulic projections and identical repeated nexus links are permitted. Conflicting links or parameters, duplicate reach IDs, missing divides, conflicting divide references, missing nexuses, loops, multiple outlets, unsupported lake references, flagged interbasin transfers, invalid numbers and nonpositive widths, lengths, areas or roughness fail validation. Interior reaches can have a flat bed. The training and inference boundary condition needs a positive slope at every terminal face.

### 20:05–20:10 — Provider mapping and NGIAB hourly forcing

The canonical CSV columns are `divide_id,elev_mean,slope_mean`. Their units are m for elevation and m/km for mean surface slope. GeoPackages store the same rows in the `divide-attributes` table. Both paths validate the requested records, maintain string IDs including leading zeros and return a DataFrame in network order. Extra records outside the selected catchment are allowed. Duplicate records for a requested divide and missing or nonfinite attribute values are errors.

```python
from neuralngen.distributed.attributes import NGIAB_V22, load_attributes

attributes = load_attributes(fabric, network.divide_ids, NGIAB_V22)

# Illustrative provider fields for a local export in cm and m/m.
mapping = {
    "elev_mean": {"column": "dem_cm", "factor": 0.01},
    "slope_mean": {"column": "local_grade", "factor": 1000},
}
replacement = load_attributes("provider.csv", network.divide_ids, mapping)
```

Copy a provider mapping into the case JSON field `mapping`, and set `attributes` to its path. A canonical CSV needs no mapping. A plain string value maps a column already in the required units. The two feature names are fixed by the local OWP-compatible LSTM. The future OWP provider schema and crosswalk still need confirmation. Switching data sources can change the distribution even when units agree. Check or refit normalization and evaluate on independent observations before deploying a replacement.

The explicit `NGIAB_V22` mapping reproduces the clone's `_get_model_attributes` and `_make_lstm_config`. It converts `mean.elevation` by 0.01 and `mean.slope` by `tan(radians(value)) * 10` because that producer encodes the angle from a vertical scale in cm and horizontal distances in m. A conventional slope angle uses `degrees=True` with the default multiplier 1000. For terrain pixels the nonlinear conversion occurs **before** spatial averaging. Separate channel bed slopes always stay in m/m.

```python
from neuralngen.distributed.forcings import load_forcings

times, forcing = load_forcings("forcings.nc", network.divide_ids)
assert forcing.shape == (len(network), len(times), 2)
```

The NetCDF output is float64 in `[divide, hour, feature]` order and the timestamps are timezone-naive UTC. Select by exact one-dimensional `ids`. Require consecutive whole hours and identical times for each selected divide. Accept NGIAB's repeated two-dimensional `Time` or the older shared time axis. In `write_outputs`, the upstream datetime cast before division by 10⁹ depends on xarray's datetime resolution. The adapter checks the actual cadence and never repairs the clock silently. Non-Gregorian calendars fail. Masked, NaN or infinite selected values, negative precipitation and nonpositive Kelvin values also fail.

Read `APCP_surface` as the one-hour precipitation amount in mm or kg/m². When that field is absent, multiply `precip_rate` in mm/s by 3600. Read `TMP_2maboveground` in K. Unit strings are checked when present, and a legacy variable without metadata takes the ngen convention. Packed values use netCDF4 scaling and masks. When both precipitation fields exist, APCP takes precedence. The checked legacy file `ngen/data/forcing/cats-27_52_67-2015_12_01-2015_12_30.nc` contains two precipitation series that differ after conversion. The adapter avoids mixing them across gaps. A source that was interpolated earlier by NGIAB needs separate provenance review.

Reads are grouped in blocks of 64 requested divides. The final array still occupies 16 bytes per divide-hour before any training tensors or solver state. The current target is a connected catchment or regional subset. Continental training would require a separately validated partition and boundary-flow scheme.

### 20:09–20:13 — Independently prepared terrain and fabric identity

The local `north-america_ACA_1s_v2r0.tif` was downloading during development. The program did not read it. ACA includes the contributing cell itself and its upstream drainage. It cannot supply either LSTM terrain feature or a local divide area. Filename tokens ACA, ACC and DIR are guarded in the terrain adapter. A renamed or unlabelled raster requires source verification. The examples below require a documented elevation layer and a documented local slope layer. The file names and units are illustrative placeholders.

```python
from neuralngen.distributed.terrain import terrain_attributes

terrain = terrain_attributes(
    fabric,
    network.divide_ids,
    "local_elevation.tif",
    "local_slope.tif",
    elevation_unit="m",
    slope_unit="degrees",
)
terrain.to_csv("attributes.csv", mode="x")
```

The helper decodes GeoPackage polygon or multipolygon geometry with its spatial reference. It validates the WKB header, envelope offset and SRS. Each north-up single-band grid has its own transformation, resolution and extent. Local windows of at most 128 × 128 cells bound intersection memory. Clip boundary cells to the polygon, account for holes, then weight overlap by area measured in EPSG:6933. Apply band scale and offset and convert to canonical units. Accept elevation in m or cm, and grade in m/km, m/m, percent or ordinary degrees. Reject contradictory band units. Missing grid coverage, nodata or nonfinite values with positive overlap beyond the numerical tolerance of 10⁻¹⁰ are errors. There is no interpolation or filling with a basin mean.

This method approximates projected edges by the straight segments between transformed vertices. It was checked on small CONUS divides. Antimeridian crossings, polar geometries, coarse grids at very large extents, nonstandard GeoPackage extensions, rotated grids and vertical datum conversion remain outside the verified use case. An independently computed slope raster needs its own resolution, smoothing and unit documentation. This implementation derives no slope from the DEM.

A second fabric can reuse a divide ID for different land. `check_divides(path, network)` compares local area at relative tolerance 10⁻⁶ and exact downstream nexus for all requested records in an external GeoPackage that provides `divides`. The beta layout can recover the nexus through `flowpaths`. Training invokes this check when attributes come from another file. For instance, `cat-11224` maps to `nex-11225` in both the checked legacy gauge file and the national file, yet its local area changes from 3.9748522455 to 7.8183002475 km². The cross-file join is rejected. Area and nexus agreement is a necessary sanity check. It cannot establish geometric identity. CSV, standalone attribute tables and forcing exports need a common hydrofabric release or a separately verified crosswalk.

### 20:13–20:17 — Hardening and verification

Added an early multiple-outlet check before materializing all reach objects in Python. Calling `load_network` with no outlet on the national file produced an actionable error in about 0.87 s in one local warm-cache run. This timing is illustrative. Also checked the channel table nexus link where supplied, added validation for missing geometry metadata and tested across the 64-row NetCDF read boundary.

| Read-only check | Result |
|---|---|
| National v2.2, `wb-18913` | Nine reaches, 81.64462461524035 km² cumulative area. The reported outlet total agrees. Nine finite NGIAB attribute pairs were extracted. |
| National v2.2, `wb-19490` | Six reaches, 66.6092095376943 km² in the selected closure. The reported total is 96.13505969969782 km². The difference equals 29.525850162003525 km² from another reach, `wb-19621`, entering the same nexus. The diagnostic fired. |
| National v2.2, `wb-18826` | Explicit lake-routing rejection. |
| `ngen/data/gauge_01073000/gauge_01073000.gpkg` | Five reaches, 31.656146462971474 km² cumulative area. A cut at `wb-11223` warns about 18.9035991181 versus 24.3575959050 km². |
| `ngen/test/data/routing/gauge_01073000_hfv4.gpkg` | Three reaches ending at `fp-6597`, 31.698449699142763 km² cumulative area. |
| `ngen/data/gauge_01073000/forcing.nc` | 5 × 720 × 2 values, 2015-12-01 00:00 to 2015-12-30 23:00 UTC. Rate fallback produced 0–5.38758016 mm/h. Temperature spanned 266.75–287.61 K. |
| Constant placeholder rasters over all three successful network geometries | All 9 + 5 + 3 divide polygons recovered 200 m from 20,000 cm and 20 m/km from 0.02 m/m. These checks validate geometry and units only. |

Run the portable checks from NeuralNgen with `test` and `terrain` extras installed.

```bash
python -m pytest -q -W error tests/test_distributed_fabric.py tests/test_distributed_forcings.py tests/test_distributed_terrain.py
ruff check src/neuralngen/distributed/{fabric,attributes,forcings,terrain}.py tests/test_distributed_{fabric,forcings,terrain}.py
```

The network, attributes and NetCDF run passed 39 tests under Python 3.10.20, SQLite 3.51.2, NumPy 2.2.5, pandas 2.3.3 and netCDF4 1.7.2. The six terrain tests passed in a separate GIS-capable environment with rasterio 1.4.4, Shapely 2.1.2 and pyproj 3.7.1. All seven files passed Ruff. Optional modules use pytest dependency skips, so check the skip count when reproducing. A first attempt to mix GIS libraries across environments failed on an incompatible PROJ database. The successful terrain run used the GIS interpreter with its matching PROJ data.

The fixtures exercise deterministic confluences, ancestor cuts, schema aliases and beta references, repeated and conflicting rows, invalid hydraulic input, graph cycles, area warnings, external-fabric identity, explicit unit conversions, missing data, packed variables, timestamp origin and alignment, independent projections, fractional cell overlaps, holes, subpixel polygons and multiple raster windows. The relational `write_example_gpkg` helper is intentionally geometry-free and refuses to overwrite a file. Terrain tests provide their own temporary polygons and metadata. No observed discharge was needed to establish these interface checks.

### 20:18 — Producer compatibility check

The NGIAB checkout pins xarray 2024.2.0 in `pyproject.toml`. Its `tests/test_forcings_regression.py` checks actual Unix seconds. The four initial timestamps in the portable NeuralNgen fixture match that regression sequence. As a separate experiment, applying the expression from `write_outputs` to four consecutive hours beginning 2018-10-01 in the local NeuralNgen environment with xarray 2025.4.0 yielded `[1, 1, 1, 1]` seconds. In that environment the cast to seconds already produced second-resolution integers before the additional division. This experiment exercised only the timestamp expression. The full NGIAB exporter in its pinned environment was outside this test. Keep preprocessing dependencies isolated, and check any upgraded producer against its own timestamp regression. NeuralNgen will reject such a malformed file.

### 20:22–20:29 — National network audit

The counts below refer to the local `/data/hydrofabric/conus_nextgen.gpkg` snapshot. They describe topology and source metadata eligibility. Field performance, available gauge records, data licensing, model calibration and forcing coverage require separate evaluation.

**Method.** Used a read-only SQLite connection and transient, indexed projections of `flowpaths`, `nexus`, `divides`, `flowpath-attributes` and `divide-attributes`. Removed only identical projected links and hydraulic rows. Each original flowpath `fid` from 1 through 828,288 became one dense graph index. Independently traversed incoming counts from all headwaters, propagating each reach's contributing count, sum of local areas, minimum length and invalid-input flags to its receiver. The five unresolved indices were checked explicitly as cycles. Grouped terminal faces by actual receiving nexus ID for the later nexus audit. A separate streaming geometry pass decoded batches of 1,024 divides in the GIS environment. The largest graph audit process used about 125 MiB high-water resident memory excluding the operating system cache. No permanent index, copied hydrofabric or derived dataset was retained.

| Item | Finding |
|---|---|
| Flowpaths and divides | All 828,288 reaches have distinct IDs and distinct divide references. 122 references have no polygon and `has_divide=0`. The 3,611 polygons without a flowpath are 2,514 coastal and 1,097 internal. |
| Terrain and attributes | All 831,777 polygons have valid GeoPackage headers, EPSG:5070 references, valid nonempty polygonal shapes and positive planar areas matching `divides.areasqkm` to relative tolerance 10⁻⁶. The 830,357 static attribute rows contain finite `mean.elevation` and `mean.slope` values in the expected ranges. All 1,420 missing static records belong to polygons without flowpaths. |
| Connectivity | 709 surplus nexus records describe repeated links. There are zero contradictory nexus receivers, zero reach/nexus ID collisions and zero dangling nonterminal receivers. A total of 213,986 reaches receive two or more tributaries. The maximum is 33. Multiple tributaries are supported. |
| Cycles | `wb-19437 → wb-19438 → wb-19439 → wb-19437` and `wb-1102857 → wb-1102858 → wb-1102857`. Directly loading one outlet in each loop reproduced the cycle rejection. |
| Channel attributes | 401 surplus rows across 400 reaches collapse to identical channel projections. Every reach has a channel row with matching downstream ID. No length, bed width or Manning coefficient is missing or nonpositive. Lengths range from 1.236 m to 95.831 km. |
| Lakes, slope and overlaps | 5,408 distinct waterbody reaches, one also lacking a local divide. The sole missing slope is at `wb-2142705`. No negative slopes. The 8,466 raw zero-slope rows represent 8,462 distinct reaches. Flat interior cells are allowed. Case loading requires a positive slope at **every** free outlet. |
| Local area | On 98 reaches, `flowpaths.areasqkm` and `divides.areasqkm` differ by more than 10⁻⁶ of the larger area. On `wb-2855823` the flowpath reports 9.8514 km² and the polygon measures 0.002700 km². The polygon agrees with the divides table. Continue using divides area for local runoff and verify the release before using these sites. |

Eligibility is evaluated for **each possible outlet**, since one excluded upstream feature affects many downstream training locations. The following rows are sequential exclusions so that overlaps count once. The nexus column uses the explicit selection added at 20:30–20:33.

| Filter | Reach cuts | Nexus cuts |
|---|---:|---:|
| Initial distinct IDs | 828,288 | 408,413 |
| No incoming flowpath | 0 | 3,611 |
| Any upstream waterbody, including the terminal reach | 56,875 | 53,666 |
| Missing local divide after prior exclusions | 365 | 283 |
| Missing bed slope after prior exclusions | 30 | 29 |
| Cyclic topology | 5 | 5 |
| Any flat terminal face among remaining cuts | 4,363 | 2,742 |
| **Passing the structural and free-outfall checks** | **766,650** | **348,077** |

Of 16,605 reaches entering explicit terminal nexuses, 15,582 pass the above filters. Among all eligible reach cuts 122,372 raise the cumulative-area warning, including 102,714 that disagree by more than 5% of the larger area. For 460 eligible cuts one or more local flowpath areas differ from the polygon record. A matched outlet total alone cannot validate every local area. Among the 348,077 eligible nexus cuts, 172,260 have more than one incoming branch.

**Numerical cost risks.** Source lengths below 50 m occur on 336 reaches, and 1,042 lengths fall below 100 m. Of the eligible reach cuts, 1,018 contain a reach shorter than 50 m and 2,873 contain one shorter than 100 m. These cells can constrain the whole solver's Courant step. There are 41,075 distinct slopes above 0.1 m/m and 82 eligible reach outlets with positive slope below 10⁻¹⁰ m/m. Check roughness, grade, channel geometry and boundary assumptions at extremes. No undocumented clipping or slope floor was introduced.

**Data-access fix.** All 14,113 terminal nexus IDs point to the external receiver `wb-0`. Giving that sentinel as an outlet initially caused SQL to select 828,283 reaches before the Python validity check. A controlled measurement stopped at the selection table before constructing those objects. It took about 2.6 seconds and 126 MiB of temporary writes. The reader now checks existence and ID type before recursion. The same input failed in about 0.23 seconds with no selection table. A regression fixture confirmed that an invalid sibling branch is never examined for this nonexistent outlet.

**Access limits.** The four network tables have no source indexes on the join IDs. SQLite's plan uses automatic covering indexes in recursion and scans the source for projections. Trials with 64 MiB memory mapping and 48 MiB caches produced no repeatable timing improvement. Memory-backed temporary tables saved about 43 MiB of temporary writes in a valid load with negligible speed benefit and a larger memory footprint. Kept SQLite's default memory policy. Load the network once per case. A large many-outlet campaign should use prepared subsets or a separately versioned, validated indexed projection. Do not rebuild a catchment from the national file for each training window.

### 20:29–20:34 — Reach and nexus interpretation

The full audit counted 17,639 nonempty gauge assignments on 17,238 reaches, with 17,638 distinct gauge strings. Gauge `02408000` appears on two reaches. Every recorded `gage_nex_id` equals the branch's downstream nexus and 14,046 assignments have sibling inflows there. Among 13,554 assignments passing the reach-cut filters, 3,441 have an outlet-area warning. In 2,335 cases the discrepancy exceeds 5% and all 2,335 have a sibling inflow.

Of the 11,363 assignments where both cuts are structurally eligible, the assigned flowpath's reported drainage area agrees with both cuts in 2,328 cases, only the reach in 6,002, only the nexus in 1,146 and neither in 1,887. Matching uses relative tolerance 10⁻⁶. These counts justify explicit selection by exact ID and an independent gauge-location check. Inferring the intended location from a matching numeric suffix, the existence of a nexus reference or a reported area can misassign a hydrograph.

The revised `load_network` accepts an exact flowpath ID or an exact nexus ID. It rejects collisions across those namespaces. A nexus query seeds every flowpath directly entering that nexus, then traces its ancestors. Its downstream receiver is excluded. The network permits several terminal faces only when all share one exact nexus. Conflicting downstream targets remain invalid. A terminal face can appear before another branch's headwater in the ordered array, so inspect **all** downstream indices to find the outlet contributions. In a multi-branch cut a stored flowpath total can already contain some siblings. The sum of those reported totals is unsuitable as a reference.

```python
from neuralngen.distributed.fabric import load_network

fabric = "/data/hydrofabric/conus_nextgen.gpkg"
network = load_network(fabric, outlet="nex-18825")
faces = [i for i, target in enumerate(network.downstream) if target == -1]
areas = network.upstream_area_km2
nexus_area_km2 = sum(areas[i] for i in faces)
print(nexus_area_km2)
```

For gauge assignment `01208990` the seven selected reaches end at `wb-18842`, `wb-18843` and `wb-18824`. Their independently accumulated areas are 3.8488500945, 4.7614502835 and 45.0585009270 km². Their combined 53.6688013050 km² matches both the reported total on `wb-18824` and the downstream reach `wb-18825` total minus its local area, 58.4865005850 − 4.8176992800 km². Selecting `wb-18824` alone produces five reaches and the expected warning. A six-hour synthetic pulse on the nexus network gave 59,035.68144 m³ lateral input, 25,896.94781 m³ integrated outlet flow, 33,138.73363 m³ final storage and a maximum interval residual of 1.10 × 10⁻¹¹ m³. The three terminal discharges were summed once. The measurement tests topology and balance. Observed gauge flow was not used.

Also verified all three nexus IDs in each local ngen gauge fixture. The older `nex-11224` includes four reaches, three terminal faces and 27.6812942175 km². The v4 `nex-6596` selects three reaches draining 31.6984496991 km². On the national fabric the largest eligible nexus cut, `nex-1801637`, loaded 2,941 reaches, 18,822 numerical cells and six terminal faces in about 1.8 seconds.

### Scale measurements

The national inventory contains 15,170 eligible reach cuts with at least 100 reaches, 1,705 with at least 500, and 447 with at least 1,000. The corresponding nexus counts at 100 and 1,000 are 15,283 and 456. The following are illustrative local CPU measurements. The file was already in the OS cache. Storage counters reported zero physical bytes fetched, while logical reads for the network and attributes combined ranged from about 4,976 to 5,351 MiB for these reach cuts. Results on cold or remote storage can be substantially slower.

| Outlet | Reaches | Numerical cells | Area (km²) | Load network (s) | Map attributes (s) | Forward 6 h (s) | Solver steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| `wb-247603` | 128 | 658 | 1,143.3001 | 1.354 | 0.093 | 0.045 | 224 |
| `wb-1539695` | 511 | 3,240 | 4,989.5999 | 1.414 | 0.090 | 0.079 | 209 |
| `wb-1540728` | 2,898 | 18,620 | 24,802.9600 | 1.461 | 0.097 | 1.007 | 466 |

The 128-reach load is the median of three runs. Other values are individual measurements. These cuts have no cumulative-area warning and all requested NGIAB attribute pairs were finite. Forward timing used one PyTorch CPU thread with inference mode, 1,000 m maximum cell length, dry initial state and six hourly local runoff depths of 0.10, 0.25, 0.50, 0.25, 0 and 0 mm, converted to m³/s by multiplying by each local km² and dividing by 3.6. Across the three cuts the maximum hourly balance residual was below 2.6 × 10⁻⁹ m³. Timings exclude LSTM inference, gradients and initialization. A full year of two float64 input features for the 2,898-reach case alone occupies about 387 MiB. These examples provide no guarantee of a practical training rate or stable long-term behavior under floods.

The sentinel regression and nexus changes brought the focused network and attribute suite to 34 tests, all passing with warnings treated as errors. The new tests cover direct and inherited terminal areas, interleaved outlet indices, repeated links, absent tributaries, conflicting IDs, cycles, nonunique destinations, beta schemas and common-terminal subsets.

### 20:35–20:41 — Compound channel metadata and bank slope audit

The preceding routing timings and six-hour balances used rectangular sections. The subsequent geometry extension leaves the constructor compatible with those networks. `Network.section` is optional. A nonempty `CompoundSection` follows `reach_ids` and supplies the following immutable vectors.

| Member | Source | Meaning |
|---|---|---|
| `bankfull_depth_m` | `Y` | Bed to bankfull stage, m |
| `top_width_m` | `TopWdth` | Main channel surface width at bankfull, m |
| `floodplain_width_m` | `TopWdthCC` | Total section width at floodplain stage, including the main channel, m |
| `floodplain_n` | `nCC` | Overbank Manning roughness |

The reach retains its own `BtmWdth`, `So` and `n`. The section requires finite positive values aligned to every selected reach. Bankfull width must exceed bed width. The total floodplain width must reach or exceed bankfull width. A source table with a `Y` column must include all three additional section columns. Missing or malformed values on a selected reach fail the load. If present, `ChSlp` must be positive and explain the supplied span `TopWdth - BtmWdth` under either the run/rise or rise/run convention. The check uses 10⁻⁵ relative and 10⁻⁶ m absolute tolerance. The raw slope cannot override the supplied depth and widths. A nearly vertical bank retains its actual small positive span.

The full CONUS audit checked all 828,689 source rows. The largest absolute difference between `TopWdth - BtmWdth` and `2 × Y × ChSlp` was 7.11 × 10⁻¹⁵ m, establishing that this file uses horizontal run per unit vertical rise. The implied units of `Y` are metres from the widths and dimensionless side slope. Every source row passed the geometry constraints. Including the extra fields leaves 828,288 unique hydraulic records and no additional duplicate conflicts. The counts in the preceding network census remain applicable.

The initially considered formula `(TopWdth - BtmWdth) × ChSlp / 2` assumes the opposite convention. On this national file it would place 13,613 distinct reaches below 1 cm and 10,500 above 10 m of bankfull depth. The extreme values illustrate the failure.

| Reach | Bed width (m) | Bankfull width (m) | ChSlp | Depth under opposite convention (m) | Supplied Y (m) |
|---|---:|---:|---:|---:|---:|
| `wb-16638` | 22.11178792 | 22.11181232 | 0.00001158283 | 1.4133 × 10⁻¹⁰ | 1.053409 |
| `wb-1795126` | 178.094802 | 241.438044 | 6.868213 | 217.52745 | 4.611333 |

The actual source depths span 0.2700–4.6113 m. There are 3,418 unique reaches exactly at the 0.27 m lower endpoint, including `wb-10001`. All unique reaches have `TopWdthCC = 3 × TopWdth` and `nCC = 2 × n` to relative tolerance 10⁻⁶. These fixed ratios suggest parameterized floodplain proxies. They do not establish local surveyed cross sections. No supplied value was clipped, inverted, filled or smoothed. The 59-reach `wb-16638` cut loaded successfully with its narrow bank span intact.

Both the five-reach legacy `ngen/data/gauge_01073000` sample and the three-reach `ngen/test/data/routing/gauge_01073000_hfv4.gpkg` sample contain top widths and `ChSlp` but lack `Y`. Their two possible slope interpretations would produce depth ranges of 0.477–0.742 versus 1.035–3.389 m and 0.458–2.211 versus 0.260–0.383 m, respectively. The adapter cannot infer which convention applies from those columns alone. It preserves the rectangular channel for an entire table lacking `Y`. Both samples and the geometry-free training fixture still load with `section=None`.

Additional successful section checks included the nine-reach `wb-18913` domain with depths of 0.347–0.681 m, seven-reach `nex-18825` with 0.348–0.623 m, the three reach cuts of 128, 511 and 2,898 channels and the 2,941-reach cut at `nex-1801637`. A warm-cache geometry load took about 1.4–1.5 s for the three reach cuts and 1.8 s for the large nexus. These are data extraction times. Solver timing with compound storage requires a separate measurement.

The focused network and attribute suite now passes 49 tests, including both side slope conventions, absent side slope with supplied geometry, missing bankfull depth column, malformed values, subsetting, immutable vectors, near-vertical banks, inconsistent widths and shape checks on direct constructors. All 14 forcing tests also passed with warnings treated as errors.

## HydroSHEDS BAS inspection

22:31–22:33 UTC on 20 December 2026.

Inspected `/data/hydrosheds/north-america_BAS_1s_v2r0.gpkg` in SQLite read-only and query-only mode. The file has one user feature layer, `north_america_BAS_1s_v2r0_BETA`. It uses `Shape` multipolygons in EPSG:4326 with an R-tree index. The metadata and data-column description tables have no rows. The field definitions below follow the local `/data/hydrosheds/HydroSHEDS_TechDoc_v2_0_0.pdf`, page 7, section 4 and Table 3. The source calls BAS a beta product. These findings apply to this file.

Counted every row and profiled each attribute without loading the polygon coordinates. There were **11,908,266 features**. All four hydrologic fields had that many non-null values.

| Column | SQLite declaration | Observed values | Interpretation |
|---|---|---|---|
| `OBJECTID` | INTEGER | 1 to 11,908,266 | GeoPackage primary key |
| `Shape` | MULTIPOLYGON | EPSG:4326 | Geometry of the local drainage unit |
| `HYBAS_ID` | MEDIUMINT | 1 to 11,908,266 | HydroSHEDS sub-basin identifier. Matched `OBJECTID` in every row of this file. |
| `STRM_ID` | MEDIUMINT | −1 to 11,558,529 | Identifier of the associated HydroSHEDS reach. All 11,558,529 positive IDs matched `HYBAS_ID`. The remaining 349,737 were −1. |
| `UPSTREAM_ACC` | DOUBLE | 1 to 4,406,800,119 | Total upstream cell count at the downstream end. Use 64-bit integers if converting to an integer type. |
| `UPLAND_SKM` | DOUBLE | 0.0001156768 to 3,181,270.5 | Total contributing watershed area in km² at the downstream end |

Do not join on −1. The technical documentation describes lumped coastal areas without a corresponding river reach. This check distinguishes missing links, without independently classifying each polygon. BAS alone has no downstream stream ID, bed slope, length, roughness, bankfull geometry, terrain elevation, mean surface slope, soil or land use. The stream-link and catchment IDs belong to HydroSHEDS, with no NextGen identifier in this file.

Use the native NextGen polygons and `areasqkm` for incremental OWP runoff. If comparing delineations, overlay polygons in a suitable equal-area projection and review many-to-many coverage, outlets and drainage boundaries. Compare `UPLAND_SKM` with cumulative modeled upstream area only at a verified common location. It cannot be summed as a local area. Use actual terrain elevation and slope products to derive `elev_mean` and `slope_mean` over the NextGen divides. Neither BAS nor the ACA and ACC rasters in the same directory provide those predictors directly. No downloaded source was modified.

The aggregate took 74.81 s on this workstation at idle I/O priority. The essential SQL can be repeated on a read-only connection.

```sql
SELECT count(*), count(UPSTREAM_ACC), min(UPSTREAM_ACC), max(UPSTREAM_ACC),
       count(UPLAND_SKM), min(UPLAND_SKM), max(UPLAND_SKM),
       count(HYBAS_ID), min(HYBAS_ID), max(HYBAS_ID),
       count(STRM_ID), min(STRM_ID), max(STRM_ID),
       sum(STRM_ID = -1), sum(STRM_ID > 0), sum(STRM_ID = HYBAS_ID),
       sum(HYBAS_ID = OBJECTID), sum(UPSTREAM_ACC < 1), sum(UPLAND_SKM <= 0)
FROM north_america_BAS_1s_v2r0_BETA;
```

## Local area conflicts in the national fabric

At the three-hour review, compared the local area fields in `/data/hydrofabric/conus_nextgen.gpkg`. The following read-only query lists affected records in decreasing relative discrepancy. The join of flowpaths to divides on divide_id has 828,166 records in this vintage.

```sql
SELECT f.id, f.divide_id, f.toid, f.areasqkm, d.areasqkm,
       f.tot_drainage_areasqkm, d.tot_drainage_areasqkm,
       f.vpuid, d.vpuid, fa.waterbodyid, fa.gage
FROM flowpaths f
JOIN divides d ON d.divide_id = f.divide_id
LEFT JOIN "flowpath-attributes" fa ON fa.id = f.id
WHERE abs(d.areasqkm - f.areasqkm) > 1e-6 * d.areasqkm
ORDER BY abs(d.areasqkm - f.areasqkm) / d.areasqkm DESC;
```

| Relative difference above | Distinct reaches |
|---|---:|
| 0.0001% | 98 |
| 0.001% | 96 |
| 0.01% | 96 |
| 0.1% | 86 |
| 1% | 68 |
| 10% | 45 |
| 100% | 2 |

Five have non-null gauge fields. Three pairs cancel at their receiving junctions, including differences of about +0.8154 and −0.8154 km² at nex-1332943. The largest examples deserve a manual overlay check. At wb-1324378 the corresponding divide reports 0.00360008 km² and the flowpath reports 6.14520 km². Their stored cumulative areas agree. This case has an upstream lake and is outside the router's current scope.

Loaded the 98 geometries via the terrain module's polygon reader in the native NAD83 / Conus Albers CRS. Compared `polygon.area / 1e6` with both fields. At relative tolerance 10⁻⁶, all 98 agreed with the divide area and none with the flowpath area. The loader now warns once per selected network for invalid or conflicting non-null flowpath areas, giving the count and first example. It consistently uses the divide footprint to convert local depth to volume. No records in the source were changed.

See the [follow-up review](distributed_review.md) for the companion input and connectivity fixes.
