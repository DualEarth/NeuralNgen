# Three reserved watersheds extend beyond the training terrain ranges

This post hoc diagnostic links the [20 reserved watersheds](../../../configs/ngiab_regional/stations.csv) to the [completed NGIAB evaluation](../ngiab_result/README.md). The [station table](terrain.csv) uses eight-digit USGS identifiers. The test period spans October 2023 through May 2024.

## The 2,888 training divides define the reference ranges

The [script](check_terrain.py) joins each divide to its terrain record by divide ID in the v2.2 GeoPackage. It multiplies `mean.elevation` by 0.01 to obtain metres and multiplies the tangent of `mean.slope` in degrees by 10 to obtain m/km. The minima and maxima across 60 training networks match the selected export within relative tolerance 10⁻¹². Mean elevation ranges from 18.7862 to 2,902.2380 m. Mean slope ranges from 3.7449 to 664.8981 m/km.

For each variable, count divides strictly below or above the training range. Divide their summed local polygon area by total watershed area to obtain each area fraction. The `outside` columns take the union of these sets, counting each divide once. The CSV stores fractions from zero to one. The table below gives percentages.

The test columns use the archived hourly gauge pairs. Nash–Sutcliffe efficiency (NSE) equals one minus the sum of squared errors divided by the sum of squared deviations of observed flow from its mean. Signed volume bias equals 100 times the ratio of summed simulated to observed flow minus 100. Positive values indicate excess simulated flow.

## Two snow watersheds exceed the elevation ceiling across most of their area

| Watershed | USGS | Divides outside either range | Area outside | Test NSE | Volume bias |
|---|---|---:|---:|---:|---:|
| Bull Lake Creek, WY | 06224000 | 42 of 53 | 77.04% | −0.114 | −33.15% |
| Dinwoody Creek, WY | 06221400 | 24 of 28 | 81.38% | −0.296 | −31.27% |
| South Fork Black Creek, FL | 02245500 | 2 of 35 | 4.84% | −1.071 | −40.38% |
| Little Bighorn River, MT | 06289000 | 0 of 59 | 0.00% | −15.686 | +185.26% |

The two Wyoming watersheds contain all 66 divides above the training elevation maximum. In Florida one divide fell below the elevation minimum and another below the slope minimum. In total, 68 of 951 reserve divides lay outside at least one range, covering 582.14 of 8,416.80 km² (6.92%). The third snow watershed, Little Bighorn River, overpredicted volume within both terrain ranges.

## The comparison describes exposure to new terrain

Each range covers one predictor at a time. A divide inside both ranges can combine elevation, slope and weather in ways absent from the training set. The three snow watersheds form a small sample. These comparisons cannot isolate the effect of elevation from other watershed differences.

## The archived inputs reproduce the table

Run from the NeuralNgen root on the GB10 with Python 3.10 or later. The script reads `/data/ngen/regional/` and `runs/ngiab_regional_v1/` and emits CSV on standard output. It checks the registry, case definitions, reserve GeoPackages, selected export metadata and test metrics against the run's recorded digests.

```sh
set -o pipefail
D=development_logs_and_review/verification/ngiab_terrain
python "$D/check_terrain.py" | cmp - "$D/terrain.csv"
```
