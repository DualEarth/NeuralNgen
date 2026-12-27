# Water year 2012 tested a different runoff regime

This audit covers the 41 source gauges and 2,348 divides of the distributed OWP v10 fit. The fitting record runs from January 1, 2009 through September 30, 2011. Validation spans October 1, 2011 through September 30, 2012. The original continuous replay starts December 1, 2008. All hourly boundaries use UTC. No spatial holdout or later test record enters these calculations.

## The decline combines real errors with smaller observed variability

At pass 162, median routed hourly NSE fell from 0.890 in fitting to 0.336 in validation. It fell at every source gauge. RMSE rose at 26 stations and decreased at 15. Observed standard deviation fell at 33. The following ratios compare each gauge with itself before taking the median.

| Validation divided by fitting | Original clock | Calendar-matched hours |
| --- | ---: | ---: |
| Precipitation rate | 0.884 | 0.839 |
| Mean discharge | 0.695 | 0.606 |
| Discharge standard deviation | 0.560 | 0.568 |
| 99th percentile discharge | 0.599 | 0.513 |
| Observed runoff divided by precipitation | 0.808 | 0.742 |

The original rainfall rate uses all hours. Each runoff-to-precipitation calculation includes only hours with observed flow. The matched check pairs water year 2012 with the pooled 2010 and 2011 water years at the same month, day and hour. It requires observed flow in all three years and removes February 29. This retained a median of 7,560 hours per year. Average temperature rose by a median 0.82 °C on the matched clock. The [period summaries](verification/regional_inputs/climate.csv) retain coverage and four water-year quarters.

For each station the ratio of validation to fitting values of $1-\mathrm{NSE}$ equals the MSE ratio multiplied by the inverse observed variance ratio. The station geometric means give $8.07 = 1.34 \times 6.02$ up to rounding. The extreme dry stations influence these means. The median RMSE ratio was 1.269. Substituting each station's fitting variance into the validation score gives a median diagnostic value of 0.790. This calculation isolates the effect of the denominator. Actual validation NSE remains 0.336.

| Gauge | Flow SD ratio | RMSE ratio | Validation NSE | Interpretation |
| --- | ---: | ---: | ---: | --- |
| 02297310, Horse Creek | 1.287 | 6.777 | −5.376 | Absolute errors rose despite higher observed variability. |
| 02472000, Leaf River | 1.118 | 3.747 | −1.307 | Simulated mean discharge nearly doubled while observed mean rose 4%. |
| 02361000, Choctawhatchee River | 0.200 | 2.222 | −9.889 | Both effects contributed. |
| 11151300, San Lorenzo Creek | 0.020 | 0.665 | −453.566 | Mean observed flow fell to 12% of fitting while simulated flow retained 58%. |
| 09512280, Cave Creek | 0.005 | 0.026 | −0.550 | Absolute errors fell sharply and observed variability fell further. |

The [paired calculations](verification/regional_inputs/climate_shifts.csv) use the actual validation mask, with a constant area conversion per station. Among 36 stations with at least 90% of validation hours observed, the median flow SD ratio was 0.564 and median RMSE ratio was 1.324.

![Paired ratios of discharge variability and error and two pass 162 storm hydrographs](verification/regional_inputs/source_shift.png)

**Figure 1.** Each point compares validation with fitting at one gauge using pass 162. Both axes use logarithmic scales. The dashed line marks equal NSE because NSE depends on RMSE divided by observed SD. The storm panels show hourly runoff depth averaged over upstream area before routing and after routing, and observed discharge expressed in the same units. Bars show UTC daily precipitation. The shaded interval marks missing discharge.

## The joint criterion selects pass 162

Each gauge qualifies at hourly NSE at least 0.5 and absolute volume bias at most 25%. All metrics below use the original routed hydrographs.

| Pass | Fitting NSE median | Validation NSE median | Validation median absolute bias | Passes both | Mean bounded NSE | Mean v10 loss |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 72 | 0.597 | 0.227 | 41.01% | 5 | 0.472 | 0.09979 |
| 144 | 0.749 | 0.242 | 30.15% | 7 | 0.485 | 0.11494 |
| 162 | 0.890 | 0.336 | 28.62% | 10 | 0.537 | 0.10360 |

The v10 selection score averages station losses. In runoff-depth units the station contribution before averaging is

$$
L_g=(1-\mathrm{NSE}_{g,v})\left(\frac{\sigma_{g,v}}{\sigma_{g,f}+0.1\ \mathrm{mm/h}}\right)^2.
$$

Here $f$ denotes fitting and $v$ validation. The multiplier for the same change in NSE varies by a factor of 60,292 across gauges. Bounded NSE in the table is $1/(2-\mathrm{NSE})$ averaged equally over gauges.

From pass 72 to 162, NSE improved at 30 gauges, absolute bias improved at 27 and eight additional gauges met both targets while three lost that status. Horse Creek added 0.01255 to mean validation loss and Leaf River added 0.00540. The net change was only 0.00382. Removing either of these gauges individually reverses the loss ranking. Both belong to hydrologic region 03. These omissions are [influence diagnostics](verification/regional_inputs/selection_by_station.csv). Both stations remain in the evaluation.

Ranking by simultaneous successes, then higher median NSE, then lower median absolute bias chooses pass 162 in every one of 41 single-station and eight single-region [deletions](verification/regional_inputs/selection_folds.csv). It also chooses 162 with the 90% coverage restriction. The paired advantage is less stable under repeated sampling.

| Resampling scheme | 162 wins paired ranking | 162 has lowest v10 loss | 162 has highest mean bounded NSE |
| --- | ---: | ---: | ---: |
| Sample 41 stations with replacement | 83.72% | 44.51% | 99.37% |
| Sample eight HUC2 regions with replacement | 85.45% | 42.65% | 100.00% |

Each of [20,000 draws per scheme](verification/regional_inputs/selection_bootstrap.csv) uses the same sampled stations for all three passes. A sampled region contributes all its member stations. The central 95% range of the pass-rate difference between 162 and 72 spans −6.25 to +29.55 percentage points under region resampling. These frequencies measure sensitivity to the gauge pool during a single validation year. The best observed count was 10 of 41.

## The largest relative volume errors occur at low runoff ratios

For every station and period, the runoff ratio divides accumulated discharge depth by accumulated precipitation over the same hours with observed flow. Discharge depth equals $3.6Q/A$ in mm/h for discharge $Q$ in m³/s and upstream network area $A$ in km². Each station's fitting ratio places it in one of three equal-frequency groups. These groups describe source basins using observations available in fitting. The four LSTM predictors stay unchanged.

| Fitting ratio range | Gauges | Median fit NSE | Median validation NSE | Median absolute bias | Meet both | Observed ratio | Direct ratio | Routed ratio |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.006 to 0.266 | 14 | 0.788 | −0.506 | 93.3% | 0 | 0.072 | 0.125 | 0.125 |
| 0.287 to 0.424 | 13 | 0.880 | 0.461 | 20.3% | 5 | 0.228 | 0.307 | 0.307 |
| 0.425 to 0.696 | 14 | 0.924 | 0.595 | 24.1% | 5 | 0.514 | 0.395 | 0.396 |

The table uses routed scores at pass 162. The final three columns give medians of the respective validation ratios. The [station records](verification/regional_inputs/regimes.csv) show overprediction at 13 of the lowest 14 stations and underprediction at 10 of the highest 14. In the lowest group, calendar-matched precipitation declined to a median 94.7% of fitting while discharge fell to 32.5%. Requiring at least 90% validation coverage retained 12 gauges in each group, with median NSE −0.371, 0.413 and 0.585 in order of increasing fitting ratio.

![Runoff depth per 100 mm precipitation for the 41 source stations at each frozen checkpoint](verification/regional_inputs/runoff_ratios.png)

**Figure 2.** Each point compares the observed and direct validation runoff depth per 100 mm precipitation at one source station. Symbols identify the three groups defined from fitting. The diagonal represents equal volumes. Shading marks the ±25% volume target. The model interquartile range, labeled IQR, spans the middle half of station values on the vertical axis. The observed interquartile range is 38.0 mm in all three panels.

The direct [interquartile range](verification/regional_inputs/runoff_ratios.csv) narrowed from 32.8 to 22.1 to 18.1 mm per 100 mm of precipitation. The corresponding routed ranges were 32.9, 22.6 and 18.2 mm. In the lowest group, median routed excess declined from +13.4 to +8.6 to +5.2 mm per 100 mm of precipitation. In the highest group it changed from +6.1 to −4.0 to −10.2 mm. Routing preserved the bias sign at every station at all three checkpoints. At pass 162, the median absolute change due to routing was 0.026 mm per 100 mm of precipitation and the maximum was 1.08 mm. Hours without observations and storage at interval boundaries affect these differences. The comparison isolates the effect of applying the channel calculation at evaluation time. Gradients through routing still influenced the fitted weights.

A volume benchmark multiplies each station's observed fitting ratio by its precipitation during valid validation hours. Median absolute bias was 24.9% for this benchmark. Routed volume at pass 162 was closer to observations at 19 of 41 gauges. The benchmark requires prior flow measurements at the station and provides one accumulated volume. The hourly NSE target requires an additional estimate of hydrograph shape and timing.

## Cold precipitation and fitting runoff ratio separate different regimes

A second [group comparison](verification/regional_inputs/regime_summary.csv) ranks gauges by the fraction of fitting precipitation falling when the basin temperature was at or below 0 °C. This is a temperature proxy for precipitation phase. The calculation uses every fitting weather hour. Median fitting NSE at pass 162 was 0.889, 0.899 and 0.899 from the lowest through highest groups. Median validation NSE was −0.160, 0.157 and 0.566, with 0 of 14, 2 of 13 and 8 of 14 gauges meeting both targets.

Across the 41 stations, [Spearman correlations](verification/regional_inputs/regime_associations.csv) with validation NSE were 0.752 for fitting runoff ratio and 0.473 for the cold precipitation fraction. After subtracting each HUC2 region's mean from each set of full-sample ranks, the correlations of the remaining ranks were 0.711 and 0.274 respectively. Omitting one region at a time and reranking left the first association between 0.719 and 0.778. These exploratory associations reflect related climate, terrain, sampling and runoff characteristics. They support reporting results across runoff regimes alongside the overall median.

## Independent input checks reproduce the original run

The [source check](verification/regional_inputs/sources.csv) matched all 41 original case fingerprints through validation. The precipitation and temperature tensors matched the selected AORC CSV fields at every hour. Each basin supplies one weather series shared by all its divides. The observed-flow mask retained 913,496 fitting and 338,107 validation hours. A second reader reconstructed discharge in m³/s as the hourly depth in mm multiplied by the NLDAS header area in m² and divided by 3,600,000. The maximum absolute discrepancy was below $2.3\times10^{-13}$ m³/s.

The [USGS clock audit](verification/regional_inputs/usgs_alignment.csv) converted each local instantaneous record to UTC using the recorded time-zone code, converted ft³/s to m³/s and averaged valid readings within each hour beginning at the CSV label. All 1,251,516 paired hourly values matched within the same tolerance. Zero offset gave the lowest RMSE in each of 82 station-period comparisons over offsets from −12 through +12 hours, using a common set of complete neighborhoods. The 87 additional hourly records occurred on the first Sunday in November. Offset metadata differed from the local archives at 03340800 and 03364500, but the discharge series aligned in UTC.

The [sampling check](verification/regional_inputs/sampling.csv) located the typical validation observation centroid near minute 22.5. Two gauges, 02361000 and 02427250, used single readings on the hour throughout the paired validation record. Over 335,210 complete regular validation hours with both endpoints available, the linear trapezoidal mean agreed with the hourly archive at median NSE 0.99981 and minimum 0.96635. This comparison bounds the size of one sampling convention change on these hours.

The [daily flow check](verification/regional_inputs/daily_sampling.csv) used local dates through the penultimate date of each period to stay inside the UTC cutoffs. The median validation-to-fitting ratio of daily mean flow was 0.697 across all available daily records and 0.696 after weighting dates by the number of hourly observations. Individual validation mean shifts due to sampling reached +80% at 02349900, −48% at 09510200 and +48% at 11473900. At 02349900 the 2,424 valid hourly observations cover only January 23 through May 3. The daily archive marks 834 of 905 validation days lacking hourly samples as estimated. The hourly evaluation retains its original masks.

All 2,348 local areas agreed with the full hydrofabric. Terrain transforms reproduced NGIAB's v2.2 mapping, dividing stored elevation by 100 for metres and computing $10\tan(\mathrm{mean.slope}\times\pi/180)$ for m/km. The median absolute difference of the CAMELS header area divided by network area from unity was 0.61%. Network area exceeded header area by 20.9% at 09492400 and fell short by 11.1% at 09512280. The area-weighted divide slopes had median ratio 0.641 to $1000\tan(\mathrm{slp\_dg\_mean}\times\pi/180)$ from the local basin-level CAMELS OWP table. The two products represent different terrain aggregations. Deployment requires the same variable definitions, transformations and fitted scalers as training.

## Rainfall uncertainty varies by storm

The [NOAA AORC methods, section 4.1](https://www.weather.gov/media/owp/operations/aorc_v1_1_methods.pdf#page=10) define source precipitation as the previous hour's accumulation and temperature as an instantaneous value at the label. The flat CAMELS archive provides no processing history for any prior conversion to interval starts. The [NLDAS forcing documentation, Table 3](https://hydro1.gesdisc.eosdis.nasa.gov/data/NLDAS/NLDAS2_README.pdf#page=14) also describes backward precipitation accumulation. These products share some source data.

The [archive comparison](verification/regional_inputs/weather_alignment.csv) found maximum precipitation correlation at zero lag in 71 of 74 available station-period comparisons with hourly NLDAS and 80 of 82 with the alternative AORC archive starting in 2010. Hourly temperature increments peaked at zero lag in every comparison. The comparison tests relative clocks. A shared one-hour convention can survive it.

At 02350900, Kinchafoonee Creek in Georgia, the original precipitation at hour $t$ aligned best with both comparison records at $t-1$ hour during fitting and validation. In validation, that offset increased correlation with the alternative AORC from 0.377 to 0.487 and with NLDAS from 0.478 to 0.524. Temperature increments and shortwave radiation aligned at the same label. Different spatial averaging of moving storms could produce an apparent local lag. The third NLDAS exception at 11473900 increased correlation from 0.8202 to 0.8209 in validation.

The [daily precipitation check](verification/regional_inputs/daily_weather.csv) aligned 14-day sums by date labels. For each station the largest v10 total through September 29 defines the interval. These windows reduce sensitivity to day boundaries. The final local date was excluded to preserve the validation cutoff.

| Gauge | Interval ends | v10 AORC | Alternative AORC | NLDAS | Daymet |
| --- | --- | ---: | ---: | ---: | ---: |
| Horse Creek | June 27 | 223.0 | 231.1 | 121.3 | 235.7 |
| Leaf River | August 30 | 269.9 | 181.0 | 195.8 | 182.8 |
| Choctawhatchee River | August 19 | 235.9 | 159.5 | 174.2 | 133.2 |

Values are mm. At Leaf River the alternative archive and Daymet support lower rainfall than the v10 record, even allowing the reference interval to slide by two days. At Horse Creek both support the magnitude of the dominant storm. Across the 41 stations, 36 had higher validation correlations of rolling 14-day Daymet precipitation with the alternative AORC archive than with the v10 archive. These comparisons motivate a check of basin polygons and aggregation provenance. The alternative archive remains a diagnostic.

## Ten water years cover more of the validation rainfall

The longer [source archive](verification/regional_replay/archive.csv) runs from October 2000 with a year of warm-up and ten fitting water years. Both candidate histories end immediately before validation. At each hour, the weather check computes complete trailing precipitation sums in mm and temperature means in °C. Windows may include antecedent hours from the continuous warm-up or fitting record. Validation extremes are compared against the same gauge's fitting extrema. The calculations keep the original v10 predictions fixed throughout.

| Stations exceeding their own training range in water year 2012 | Original fitting record | Ten water years |
| --- | ---: | ---: |
| High 7-day precipitation | 4 | 0 |
| High 30-day precipitation | 4 | 1 |
| Low 30-day precipitation | 11 | 2 |
| High 7-day temperature | 12 | 6 |
| High 30-day temperature | 10 | 5 |
| Any high precipitation record over 1, 3, 7 or 30 days | 11 | 1 |
| Same check with at least 90% response coverage | 14 | 2 |
| No single historical hour at least as wet over 1, 7 and 30 days simultaneously | 19 | 5 |

The response-coverage check requires at least 152 measured fitting hours in the 168 hours starting at each candidate fitting hour. The simultaneous comparison asks whether one past hour reached all three precipitation totals. Separate historical storms can set different duration records.

At Horse Creek, 7-day validation rainfall reached 210.4 mm against the original fitting maximum of 161.1 mm. At 30 days the corresponding numbers were 393.1 and 272.3 mm. The decade expands the respective maxima to 285.3 and 414.6 mm. At Leaf River the validation 30-day maximum of 432.8 mm still exceeds the decade maximum of 351.4 mm. The five gauges with unmatched simultaneous amounts in the decade are 01181000, 02297310, 02427250, 02472000 and 08023080.

A validation hour counts as exposed if a record occurred that hour or in the preceding 167 validation hours. For each station the squared errors in exposed hours are summed and divided by the **whole-period** count and squared v10 scale. The sum across stations divided by the sum of all station losses gives the regional loss share. Gauges contribute equally to the mean percentage of hours.

| History defining high precipitation records at 1, 3, 7 or 30 days | Mean exposed hours | Share of routed pass 72 loss | Share of direct pass 162 loss |
| --- | ---: | ---: | ---: |
| Original | 1.085% | 18.81% | 37.57% |
| Decade | 0.182% | 8.34% | 10.90% |

Using the simultaneous three-duration test, the corresponding routed pass 72 shares are 25.76% and 11.62%. Direct pass 162 shares are 43.28% and 20.57%. A separate calendar-month check compares monthly precipitation totals and monthly mean temperatures with the same calendar month of each historical year. Against the decade, 27 of 492 station-months set wet records and accounted for 24.84% of routed pass 72 loss. Eighty set warm records and accounted for 27.27%. These groups overlap. An extreme regional loss share can arise at a few gauges. The percentages measure exposure in fixed predictions. A new fit must establish how much skill additional years recover.

## The largest errors are concentrated in storms

At pass 162 before routing, the 168 consecutive hours with the most squared error contained a median 40.7% of each station's total validation squared error. The fraction exceeded 50% at 15 gauges. The same calculation gave 22.8% in fitting, which spans almost three times as many hours. The window statistic treats missing observations as absent contributions to the error sum. It retains each window's valid-hour count.

Pre-channel flow is the upstream area-weighted sum of divide runoff expressed in mm/h. Comparison with the gauge at the same hour includes channel delay. At Horse Creek, the worst 168 hours beginning June 24 at 15 UTC contained 102.6 mm of direct runoff and 22.4 mm of observed gauge flow. They contributed 85.0% of the station's squared error. At Leaf River the corresponding window beginning August 30 at 05 UTC contained 87.7 and 31.2 mm. Both windows had 168 observations. Leaf River lacks 72 observations immediately before that window. At 08023080, 195.9 mm of precipitation fell on the last two validation dates. The cutoff limits the visible response to that storm.

At pass 162, complete nonoverlapping 168-hour blocks gave a median direct NSE of 0.485 in validation and 0.930 in fitting. On the same retained hours the hourly medians were 0.176 and 0.754. Each aggregation starts at the period boundary, discards an incomplete tail and requires observations for every hour of a block. Weekly sums reduce sensitivity to short phase errors while preserving substantial differences between fitting and validation.

## Rainfall changes explain part of the Leaf River error

The two [frozen storm interventions](verification/regional_inputs/storm_intervention.csv) begin with the unaltered model state at the start of validation. They retain temperature, elevation, slope and all v10 pass 162 weights. Each storm is the wettest 14 days from the precipitation comparison above. Each response window includes those 14 days and the next 14 days. The alternative hourly rainfall comes from the same gauge in the separate AORC archive starting in 2010.

For the amount check, one factor scales the original storm to the alternative total. For the pattern check, the alternative series is rescaled to the original total. The antecedent check replaces only precipitation from the start of validation until the first storm hour. The complete substitution changes precipitation from validation onset through the end of the response window. These are retrospective perturbations of frozen direct runoff.

| Accumulated depth on observed hours, mm | Horse Creek | Leaf River |
| --- | ---: | ---: |
| Observed | 51.7 | 37.6 |
| Original direct prediction | 122.7 | 184.2 |
| Alternative storm amount | 125.1 | 133.1 |
| Alternative storm pattern | 126.7 | 145.4 |
| Both amount and pattern | 128.7 | 120.8 |
| Alternative antecedent rain | 132.4 | 128.8 |
| Complete substitution | 137.0 | 85.6 |

Horse Creek had 672 valid hours and Leaf River had 600. At Leaf River the previous 30 days of precipitation changed from 310.5 to 185.6 mm under the antecedent perturbation. The resulting 55.4 mm decline in direct runoff with identical subsequent weather shows how rainfall history affected the model state. The complete substitution still produced 2.28 times observed gauge volume on the common Leaf River hours. The mixed coverage and channel storage across the interval boundaries constrain interpretation of this comparison. The paired storm responses support a combined forcing and model diagnosis.

## Residual attribution uses common clocks

For a station let $r$ be the correlation of simulated and observed hourly flow, $a$ the ratio of their standard deviations, and $b$ the mean simulation error divided by observed standard deviation. The exact identity $1-\mathrm{NSE}=b^2+(1-a)^2+2a(1-r)$ separates mean, spread and correlation errors. Correlation includes timing and shape. For a constant prediction the correlation term is zero by continuity. A diagnostic upper bound for an affine recalibration using the same observed record and a nonnegative gain is $\max(0,r)^2$. The original model scores use unchanged predictions.

Seasons divide the water year into October through December, January through March, April through June and July through September. The separate flow analysis groups zero flow, then positive flow at or below the median, above the median through the 90th percentile, above the 90th through the 99th, and above the 99th. Percentiles use all valid observations including zero. Ties remain together. One calculation uses each period's own thresholds and another holds the fitting thresholds fixed. Each group contributes its share of station squared error, its contribution to original normalized loss, and signed volume error relative to total observed station volume. Each partition is checked against the station's total.

For the time sensitivity check, all stations omit one common interval and recompute observed mean, variance, residuals and volume from retained hours. The original fitting scale stays fixed. The check deletes 360 seven-day windows starting at midnight, all 12 calendar months and four water-year quarters separately. These overlapping omissions share data and give a sensitivity assessment. The [replay tables](verification/regional_inputs/replay_tables.md) summarize the hourly, weekly, seasonal and selection comparisons.

Among all three direct replays, pass 144 ranked first under the joint rule for every one of the 376 deletions. A separate [pairwise comparison](verification/regional_inputs/omission_pair.csv) of the archived pass 72 routed validation hydrograph and the reconstructed pass 162 routed hydrograph preferred 162 under the joint rule and mean bounded NSE for every deletion. The v10 loss preferred 162 over 72 when removing any of the eight weeks beginning June 20 through 27, either June or July or either of the two quarters beginning in April and July. These pairwise results identify the influence of the Horse Creek storm on the original comparison.

## Source and archive labels agree across the leap day

The [independent text check](verification/regional_inputs/provenance.csv) reads the original rows in file order. It requires a single label for each expected UTC hour from January 1, 2009 through September 30, 2012, including all 24 labels on February 29. All 1,347,096 source station-hours of precipitation and temperature matched the v10 replay cache. Weighting the fitting weather by divide count reproduced the saved precipitation mean and standard deviation of 0.140120 and 0.994028 mm/h in [all three bundles](verification/regional_inputs/weather_scalers.csv). The original field was APCP_surface in the 1980 archive. The NLDAS header supplied the area for the observation conversion.

The five largest networks by divide count account for 1,107 of 2,348 rows in each hour of weather normalization. If $w_g$ is the fraction of divides belonging to station $g$, $1/\sum_g w_g^2$ equals 17.4. This describes the concentration of repeated weather rows in the scaler. The validation loss averages the gauge losses equally. The [weighting comparison](verification/regional_inputs/weather_weighting.csv) weights the complete 24,072-hour fitting series of each gauge by the indicated quantity and computes pooled population moments.

| Weight per station | Rain mean, mm/h | Rain SD, mm/h | Temperature mean, °C |
| --- | ---: | ---: | ---: |
| Divide count, as trained | 0.1401 | 0.9940 | 15.35 |
| Network area | 0.1392 | 0.9966 | 15.32 |
| Equal per gauge | 0.1375 | 0.9534 | 13.76 |

The NLDAS comparisons read total_precipitation for the same gauge at the same label. Thirty-seven source gauges have a separate NLDAS CSV. The values in these CSVs reproduce both weather fields in the combined CAMELS NetCDF exactly at the latter file's float32 precision. The 1,131,321 paired gauge observations in that file also reproduced the original missing-hour masks for those 37 stations. The substitute rainfall differed from v10 in 193,762 fitting and 64,267 validation hours. Both products contain many dry hours.

In [station cross-checks](verification/regional_inputs/station_alignment.csv), each of the 37 NLDAS validation rain series had its highest hourly correlation with the corresponding AORC station among all 41 sources. Mean same-station hourly correlations were 0.713, 0.709 and 0.696 in water years 2010, 2011 and 2012. The two AORC copies had mean correlations of 0.802 in both complete water years 2011 and 2012. Three validation rain series from the alternative archive correlated more strongly with a nearby source's v10 rain than their own. The paired gauges were 03439000 and 03456500, 04197100 and 04197170, and 01169000 and 01170100. These comparisons are a check for station swaps. Neighboring storms and overlapping grid cells can also give close correlations.

The [monthly lag check](verification/regional_inputs/weather_months.csv) compares identical interior hours at offsets of zero, one hour in each direction and one day in each direction. In February 2012 the median same-label correlation with NLDAS was 0.642 and the two one-day correlations were −0.022 and −0.015. In March those values were 0.785, −0.012 and −0.019. The [native row checks](verification/regional_inputs/weather_years.csv) found no adjacent days with repeated hourly temperature and wet precipitation vectors in the source AORC series. Some individual wet rates persisted for up to 24 hours. Raw labels alone cannot identify fills performed by the supplier.

[NASA's NLDAS-2 documentation](https://ldas.gsfc.nasa.gov/nldas/v2/forcing) dates the transition from a unified to an operational daily precipitation analysis to January 1, 2012 and identifies changes to interpolation and missing-data treatment. [NOAA's AORC v1.1 methodology](https://www.weather.gov/media/owp/operations/aorc_v1_1_methods.pdf#page=15) describes a transition to Stage IV where available in 2010. The flat files omit version and gridding history. The checks support a stable relative clock across the 2011–2012 boundary, while leaving the spatial averaging and rainfall amplitude uncertain.

## The two precipitation products differ in storm concentration

The [combined NetCDF](verification/regional_inputs/netcdf_inventory.csv) provides complete precipitation records for all 41 gauges, including four without a separate NLDAS CSV. Each station has 32,856 fitting and validation rainfall labels and the original observed-flow mask. The [same-season comparison](verification/regional_inputs/same_season_weather.csv) uses January through September of each calendar year, including February 29 in 2012, on the common UTC clock. Each cell gives the median across 41 stations. Rainfall ratios divide v10 AORC by NLDAS within each gauge. A daily value sums the 24 hours beginning at 00 UTC.

| Year | Rainfall ratio | Hourly SD ratio | AORC rain in hours above 5 mm | NLDAS rain in hours above 5 mm | Hourly correlation | Daily correlation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2009 | 1.009 | 1.364 | 38.3% | 21.6% | 0.706 | 0.903 |
| 2010 | 1.041 | 1.357 | 46.4% | 24.6% | 0.664 | 0.895 |
| 2011 | 1.057 | 1.362 | 44.9% | 23.4% | 0.741 | 0.904 |
| 2012 | 1.093 | 1.335 | 38.7% | 25.3% | 0.679 | 0.878 |

Within each station and season, every complete 24-hour precipitation and temperature vector was unique. In 2012 four runs of at least 12 consecutive hours at the same positive AORC rain rate contributed 9.6 mm across all gauges out of 32,619 mm summed across gauges. The products differed in rain concentration throughout fitting as well as validation. The 2012 ratio of total rain was the largest in these four seasons.

## The two AORC archives disagree most at larger basins

The [size comparison](verification/regional_inputs/aorc_size_summary.csv) ranks the 41 source networks by upstream area and divides the sequence into groups of 14, 13 and 14 stations. The [station calculations](verification/regional_inputs/aorc_by_area.csv) use complete nonoverlapping hours or days beginning October 1 at 00 UTC. Each row below gives group medians. Ratios divide precipitation statistics in the original 1980 archive by those in the alternative 2010 archive.

| Water year | Group | Hourly correlation | Hourly SD ratio | Daily SD ratio | Total rain ratio |
| --- | --- | ---: | ---: | ---: | ---: |
| 2011 | Small | 0.882 | 1.049 | 1.015 | 1.010 |
| 2011 | Middle | 0.861 | 1.032 | 0.994 | 0.989 |
| 2011 | Large | 0.659 | 1.244 | 1.030 | 0.972 |
| 2012 | Small | 0.898 | 1.026 | 1.020 | 0.993 |
| 2012 | Middle | 0.831 | 1.128 | 1.063 | 1.016 |
| 2012 | Large | 0.686 | 1.229 | 1.004 | 0.970 |

The [Spearman correlations](verification/regional_inputs/aorc_area_ranks.csv) of network area with agreement between hourly precipitation records were −0.599 in 2011 and −0.558 in 2012. Omitting one HUC2 region at a time left this correlation negative in every case. Differences in the concentration of hourly rain at larger basins were present in fitting. Spatial averaging, storm structure and product versions could all contribute. An independent check would use the same AORC grids and basin polygons to reconstruct each hourly series with documented cell weights.

## High flows dominate routed errors

At pass 162, the largest error week for Horse Creek after routing started June 25 at 06 UTC. The simulated 100.7 mm exceeded 24.6 mm observed. That week held 89.3% of the station's validation squared error. At Leaf River, the largest routed error week beginning August 30 at 05 UTC contained 104.4 mm simulated and 31.2 mm observed. The across-gauge median for the largest week was 42.4%, and 14 gauges exceeded 50%.

The highest one percent of valid observed hours contributed 38.0% of routed normalized validation loss. Hours above the validation 90th percentile contributed 81.7%. The four quarterly shares of validation loss were 19.7% in October through December, 32.3% in January through March, 20.2% in April through June and 27.9% in July through September. Using the original fitting history, the high-precipitation exposure check attributed 32.4% of routed validation loss to the affected hours. The same fixed predictions gave 9.1% with the decade thresholds.

For routed validation, mean station shares of squared error were 7.2% mean error, 24.3% spread mismatch and 68.5% correlation loss. At 16 stations the correlation limited even the same-record affine upper bound to below 0.5. Aggregating complete weeks raised median NSE from 0.346 on the retained hours to 0.490 on the weekly totals. The corresponding fitting values were 0.888 and 0.939. These time scales place part of the skill gap beyond subdaily travel-time errors.

## Changing the rain field has a larger effect than a one-hour shift

The sensitivity runs restore each frozen model's recurrent state through the fitting boundary, then change only the named weather fields. Every divide retains its own state throughout validation. All variants use the same first 8,783 validation hours before masking missing observations. Dropping the final hour admits a next-label test without entering the temporal test record. All simulations in this section are direct, area-aggregated runoff evaluated against observed gauge discharge. Results combine meteorology, runoff modeling and the absence of channel travel in this diagnostic.

At pass 144, using the next precipitation label improved 23 of 41 gauges with a median paired change of +0.003 NSE. At 162 it improved nine with a median change of −0.025. The previous label gave −0.008 and +0.018 respectively. Across both passes, the median absolute percentage change in accumulated simulated volume under either shift was less than 0.5%. Changing the clock based on direct hydrograph fit would depend on the checkpoint.

| Pass 162 intervention | Stations | Original median NSE on same gauges | Intervention median NSE | Median paired change | Median absolute bias | Meet both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Alternative AORC precipitation | 41 | 0.178 | 0.207 | +0.030 | 27.3% | 10 |
| Alternative AORC temperature | 41 | 0.178 | 0.176 | −0.001 | 28.9% | 6 |
| Both alternative AORC fields | 41 | 0.178 | 0.206 | +0.028 | 28.2% | 9 |
| NLDAS precipitation | 37 | 0.086 | 0.260 | +0.152 | 19.6% | 8 |
| NLDAS temperature | 37 | 0.086 | 0.148 | +0.016 | 27.1% | 7 |
| Both NLDAS fields | 37 | 0.086 | 0.248 | +0.182 | 19.7% | 7 |

The [temperature comparisons](verification/regional_inputs/temperature_summary.csv) convert NLDAS temperatures to kelvin. The median paired change subtracts scores within each station first. Original pass counts were eight of 41 and seven of 37. Rainfall substitution alone improved NSE at 24 of 37 gauges and absolute bias at 19. The four largest increases in bounded NSE came from Horse Creek, Arroyo Valle, Choctawhatchee River and Leaf River. Together they contributed 67% of the net increase. All four still fell short of the joint target. At Horse Creek, direct NSE rose from −8.999 to 0.263 while bias changed from +40.7% to −51.7%. NLDAS supplied much less of the June storm than the other three products. Reduced flow error in one experiment can coincide with a larger volume deficit.

The [other two frozen checkpoints](verification/regional_inputs/rain_summary.csv) also showed sensitivity to the NLDAS precipitation substitution in the same 37 gauges. The median paired changes were +0.114 at pass 72 and +0.130 at pass 144. NSE improved at 27 and 22 gauges respectively. At pass 72 the median absolute volume bias declined from 46.1% to 28.0%, and at pass 144 from 34.7% to 24.8%.

## Storm allocation explains more of the substitution effect than the annual total

The [factor comparison](verification/regional_inputs/rain_factor_scores.csv) retains pass 162, the direct runoff calculation and the first 8,783 hours of validation. For each station the hourly pattern is the vector of hourly amounts divided by its sum over the period. Multiplying that pattern by either field's total yields four combinations. The pattern includes changes in seasonal distribution, storm magnitudes, wet hours and within-storm timing. Each score uses the v10 observed-flow mask.

| Rainfall intervention | Stations | Median paired NSE change | Higher NSE | Median absolute bias | Pass both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 37 | 0.000 | 0 | 29.4% | 7 |
| NLDAS total, original pattern | 37 | +0.011 | 20 | 38.1% | 6 |
| Original total, NLDAS pattern | 37 | +0.137 | 26 | 27.0% | 7 |
| NLDAS total and pattern | 37 | +0.152 | 24 | 19.6% | 8 |
| NLDAS monthly totals, original within-month pattern | 33 | +0.120 | 22 | 27.4% | 5 |
| Three-hour smoother, original total | 37 | +0.016 | 21 | 22.3% | 9 |

The monthly calculation requires positive AORC rain in each month with positive NLDAS rain, excluding four stations. The smoother weights the preceding, current and following hour by 0.25, 0.50 and 0.25 and restores the period total. These checks use retrospective weather information. The production simulations use the original inputs.

Mean bounded NSE rose from 0.4692 to 0.5325 when both components changed. At each station, the [additive comparison](verification/regional_inputs/rain_factors.csv) averages the score change from replacing each component first and replacing it second. Averaged over stations this attributed +0.0052 to the period total and +0.0581 to the pattern. The corresponding decreases in mean v10 loss were 0.0219 and 0.0390. Horse Creek and Leaf River together accounted for 81% of the net loss decrease. The two criteria quantify different consequences of a small number of large storms.

## Rainfall precision has a small median effect

The [rounding experiment](verification/regional_inputs/precision.csv) substitutes the NLDAS precipitation field at all 41 sources, then repeats the calculation after rounding hourly precipitation to the AORC archive's 0.1 mm precision. Pass 162 again uses the common first 8,783 hours of validation. The four missing CSVs use NetCDF values. The other 37 use the individually archived CSVs.

| Rain | Median wet hours | Median NSE | Median paired change from original | Median absolute bias | Meet both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original AORC | 6.74% | 0.178 | 0.000 | 28.9% | 8 |
| NLDAS | 19.33% | 0.263 | +0.147 | 21.5% | 9 |
| Rounded NLDAS | 11.16% | 0.261 | +0.145 | 22.0% | 9 |

Wet hours have positive precipitation. Rounding changed median station rain totals by −0.55%. The median absolute within-station change in NSE from rounding was 0.0031. Three stations exceeded 0.2 in absolute change, including the sparsely sampled 02349900 and two dry California stations, 11151300 and 11176400. Both NLDAS series improved NSE at 25 of the 41 gauges. With unrounded NLDAS, the median ratio to the original was 0.929 for precipitation and 0.866 for accumulated simulated runoff.

## The response to rainfall substitution changes across years

The [complete water-year experiment](verification/regional_inputs/water_years.csv) uses pass 162 at the 41 source gauges. At 00 UTC each October 1, each branch starts from the continuously propagated state of every original divide. The original precipitation and temperature advance the reference state from December 1, 2008 onward. A substitution changes only precipitation during the named water year. Its terminal state is discarded. All unaltered branches reproduced their archived direct runoff traces. These comparisons include every validation label because each experiment uses only weather at the current label.

| Water year | Original median NSE | NLDAS median NSE | Median paired change | Higher NSE | Original meet both | NLDAS meet both |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2010, fitting | 0.754 | 0.635 | −0.091 | 8 | 32 | 21 |
| 2011, fitting | 0.645 | 0.524 | −0.098 | 11 | 25 | 17 |
| 2012, validation | 0.178 | 0.263 | +0.147 | 25 | 8 | 9 |

![Direct runoff skill for each source gauge under the original and substitute precipitation fields](verification/regional_inputs/paired_rain.png)

**Figure 3.** Each station contributes one point per water year. The axes transform the hourly direct NSE to $1/(2-\mathrm{NSE})$. A value of 0.5 corresponds to NSE zero, and two thirds corresponds to NSE 0.5. Points above the dashed equality line show a higher score with NLDAS precipitation. Each mean change averages the vertical value minus the horizontal value over all 41 stations.

The [yearly summaries](verification/regional_inputs/water_year_summary.csv) give changes in mean bounded NSE of −0.068 and −0.078 during fitting and +0.052 in validation. At 33 stations the validation change exceeded the average change in the two fitting years. The alternative AORC substitution gave a median paired change in ordinary NSE of −0.018 in water year 2011 and +0.030 in water year 2012.

The original field's advantage during fitting is consistent with sensitivity to the storm sequences seen during optimization. Changes in runoff regime, regional storm characteristics and the precipitation archives can all affect the difference between years. The comparison uses a single fitted model and one validation year. Choosing between products would require matched training and validation under each precipitation source and independent verification of the aggregation weights.

## The next source pilot needs separate checks on volume and timing

Select the rainfall-runoff weights using routed source validation against the joint hourly NSE and volume target. Retain the fitting-only runoff-ratio groups and check their pass counts, signed volume errors and annual volumes before and after routing. The lowest group has a systematic excess and the highest group shifts toward a deficit at later checkpoints. A comparison of the routed and direct totals at fixed weights isolates the impact of the routing calculation on that volume difference. It cannot identify compensating changes learned earlier through the routing gradients.

Use the decade of source history to expose the LSTM to more of the observed storm range. Recheck the wettest storms still outside that range. Reproduce event volumes from the original gridded product and catchment weights before changing precipitation archives. The uncertainty in spatial averaging and the shared weather supplied to all divides limit how far a gauge fit can identify individual local runoff. An assessment of transfer to new stations needs a separate spatial evaluation.

## The development record covers the source audit on December 27, 2026

All times in this record are UTC.

| Time | Check | Outcome |
| --- | --- | --- |
| 06:33 to 06:59 | Reconstructed source domains, weather, discharge and clock conventions. | All 41 original case identities matched. The independent readers retained the original mask. |
| 07:00 to 07:35 | Checked seasonal and flow partitions, training support, influence of stations and synchronized time deletions. | Every station partition summed to its reference total. The early calculations used complete direct replays and the archived pass 72 validation hydrograph. |
| 07:36 to 08:09 | Repeated the diagnostics on the completed pass 162 routed replay. Tested rainfall, temperature and event perturbations at frozen weights. | The saved validation metrics were recovered. After one interrupted temperature process, station-specific cache keys allowed the weather checks to restart and complete. |
| 08:10 to 08:25 | Cross-checked the complete NLDAS inventory, rounded rainfall, area dependence and regime splits. Repeated the raw reconstruction. | All 123 per-gauge data archives reproduced their arrays, and 20 tabular outputs matched byte for byte on the same machine. |
| 08:26 onward | Compared all three passes by fitting runoff ratio and perturbed complete water years from their original starting states. | The validation volume bias retained its sign through routing in all 123 station-pass pairs. |

Eleven automated checks cover record alignment, masking, weekly omission, ranking, historical weather support, factor allocation, aggregation and state branching. A synthetic 9,632-hour CPU LSTM trace branches after hour 9,021, changes the subsequent precipitation, then restores and replays the unaltered sequence. The original hidden and cell state tensors stayed unchanged. The restored trace matched a continuous forward pass to the stated test tolerance. A reset at the boundary changed its initial predictions. This verifies continuity in these diagnostic calculations. The duration of hydrologic memory learned by the fitted weights is a separate empirical question.

## The audit is reproducible from the saved source runs

The original source bundles and history live in `runs/owp_snow_distributed_v10`. The study manifest is `/data/ngen/owp_snow/manifest.json`. Additional checks read the local USGS, Daymet, CAMELS attribute and weather archives under `/data/CAMELS_US` and the v2.2 hydrofabric under `/data/ngen/hydrofabric`.

The [source replay](verification/regional_replay/replay.py) supplies each pass's direct runoff, station signature, time and state inputs in `runs/regional_v11/e{1,2,3}/{gauge}_local.npz`. Its routed files are `{gauge}.npz` in the same directories. The [historical input check](verification/regional_replay/archive_check.py) supplies `runs/regional_v11/history/{gauge}.npz`. Direct diagnostics use the frozen deployment evaluation. Routed diagnostics use the original fitting evaluation's parameter settings to reproduce the stored hydrographs. Every additional weather experiment uses the frozen pass identified in its table and the source station mask.

With those caches available, run the following CPU commands from the repository root. The Python environment must include the project dependencies, NetCDF4, Matplotlib and pytest. The local audit caches are stored under `runs/regional_inputs`. The scripts write summary tables in [verification/regional_inputs](verification/regional_inputs/).

```bash
set -e
export PYTHONPATH=src
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export MPLBACKEND=Agg
python_bin=/home/dualearth8/miniconda3/envs/neuralhydrology/bin/python
audit=development_logs_and_review/verification/regional_inputs
"$python_bin" -m pytest -q -p no:cacheprovider "$audit/test_calculations.py"
for task in source_data check_discharge intervals check_weather daily check_selection climate archives \
            rain_sensitivity temperature_sensitivity storm_intervention rain_factors precision \
            water_years rain_figure replay_tables
do
    "$python_bin" -u "$audit/$task.py"
done
```

The last command can run independently once all replay files, the per-gauge input and reference archives under `runs/regional_inputs`, and the climate and selection tables exist. It stops before replacing any interim table if an input file is missing. It recalculates the residual terms, flow and seasonal partitions, omission tests, precipitation and temperature records, the runoff-ratio diagnostics, the first two figures and the [checkpoint tables](verification/regional_inputs/replay_tables.md).

```bash
PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
    /home/dualearth8/miniconda3/envs/neuralhydrology/bin/python \
    development_logs_and_review/verification/regional_inputs/replay_tables.py
```

## Incremental areas agree with equal-area polygons

[polygon_area.py](verification/regional_inputs/polygon_area.py) selects the 2,348 divide identifiers in the source rehearsal, reads the original geometries in EPSG 5070, and checks geometry validity and area using GDAL. All areas from the training subsets agree with the source polygons. Two flowpath fields at 11151300 differ by equal and opposite amounts of 2.3787 km² at wb-3320003 and wb-3320014. The [area table](verification/regional_inputs/polygon_area.csv) records both fields and geometry-derived values. NeuralNgen uses the divide areas.

The [station comparison](verification/regional_inputs/area_effect.csv) repeats the conversion to direct discharge with the two different area sources at each archived checkpoint. Aggregate volume changes include every hour, while NSE differences use the same observed hours for each member of a pair. At pass 162 the flowpath fields would increase total direct volume by 1.66% in WY2012. This comparison uses identical local predictions and isolates the conversion to lateral flow before routing.

Run at the repository root once the v10 hourly reference and the regional source calendar are available. The first script uses the system GDAL bindings. The second uses the neuralhydrology environment.

```bash
I=development_logs_and_review/verification/regional_inputs
/usr/bin/python3 "$I/polygon_area.py"
python "$I/area_effect.py"
```
