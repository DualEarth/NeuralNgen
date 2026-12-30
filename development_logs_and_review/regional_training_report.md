# CAMELS records document training checks

**Appendix A   /   CAMELS experiments and integration checks**

> The [full OWP report](regional_training_report.pdf) presents both regional fits. Its [LaTeX source](../manuscript/owp_report.tex) defines the main text. Pages A1–A55 document the historical CAMELS analyses and the tests behind the training procedure.

### Large volume errors appear before routing

In the archived v10 run, the final model reached a median hourly Nash–Sutcliffe efficiency (NSE) of 0.890 on fitting dates and 0.336 in the next water year. At the 14 gauges with the lowest fitting ratios of runoff to precipitation, 13 received too much water and none met the joint target. Routing preserved the direction of volume bias at every gauge across all three validation replays.

| Check | Measured result |
| --- | --- |
| Model choice | 10 of 41 qualified at pass 162 under the joint selection rule |
| Channel delay | Median WY2012 lag was +0.5 h at 20 familiar outlets |
| State continuity | OWP matched 841,536 hourly depths within 0.00000335 mm/h |
| Local evidence | A 21.7% change in local water corresponded to 1.8% at the outlet |
| Regional rehearsal | All 2,348 divides received a gradient with weights held fixed |

*The lag check uses the v11 hydraulic settings. The local check measures absolute changes across tributaries and at their outlet, each relative to the original volume. Both checks report medians over the same 20 outlets.*

### Both regional fits selected pass 14

The local LSTM receives hourly precipitation and temperature with elevation and slope. A hydraulic approximation specific to each divide carries gauge errors back to local runoff. Full channel replays evaluate three checkpoints. A station meets the joint target at **NSE ≥ 0.50 and absolute volume bias ≤ 25%**.

Four of 13 development probes met both targets. Median NSE across all 13 was 0.274. In [CAMELS v11](verification/regional_v11_result/README.md), eight of 26 withheld gauges qualified in WY2013, with median NSE 0.320 across all 26. In [NGIAB](verification/ngiab_result/README.md), 12 of 20 qualified from October 2023 through May 2024, with median NSE 0.605 across all 20.

## The evidence spans three scales

### A station establishes how much water passed the gauge

At each recorded hour, compare simulated and measured discharge at the same location. The station provides direct evidence for the timing and volume arriving at that point. Fit on earlier dates and evaluate the following year at the same gauge to measure transfer through time.

### A tributary contributes an unobserved fraction

The hydrofabric connects each local drainage area, or divide, to a channel reach. A gauge can have hundreds of these upstream. Test whether a change at a divide affects the predicted gauge, whether the optimizer responds to the change and whether the inferred runoff is correct when a controlled reference is available. Each test answers a different question.

### A new watershed tests regional transfer

A shared model receives weather and terrain for geographically withheld watersheds. The development probes came from the CAMELS source set. The completed v11 evaluation used 26 separate stations.

Page numbers below refer to Appendix A. Pages A29–A41 document sensitivity tests with the earlier travel calibration. Pages A46–A48 use the v11 hydraulic settings. These historical checks reuse training and validation records.

| PDF pages | Analysis |
| --- | --- |
| 3–6 | Station roles, checkpoint selection and duplicate travel time |
| 7–8 | Hydraulic steps, channel crossings and a second routing method |
| 9–12 | Changes in streamflow, runoff volumes, drainage areas and storms |
| 13–15 | Persistent state, training boundaries and dry-weather behavior |
| 16–20 | Travel during training, gradient accuracy and shared updates |
| 21–28 | Local identifiability, controlled runoff and tributary observations |
| 29–35 | Repeatability, longer fitting histories and four later water years |
| 36–41 | Schedule, scaling, observation coverage, travel and initial memory |
| 42–48 | Production pilot, independent OWP checks and sensitivity |
| 49–52 | Code map, full-size rehearsal, timing and verification |
| 53–55 | Launch, evaluation, limits and reproducibility |

> **Reading the results.** Higher NSE indicates lower squared error relative to the variability of measured flow. An NSE of zero matches the measured mean as a constant predictor. A positive volume bias means excess water. A positive timing offset means late arrival.

## The CAMELS experiments separate space and time

The transferable quantity is hourly water depth delivered from an individual drainage area to its channel. One long short-term memory network (LSTM) uses the same parameters on every divide. Each divide has its own hidden and cell states. Summing simulated depth times divide area gives the generated volume upstream of a gauge. The hydraulic calculation estimates how much of that volume crosses the gauge during each hour. Discharge observations constrain that last quantity.

### Source records establish the time split

| Experiment | Warm-up starts | Fitting starts | Fitting ends | Evaluation |
| --- | --- | --- | --- | --- |
| Original v10 | Dec 2008 | Jan 2009 | Sep 2011 | WY2012 |
| Extended pilot and v11 | Oct 2000 | Oct 2001 | Sep 2011 | WY2012 |
| Earlier short fit | Jan 2005 | Jan 2006 | Sep 2008 | WY2009 to 2012 |
| Earlier extended fit | Oct 2000 | Oct 2001 | Sep 2008 | WY2009 to 2012 |

Water years (WY) start October 1 of the preceding calendar year. The intervals above include the first and last full months in UTC. WY2012 has 8,784 hours. The v10 reconstruction spans 33,600 hours per source. The extended trajectory spans 105,192 hours, with 8,760 hours of warm-up and 87,648 fitting hours. Every gauge keeps its original missing-value mask within the overlapping period.

### Basin roles separate diagnosis from testing

The v10 replay covers 41 gauges and 2,348 divides. One panel fits eight gauges and uses four others as spatial probes. A second disjoint panel fits 12 and probes nine. Each panel uses its fitting gauges alone for scaling, loss and selection. All probes appeared in v10 training.

The 26 CAMELS spatial holdouts retain their December 2008 start. The label `train` identifies fitting dates at geographically withheld locations. The `test` row covers later dates as well, from October 2012 through September 2013. Both CAMELS exports used this calendar.

> **Station roles.** The panels measure transfer within the 41-source development sample. The [v10 and v11 records](verification/regional_v11_result/v10_v11_paired.csv) archive 26 other gauges. The NGIAB study has its own watersheds and calendar.

## Joint scoring identifies v10 pass 162

At each gauge, keep every hour with an observed discharge. Hourly Nash–Sutcliffe efficiency (NSE) equals one minus the sum of squared errors divided by the sum of squared deviations from the observed mean. Volume bias equals 100 times the simulated volume divided by observed volume, minus 100. Positive bias indicates excess volume. Equal hourly durations cancel in the ratio. Both calculations use the same observed hours.

A gauge qualifies when **NSE ≥ 0.50 and absolute volume bias ≤ 25%** together. Qualification requires both metrics to be defined. Rank full hydraulic replays by number qualifying, then higher median NSE, then lower median absolute bias. An exact tie keeps the earlier model. All 41 gauges have both measures in the original validation year.

| Pass | Fit NSE | WY2012 NSE | Absolute bias | Qualifying | Old loss |
| --- | --- | --- | --- | --- | --- |
| 72 | 0.597 | 0.227 | 41.01% | 5 / 41 | 0.09979 |
| 144 | 0.749 | 0.242 | 30.15% | 7 / 41 | 0.11494 |
| 162 | 0.890 | 0.336 | 28.62% | 10 / 41 | 0.10360 |

*The table uses medians of gauge NSE and absolute validation bias. The last column is the arithmetic mean of the original station losses. The archived export remains pass 72.*

### Two outlets account for much of the loss variation

The old score divided each station's validation mean squared depth error by the square of its fitting standard deviation plus a 0.1 mm/h offset inside the square. The same change in validation NSE therefore received different weights according to the station's validation variance relative to the fitting scale.

The difference in mean loss between passes 162 and 72 was +0.00382. Contributions from Horse Creek and Leaf River were +0.01255 and +0.00540 respectively. The other stations together contributed about −0.01413. Eight stations qualified at pass 162 alone among these two checkpoints and three at pass 72 alone.

### The choice survives omission checks

The joint rule selected pass 162 in all 41 single-gauge deletions and all eight single-region deletions. In 20,000 paired draws of eight hydrologic regions with replacement, it selected 162 in 85.45%. Each draw included all gauges in each sampled region. The [resampling analysis](regional_inputs.md) describes sensitivity to composition in a single year. Thirty-one gauges fell outside the joint target at pass 162.

## The v10 replay checks volume and lag

For each of the 41 source gauges, replay 33,600 hours at each saved checkpoint. Compare the sum of upstream local inflows in m³/s with the same generated water after channel routing. Score each against observed discharge at identical valid hours. All 123 routed replays reproduced the archived observation counts, NSE, bias and RMSE within the [verification tolerances](verification/regional_replay/README.md).

![Median hourly efficiency and offset for the three checkpoints](verification/regional_report/checkpoints.png)

*Each line connects two medians from the same 41 gauges. Lag maximizes correlation over ±24 integer hours on the common interior sample. A positive lag means the simulation arrives late. All replays use nonnegative deployed runoff. Direct runoff is a timing diagnostic because the observed water has already traversed the channel.*

### Direct predictions had zero median lag

During the first 144 passes, training compared an area-weighted signed prediction directly with gauge flow. At both checkpoints, median validation lag was zero before routing and +9 hours afterward. The lag measures the alignment of the two time series at the gauge.

The last 18 passes used a fitted 48-hour response per outlet and also changed the output clamp, overlap, dropout, residual scaling and learning rate. At pass 162, eight direct series and ten routed series met both validation criteria. The channel redistributed the same generated water over time.

### A time shift tests sensitivity to alignment

Estimate a separate shift per outlet using only fitting data and a wider ±96-hour search. Apply it unchanged on matched interior validation hours. Median differences between shifted and unshifted routed NSE were +0.105, +0.073 and +0.005 at successive passes. Advancing predictions can require future values. This retrospective calculation diagnoses timing and stays outside the prediction workflow.

## Synthetic runoff separates two delays

A controlled model stores snow, soil moisture, rapid flow and groundwater at 116 divides. Each of eight basins receives its own hourly weather. The nonlinear channel routes the known runoff. Two identically initialized LSTMs learn from the resulting outlets for 100 passes. One compares upstream generation directly to the gauge. The other includes travel from each divide during training.

![Lag before and after routing in the controlled experiments](verification/regional_timing/replicated_timing.png)

*At each gauge, maximize hourly correlation over ±48 hours on identical interior samples. Interpolate between adjacent offsets at the maximum. Positive is late. Crosses show the delay of routing true runoff once at left and the extra delay of two traversals at right. Lines link runs at the same gauge.*

During the subsequent 26 weeks, median lags relative to true generation were 4.63 and 0.05 hours for the direct and travel losses, respectively. Corresponding gauge lags were 4.70 and 0.09 hours after nonlinear routing. The delay was mainly common to the basin. The timing of individual divides contributed little to the extra delay.

The measured-flow check included 74 usable fitting station-years. Median absolute lag was 0.72 hours with travel in the loss. The [timing study](verification/regional_timing/README.md) includes rain perturbations, seed checks and independent routing. A gauge label includes channel delay. Assigning the entire delay to runoff generation can count travel time twice.

## Water crosses several reaches in one hour

The model supplies one mean lateral rate per reach per hour. The channel divides the hour into adaptive steps of at most 120 seconds. Its staggered one-dimensional Saint-Venant calculation conserves water by exchanging signed face volumes. Upwind momentum transport, a pressure gradient, donor-volume limits and implicit friction govern the updates. Tributaries join the receiving reach through its upstream cell. The outlet records the signed water volume through the selected faces divided by 3,600 seconds.

The time step depends on velocity, gravity-wave speed and effective cell length. The Courant number must satisfy the 0.4 bound at both ends of a step. A failed trial rolls back. When the Courant restriction controls, the production proposal starts at 0.398. The six-event check measured a mean 21.93% difference in attempt counts relative to starting at the bound. The original controller remains available for exact reconstruction of v10.

### Throughput and signal speed have different meanings

A one-hour inflow of 4 m³/s enters the first of eight initially dry 180 m reaches. The outlet exports 79.61% of the 14,400 m³ during that hour. The remainder stays in storage. A centered ±0.001 m³/s perturbation verified the first-hour outlet derivative with respect to headwater input.

With actual network geometry, a passive tracer marks the new lateral water for one hour. Each face transfers its donor cell's labeled fraction. In six modeled events, 0.12% to 14.63% of the new volume had at least two net reach-end crossings in an hour, counting the terminal boundary, on the 500 m grid. The corresponding range at 250 m was 0.07% to 13.91%. The wave can also displace previously stored water, so the rate response can precede the arriving tracer.

### Six event windows test hydraulic sensitivity

| Change from v10 | Flow difference | Peak difference | Centroid shift |
| --- | --- | --- | --- |
| 10 min exchange | 0.00091% | 0.00131% | 0.00004 h |
| 5 min exchange | 0.00204% | 0.00277% | 0.00011 h |
| 125 m cells | 1.68% | 0.71% | 0.050 h |
| Roughness reduced 25% | 22.71% | 30.16% | 3.70 h |
| Roughness raised 25% | 17.39% | 14.13% | 3.40 h |

*Each column shows the largest absolute change across six 144-hour windows. Flow difference is summed absolute discharge difference divided by summed reference flow. Centroids weight hour by flow. Exchange tests repeat the same hourly rates. See the [router audit](regional_router.md) for solver equations, convergence and boundary checks.*

## Two dry basins have large routing differences

Route identical inputs with a [pinned t-route kernel](verification/regional_transfer/README.md), advancing tributaries before downstream reaches. Compare hourly means of twelve five-minute Muskingum–Cunge outputs with Saint-Venant hourly means. The network driver reproduced 56,160 separate segment calls.

![Discharge differences for a second routing method at identical local input](verification/regional_transfer/transfer.png)

*Sum absolute hourly flow differences across WY2012 at pass 162 and divide by cumulative Saint-Venant discharge. Rank the 41 basins. Ranks 21, 40 and 41 show the median and two largest changes. Plot the 48 hours before and 72 after the largest absolute discrepancy. Percentages cover the year.*

Both channels qualified the same ten basins. Median absolute NSE change was 0.008. Median flow difference was 2.55%, rising to 34.78% and 39.21% at 08082700 and 09512280.

Relative to the five-minute comparison, median differences were 0.33% at ten minutes, 6.54% using raw bank slopes in place of reciprocals and 12.26% using only preceding upstream flow.

In a separate dry-channel pulse check this kernel released 23% excess volume for a three-hour, 1 m³/s input. Use it to test sensitivity. At 30 of 41 gauges only a subset of tributaries at the national nexus belongs above the station. Verify those faces at handoff.

## Smaller flows magnified forecast errors

At pass 162 every source gauge lost NSE in WY2012. Two effects explain the decline. For each gauge, one minus NSE equals the mean squared error divided by observed variance. Comparing years therefore multiplies the change in mean squared error by the inverse change in observed variance.

| WY2012 divided by fitting | Median ratio | Calendar matched |
| --- | --- | --- |
| Precipitation rate | 0.884 | 0.839 |
| Mean discharge | 0.695 | 0.606 |
| Discharge standard deviation | 0.560 | 0.568 |
| 99th percentile discharge | 0.599 | 0.513 |
| Runoff divided by precipitation | 0.808 | 0.742 |

The matched check pairs the same month, day and UTC hour in water years 2010, 2011 and 2012. It pools the first two years, requires observations in all three and excludes February 29. The median retained sample was 7,560 hours per year. This controls for the incomplete first fitting year and seasonal gaps.

### Two kinds of failure coexist

Root mean squared error (RMSE) increased in 26 basins and decreased in 15. Observed variability fell in 33. The median station ratio of validation to fitting RMSE was 1.269. Replacing only the validation variance in the denominator with the fitting variance raises the median diagnostic score to 0.790. Observed validation NSE remains 0.336.

At Horse Creek, RMSE rose by a factor of 6.78 despite a 29% increase in observed standard deviation. At San Lorenzo Creek, RMSE fell by about one third while the observed standard deviation fell to 2% of its fitting value. These two hydrographs require different diagnoses even though both scores are negative.

### A few events dominate validation error

Sum squared errors over each rolling 168-hour interval where discharge was observed. The worst interval accounted for a median 42.4% of annual squared error. Fourteen stations accumulated more than half of the year's squared error in one such week. A missed storm or a false peak can dominate the annual error. Its effect on NSE depends on observed flow variability in that year.

The [station audit](regional_inputs.md) includes precipitation substitutions, leave-period-out checks, individual storms and exact observation masks.

## The runoff range narrows before routing

At each station divide total observed runoff depth by total precipitation over the hours with valid discharge. Use this ratio on fitting data to group the gauges into thirds. Repeat the calculation over WY2012 using observed, generated and routed runoff.

![Direct validation runoff against measured runoff per 100 mm of precipitation](verification/regional_inputs/runoff_ratios.png)

*Multiply each ratio by 100 to express runoff per 100 mm of rain and snow. Each point compares generated and observed volumes at a gauge. The band covers ±25% relative bias. The interquartile range (IQR) measures the spread of the middle half of the stations. The observed IQR was 38.0 mm.*

| Fitting group | Gauges | Fit NSE | WY2012 NSE | Absolute bias | Qualifying |
| --- | --- | --- | --- | --- | --- |
| Lowest | 14 | 0.788 | −0.506 | 93.3% | 0 |
| Middle | 13 | 0.880 | 0.461 | 20.3% | 5 |
| Highest | 14 | 0.924 | 0.595 | 24.1% | 5 |

*Pass 162 routed medians. Absolute bias uses WY2012 observations.*

Of the lowest 14, thirteen received too much predicted water. Of the highest 14, ten received too little. The middle half of predictions spanned 18.1 mm before routing and 18.2 mm after. Across all 123 station and checkpoint comparisons, routing preserved the direction of volume bias.

The ratios group stations by measured response during fitting. The local model uses terrain, weather and recurrent state at an ungauged divide. These groups locate volume errors using information available at the gauge.

## Polygon areas resolve a local discrepancy

### Area controls the conversion from depth to volume

A depth of 1 mm over 1 km² generates 1,000 m³. The uniform application of that depth over an hour supplies 0.27778 m³/s. Using the correct incremental area is essential when a receiving channel converts local OWP output into a lateral inflow.

For all source divides, join the original GeoPackage polygons by divide identifier to the subset supplied to training. Check each geometry and calculate its planar area in the native equal-area projection, NAD83 Conus Albers. Divide by one million for km². All 2,348 geometries passed the validity check. Their areas agreed with the local areas used by NeuralNgen within floating-point precision.

### Two records exchange 2.379 km²

All flowpath area fields agreed with the divides to within one part per million except two above San Lorenzo Creek, gauge 11151300. The [polygon comparison](verification/regional_inputs/polygon_area.csv) gives the following values.

| Incremental area | Polygon and model | Flowpath field | Relative difference |
| --- | --- | --- | --- |
| cat-3320003 | 10.9201 km² | 13.2988 km² | +21.78% |
| cat-3320014 | 10.9845 km² | 8.6058 km² | −21.66% |
| All 76 divides | 603.7879 km² | 603.7879 km² | 0.00% |

The two differences cancel at the basin scale. Their effects on generated water depend on the two local runoff rates.

### Excess generation remains at San Lorenzo Creek

Keep all hourly local depths from v10 fixed. Recalculate the upstream discharge sum using flowpath areas. Divide the change in total volume by the original volume. Across all 8,784 hours of WY2012 the changes were +0.41%, +0.95% and +1.66% at successive checkpoints. At pass 162, the original direct mean on 8,783 measured hours was 0.531 m³/s, compared with 0.059 observed. The [area substitution](verification/regional_inputs/area_effect.csv) increases the excess slightly.

Keep the polygon areas for these two lateral inflows. A check on terminal drainage area alone would miss this exchange between tributaries.

## Two storms expose opposite runoff errors

At Millers Creek near Munday, Texas (08082700), WY2012 NSE was −6.73 at pass 25 of the short fit and −9.87 at pass 14 of the long fit. These pilot selections at seed 101 use 90 days of channel warm-up.

![Rain and discharge during two Millers Creek storms](verification/regional_report/millers.png)

*Hourly discharge and six-hour rainfall in UTC. Convert generated depth to flow by area before routing (dotted) and compare with routed flow (teal). The dashed line changes only WY2012 precipitation to NLDAS at the same starting states. Compare peak timing and height within columns. Flow scales differ.*

### One October week explains 91% of annual squared error

A rolling 168-hour sum of squared errors reached its maximum in the week starting October 8 at 20 UTC. The original model generated 6.80 mm and the gauge measured 0.165 mm of equivalent depth. The channel released 7.05 mm including previously stored water. Its maximum of 23.79 m³/s compares with 0.56 m³/s observed. Resetting only the LSTM at October 1 increased the maximum to 98.53 m³/s. In the seven days centered on the September measured peak, simulated generation was zero and measured depth was 1.83 mm.

With NLDAS precipitation the October peak was 5.74 m³/s. In September the weekly maximum was 0.90 m³/s with 9.30 observed. In this eight-gauge forcing check, median NSE was 0.376 and one gauge qualified. The precipitation assigned to a given storm influences the diagnostic.

## State persists across every training week

Each divide carries a 126-element hidden vector and a 126-element cell vector. Weather advances both through gaps in discharge. In v10, every pass replayed all prior weather with the weights from the beginning of that pass. Shuffled weekly updates retrieved the saved states. Those states retained long histories. As optimization progressed, the saved states reflected increasingly old weights.

### The regional fits advance in chronological order

For a target from hour a up to hour b, the incoming state precedes a minus 336 hours. Advance it by the target length, keep that boundary for the next update, then advance another 336 hours. Differentiate through both segments together. Detach the saved boundary from earlier computations. This uses each weather hour once on the carried trajectory. It also recomputes the recent history under the current weights.

Each optimization step can assign credit over 503 or 504 hours. Earlier weather still influences runoff through the incoming state. Reset only when beginning a new pass at the archive start. During frozen replay, carry both model and channel states continuously into validation.

### A complete replay provides a reference

With fixed weights, all 144 tested weekly boundaries and predictions agreed exactly with the continuous trajectory. For 12 steps per run, reconstruct the incoming state at current weights from the archive start. Use the same 503 or 504 hours for both gradient calculations with dropout off. This isolates state staleness. Divide the norm of the difference by the reference gradient norm. The table shows median errors.

| Starting weights | Cached starts | Chronological carry |
| --- | --- | --- |
| Initialization | 0.030 | 0.002 |
| Short pilot pass 12 | 0.517 | 0.260 |
| Short pilot pass 38 | 0.500 | 0.290 |

At frozen long-pilot weights, reset both states after nine years and compare the following weekly basin runoff with uninterrupted predictions. For the week starting at day 180, six of eight RMS changes exceeded 1% of the fitting standard deviation of simulated basin-mean runoff. By the week starting at day 365 the maximum was 0.72%. A separate [controlled impulse](regional_memory.md) verified that state can retain a signal over a year.

> **Deployment.** Maintain one state pair per divide in stable order. Carry and restore both components at restarts. Verify the [actual learned memory](verification/regional_trials/retention_summary.csv) separately from the length of history that the software permits.

## Four updates share one state trajectory

Read the first and last UTC labels of each target window from the [regional calendar](verification/regional_trials/whole_calendar.csv). Subtract 00 UTC on October 1, 2001 from each timestamp and express the difference in hours. Add one hour to the last label to specify the exclusive end. Subtract 336 hours from each end of that interval to draw the dark segment. Fill the interval from the end of the dark segment to the target start with the light segment.

![How each update propagates the hidden and cell states to its successor](verification/regional_report/chronology.png)

*Dark blue advances the carried states. The arrows pass both tensors to the next update, detached from the previous gradient calculation. The light block completes the antecedent weather. Green shows the hours with eligible gauge targets. Gradients extend through the whole row.*

### The first window has 167 targets

The first incoming state contains 8,424 hours of initialization. The training calculation advances that state from hour −336 to just before hour −169. It keeps this boundary while completing the rest of the first row. The second row starts there, after the optimizer update. Its first 168 hours advance the boundary to just before hour −1. Each scored hour belongs to exactly one week.

Over ten years, 48 intervals of 167 hours and 474 intervals of 168 hours cover all 87,648 hours. Hours without measurements still drive runoff and change later states. This arrangement preserves the early weather history across updates while limiting the memory needed to compute a gradient. Frozen inference advances one hour per update.

## Two divides sustain runoff during dry weather

Divide `cat-3309901` above 11473900 received 1,256.70 mm of precipitation during WY2012. Generated runoff divided by precipitation fell from 0.242 at pass 72 to 0.018 at pass 144, then rose to 4.875 at pass 162. Its largest absolute cell activation reached 8,741 at the start of validation and 14,606 at the end. These activations are dimensionless.

### The initial state controls the anomaly

Start every comparison on October 1, 2011 with identical pass 162 weights and terrain. Change the initial states or the following weather. The alternative states belong to the nearest other divide in standardized elevation and slope. Both divides normally receive identical weather.

| Initial hidden and cell states | Validation weather | Local depth |
| --- | --- | --- |
| Original | Actual | 6,125.90 mm |
| Zero | Actual | 113.44 mm |
| Neighbor | Actual | 2.75 mm |
| Original | No rain, actual temperature | 4,506.82 mm |
| Original | No rain, constant 288 K | 5,894.11 mm |
| Neighbor | No rain, constant 288 K | 0.00 mm |

All quantities precede channel routing. Stored water can support runoff through dry weather. The [long continuations](regional_memory.md) provide another test. After three years of zero precipitation, this divide released 5,878 mm during year three at 288 K. A second divide, `cat-1016582` above 03456500, released 1,133 mm in year three at 278 K.

### Screening starts from the end of fitting

The regional code branches each divide's fitted state into 13 weeks of dry weather at 278 K and at 288 K. It flags average runoff above 0.10 mm/h during the final week at either temperature. Other checks identify divides producing more runoff than precipitation in both fitting and validation, producing zero throughout fitting or producing positive runoff in fewer than 1% of training hours.

The cutoffs prioritize review. A delayed snowmelt response, perennial spring or intermittent channel can also trigger a flag. Keep the continuous forecast intact while investigating the affected area. Resetting all states would discard the long hydrologic history needed elsewhere.

## Training assigns travel to each divide

For each network, convert local hourly depth r into an inflow by multiplying by area in km² and dividing by 3.6. Run the nonlinear channel at uniform reference rates of 0.01, 0.1 and 1 mm/h. Each reference establishes velocities and depths along all paths. Use 72-hour blocks, stopping when the last 12 outlet hours match total input within a relative error of one part per million or after twelve blocks. Reject residual errors of 0.001 or greater.

### A single backward calculation gives all paths

From the equilibrated state, run 336 hours of constant inflow. Differentiate the last outlet discharge with respect to each divide's inflow in each preceding hour, including that hour. Reverse the time index to get an impulse response at lags 0 through 335. Each response must integrate to within 1% of unity and have at most 0.05 total negative mass. Remove small negative portions and normalize each response to sum to one. Hydraulic geometry and the prescribed loading alone determine these curves.

### Each generated volume enters once

The first 0.03162 mm/h takes the low-rate response. The increment up to 0.31623 mm/h takes the middle response. Any remaining runoff takes the high-rate response. The two breakpoints are geometric means of adjacent reference rates. Convolve the three increments with their respective responses. Add the results by upstream area fraction to obtain the gauge prediction in mm/h. The 512-point Fourier transform uses 335 preceding runoff hours. Discarding the first 335 outputs avoids circular contamination in the scored hours.

### The optimizer targets residuals at all available outlets

For each station and weekly window sum the squared hourly depth residuals over observed hours. Divide this sum by N × (σ + 0.05)², where N is that station’s total number of valid fitting hours and σ its population standard deviation of hourly runoff depth in mm/h. Average the contributions over gauges and multiply by the number of windows per pass, 522 for v11 and 209 for NGIAB. Each gauge has equal nominal weight over a pass. The Adam optimizer clips the joint gradient norm to one and uses 10% dropout on features entering the output layer. A cosine schedule reduces the learning rate from 0.002 to 0.000124 at pass 14.

In the regional workflow the [projection](../src/neuralngen/distributed/travel.py) enters only the training loss. All three candidate exports undergo complete nonlinear channel replay before selection.

## The projection has measurable error

Feed each trained runoff series into the complete nonlinear channel and into each candidate approximation. Compare the estimated hydrograph with the **nonlinear model output** using NSE, total absolute difference divided by total reference discharge and the ratio of the two largest discharges. This measures agreement between calculations on the same inputs. The observational scores use a separate reference.

| Approximation | Median NSE | Lowest NSE | Flow difference | Peak ratio |
| --- | --- | --- | --- | --- |
| Immediate aggregation | 0.519 | −3.375 | 29.94% | 1.274 |
| Original fitted 48-hour filter | 0.970 | −0.650 | 9.89% | 0.986 |
| Single flow per divide | 0.977 | 0.043 | 7.26% | 0.950 |
| Three levels by basin | 0.988 | 0.635 | 4.90% | 0.968 |
| Three levels per divide | 0.988 | 0.592 | 4.68% | 0.976 |

*Each row uses 41 station hydrographs for WY2012 at pass 162. Flow differences and peak ratios are medians. The single flow is 0.1 mm/h. The basin version assigns travel fractions according to the upstream mean runoff each hour. The local version uses each divide's depth.*

### Local rate preserves separate tributary responses

In the local calculation, changing one tributary’s runoff changes just its own contribution to the projected hydrograph. A basin-wide switch can alter the timing assigned to water on other paths. Median relative RMS error for the local calculation was 9.26%.

Over the fitting records at passes 72, 144 and 162 the local method had median agreement of 0.996, 0.996 and 0.994. The corresponding validation values were 0.995, 0.993 and 0.988. The [comparison](verification/regional_replay/approximation.csv) uses the original controller for consistency with the archived hydraulics.

### Dry channels can respond differently

At 09512280 the pass 162 validation peak was 2.53 times the nonlinear peak. The flow difference reached 52.7%. The nonlinear solver tracks the wetting of a dry reach and changes in channel storage. Training uses equilibrium responses. The full nonlinear replay supplies the discharge used for selection.

## Flow paths affect the gradient direction

At a gauge peak, a nearby divide can supply too much water while a slower tributary supplies too little at that hour. Among 35 source networks with complete observations for a 120-hour peak window, 19 had opposing signs of the hydraulic loss derivative across divides in the first hour. Instantaneous aggregation gives every tributary the same sign.

### The full channel supplies a numerical reference

Use pass 162 to generate local depths, then hold the initial channel and recurrent states fixed. Differentiate half the sum of squared discharge errors with respect to hourly lateral inflows. Apply the depth-to-discharge conversion and differentiate the LSTM to obtain a second vector over shared model parameters. Repeat with each approximation of outlet flow. The cosine is the dot product divided by both vector lengths. A value of one indicates identical directions. A negative value indicates that a sufficiently small step along one descent direction increases the other objective.

| Training calculation | Inflow cosine | Weight cosine | Opposed weight vectors |
| --- | --- | --- | --- |
| Immediate aggregation | 0.213 | 0.662 | 9 / 35 |
| One fitted filter per outlet | 0.710 | 0.924 | 1 / 35 |
| One steady flow per path | 0.701 | 0.750 | 13 / 35 |
| Three flows per path | 0.918 | 0.972 | 1 / 35 |

*Values are medians over 35 events spanning 2,107 divides. Each method uses its own simulated residuals. The [individual events](verification/regional_replay/credit.csv) also report derivative magnitudes.*

### Hydrograph errors also rotate the gradient

Using the full channel residuals, the three-level calculation had median cosines of 0.973 at inflows and 0.995 at weights. This isolates the derivative of travel from the simulated residuals. With its own residuals, the median norm of the weight-gradient error was 47% of the reference norm. A close direction permits a substantial difference in step size.

> This comparison measures how closely the training procedure follows the selected hydraulic equations. The test uses fixed weights during high flows. Independent runoff observations would be required to measure physical accuracy at a divide.

## Shared updates have uneven effects

### An opposing direction can have a small effect

Take the weights at the end of a 14-pass, eight-gauge fit. At each of 522 weeks, form each gauge's derivative separately. The dot product of that gradient with the sum over gauges gives the first-order decrease per unit learning rate along the negative combined gradient. A negative value means the gauge's objective would increase for a sufficiently small step.

Without dropout, 789 of 2,955 gauge-weeks with appreciable signal opposed that direction. The signs differed within 419 weeks. After clipping each combined vector to norm one, the sum of predicted increases was 0.91% of the sum of predicted decreases. Each gauge had a negative net loss derivative. Two dropout draws gave about 39.5% opposed directions. These [direction checks](verification/regional_review/credit/vector_summary.csv) hold weights constant and omit Adam’s running moments.

### A projected step tests local descent

In a separate 52-week fit, project the proposed Adam step toward a direction that reduces every well-observed, active gauge loss to first order. Evaluate the actual loss changes using identical incoming states. Across three initializations, the projected step had negative loss changes for 642 current and 596 following gauge-weeks. Each initialization used the same 407 observed gauge-weeks.

### A second check follows four complete passes

Train continuously for four passes and score the following 26 weeks with frozen weights. Across three seeds, the relative difference in mean normalized loss after projecting the step was +3.5% without dropout and +6.1% with dropout. The joint count stayed the same. The [paired trials](verification/regional_review/updates/README.md) used identical initialization and masks within each pair. All dates fell inside the original fitting record.

The regional trainer uses Adam and monitors access to the loss. A nonzero derivative indicates that the outlet residual depends on the divide’s prediction. Full trajectories quantify how much water each divide contributes and how reproducible its behavior is.

## Low flows can lose the training signal

A weekly outlet residual can depend on water generated before the first hour of that week. A second constraint comes from the output layer. A negative raw value yields zero runoff after the nonnegative clamp. The local derivative is zero in that range.

### Two checks measure access to supervision

During training, record whether the derivative of the weekly loss with respect to a divide's local runoff exceeds one hundred-millionth of its largest hourly magnitude anywhere in the current calculation. Require positive runoff at a sensitive hour in a second count. Record the observed gauge depth in weeks without such an hour. The depth belongs to the outlet. To summarize by basin, multiply by each divide's area fraction before adding.

In a separate [frozen pilot reconstruction](verification/regional_review/credit/README.md), evaluate full gauge gradients with dropout disabled. At pass 14, 6.53% of weeks with positive observed depth had a zero gradient through the local network. Those weeks contributed just 0.12% of the total observed depth. At 09508300, 124 of 193 positive weeks in the lower half of that site's flow distribution lost all signal. The stratified check uses weeks with at least 84 observed hours and orders weeks separately at each site.

### Gradient clipping affects the number of active weeks

Run the first pass with three initializations on CPU. At gradient norm limits of one and five, 746 and 115 of 1,566 updates were clipped, respectively. The runs used matching random masks. In the top flow quartile, 75.3% and 11.8% of gauge-weeks coincided with a clipped update.

Among 9,654 positive gauge-weeks, counts without a gradient were 84 and 143 at the two limits. The relative difference in frozen fitting loss was 7.06%. The median paired difference in absolute bias was 5.45 percentage points. The [clipping check](verification/regional_review/credit/cap_pairs.csv) covers the first pass.

> A regional summary weights many high-flow hours. For intermittent outlets, check the number and volume of low-flow periods receiving a gradient as well as performance on storms.

## One outlet can hide different local responses

Take three contributing divides. For each, convolve a common 12-hour pulse with the difference between the other two travel responses in cyclic order. Choose one common factor to keep rates positive within the same response layer. Divide the resulting signed volumes by the respective contributing areas to obtain depth changes. Every divide retains its total volume. The three changes cancel each hour. After convolution to the outlet they cancel again because convolution order commutes.

![Nonunique subcatchment runoff and nonlinear outlet response](verification/regional_timing/conservative_timing.png)

*The left panels show the first 36 hours at one divide and the corresponding outlet difference. The right panel divides the integrated absolute outlet change by the area-weighted sum of absolute local changes. The control cycles the same changes across the three paths, preserving their combined magnitude. A smaller fraction means less information reaches the gauge.*

At all eight networks the projected gauge series agreed within 1.3 × 10⁻¹⁶ mm/h. The nonlinear channel retained a median 1.88% of the constructed difference compared with 35.33% for the control. Five-minute Muskingum–Cunge routing retained 3.58% and 34.78%, respectively.

The [construction](verification/regional_timing/README.md) uses freely specified input hydrographs. Shared LSTM weights restrict which hydrographs are attainable. Independent interior measurements, spatial forcing contrasts and local response checks help distinguish among attainable solutions.

## Spatial rainfall tests local responses

The synthetic storage model supplies known pre-channel runoff at every divide. A 52-week fit uses only the eight routed outlets. Evaluate the next 26 weeks at 116 divides. In one experiment all divides in a basin receive the same precipitation. In a second, divide the basin into two equal areas by elevation. Multiply rainfall by 1.8 on one half and 0.2 on the other. Reverse the multipliers between storms after at least 24 dry hours. Average across the boundary divide. Each basin's hourly total stays unchanged.

### Local response has a common and a spatial part

Subtract the area-weighted mean from each field at every hour. Sum area-weighted squared error in these deviations and divide by the corresponding sum of squared true deviations. Subtract that fraction from one to get spatial skill. Zero means the error energy equals the energy of the true deviations. All predictions in the table use the same kind of weather for fitting and evaluation.

| Rain | Training | Local NSE | Absolute bias | Qualifying | Spatial skill |
| --- | --- | --- | --- | --- | --- |
| Shared | Direct | 0.685 | 4.2% | 88 / 116 | −0.238 |
| Shared | With travel | 0.820 | 14.2% | 71 / 116 | −0.157 |
| Variable | Direct | 0.643 | 13.6% | 58 / 116 | 0.572 |
| Variable | With travel | 0.835 | 14.8% | 58 / 116 | 0.794 |

*Local efficiency and absolute bias are medians over divides. Spatial skill is the median over eight basins. Scores use the final weights after 100 passes. See the [crossed experiments](verification/regional_trials/spatial_summary.csv) for both weather regimes.*

The basin mean alone carries zero spatial information. With varying rainfall and travel in the loss, spatial skill was positive in seven of eight networks. Of the 116 divides, 83 had local NSE of at least 0.50. Twenty-five of those missed the volume threshold, leaving 58 that met both criteria.

> **Spatial evaluation.** The common response can dominate local NSE. Comparing spatial deviations against independent local measurements tests where the model assigns water among tributaries.

## One group of errors follows the storms

In the spatial rainfall experiment, 13 of 116 divides had a negative difference in future hourly NSE between passes 100 and 1. All 13 were upstream of 08082700. These scores use synthetic runoff during 26 weeks after fitting. Group membership stays fixed during the storm test.

### Reversing storm placement preserves basin rainfall

Keep the earlier weather and the fitted weights unchanged. For each future hour, replace the local rainfall with twice the basin mean minus that divide's rainfall. The two halves exchange their multipliers. Run the storage equations and the LSTM on this revised weather. Compare pass 100 local predictions to the corresponding synthetic truth under each pattern.

![Paired synthetic local skill in the 23 divides of 08082700](verification/regional_report/swapped.png)

*Order divides by elevation. The shaded divide spans the area midpoint. In the lower panel, sum squared errors over every 168-hour window. Divide the largest sum by the total over all 26 weeks. Lines pair the same divide before and after reversal.*

For the group of 13, median local NSE was −0.751 under original forcing and 0.415 after reversal. For the other ten, the values were 0.450 and −0.524. In the first group, the worst week accounted for 88% of error at the median. In a separate [reversal of earlier weather alone](verification/regional_trials/storm_swap_divides.csv), the same group had a median NSE of −0.516. Storm placement concentrated error in the half receiving heavy rain.

## One storm produced excess runoff

At 02 UTC on April 16, 2010 a 52-hour storm began at 08082700. The basin series supplied 108.70 mm. In the spatial experiment, the lower 12 divides received 195.66 mm each. The upper ten received 21.74 mm and the divide at the boundary received 151.0 mm. This boundary divide is the thirteenth member of the group on page A23. During fitting the largest 52-hour totals were 115.74 mm in the lower group and 105.12 mm in the upper group.

### A single storm tests the learned local response

Run the same model with the original weather and with only that one storm reversed. Every other hour keeps its original forcing. Keep the same states preceding the intervention. Evaluate each divide against a fresh storage-model simulation of its own weather.

Take the maximum local rate and the total generated depth during the 168 hours beginning with that storm. Find the first maximum in each series and subtract the true peak hour from the predicted one. The table gives medians across divides that received 195.66 mm.

| Heavy rain location | Pass | True peak | Model peak | Lag | True depth | Model depth |
| --- | --- | --- | --- | --- | --- | --- |
| Lower group | 1 | 1.380 | 0.753 | −12 h | 46.55 | 33.71 |
| Lower group | 100 | 1.380 | 3.515 | −1 h | 46.55 | 89.35 |
| Upper group | 1 | 1.937 | 0.753 | −12 h | 60.68 | 33.40 |
| Upper group | 100 | 1.937 | 4.095 | 0 h | 60.68 | 118.37 |

*All peak rates are in mm/h and depths in mm. These values are local runoff before channel travel. A negative lag means early.*

The [event experiment](verification/regional_trials/april_event.csv) reproduced the excess response in both groups. The storm week accounted for a median 88% and 93% of squared error over 26 weeks at the two heavy-rain locations at pass 100. The median peak lag was within one hour of zero at both locations.

The actual hourly distribution of rain within this watershed is unknown here. This intervention uses controlled rainfall contrasts and a deterministic runoff model. It establishes a failure mechanism that can be tested with independent storm observations.

## Added rain can change months of runoff

Begin four separate simulations at midnight UTC on October 1, January 1, April 1 and July 1 of WY2012. Duplicate the uninterrupted LSTM state at each date. Add 2 mm per hour to the first six hours in one copy. Keep the temperature and all later weather identical. For each divide, sum the hourly difference in generated depths over 90 days. This tests the LSTM response before routing.

### Most responses fall within the screening band

The screening band extends from −0.6 to 12.6 mm, allowing 5% of the 12 mm intervention on either side. Each divide appears at four dates. The basin check applies the same band after summing by contributing area fraction.

| Model and locations | Divide cases | Below | Above | Basins and dates outside band |
| --- | --- | --- | --- | --- |
| v10 pass 72 | 9,392 | 101 | 85 | 0 / 164 |
| v10 pass 144 | 9,392 | 351 | 667 | 10 / 164 |
| v10 pass 162 | 9,392 | 375 | 624 | 17 / 164 |
| Short, fitting basins | 1,940 | 4 | 162 | 9 / 80 |
| Decade, fitting basins | 1,940 | 0 | 199 | 8 / 80 |
| Short, probes | 3,192 | 20 | 93 | 1 / 52 |
| Decade, probes | 3,192 | 1 | 176 | 5 / 52 |

*The v10 runs use all 41 sources. Pilot rows combine the two source panels at fixed final weights and seed 101. Counts weight a large network more strongly because it contains more divides.*

At pass 162, 65 of 164 basin-dates had a flagged divide. Seventeen had a flagged basin total. The median basin increment was 2.82 mm. It ranged from −2.82 to 28.12 mm. For the decade pilots the median was 2.20 mm at the fitting basins and 3.18 mm at the probes. Across both panels one divide case fell below −0.6 mm and 375 exceeded 12.6 mm in those pilots.

Runoff over a finite interval can include earlier storage and a change in the fraction of subsequent rain released. The [interventions](verification/regional_trials/pulse_check.py) measure how simulated generation responds to a prescribed precipitation change.

## A single fit amplified later storms

The largest 90-day basin response in the short pilots occurred on the Green River near Colrain (01170100). Repeat the April 1 intervention at three initializations of both models. Track the cumulative difference in hourly basin generation over the next 183 days. Repeat the control and the perturbed branch with zero precipitation after the six-hour addition, preserving the observed temperature.

![Cumulative Green River runoff after adding 12 mm upstream of the channel](verification/regional_report/response.png)

*Each solid line subtracts the unmodified weather trajectory from the trajectory receiving 12 extra millimetres. The dotted line gives the difference with subsequent precipitation removed from both trajectories at seed 101. The vertical scales differ. The horizontal line marks 12 mm.*

### The effect depends on later inputs and initial weights

At seed 101 the short fit produced an additional 7.34 mm in seven days, 35.03 mm in 30 days and 109.74 mm in 90 days. Removing later rain reduced the 90-day response to 23.22 mm. The original forcing contained 633.1 mm over 183 days. The 86.52 mm difference quantifies the interaction with later precipitation.

At the other two seeds, the 90-day increments were 2.82 and 9.15 mm. The three decade fits gave 3.04, 10.45 and 5.44 mm. These [replays](verification/regional_trials/pulse_path.csv) illustrate one extreme selected after screening. They show that a long-lived state can amplify an input perturbation enough to alter runoff from later storms.

## Horse Creek exposes an input conflict

The network above 02297310 contains the interior station 02297155 on Horse Creek. Its ten upstream divides drain 107.2 km², 18.82% of the modeled basin. A separate gauge measures this branch, which contributes directly to the downstream fitting target. Only the downstream record entered the 12-gauge panel fit. The decade model at pass 14 gave interior NSE −0.092 in WY2012. With a uniform depth equal to the basin’s hourly mean the interior NSE was −0.093. The station had little sensitivity to this redistribution.

### The two rain series imply negative local rainfall

If the outer basin receives mean depth P and the branch receives B, the remaining area must receive (P − 0.1882 B) / 0.8118. That value was negative in 229 hours of WY2012 using AORC. In 205 of the branch's 429 wet hours, the outer basin reported zero rain. Even allowing 0.05 mm rounding in each series, 161 hours remained inconsistent. Enforcing the outer hourly totals would remove 43.3% of recorded branch precipitation, or at least 38.2% with rounding. The discrepancy concerns the area means defined by these boundaries.

### Changing rainfall alters both forecasts

Hold weights and temperature fixed. Replace precipitation from December 2008 onward, replay continuously and score the same observed WY2012 hours at each gauge.

| Rain assigned to divides | Interior NSE | Bias | Outer NSE | Bias |
| --- | --- | --- | --- | --- |
| Shared AORC | −0.092 | −31.6% | 0.066 | −2.4% |
| Branch AORC, remainder unchanged | 0.222 | −36.2% | 0.189 | −3.7% |
| NLDAS, nested areas | −0.121 | −45.8% | 0.090 | −72.2% |
| AORC totals, NLDAS fractions | −0.249 | −83.9% | 0.037 | +3.1% |

The second row changes hourly basin totals. Spreading those new totals uniformly gave NSE of 0.030 at the interior station and 0.110 at the outer station. For NLDAS, enforcing nonnegative remainder rainfall cost 0.0011% of branch water. That consistency still left large volume errors. In the last row, dry NLDAS hours use shared AORC. The [branch checks](verification/regional_trials/branch_rain.csv) motivate computing all local averages from a common gridded field and verifying their sums before calibration.

## Gauges accept different runoff patterns

For each of the 33 watersheds, take the terminal decade fit at seed 101. At every hour preserve the entire basin's generated volume. In the uniform control give each divide the basin-average depth. In the reflection control, line up the divides by average travel time at 0.1 mm/h. Assign them intervals proportional to their area, then reverse the line. A divide receives the average depth over its interval after reversal. This exchanges water between slower and faster paths, including divides with unequal areas.

Run the full nonlinear channel from the beginning of each history. Sum the absolute changes in hourly volume across divides or at the outlet, then divide by the corresponding original total volume. These sums use every hour. NSE uses observed hours only. The final column subtracts the NSE under redistribution from the original NSE at each station.

| WY2012 group | Control | Local change | Outlet change | NSE difference |
| --- | --- | --- | --- | --- |
| 20 fitting | Uniform | 15.09% | 1.02% | −0.0009 |
| 20 fitting | Reflection | 21.73% | 1.84% | −0.0008 |
| 13 probes | Uniform | 14.02% | 0.84% | −0.0026 |
| 13 probes | Reflection | 19.65% | 1.57% | −0.0033 |

*Entries are separate medians over stations. Local changes can exceed 100% because removing water in one place and adding it elsewhere both enter the absolute difference.*

### Every qualification survived both changes

For reflection, the sign of the NSE difference was positive at nine of 20 fitting sites and five of 13 probes. At 11176400, reflection changed local generation by 111.1% and outlet flow by 37.2%. The original and reflected series gave NSE −3.34 and −3.78, respectively.

The [first panel](verification/regional_trials/placement_pilot.csv) retained every qualification on fitting dates and across two extra seeds. The [second panel](verification/regional_trials/placement_confirm.csv) also retained every fitting qualification. Gauge flow constrains the total water passing that location. Local measurements help distinguish patterns with similar routed flow.

## Local runoff varies across initializations

For each pair of seeds, compare hourly local depths at matching divides over all of WY2012. Multiply absolute differences by divide area, sum over space and time, then divide by the mean of the two generated volumes. Separately compare routed discharge with the analogous calculation at each gauge. Take the median of three seed pairs at a station before computing the median across stations.

| Station role | Fitting history | Local difference | Outlet difference | Spatial agreement |
| --- | --- | --- | --- | --- |
| Eight fitting | Short | 55.5% | 41.6% | 0.369 |
| Eight fitting | Decade | 30.9% | 26.7% | 0.756 |
| Four probes | Short | 71.8% | 64.7% | 0.367 |
| Four probes | Decade | 48.8% | 43.8% | 0.687 |

Spatial agreement is the cosine between the two models' hourly deviations from their respective basin means, weighting each divide by area. A value near one indicates similar placement and timing of local departures from the basin average. It permits different magnitudes.

### Some apparently stable hydrographs hide spatial disagreement

At 03455500 the decade fit gave a median outlet difference of 14.8%. Local rates differed by 30.3%. After removing the hourly basin mean, spatial deviations accounted for 73.7% of the squared local difference. This decomposition separates common changes from compensating changes within the basin.

At 03456500, one of the four probes, the paired annual deviations across divides had a median cosine of −0.350. Two seed pairs had negative cosines. The third had a cosine of +0.903. The median outlet difference across all three pairs was 15.7%. The annual and hourly calculations answer different questions because storm-by-storm deviations can cancel over the year.

The [per-gauge measurements](verification/regional_trials/stability_gauges.csv) use the final pass of each run. Seeds change both initialization and dropout. The training gauges have different durations of replay as well as fitting. All probes have the same December 2008 start. Measurements within a network would be needed to identify the local runoff response.

## History tests use a common set of gauges

Use the screening travel curves and train for 51 passes over the short record or 14 over the decade. This gives 7,344 and 7,308 updates respectively. Keep the weights at the final pass. Replay all local and channel history. The two panels fit separate models. Each probe starts in December 2008 in both treatments. Use the common seed 101 for one pair per gauge.

![Station NSE under two fitting histories at a fixed update budget](verification/regional_report/endpoints.png)

*Each point uses the same observed WY2012 hours on both axes. Tick labels show NSE at positions 1 / (2 − NSE), which keeps very negative values visible. The diagonal marks equal scores. Dashed lines mark NSE of 0.50. Teal marks sites meeting both criteria in the decade fit.*

| Decade fit | Sites | Median absolute bias | Median NSE | Both targets |
| --- | --- | --- | --- | --- |
| Fitting basins | 20 | 19.1% | 0.528 | 9 |
| Probe basins | 13 | 51.0% | 0.250 | 5 |

The [station table](verification/regional_report/endpoints.csv) preserves both scores at each gauge. For the nine probes in the second panel, the station at the median was 02296500 for the short history and 04224775 for the decade history. A group median can represent different stations across runs.

## Probe volume errors remain large

In the 13 spatial probes, median absolute bias was 51.0% for the decade fit. The same two disjoint panels supplied 20 familiar stations and 13 probes. Gauge counts by hydrologic region describe how many observations each region contributes to the station summaries.

### Eight regions contribute to each group

Group the archived station rows by two-digit hydrologic unit code. Count stations meeting both criteria within each region and divide by the number evaluated there. Use the fixed decade fit with seed 101. Each entry gives the numerator and denominator for WY2012.

| Hydrologic region | Fitting basins | Probes |
| --- | --- | --- |
| 01 | 2 / 3 | 1 / 2 |
| 03 | 0 / 4 | 1 / 2 |
| 04 | 2 / 2 | 0 / 1 |
| 05 | 1 / 1 | 1 / 2 |
| 06 | 1 / 1 | 2 / 2 |
| 12 | 1 / 3 | 0 / 1 |
| 15 | 0 / 3 | 0 / 1 |
| 18 | 2 / 3 | 0 / 2 |

### Repeated runs share the same observations

The [regional composition check](verification/regional_report/composition.csv) resamples the eight regions with replacement 20,000 times, including all gauges each time a region is drawn. A single station can supply the entire contribution of one region in a group.

With three seeds on the first panel, 11 of 24 fitting cases and five of 12 probe cases met both criteria under the decade fit. The repeated scores represent eight fitting basins and four probes. All three runs use the same weather and discharge observations.

## Two dry probes have large volume errors

For each probe, pair WY2012 with each of the previous ten water years on the same month, day and UTC hour. Exclude February 29 and require observed discharge in both years. Weight each matched WY2012 hour equally, dividing its historical weight across available reference years. The pilots fit source gauges only. This retrospective comparison uses the frozen terminal forecasts.

All 13 gauges produced less water in WY2012 than their historical means on matched hours. The median ratios were 0.89 for precipitation and 0.80 for observed runoff. Only two stations had less runoff than in every earlier paired year.

### Absolute errors and efficiency answer different questions

| Station | Observed hours | Precipitation | Observed flow | Routed flow | NSE |
| --- | --- | --- | --- | --- | --- |
| Sycamore Creek | 6,099 | 179.9 mm | 1.59 mm | 8.28 mm | −262 |
| San Lorenzo Creek | 8,783 | 405.8 mm | 3.07 mm | 49.81 mm | −3,718 |

*The table uses all observed hours, including leap day. Convert discharge to equivalent depth using the contributing area. Both predictions use the decade fit on the second panel, at seed 101.*

The two stations had the smallest absolute hourly RMSE among the 13 probes, 0.017 and 0.027 mm/h. They also had very little observed variability. Simulated standard deviations reached 16 and 60 times the observed values. The squared difference between simulated and observed standard deviations accounts for 91% and 95% of hourly mean squared error respectively.

At Sycamore Creek (09510200), missing discharge spans 159 mm of precipitation, 47% of the annual total. The error during these intervals remains unknown. San Lorenzo Creek (11151300) lacks one rainless hour. Its 46.74 mm excess covers nearly the entire year.

### San Lorenzo lies outside its training range

Runoff divided by precipitation at San Lorenzo ranged from 0.005 to 0.055 across previous paired years. The corresponding decade fitting ratios at the 12 training stations spanned 0.098 to 0.688. The model produced 0.123 at San Lorenzo versus 0.0076 observed. Across the full set of 13 probes only six predicted ratios moved closer to the fitting median than the observed values. The [individual records](verification/regional_inputs/probes/README.md) show why this explanation applies unevenly.

## Initial weather affects early predictions

The formal CAMELS spatial run has 31 days of warm-up before the first reported hour in January 2009. The development probes have 34 months of weather before the first scored hour in October 2011. This check varies the duration of initial weather by more than eight years while holding the trained weights fixed.

### Earlier weather changes the first forecasts

For each of the 13 probes, keep the decade model at pass 14 and seed 101. Initialize both the LSTM and the channel at the start of December 2008 or the start of October 2000. Verify identical inputs on the common dates. After routing, sum the absolute hourly differences in flow and convert to depth over the upstream area. For the local comparison, take absolute differences before summing with area weights. Percentages divide by the mean of the two simulated volumes. All columns give medians across gauges.

| Comparison interval | Local mm | Outlet mm | Outlet difference |
| --- | --- | --- | --- |
| December 2008 | 19.773 | 20.159 | 61.93% |
| First week of 2009 | 1.816 | 1.784 | 12.97% |
| Week starting 90 days later | 0.200 | 0.228 | 0.69% |
| Week starting 180 days later | 0.016 | 0.016 | 2.11% |
| Week starting 365 days later | 0.00050 | 0.000505 | 0.016% |
| WY2012, all 8,784 hours | 0.000073 | 0.000022 | 0.000003% |

Percent changes can grow in a low-flow week while the absolute differences shrink. Two gauges still differed by more than 1% during the week starting January 1, 2010.

### Both starts give the same WY2012 classifications

By WY2012, the largest absolute outlet difference was 0.032 mm over the entire year at 11151300. This station's volume bias changed from +1,523% to +1,522%. All 13 [joint decisions](verification/regional_trials/probe_memory.csv) agreed between initializations. The first months deserve separate attention when using the full-period scores. In the later year these weights retained little influence from the weather before December 2008.

## Four later years show uneven transfer

For a retrospective hindcast, change the last fitting date to September 30, 2008. Fit eight gauges at each of three initializations. Both histories have one full year of initialization. The shorter record starts fitting in January 2006 and runs 51 passes. The extended record starts fitting in October 2001 and runs 20 passes. This gives 7,344 and 7,320 updates respectively. Freeze the last weights and continue both the LSTM and nonlinear channel through September 2012. The four additional gauges use a common January 2005 start.

### Eight fitting gauges contribute 24 records a year

| Water year | Short NSE | Extended NSE | Short qualify | Extended qualify | Extended absolute bias |
| --- | --- | --- | --- | --- | --- |
| 2009 | 0.473 | 0.578 | 5 / 24 | 9 / 24 | 18.7% |
| 2010 | 0.493 | 0.586 | 9 / 24 | 12 / 24 | 21.0% |
| 2011 | 0.574 | 0.343 | 11 / 24 | 5 / 24 | 27.3% |
| 2012 | 0.362 | 0.377 | 3 / 24 | 4 / 24 | 36.2% |

*Each year has eight training gauges at three seeds. Columns give median NSE, counts meeting both targets and median absolute bias. Each model uses the same weights throughout these four years.*

Across the 96 gauge-year-seed records, 30 met both targets in the extended fit. The number in any one year ranged from four to 12. A year contributes repeated weather at each of the eight locations.

### Four spatial probes contribute 48 records

Five of 48 records met both criteria in the extended fit. Changing the fit duration altered the joint classification at two probes, 03456500 and 03364500. This test samples four different sequences of storms at each probe.

The [forecast records](verification/regional_trials/hindcast_sv.csv) cover one fitting cutoff. The four years reuse the same fitted models and the three seeds reuse the same weather. This check shows how much an inference from a single evaluation year can depend on the training dates and station sample.

## Most error persists across initializations

For each observed hour, take the mean of the three independently simulated outlet discharges. The average squared error of the three forecasts equals the squared error of that mean plus the population variance across forecasts. Sum each term over identical observed hours at one gauge in one year. Divide the summed variances by the sum over hours of the mean squared error across seeds to obtain the percentage associated with differences between fits.

### The three models often miss volume in the same direction

| Fit end | History | Locations | Gauge-years | Seed variation | Same bias direction |
| --- | --- | --- | --- | --- | --- |
| 2008 | Short | Fitting | 32 | 7.5% | 26 |
| 2008 | Extended | Fitting | 32 | 7.0% | 25 |
| 2008 | Short | Probes | 16 | 6.9% | 15 |
| 2008 | Extended | Probes | 16 | 3.8% | 16 |
| 2011 | Short | Fitting | 8 | 18.8% | 6 |
| 2011 | Decade | Fitting | 8 | 5.2% | 6 |
| 2011 | Short | Probes | 4 | 12.3% | 3 |
| 2011 | Decade | Probes | 4 | 4.3% | 3 |

*Seed variation is the median share across gauge-years. The last column counts gauge-years where all three signed volume errors agreed. The 2008 fits supply four subsequent years. The 2011 fits supply one. All models in this table use the first panel.*

### Mean local runoff gives a separate trajectory

Average hourly depth across the three initializations at each divide before routing. Start the complete nonlinear calculation from the beginning of each archive. The mean local runoff trajectory met both criteria in one of 16 probe-years for the 2008 extended fits and two of four probes for the 2011 decade fit.

The [decomposition](verification/regional_trials/seed_error.csv) isolates variation across initializations. The remaining error can include input error, hydrologic response, channel assumptions and uncertainty in measured discharge. The three seeds characterize variation within each set of fitted models.

## Schedule tests reuse the same eight gauges

For the first panel, use the same decade of fitting and seed 101. Vary the length of the cosine learning rate schedule. Evaluate the last model in each schedule with the three-level projection used during training. At 14 passes the median fitting NSE was 0.680 and validation NSE was 0.568. At 28 passes the respective medians were 0.800 and 0.359. These are separate schedules from initialization.

### The projection and channel have distinct roles

In each sensitivity test, use projected flow on the eight sources to select a checkpoint by the joint rule. Score that checkpoint on the same sources with nonlinear hydraulics. All seven runs selected pass 14. The table describes the settings varied in these historical runs.

| Check | Setting |
| --- | --- |
| Calendar | Chronological, with persistent state |
| State access | Shuffled windows with cached states |
| Regularization | Dropout disabled |
| Residual weight | Scale offset of 0.01 mm/h |
| Volume | Same offset with a weekly volume penalty |
| Credit interval | 672 preceding hours |
| Rainfall | Alternating AORC and NLDAS inputs |

*All LSTM histories were continuous at inference. The calendar run includes the entire channel history. Other screens used 90 days of channel initialization. All 66 decisions across four fits agreed between initializations.*

The [screening records](verification/regional_trials/README.md) reuse stations and a validation year. In these checks, median routed NSE ranged from 0.430 to 0.662, median absolute bias from 20.7% to 43.2%, and the number meeting both criteria from one to four of eight. The regional procedure evaluates each candidate with a full channel replay.

## Scaling depth also affects travel

Depth errors can arise from a shared scale error in the output layer. Test that possibility by multiplying all generated runoff by one positive factor. Use the eight fitting stations at seed 101 after 14 passes. Keep all local time patterns and relative spatial differences intact.

### Only fitting observations set the correction

First take projected hourly depth at the gauge x and observed depth y at a station. Average x times y over its observed fitting hours. Divide by the square of that station's fitting standard deviation of y plus 0.05 mm/h inside the square. Sum over stations. Repeat with x squared in the numerator. The ratio of these two sums minimizes the normalized squared residual if the hydrograph scales linearly.

For a second estimate add the product of each station's mean x and mean y to the first sum and squared mean x to the second, in both cases dividing the added term by the square of mean y plus 0.002 mm/h inside the square. Finally, apply each multiplier to the local depths and recompute the flow-dependent travel projection before evaluating. This last step accounts for changes in timing when depth changes.

| Multiplier | Fitting absolute bias | Fitting qualify | WY2012 absolute bias | WY2012 qualify |
| --- | --- | --- | --- | --- |
| Original 1.000 | 23.1% | 4 / 8 | 20.7% | 4 / 8 |
| Hourly 1.196 | 9.3% | 6 / 8 | 39.7% | 2 / 8 |
| With volume 1.227 | 9.9% | 7 / 8 | 40.5% | 2 / 8 |

*Bias columns give station medians. The model and projection remain unchanged apart from the stated depth multiplier.*

The [scale test](verification/regional_trials/gain_check.csv) changed water production by about one fifth. The count meeting both criteria was zero at the four spatial probes with either fitted multiplier. Deployment uses the LSTM depths in mm/h with a multiplier of 1.000.

## Observation masks define the scored hours

The distributed model carries one state pair per divide and supplies generated depth to the full channel. In this coverage check, use frozen CPU inference and the December 2008 start at probes. Select the distributed columns from the [historical archive](verification/regional_trials/lumped_pairs.csv). Use the two disjoint panels at seed 101. Take the final weights in each schedule.

### Matching gauges have identical WY2012 coverage

| History | Locations | Paired hours | Median NSE | Absolute bias | Qualify |
| --- | --- | --- | --- | --- | --- |
| Short | Fitting years | 444,474 | 0.789 | 5.4% | 17 / 20 |
| Short | WY2012 known | 163,196 | 0.268 | 23.9% | 3 / 20 |
| Short | WY2012 probes | 106,065 | 0.158 | 51.7% | 1 / 13 |
| Decade | Fitting years | 1,561,383 | 0.658 | 15.9% | 13 / 20 |
| Decade | WY2012 known | 163,196 | 0.528 | 19.1% | 9 / 20 |
| Decade | WY2012 probes | 106,065 | 0.250 | 51.0% | 5 / 13 |

*Sum the valid hourly pairs across stations in each row. Compute NSE and absolute volume bias separately at each station, then take the median over stations. Counts require both criteria at the same station.*

Each WY2012 record has up to 8,784 hours per gauge. The fitting stations contributed measurements in 163,196 of 175,680 possible gauge-hours. The probes contributed 106,065 of 114,192 possible gauge-hours. Missing observations leave a gap in the error calculation while weather continues to drive the recurrent state.

The station summaries weight each gauge once. A station with gaps contributes a score on its measured hours. Observed-hour coverage can be especially relevant when an event coincides with a long gap, as at Sycamore Creek on page A32.

## The timing test measures channel delay

Fit two distributed LSTMs with the same initial weights, labels, divide rows, weather, recurrent history and optimizer. In one loss compare the instantaneous upstream area mean directly to the observations. In the other apply the three-level travel projection. Hold the update count at 7,308. Freeze each model, then route the generated water once through the full channel from the start of the archive.

![Difference in routed WY2012 timing when the training loss includes travel](verification/regional_report/timing.png)

*Each line connects two WY2012 forecasts at one gauge for seed 101. Order gauges by lag for the instantaneous loss. Shift predictions by each integer offset within ±24 hours and maximize correlation on common interior observed hours. Positive means late. The −24 h value at 09512280 reaches the search boundary.*

For the instantaneous and travel losses, median signed lags at known outlets were +6.5 and +1 hour respectively. The corresponding probe medians were +6 and +1 hour. These offsets include the hydraulic delay in the final replay.

At 09512280 the travel loss gave a +4 hour lag and NSE of −90.51. Correlation measures alignment after centering and scaling each series. A lag near zero can accompany large volume errors.

## Two channels test timing sensitivity

Route the same local runoff from the travel loss independently with the nonlinear channel and the five-minute Muskingum–Cunge channel. Compute signed lag, hourly NSE and qualification at each station. Each row reports the median lag, median NSE and joint count for WY2012 at seed 101.

| Outlets | Channel | Median lag | Median NSE | Joint count |
| --- | --- | --- | --- | --- |
| 20 known | Nonlinear | +1 h | 0.528 | 9 / 20 |
| 20 known | Five-minute | 0 h | 0.529 | 9 / 20 |
| 13 probes | Nonlinear | +1 h | 0.250 | 5 / 13 |
| 13 probes | Five-minute | +1 h | 0.250 | 4 / 13 |

### Local runoff precedes outlet discharge

At the twenty known stations, the median lag of local generation relative to observed discharge during fitting was −6.5 hours. After nonlinear routing the median was zero. The [timing records](verification/regional_trials/transport_summary.csv) hold network architecture and optimizer fixed. Local generation and routed flow represent different points along the water path.

In the first panel with three seeds, both channels gave 11 qualifying WY2012 records out of 24 at familiar gauges. This count includes repeated runs at eight sites.

### Median scores and joint counts summarize different quantities

The probe medians round to the same NSE under each channel. The joint count also depends on the absolute bias at each location. These sensitivity checks cover the two specified channel implementations. The operational receiving channel requires its own verification.

## State retention depends on initial gates

Both training procedures carry hidden and cell states throughout the same decade. The standard model initializes each forget bias to three. In the comparison, assign 63 of the 126 cells nominal time scales τ spaced logarithmically from 24 to 13,140 hours. Set their forget biases to log(τ − 1) and input biases to the opposite value. With zero input and recurrent contributions the initial forget fraction is 1 − 1 / τ. During training, weather, recurrent inputs and changing weights control the actual memory.

### The influence of a reset persisted for years at some sites

At the final pass, repeat the [state reset test](verification/regional_trials/retained_summary.csv) at all 20 fitting outlets using seed 101. Remove the first nine years of state on October 1, 2009. From that hour onward, supply both histories with identical inputs. For each week below, compute the root mean squared difference in basin-average generated depth as a percentage of its uninterrupted fitting standard deviation. Day one is the day of reset.

| Week begins | Standard median | Slower median | Standard above 1% | Slower above 1% |
| --- | --- | --- | --- | --- |
| Day 1 | 44.10% | 69.13% | 20 | 20 |
| Day 180 | 1.24% | 18.33% | 11 | 19 |
| Day 365 | 0.0027% | 1.56% | 1 | 12 |
| Day 730 | <0.00001% | 0.69% | 1 | 10 |
| Day 1,000 | <0.00001% | 0.05% | 0 | 4 |

### Retention and outlet error have separate measures

At 7,308 updates, the initialization with a range of time scales yielded median fitting NSE 0.734. Fifteen of 20 fitting stations met both criteria. In WY2012, seven of 20 familiar stations and three of 13 probes qualified. The reset test measures dependence on earlier inputs at the same weights.

The [gate experiments](verification/regional_trials/gates_summary.csv) also include three seeds for the eight-station panel. With the range of initial time scales, 20 of 24 records qualified in fitting and eight in WY2012. State dependence can carry earlier errors as well as storage information.

## The eight-gauge CAMELS pilot selected pass 14

The production trainer ran on eight source outlets with 116 distinct divides, using seed 101, the updated controller and the original archive files. Each checkpoint received a fresh replay of 105,192 hours. For the three comparisons below, all discharge observations are from these eight outlets. A separate four-basin probe replay began after the choice was fixed.

| Pass | Fitting NSE | Fitting qualify | WY2012 NSE | WY2012 absolute bias | WY2012 qualify |
| --- | --- | --- | --- | --- | --- |
| 7 | 0.513 | 3 | 0.100 | 62.5% | 2 |
| 10 | 0.607 | 6 | 0.374 | 32.6% | 1 |
| 14 | 0.672 | 7 | 0.514 | 27.5% | 2 |

*Each row uses frozen hydraulic medians and joint counts. Passes 7 and 14 tied on count. Higher median validation NSE selected pass 14.*

### Four fitting outlets reached the efficiency target in WY2012

| Gauge | Fit NSE | Fit bias | WY2012 NSE | WY2012 bias |
| --- | --- | --- | --- | --- |
| 01170100 | 0.721 | −13.3% | 0.587 | +7.6% |
| 02395120 | 0.797 | −24.7% | 0.258 | −50.2% |
| 02465493 | 0.621 | −18.8% | −0.089 | +9.9% |
| 03455500 | 0.683 | −13.9% | 0.811 | −28.8% |
| 08050800 | 0.553 | −13.4% | 0.687 | +23.8% |
| 08082700 | 0.660 | −17.0% | −1.493 | +26.2% |
| 09508300 | 0.654 | −29.4% | 0.440 | −57.4% |
| 11451100 | 0.815 | −3.6% | 0.673 | +55.6% |

All eight underestimated fitting volume. Five overestimated volume in WY2012. Stations 01170100 and 08050800 met both objectives. At 03455500 and 11451100, NSE exceeded 0.50 and volume errors had opposite signs.

The [four spatial probes](verification/regional_trials/workflow.csv) gave median NSE 0.496 and median absolute bias 22.8%. Two probes qualified, 03439000 and 03456500. Predictions were low at all four, by 4% to 65%.

## Most observed water supplied a training signal

A labeled week provides information to a divide when changing its runoff would change the loss. Record the derivative at every generated hour in the current and preceding windows. Count a divide-week as sensitive if any absolute derivative exceeds one hundred-millionth of the maximum for that divide in that window. Count it as active if a positive runoff prediction also occurs at a sensitive hour. The second condition checks whether the loss can pass back through the nonnegative output.

Average the active indicator across observed weeks. For water coverage, weight each week by its total observed depth. Average both percentages over divides using area fractions. The last column gives the lowest water coverage of any single divide. A single active hour can count an entire week, so the measure describes access to supervision.

| Eight fitting outlets | Median active | Lowest active | Median water | Lowest water | Lowest divide |
| --- | --- | --- | --- | --- | --- |
| Pass 1 | 91.95% | 78.23% | 98.28% | 97.67% | 93.63% |
| Pass 7 | 97.03% | 63.67% | 99.92% | 98.22% | 97.07% |
| Pass 14 | 98.86% | 68.57% | 99.96% | 98.72% | 97.61% |

The [pass records](verification/regional_trials/workflow_signal.csv) show that every divide had an active interval in every pass. All 7,308 steps had a nonzero gradient. The cap of one applied at 1,372 steps, 18.8% of the total.

### Low-flow coverage still varies

At 09508300 the final active fraction was only 68.6%. The weeks with access covered 98.7% of observed water. Missing low-flow derivatives can still affect baseflow and recession skill. The outlet missed WY2012 volume by 57.4%.

After the chosen pass, all 116 divides produced runoff during at least 1% of fitting hours. The highest final-week dry stress rate was 0.0412 mm/h. The count exceeding precipitation in both fitting and validation was zero. These diagnostics give context to the [local model outputs](verification/regional_trials/workflow_divides.csv). Each divide's true generated depth remains unmeasured.

## Eight networks verify hydraulic replay

For each saved pilot configuration, freeze the exported model and recompute the entire 12-year trajectory. Verify the generated volume for every divide against the fitting and validation totals. Sum incremental inflow directly at the gauge and compare this with discharge from the serial implementation of the hydraulic solver. Score both on the same observation mask.

| Period | Pass | Direct NSE | Routed NSE | Direct lag | Routed lag |
| --- | --- | --- | --- | --- | --- |
| Fitting | 7 | 0.410 | 0.513 | −4.0 h | 0.0 h |
| Fitting | 10 | 0.545 | 0.607 | −3.5 h | 0.0 h |
| Fitting | 14 | 0.586 | 0.672 | −3.0 h | 0.0 h |
| WY2012 | 7 | −0.067 | 0.100 | −5.0 h | 0.0 h |
| WY2012 | 10 | 0.253 | 0.374 | −5.0 h | 0.0 h |
| WY2012 | 14 | 0.346 | 0.514 | −4.5 h | +0.5 h |

*Station medians. Lag maximizes correlation on common hours at integer offsets within ±24 hours. Positive means late. The direct and routed series share an observation mask at each station.*

### Residual timing errors concentrate at individual stations

At the selected pass, routed lag was +1 hour at 03455500 and +4 hours at 08050800. At 02465493 the routed series had a lag of −14 hours and NSE of −0.089. The sign records whether the simulated response arrived before or after the observed flow.

The [hourly histories](verification/regional_trials/workflow_timing.csv) agree with the original CUDA outlet scores at the three checkpoints. For the two checkpoints with archived hourly validation predictions, the largest difference was below 1.2 × 10⁻¹³ m³/s. A [repeat of the complete CUDA evaluation](verification/regional_trials/repeated_replay.csv) at pass 10 recovered the archived summary and the new timing columns. All 70,272 hourly outputs agreed with the serial replay within 1.0 × 10⁻¹³ m³/s. Each check disabled training gradients on the model. Both regional fits calculated direct and routed diagnostics together.

## OWP reproduced hourly runoff and state

The receiving Basic Model Interface (BMI) advances one hour per call. Run the unmodified OWP implementation from a zero start at the largest divide by area in each of the eight pilot basins. At each hour set precipitation and air temperature, advance the model, then read depth and flux. Simulate the same divide in its full spatial batch in NeuralNgen. Compare every hourly depth, both state vectors at every chunk boundary and volume flux against the depth and incremental area conversion.

| Interval | Hourly pairs | State pairs | Largest depth discrepancy |
| --- | --- | --- | --- |
| Initial year | 70,080 | 416 | 0.000000838 mm/h |
| Ten fitting years | 701,184 | 4,176 | 0.000003341 mm/h |
| WY2012 | 70,272 | 424 | 0.000002596 mm/h |

*Each comparison uses the same selected model at pass 14. The table gives upper bounds rounded outward for the absolute difference. The full test used 841,536 hourly pairs.*

Sum signed differences over 12 years before taking absolute values. The largest site total was below 0.000315 mm. Within each site and period, compute the root mean square state difference across components and boundaries. The largest [hidden and cell differences](verification/regional_trials/workflow_bmi.csv) were below 0.00000060 and 0.000068 respectively.

### The transfer files also detect a weekly reset

Copy the model, scaler and configuration into a new directory. Adjust the receiving run path. Drive a warm and a cold site for 336 hours, including a 36 mm, 12-hour event centered on the weekly boundary. Compare against the supplied hourly runoff using tolerance 0.00005 mm/h plus 0.02% of the reference rate.

The [relocated pilot](verification/regional_trials/transfer_bmi_pilot.csv) matched both trajectories to within 0.000000052 mm/h. Repeating the second week from zero changed all 168 predictions beyond tolerance at both sites. This procedure tests units, input ordering, scaling, state continuity and inference. The receiving channel needs its own verification against flows.

## Small hydraulic changes alter learned weights

### Two sets of travel responses reproduce two fits

The first screening calculations used a Courant proposal factor of 1.000. The production pilot used 0.995 to reduce rejected steps. Compare the normalized travel responses at the same three reference rates. Sum the absolute differences over 336 lags for each divide and rate. The largest sum across 348 curves was 0.002489. Each individual curve sums to one.

Repeat both complete 14-pass fits using the production trainer at seed 101. Hold all station order, labels, predictor values, dates, input statistics, optimizer settings and initial weights fixed. Supply the two different sets of responses. The [repetitions](verification/regional_trials/replay_updates.csv) reproduced each reference’s pass losses, clipping counts and final parameter tensors exactly. Both ended at the same GPU random state as the production run. The two fits followed different paths starting in pass one.

### Frozen hydraulics explain little of the change

After training, run both sets of weights with both step controllers through the full nonlinear channel. For each period, sum absolute hourly discharge differences and divide by the reference volume. Across the 40 checks with fixed weights the maximum was below 0.00388%. All 40 qualification decisions agreed.

Next fix the evaluation controller at 0.995 and compare the learned weights. Measure the absolute difference between paired hydrographs relative to their mean volume. For local depth, sum the absolute hourly volume differences over all divides before computing the fraction. Take medians over gauges.

| Period | Local difference | Outlet difference | Qualifying at 1.000 | At 0.995 |
| --- | --- | --- | --- | --- |
| Fitting | 26.23% | 21.49% | 4 / 8 | 7 / 8 |
| WY2012 known | 33.13% | 26.67% | 4 / 8 | 2 / 8 |
| WY2012 probes | 35.71% | 32.91% | 2 / 4 | 2 / 4 |

*The last two columns refer to the controller used to construct the training responses. Both have identical hydraulic evaluation settings.*

The [crossed runs](verification/regional_trials/controller_effect.csv) explain the different results reported for screening and production. The same initialization can yield substantially different forecasts after 7,308 updates. Save the calibrated curves with the optimizer state when resuming.

## Three seeds test calibration sensitivity

Use the same eight training stations and four probes at seeds 101, 211 and 353. Pair training on the existing response curves with training on the production curves. Keep the final weights after 14 passes in both cases. Compare all distributed outputs with continuous nonlinear routing under the same 0.995 proposal factor. The results below concern WY2012. Repeated seeds provide three estimates at each gauge from the same weather and observations.

### Each gauge contributes one record per seed

| Seed | Known, screening | Known, regional | Probes, screening | Probes, regional |
| --- | --- | --- | --- | --- |
| 101 | 4 / 8 | 2 / 8 | 2 / 4 | 2 / 4 |
| 211 | 4 / 8 | 2 / 8 | 1 / 4 | 1 / 4 |
| 353 | 3 / 8 | 2 / 8 | 2 / 4 | 1 / 4 |

The median absolute difference in local volume trajectories between calibrations was 31.4% across the 24 familiar-station pairs and 39.3% across the 12 probe pairs. The calculation uses the volume weights on page A46.

### Repeated scores share weather and observations

For the regional fit, median [correlation lag](verification/regional_trials/paired_final.csv) was zero for 24 familiar cases and +1 hour for 12 probe cases. Median absolute bias was 29.6% for familiar cases and 23.8% for probes. These summaries treat each station and seed combination as a record.

At 01170100 the production model met both criteria in all three repetitions. At 08050800 it did so twice, and at 03455500 once. Only one probe, 03456500, qualified at all three seeds. The [station pairs](verification/regional_trials/controller_seeds.csv) indicate how few watersheds account for multiple qualifying records.

This sensitivity test uses the last weights after a fixed number of updates. Full regional runs evaluate three checkpoints with the routed source objective. The second panel supplies separate stations for a single seed.

## Four of 13 CAMELS probes met both targets

For each disjoint panel, take the final weights at seed 101 after 7,308 updates. Count each station once. The distributed procedure uses the v11 settings and a complete hydraulic replay with proposal factor 0.995. Calculate WY2012 scores on the observed hours at each station. Each panel has its own fitted weights.

| Locations | Panel | Median NSE | Median absolute bias | Median lag | Qualify |
| --- | --- | --- | --- | --- | --- |
| Familiar | First | 0.514 | 27.5% | +0.5 h | 2 / 8 |
| Familiar | Second | 0.298 | 28.5% | 0 h | 5 / 12 |
| Familiar | Both | 0.445 | 27.5% | +0.5 h | 7 / 20 |
| Probes | First | 0.496 | 22.8% | +1 h | 2 / 4 |
| Probes | Second | −0.108 | 35.4% | +2 h | 2 / 9 |
| Probes | Both | 0.274 | 27.3% | +1 h | 4 / 13 |

*Medians for both panels pool [individual stations](verification/regional_trials/paired_final.csv). Lag gives the integer offset of maximum correlation at each station. These development records come from the 41 CAMELS sources.*

### At one probe the volume error was +1,604%

Probes 03439000, 03456500, 01181000 and 03346000 met both targets. Station 02427250 had NSE 0.591 and volume bias +39.5%. At 11151300, NSE was −4,953 and volume bias reached +1,604%. A station summary gives this outlet one observation in a sample of 13.

The [summary](verification/regional_trials/paired_summary.csv) records these same station groups. The v11 and NGIAB experiments used the 0.995 factor for both calibration and evaluation.

## The code separates runoff and channel flow

The [NeuralNgen](../README.md) implementation places reusable components under `src/neuralngen/distributed/` and experiment drivers in `scripts/`. Both regional fits share the runoff model, travel calculation, optimizer and export format.

### Each divide carries its own state

- `train_owp_snow.py` launches the CAMELS experiment. The NGIAB driver `train_ngiab_regional.py` loads native cases through `ngiab_cases.py`. Both lock the run, verify station roles and pin station order.
- `owp_archive.py` builds the longer source chronology in memory. `data.py` and `camels.py` resolve the fabric, indexed catchments, attributes, clocks, units, observation masks and gauge faces. The model receives precipitation, air temperature, elevation and slope.
- `owp.py` implements the rainfall–runoff network, fitted input and output scaling, recurrent states, nonnegative output and OWP serialization. Separate hidden and cell vectors retain each divide's history.

### Channel responses connect runoff to gauge errors

- `routing.py` defines the channel geometry, water storage and momentum updates. `_cuda.py` and `_routing.cu` implement accelerated forward and reverse calculations. `travel.py` uses the channel derivatives to estimate three volume-preserving responses per divide.
- `owp_regional.py` arranges all sources in a fixed order, advances state, computes the projected outlet residuals and updates the shared weights. `optimization.py` supplies the area fractions and masked loss calculation.
- `training.py` groups hydraulic replays and calculates station scores. `owp_response.py` manages restarts and publishes frozen checkpoints. `diagnostics.py` ranks the checkpoints. `owp_diagnostics.py` checks the training signal and tests local behavior.

### The exported model supplies local runoff

`score_owp_snow.py` reconstructs the input inventory, checks the selected model and publishes holdout outputs together. `verify_coastal_holdout.py` supplies shared export checks. The verification directories under `development_logs_and_review/` contain the [experiments](verification/regional_trials/README.md) and their measurement tables. The trained OWP component uses only the local LSTM and its transforms. At deployment, the receiving channel takes the resulting lateral water once.

## All 2,348 divides received an initial derivative

The rehearsal used the original 41 CAMELS source gauges. We computed the channel responses with the v11 controller and loaded weather and labels through WY2012. A recorder replaced the optimizer for one 522-window pass. The model digest stayed identical across the pass.

### Missing observations delay the first contribution

| Calibration or supervision check | Result |
| --- | --- |
| Steady flow operating points | 123 |
| Largest absolute error in response mass | 0.00000408 |
| Largest negative response mass before adjustment | 0.02103 |
| Longest mean delay of a divide | 139.95 h |
| Active divides through window 1 | 2,334 |
| Active divides through window 2 | 2,336 |
| Active divides through window 314 | 2,348 |
| Smallest active interval count at any divide | 208 |
| Optimizer updates | 0 |

Each [time interval](verification/regional_trials/window_support.csv) has observations at 27 to 41 outlets. Two divides had a derivative at their runoff rates in the first window and first passed one through a positive output in the second. All 12 divides above 08050800 first received a signal during window 314. This [gauge’s first label](verification/regional_trials/gauge_support.csv) is at 06 UTC on October 1, 2007. Each of its 208 observed weeks supplied an active derivative at every one of its divides.

### Loss weights and input normalization serve different purposes

The training objective divides each station's contribution by its own observed count. At 08050800 there are 34,313 observed fitting hours. Before variance scaling, an hour there receives 2.55 times the weight of one at a complete station.

The input scaler uses one weather and terrain contribution per divide. A [sensitivity test](verification/regional_trials/moments.py) assigned each basin equal weight, then apportioned that weight by area within the basin. With projected flow at seed 101, six familiar outlets and three probes qualified under this transformation. The residual loss uses separate weights for gauge errors.

## Frozen hydraulic replay takes most of the pilot time

The GB10 used one GPU process at a time. The LSTM trained on CUDA. Frozen evaluations ran the local LSTM on CPU using OWP inference arithmetic and grouped the independent hydraulic calculations on CUDA.

| Measured task | Time |
| --- | --- |
| All 41 networks, three operating points per network | 745 s |
| 41 networks, 522 backward windows at fixed weights | 152 s |
| Eight-network pilot, all 14 optimization passes | 116 s |
| Pilot pass 7, continuous hydraulic evaluation | 312 s |
| Pilot pass 10, continuous hydraulic evaluation | 289 s |
| Pilot pass 14, continuous hydraulic evaluation | 276 s |
| Eight-network workflow including four probes | 19 min 24 s |

*The first row sums the 41 [calibration times](verification/regional_trials/calibration_runtime.csv). The first two rows are separate full-size exercises. The last row spans the entire pilot from starting the job through the signal report. The three frozen evaluations took about 75% of the pilot's elapsed time.*

### Evaluation groups preserve basin states

Take a high-inflow week per basin, a November 2011 week and a June 2012 week at v10 pass 162. Start each channel from zero. The [channel times](verification/regional_replay/batch_benchmark.csv) for all 41 networks were 29.44 s in eight groups and 14.05 s in one group. Discharge and step counts agreed. Frozen execution stores the hourly states. Each basin retains its own state and time step.

The v11 weather tensor for the training pass stored 41 distinct records, 63.2 MB. The trainer expands the current window by divide in the same order as the recurrent states. Peak PyTorch allocation during the [fixed-weight pass](verification/regional_trials/whole_summary.csv) reached 13.22 GB. The GB10 shares physical memory across CPU and GPU. This statistic covers PyTorch device allocations only.

The completed v11 fit used 7,308 optimizer updates, three full source replays and a 26-station evaluation. The NGIAB fit used 2,926 updates over four fitting years. It evaluated three checkpoints at 60 source gauges and the selected model at 20 spatial reserves.

## The workflow passed the integration checks

The [historical integration run](verification/regional_report/integration.txt) passed all 567 checks in 197.59 seconds. The full repository suite on 28 December passed 633 tests with 14 PyTorch deprecation warnings. The environment included the official OWP model and BMI, NGIAB preprocessing modules and a native NextGen executable.

### The code protects the experimental split

The regional driver checks the source and target manifests, network identifiers and time roles. It pins station order in an adjacent file. The restart state ties the model, optimizer and hydraulic responses to the training studies, parameter settings, numerical backend and progress. A new physical observation, a changed input file or an altered station order can invalidate a comparison. Retain the original files while a run is in progress.

A process interruption during an optimization pass repeats that pass from the last saved boundary. A failure in frozen replay returns to the saved model awaiting its evaluation. Test cases cover early interruptions and restoration through model selection. Restart checks include hidden and cell vectors, forecast values and optimizer history.

### A completed result has a separate validation path

After the three full source evaluations the workflow identifies the selected checkpoint. The scoring code rechecks the shared split, inputs and OWP handoff. It publishes the spatial scores and provenance together. A repeated launch checks an existing completed result against the recorded inventory. A failed check requires inspection of the affected files.

### Scientific acceptance follows engineering verification

At the selected NGIAB checkpoint, the 60 source gauges had a median validation NSE of 0.585. The direction of volume bias persisted through routing at all 60. The [reserve records](verification/ngiab_result/holdout.csv) show that 11 of the 12 gauges meeting both test criteria had underestimated period maxima. Each maximum uses all hours with paired discharge.

> **Interface verification.** The [OWP comparison](verification/ngiab_handoff/README.md) tested the selected NGIAB export over 970,368 divide hours. The largest absolute difference in hourly runoff depth from NeuralNgen was below 0.000001 mm.

## Each launcher verifies its completed run

The [CAMELS guide](../docs/distributed.md#launch-the-persistent-owp-regional-run-v11) describes the 41-source, 26-target manifest in `/data/ngen/owp_snow/`. The [NGIAB guide](../docs/distributed.md#train-the-60-ngiab-watersheds) uses 60 sources and 20 reserves in `/data/ngen/regional/`. Both launchers select their Python interpreter on the GB10.

```bash
cd ~/NeuralNgen
tmux new-session -d -s owp-v11 -c "$PWD" 'bash scripts/run_owp_regional.sh'
tail -F runs/owp_snow_distributed_v11.log
```

The commands above address the historical v11 run. Its manifest retains an `epochs` value of 30. Both regional procedures train for 14 passes and evaluate passes 7, 10 and 14. The corresponding NGIAB command is below.

```bash
cd ~/NeuralNgen
tmux new-session -d -s ngiab-v1 -c "$PWD" 'bash scripts/run_ngiab_regional.sh'
tail -F runs/ngiab_regional_v1.log
```

The session survives logout. Ctrl+C stops the log viewer. The adjacent `.status` file reports `running` or the exit code. A zero exit signals completion or successful verification of a completed result. After an interruption, repeat the command when the old session has ended. Preserve the split file, inputs and output directory.

### Source validation determines the selected export

In `runs/owp_snow_distributed_v11/` and `runs/ngiab_regional_v1/`, `passes.csv` records optimizer behavior and `history.csv` the frozen evaluations. The station records are in `fitting_history.csv` and `validation_history.csv`. The selection is in `best.json`. Local checks use `source_audit.csv`, `review_divides.csv` and `training_signal-*.csv`.

The file `holdout/summary.csv` summarizes spatial transfer. Individual scores appear in `holdout/metrics.csv`. The test row also withholds time. Two pairs of CAMELS target gauges share upstream areas.

### The receiving channel takes each lateral flow once

Copy the three files in `handoff.json`. Keep the weights and `config.yml` at the top level and the scaler under `train_data/`. In the copy, set `run_dir` to the absolute destination path. Check `transfer_check.csv` hourly from a zero start per site, retaining both recurrent states. BMI depth in metres times 1,000 gives millimetres. Hourly depth in mm times local area in km² divided by 3.6 gives m³/s.

## Local runoff still needs independent evidence

### The gauge constrains water passing a point

An hourly discharge record combines local generation, network transport and stored water. Compensating changes above a station can leave the gauge almost unchanged. The state and gradient checks show continuity and access to the loss. The timing comparisons establish how much of a measured delay the chosen channel can explain. Independent measurements within a network are needed to identify locally correct generation.

The CAMELS experiments assigned one precipitation and temperature series to each basin. Terrain and recurrent state distinguished its divides. The [NGIAB collection](verification/ngiab_regional/README.md) used local averages of a common gridded product. Summing those averages by area above interior and terminal gauges provides a check on precipitation and drainage boundaries.

### The receiving router changes the forecast

The receiving channel’s drainage areas, junction faces, geometry, time convention and initial storage affect gauge discharge. First compare the two routers with isolated tributary pulses of known volume, then with identical continuous lateral inflows. Compare volume, storm centroid, peak and lag at interior and terminal gauges. For the CAMELS replay above 11151300, verify that the receiving channel uses the two local polygon areas on page A11.

### The evaluation periods sample different conditions

The v10 and v11 spatial evaluations share 26 CAMELS stations. Both test WY2013 with two nested station pairs. Those pairs share portions of their contributing areas.

The NGIAB test spans October 2023 through May 2024. Weather resolution, fitting period and station sample all changed. The comparison across collections cannot isolate any one effect. The three snow and one dry reserve watersheds give limited evidence about those climate groups. The [terrain check](verification/ngiab_terrain/README.md) identified two snow watersheds with most of their area above the training elevation range.

### Release requires a local model check

Review the dry-weather and runoff-volume flags, the spatial coverage of training derivatives and examples from contrasting terrain and flow regimes. Preserve the three inference files together. Test the hourly parity records through the receiving BMI before using those weights to supply its channel.

## The evidence can be checked station by station

The [scorebook](regional_scorebook.xlsx) gives historical CAMELS station values. Filter by eight-digit station ID and align periods before interpreting the scores. The [v11 tables](verification/regional_v11_result/README.md) cover the 26 CAMELS targets. The [NGIAB tables](verification/ngiab_result/README.md) cover 60 source and 20 reserve stations.

### The verification scripts reproduce the calculations

- The [development journal](regional_iterations.md) records the experiments, verification failures, fixes and decisions in UTC.
- The [station and input review](regional_inputs.md) covers forcing gaps, volume ratios, recent weather, uncertainty and event concentration.
- The [source replay](verification/regional_replay/README.md) reconstructs the archived models, gradient comparisons and speed measurements.
- The [router review](regional_router.md) contains channel equations, step rejection, hydraulic tests, mass closure and tracer checks.
- The [alternative routing study](verification/regional_transfer/README.md) describes the comparison solver, station faces, source revision and checks against the upstream implementation.
- The [persistent-state review](regional_memory.md) includes restart controls, derivative checks, long recessions and hourly inference.
- The [credit analysis](verification/regional_review/credit/README.md) measures access to gauge supervision at the divide level. The [optimizer comparison](verification/regional_review/updates/README.md) measures the effects of shared updates.
- The [timing experiments](verification/regional_timing/README.md) test local generation against known synthetic fields and construct responses that look identical at an outlet.
- The [regional pilot instructions](verification/regional_trials/README.md) specify training, comparisons, historical periods and the OWP interface verification.
- The [build instructions](verification/regional_report/README.md) reproduce the CAMELS figures, scorebook and supporting analysis from the measurement tables.

### The report links each analysis to its evidence

The [OWP report](regional_training_report.pdf) opens with the completed experiments. The [TeX source](../manuscript/owp_report.tex) defines the main text. The guide on page A2 indexes this appendix. The Markdown preserves relative links. Hourly archives and fitted models remain on the workstation.

