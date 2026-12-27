# Distributed runoff learning for NextGen

**27 December 2026   /   Regional hydrology and model transfer**

> **Decision.** Run the 41-source experiment with the persistent regional procedure. Treat its frozen spatial evaluation as the next test of transfer. The launch configuration met both targets at four of 13 development probes. Its accuracy on new watersheds remains uncertain.

### Large volume errors appear before routing

In the archived v10 run, the final model reached a median hourly Nash–Sutcliffe efficiency (NSE) of 0.890 on fitting dates and 0.336 in the next water year. At the 14 gauges with the lowest fitting ratios of runoff to precipitation, 13 received too much water and none met the joint target. Routing preserved the direction of volume bias at every gauge across all three validation replays.

| Check | Measured result |
| --- | --- |
| Model choice | 10 of 41 qualified at pass 162, up from 5 at the archived pass 72 |
| Channel delay | Median WY2012 lag fell from +6.5 h to +0.5 h at 20 familiar outlets |
| State continuity | OWP matched 841,536 hourly depths within 0.00000335 mm/h |
| Local evidence | A 21.7% change in local water corresponded to 1.8% at the outlet |
| Regional rehearsal | All 2,348 divides received a gradient with weights held fixed |

*The delay comparison adds travel during fitting in the launch configuration. The local check compares absolute changes across tributaries and at their outlet, each relative to the original volume. Both results are medians over the same 20 outlets.*

### The next run has one training procedure

The local LSTM receives hourly precipitation and temperature with elevation and slope. A hydraulic approximation specific to each divide carries gauge errors back to local runoff. Three full channel replays rank models by how many gauges reach **NSE ≥ 0.50 and absolute volume bias ≤ 25%** together.

Across 13 probes, median NSE reached 0.274 for the distributed model and 0.132 for the lumped control. Both targets were met at four and three probes respectively. The full regional fit and all 26 formal spatial evaluations remain for the next run.

## The evidence spans three scales

### A station establishes how much water passed the gauge

At each recorded hour, compare simulated and measured discharge at the same location. The station provides direct evidence for the timing and volume arriving at that point. Fit on earlier dates and evaluate the following year at the same gauge to measure transfer through time.

### A tributary contributes an unobserved fraction

The hydrofabric connects each local drainage area, or divide, to a channel reach. A gauge can have hundreds of these upstream. Test whether a change at a divide affects the predicted gauge, whether the optimizer responds to the change and whether the inferred runoff is correct when a controlled reference is available. Each test answers a different question.

### A new watershed tests regional transfer

Train a shared model on one group of watersheds, then supply a second group with weather and terrain. The development probes are source watersheds reserved within each small experiment. The operational evaluation uses a separate set of 26 stations.

Pages 29 through 41 compare training choices using the earlier travel calibration. Pages 46 through 48 repeat the comparison with the hydraulic settings in the launch script. Use page 48 for the final comparison against lumped training.

| PDF pages | Analysis |
| --- | --- |
| 3–6 | Station roles, checkpoint selection and duplicate travel time |
| 7–8 | Hydraulic steps, channel crossings and a second routing method |
| 9–12 | Changes in streamflow, runoff volumes, drainage areas and storms |
| 13–15 | Persistent state, training boundaries and dry-weather behavior |
| 16–20 | Travel during training, gradient accuracy and shared updates |
| 21–28 | Local identifiability, controlled runoff and tributary observations |
| 29–35 | Repeatability, longer fitting histories and four later water years |
| 36–41 | Schedule, scaling, lumped control, travel and initial memory |
| 42–48 | Production pilot, independent OWP checks and sensitivity |
| 49–52 | Code map, full-size rehearsal, timing and verification |
| 53–55 | Launch, evaluation, limits and reproducibility |

> **Reading the results.** Higher NSE indicates lower squared error relative to the variability of measured flow. An NSE of zero matches the measured mean as a constant predictor. A positive volume bias means excess water. A positive timing offset means late arrival.

## Each experiment tests a different prediction

The transferable quantity is hourly water depth delivered from an individual drainage area to its channel. One long short-term memory network (LSTM) uses the same parameters on every divide. Each divide has its own hidden and cell states. Summing simulated depth times divide area gives the generated volume upstream of a gauge. The hydraulic calculation estimates how much of that volume crosses the gauge during each hour. Discharge observations constrain that last quantity.

### Source records establish the time split

| Experiment | Warm-up starts | Fitting starts | Fitting ends | Evaluation |
| --- | --- | --- | --- | --- |
| Original v10 | Dec 2008 | Jan 2009 | Sep 2011 | WY2012 |
| Extended pilot | Oct 2000 | Oct 2001 | Sep 2011 | WY2012 |
| Earlier short fit | Jan 2005 | Jan 2006 | Sep 2008 | WY2009 to 2012 |
| Earlier extended fit | Oct 2000 | Oct 2001 | Sep 2008 | WY2009 to 2012 |

Water years (WY) start October 1 of the preceding calendar year. The intervals above include the first and last full months in UTC. WY2012 has 8,784 hours. The v10 reconstruction spans 33,600 hours per source. The extended trajectory spans 105,192 hours, with 8,760 hours of warm-up and 87,648 fitting hours. Every gauge keeps its original missing-value mask within the overlapping period.

### Basin roles separate diagnosis from testing

The v10 replay covers 41 gauges and 2,348 divides. A development panel fits eight of those gauges and uses four others as spatial probes. A second disjoint panel fits 12 and probes nine. Probes supply no labels, normalization statistics or checkpoint scores to their panel. All have appeared in v10 training and remain development data.

The 26 formal spatial holdouts retain the original start in December 2008. In their output, `train` names calendar dates. Every one of those basins is geographically withheld throughout. The `test` row additionally withholds time, covering October 2012 through September 2013. The previous workflow had already reported these scores. This review made no new predictions there or in the subsequent source test year.

> **Interpretation.** The replays diagnose changes through time at familiar outlets. Smaller experiments test the procedure. Only a new regional fit and a frozen export evaluation can quantify performance on the operational split.

## The objective selects pass 162

At each gauge, keep every hour with an observed discharge. Hourly Nash–Sutcliffe efficiency (NSE) equals one minus the sum of squared errors divided by the sum of squared deviations from the observed mean. Volume bias equals 100 times the simulated volume divided by observed volume, minus 100. Positive bias indicates excess volume. Equal hourly durations cancel in the ratio. Both calculations use the same observed hours.

A gauge qualifies when **NSE ≥ 0.50 and absolute volume bias ≤ 25%** together. Undefined metrics cannot qualify. Rank full hydraulic replays by number qualifying, then higher median NSE, then lower median absolute bias. An exact tie keeps the earlier model. All 41 gauges have both measures in the original validation year.

| Pass | Fit NSE | WY2012 NSE | Absolute bias | Qualifying | Old loss |
| --- | --- | --- | --- | --- | --- |
| 72 | 0.597 | 0.227 | 41.01% | 5 / 41 | 0.09979 |
| 144 | 0.749 | 0.242 | 30.15% | 7 / 41 | 0.11494 |
| 162 | 0.890 | 0.336 | 28.62% | 10 / 41 | 0.10360 |

*The table uses medians of gauge NSE and absolute validation bias. The last column is the arithmetic mean of the original station losses. The archived export remains pass 72.*

### Two outlets changed the prior decision

The old score divided each station's validation mean squared depth error by the square of its fitting standard deviation plus a 0.1 mm/h offset inside the square. The same change in validation NSE therefore received different weights according to the station's validation variance relative to the fitting scale.

From pass 72 to 162, Horse Creek alone added 0.01255 to mean loss and Leaf River added 0.00540. The net increase over all stations was only 0.00382. Meanwhile NSE improved at 30 gauges and absolute bias improved at 27. Eight new stations met both targets and three lost that status.

### The choice survives omission checks

The new rule picked 162 in all 41 single-gauge deletions and all eight single-region deletions. In 20,000 paired draws of eight hydrologic regions with replacement, it picked 162 in 85.45%. Each draw included all gauges in each sampled region. The central 95% of changes in the fraction qualifying spanned −6.25 to +29.55 percentage points. The [resampling analysis](regional_inputs.md) describes sensitivity to composition in a single year. Ten successes still leave 31 gauges below the objective.

## Routing raised median NSE after refinement

For each of the 41 source gauges, replay 33,600 hours at each saved checkpoint. Compare the sum of upstream local inflows in m³/s with the same generated water after channel routing. Score each against observed discharge at identical valid hours. All 123 routed replays reproduced the archived observation counts, NSE, bias and RMSE within the [verification tolerances](verification/regional_replay/README.md).

![Median hourly efficiency and offset for the three checkpoints](verification/regional_report/checkpoints.png)

*Each line connects two medians from the same 41 gauges. Lag maximizes correlation over ±24 integer hours on the common interior sample. A positive lag means the simulation arrives late. All replays use nonnegative deployed runoff. Direct runoff is a timing diagnostic because the observed water has already traversed the channel.*

### The first two checkpoints anticipate no further travel

During the first 144 passes, training compared an area-weighted signed prediction directly with gauge flow. At both checkpoints, median validation lag was zero before routing and +9 hours afterward. Routing improved validation NSE at 16 stations at pass 72 and 17 at pass 144.

The last 18 passes used a fitted 48-hour response per outlet and also changed the output clamp, overlap, dropout, residual scaling and learning rate. Pass 162 generated water earlier. Routing now improved NSE at 40 of 41 stations in fitting and 34 in validation. Joint successes on validation went from eight before routing to ten after it.

### Removing a fixed delay explains less of the final error

Estimate a separate shift per outlet using only fitting data and a wider ±96-hour search. Apply it unchanged on matched interior validation hours. The median paired gains in routed hourly NSE were 0.105, 0.073 and 0.005 at successive passes. Advancing predictions can require future values. This retrospective calculation diagnoses timing and stays outside the prediction workflow.

## Direct fitting can learn channel delay

A controlled model stores snow, soil moisture, rapid flow and groundwater at 116 divides. Each of eight basins receives its own hourly weather. The nonlinear channel routes the known runoff. Two identically initialized LSTMs learn from the resulting outlets for 100 passes. One compares upstream generation directly to the gauge. The other includes travel from each divide during training.

![Lag before and after routing in the controlled experiments](verification/regional_timing/replicated_timing.png)

*At each gauge, maximize hourly correlation over ±48 hours on identical interior samples. Interpolate between adjacent offsets at the maximum. Positive is late. The crosses show the delay of routing true runoff once at left and the extra delay of two traversals at right. Each connecting line compares the two training methods.*

The direct fit lagged true basin generation by a median 4.63 hours in the subsequent 26 weeks. With travel included, the lag was 0.05 hours. After nonlinear routing the corresponding gauge lags were 4.70 and 0.09 hours. The relative timing of divides within a basin explained little of the extra delay. The model learned mainly a shared basin delay.

With measured discharge, including travel moved routed predictions earlier in 72 of 74 usable fitting station-years. Absolute lag fell in 67, with the median falling from 4.23 to 0.72 hours. The [timing study](verification/regional_timing/README.md) includes rain perturbations, seed checks and independent routing. Direct fitting can absorb channel delay. Routing that output adds travel a second time.

## Water crosses several reaches in one hour

The model supplies one mean lateral rate per reach per hour. The channel divides the hour into adaptive steps no longer than 120 seconds. Its staggered one-dimensional Saint-Venant calculation conserves water by exchanging signed face volumes. Upwind momentum transport, a pressure gradient, donor-volume limits and implicit friction govern the updates. Tributaries join the receiving reach through its upstream cell. The outlet records the signed water volume through the selected faces divided by 3,600 seconds.

The time step depends on velocity, gravity-wave speed and effective cell length. The Courant number must satisfy the 0.4 bound at both ends of a step. A failed trial rolls back. Starting slightly below the bound, at 0.398 when the Courant restriction controls, reduced attempts by 21.93% on average in the six-event comparison. The original controller remains available for exact reconstruction of v10.

### Throughput and signal speed have different meanings

A one-hour inflow of 4 m³/s enters the first of eight initially dry 180 m reaches. The outlet exports 79.61% of the 14,400 m³ during that hour. The remainder stays in storage. A centered ±0.001 m³/s perturbation verified the first-hour outlet derivative with respect to headwater input.

With actual network geometry, a passive tracer marks the new lateral water for one hour. Each face transfers its donor cell's labeled fraction. In six modeled events, 0.12% to 14.63% of the new volume had at least two net reach-end crossings in an hour, counting the terminal boundary, on the 500 m grid. The corresponding range at 250 m was 0.07% to 13.91%. The wave can also displace previously stored water, so the rate response can precede the arriving tracer.

### Hydraulic assumptions dominate the exchange interval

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

Sum squared errors over each rolling 168-hour interval where discharge was observed. The worst interval accounted for a median 42.4% of annual squared error. Fourteen stations accumulated more than half of the year's squared error in one such week. The high fitting scores show the network's ability to reproduce the particular events it saw. The combination of missed events, false peaks and reduced flow variability explains why repeating the same short record gave little assurance about later years.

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

A simple volume estimate using each station's fitting runoff ratio times validation precipitation achieved 24.9% median absolute bias. Only 19 of 41 routed predictions beat it. This benchmark needs previous flow measurements. The model must infer response from terrain, weather and history to work at an ungauged divide.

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

NLDAS rain reduced the October peak to 5.74 m³/s. The September weekly maximum was 0.90 m³/s versus 9.30 observed. Across eight gauges it reduced median NSE from 0.544 to 0.376 and the number qualifying from four to one. These products differ enough to change the diagnosis of individual storms.

## State persists across every training week

Each divide carries a 126-element hidden vector and a 126-element cell vector. Hours without discharge observations still advance both. In v10, every pass replayed all prior weather with the weights from the beginning of that pass. Shuffled weekly updates retrieved the saved states. Those states retained long histories. As optimization progressed, the saved states reflected increasingly old weights.

### The new pass moves forward in time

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

Over ten years, 48 intervals of 167 hours and 474 intervals of 168 hours cover all 87,648 hours. Hours without measurements still drive runoff and change later states. This arrangement preserves the early weather history across updates while limiting the memory needed to compute a gradient. Each frozen inference row in a receiving system can advance one hour at a time without any overlap.

## Two divides sustain runoff without rain

Divide `cat-3309901` above 11473900 received 1,256.70 mm of precipitation during WY2012. Generated runoff divided by precipitation fell from 0.242 at pass 72 to 0.018 at pass 144, then rose to 4.875 at pass 162. Its largest absolute cell activation reached 8,741 at the start of validation and 14,606 at the end. These internal values have no physical storage units.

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

From the equilibrated state, run 336 hours of constant inflow. Differentiate the last outlet discharge with respect to each divide's inflow in each preceding hour, including that hour. Reverse the time index to get an impulse response at lags 0 through 335. Each response must integrate to within 1% of unity and have at most 0.05 total negative mass. Remove small negative portions and normalize each response to sum to one. These curves depend on hydraulic geometry and forcing level. They use no measured flow or fitted rainfall–runoff weights.

### Each generated volume enters once

The first 0.03162 mm/h takes the low-rate response. The increment up to 0.31623 mm/h takes the middle response. Any remaining runoff takes the high-rate response. The two breakpoints are geometric means of adjacent reference rates. Convolve the three increments with their respective responses. Add the results by upstream area fraction to obtain the gauge prediction in mm/h. The 512-point Fourier transform uses 335 preceding runoff hours. Discarding the first 335 outputs avoids circular contamination in the scored hours.

### The optimizer targets residuals at all available outlets

For each station and weekly window sum the squared hourly depth residuals over observed hours. Divide this sum by N × (σ + 0.05)², where N is that station’s total number of valid fitting hours and σ its population standard deviation of hourly runoff depth in mm/h. Sum the contributions over gauges and multiply by 522 divided by the number of gauges. Each gauge has equal nominal weight over a pass. The Adam optimizer clips the joint gradient norm to one and uses 10% dropout on features entering the output layer. A cosine schedule reduces the learning rate from 0.002 to 0.000124 at pass 14.

In the regional workflow the [projection](../src/neuralngen/distributed/travel.py) enters only the training loss. All three candidate exports undergo complete nonlinear channel replay before selection.

## The projection matched most hydrographs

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

The two three-level methods gave similar outlet errors. With the local calculation, changing one tributary's runoff changes just its own contribution to the projected hydrograph. A basin-wide switch can alter the timing assigned to water on other paths. The local method also had lower median relative RMS error, 9.26% versus 9.64%.

Over the fitting records at passes 72, 144 and 162 the local method had median agreement of 0.996, 0.996 and 0.994. The corresponding validation values were 0.995, 0.993 and 0.988. The [comparison](verification/regional_replay/approximation.csv) uses the original controller for consistency with the archived hydraulics.

### Dry channels can respond differently

At 09512280 the pass 162 validation peak was 2.53 times the nonlinear peak. The flow difference reached 52.7%. Equilibrium responses cannot fully represent the first wetting of a dry reach or the filling and draining of channel storage. Full replay protects the checkpoint decision. Training still sees the approximation.

## Travel improves the direction of learning

At a gauge peak, a nearby divide can supply too much water while a slower tributary supplies too little at that hour. Among 35 source networks with complete observations for a 120-hour peak window, 19 had opposing signs of the hydraulic loss derivative across divides in the first hour. Instantaneous aggregation gives every tributary the same sign.

### The full channel supplies a numerical reference

Use pass 162 to generate local depths, then hold the initial channel and recurrent states fixed. Differentiate half the sum of squared discharge errors with respect to hourly lateral inflows. Apply the depth-to-discharge conversion and differentiate the LSTM to obtain a second vector over shared model parameters. Repeat with each faster estimate of outlet flow. The cosine is the dot product divided by both vector lengths. A value of one indicates identical directions. A negative value indicates that a sufficiently small step along one descent direction increases the other objective.

| Training calculation | Inflow cosine | Weight cosine | Opposed weight vectors |
| --- | --- | --- | --- |
| Immediate aggregation | 0.213 | 0.662 | 9 / 35 |
| One fitted filter per outlet | 0.710 | 0.924 | 1 / 35 |
| One steady flow per path | 0.701 | 0.750 | 13 / 35 |
| Three flows per path | 0.918 | 0.972 | 1 / 35 |

*Values are medians over 35 events spanning 2,107 divides. Each method uses its own simulated residuals. The [individual events](verification/regional_replay/credit.csv) also report derivative magnitudes.*

### Hydrograph errors also rotate the gradient

When each method used identical residuals from the full channel, the three-level method reached median cosines of 0.973 at inflows and 0.995 at weights. The lower values with its own residuals indicate that differences in the simulated hydrograph also matter. With its own residuals, the median norm of its weight-gradient error was 47% of the reference norm. A close direction permits a substantial difference in step size.

> This comparison measures how closely the training procedure follows the selected hydraulic equations. The test uses fixed weights during high flows. Independent runoff observations would be required to measure physical accuracy at a divide.

## Shared updates have uneven effects

### An opposing direction can have a small effect

Take the weights at the end of a 14-pass, eight-gauge fit. At each of 522 weeks, form each gauge's derivative separately. The dot product of that gradient with the sum over gauges gives the first-order decrease per unit learning rate along the negative combined gradient. A negative value means the gauge's objective would increase for a sufficiently small step.

Without dropout, 789 of 2,955 gauge-weeks with appreciable signal opposed that direction. The signs differed within 419 weeks. After clipping each combined vector to norm one, the summed adverse effects amounted to 0.91% of the favorable effects. Every gauge had a net favorable sum. Two dropout draws increased the opposed fraction from 26.7% to about 39.5% while preserving about 99.4% of the deterministic first-order gain. These [direction checks](verification/regional_review/credit/vector_summary.csv) hold weights constant and omit Adam's running moments.

### Forcing simultaneous descent helped the current week

In a separate 52-week fit, project the proposed Adam step toward a direction that reduces every well-observed, active gauge loss to first order. Compare the actual changes from the original and corrected steps using identical incoming states. At three initializations, the count of improved gauge-weeks rose from 489 to 642 on the current targets and from 484 to 596 on the following targets. These counts reuse 407 observed gauge-weeks at each initialization.

### Longer comparisons favor the original optimizer

Train continuously for four passes and score the following 26 weeks with frozen weights. Across three seeds the correction raised mean normalized loss by 3.5% without dropout and 6.1% with dropout. The count satisfying both targets stayed the same. The [paired trials](verification/regional_review/updates/README.md) used identical initialization and masks within each pair. All dates fell inside the original fitting record.

The regional method retains ordinary Adam and monitors which divides receive a signal. A nonzero derivative indicates an opportunity to learn. Improvement throughout a region must be measured across the full trajectory, including how much water each divide contributes and how reproducible its behavior is.

## Low flows can lose the training signal

A weekly outlet residual can depend on water generated before the first hour of that week. A second constraint comes from the output layer. A negative raw value yields zero runoff after the nonnegative clamp. In that case the residual cannot change that raw value through the local derivative.

### Two checks separate access to supervision from improvement

During training, record whether the derivative of the weekly loss with respect to a divide's local runoff exceeds one hundred-millionth of its largest hourly magnitude anywhere in the current calculation. Require positive runoff at a sensitive hour in a second count. Record the observed gauge depth in weeks without such an hour. The depth belongs to the outlet. To summarize by basin, multiply by each divide's area fraction before adding.

In a separate [frozen pilot reconstruction](verification/regional_review/credit/README.md), evaluate full gauge gradients with dropout disabled. At pass 14, 6.53% of weeks with positive observed depth had no gradient through the local network. Those weeks contributed just 0.12% of the total observed depth. At 09508300, 124 of 193 positive weeks in the lower half of that site's flow distribution lost all signal. The stratified check uses weeks with at least 84 observed hours and orders weeks separately at each site.

### Looser clipping produces mixed effects

Run the first pass with three initializations on CPU. Raise the maximum joint gradient norm from one to five with matching random masks. The number of clipped updates fell from 746 to 115 of 1,566. In the top flow quartile the share of gauge-weeks attached to a clipped update dropped from 75.3% to 11.8%.

The number of positive gauge-weeks without a gradient rose from 84 to 143 out of 9,654. Frozen fitting loss increased 7.06%. In the following year three of 24 repeated cases qualified with the larger cap, compared with zero under the original cap. Median paired absolute bias increased 5.45 percentage points. The [comparison](verification/regional_review/credit/cap_pairs.csv) covers one pass. It gives limited support for changing the norm limit.

> A regional summary weights many high-flow hours. For intermittent outlets, check the number and volume of low-flow periods receiving a gradient as well as performance on storms.

## One outlet can hide different local responses

Take three contributing divides. For each, convolve a common 12-hour pulse with the difference between the other two travel responses in cyclic order. Choose one common factor to keep rates positive within the same response layer. Divide the resulting signed volumes by the respective contributing areas to obtain depth changes. Every divide retains its total volume. The three changes cancel each hour. After convolution to the outlet they cancel again because convolution order commutes.

![Nonunique subcatchment runoff and nonlinear outlet response](verification/regional_timing/conservative_timing.png)

*The left panels show the first 36 hours at one divide and the corresponding outlet difference. The right panel divides the integrated absolute outlet change by the area-weighted sum of absolute local changes. The control cycles the same changes across the three paths, preserving their combined magnitude. A smaller fraction means less information reaches the gauge.*

At all eight networks the projected gauge series agreed within 1.3 × 10⁻¹⁶ mm/h. The nonlinear channel retained a median 1.88% of the constructed difference compared with 35.33% for the control. Five-minute Muskingum–Cunge routing retained 3.58% and 34.78%, respectively.

The [construction](verification/regional_timing/README.md) uses freely specified input hydrographs. Shared LSTM weights restrict which hydrographs are attainable. Independent interior measurements, spatial forcing contrasts and local response checks help distinguish among attainable solutions.

## Spatial rainfall reveals local skill

The synthetic storage model supplies known pre-channel runoff at every divide. A 52-week fit uses only the eight routed outlets. Evaluate the next 26 weeks at 116 divides. In one experiment all divides in a basin receive the same precipitation. In a second, divide the basin into two equal areas by elevation. Multiply rainfall by 1.8 on one half and 0.2 on the other. Reverse the multipliers between storms after at least 24 dry hours. Average across the boundary divide. Each basin's hourly total stays unchanged.

### Local response has a common and a spatial part

Subtract the area-weighted mean from each field at every hour. Sum area-weighted squared error in these deviations and divide by the corresponding sum of squared true deviations. Subtract that fraction from one to get spatial skill. Zero means the deviation error matches that from putting an equal depth everywhere. Positive values measure the proportional error reduction relative to that uniform estimate. All predictions in the table use the same kind of weather for fitting and evaluation.

| Rain | Training | Local NSE | Absolute bias | Qualifying | Spatial skill |
| --- | --- | --- | --- | --- | --- |
| Shared | Direct | 0.685 | 4.2% | 88 / 116 | −0.238 |
| Shared | With travel | 0.820 | 14.2% | 71 / 116 | −0.157 |
| Variable | Direct | 0.643 | 13.6% | 58 / 116 | 0.572 |
| Variable | With travel | 0.835 | 14.8% | 58 / 116 | 0.794 |

*Local efficiency and absolute bias are medians over divides. Spatial skill is the median over eight basins. Scores use the final weights after 100 passes. See the [crossed experiments](verification/regional_trials/spatial_summary.csv) for both weather regimes.*

When rain was shared, assigning the exact basin mean to every divide qualified all 116. Such a forecast supplies zero spatial information. With varying rainfall this control qualified 61. Training with travel recovered spatial differences in seven of eight networks and improved median local NSE. The count with local NSE of at least 0.50 rose from 76 to 83. Of these, 18 and 25 missed the volume threshold, leaving 58 successes in both cases.

> **Meaning for OWP.** An outlet score or even a local NSE dominated by the common response cannot establish that the model puts the right quantity of water in each tributary. Check spatial deviations as well as total volume where local reference data exist.

## One group of errors follows the storms

In the spatial rainfall experiment the travel-trained model improved future hourly NSE from pass 1 to pass 100 at 103 of 116 divides. All 13 declines occurred upstream of 08082700. For comparison, the shared-rain experiment improved at all 116. These scores use synthetic runoff during 26 weeks after fitting.

### Reverse storm placement while keeping basin rainfall fixed

Keep the earlier weather and the fitted weights unchanged. For each future hour, replace the local rainfall with twice the basin mean minus that divide's rainfall. The two halves exchange their multipliers. Run the storage equations and the LSTM on this revised weather. Compare pass 100 local predictions to the corresponding synthetic truth under each pattern.

![Paired synthetic local skill in the 23 divides of 08082700](verification/regional_report/swapped.png)

*Order divides by elevation. The shaded divide spans the area midpoint. In the lower panel, sum squared errors over every 168-hour window. Divide the largest sum by the total over all 26 weeks. Lines pair the same divide before and after reversal.*

In the original group of 13, median local NSE moved from −0.751 to 0.415. The other ten moved from 0.450 to −0.524. In the first group, the worst week accounted for 88% of error at the median. In a separate [reversal of earlier weather alone](verification/regional_trials/storm_swap_divides.csv), the same group still had a median NSE of −0.516. Changing where the same storms fell during evaluation reversed the skill contrast.

## Better peak timing coincided with excess water

At 02 UTC on April 16, 2010 a 52-hour storm began at 08082700. The basin series supplied 108.70 mm. In the spatial experiment, the lower 12 divides received 195.66 mm each. The upper ten received 21.74 mm and the divide at the boundary received 151.0 mm. This boundary divide is the thirteenth member of the group that lost NSE. During fitting the largest 52-hour totals were 115.74 mm in the lower group and 105.12 mm in the upper group.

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

The [event experiment](verification/regional_trials/april_event.csv) reproduced the excess response in both groups. The storm week accounted for a median 88% and 93% of squared error over 26 weeks at the two heavy-rain locations at pass 100. Both forecasts improved timing while amplifying a storm outside the local fitted range.

The actual hourly distribution of rain within this watershed is unknown here. This intervention uses controlled rainfall contrasts and a deterministic runoff model. It establishes a failure mechanism that can be tested with independent storm observations.

## Added rain can change months of runoff

Begin four separate simulations at midnight UTC on October 1, January 1, April 1 and July 1 of WY2012. Duplicate the uninterrupted LSTM state at each date. Add 2 mm per hour to the first six hours in one copy. Keep the temperature and all later weather identical. For each divide, sum the hourly difference in generated depths over 90 days. This tests the LSTM before routing, with no streamflow observations in the calculation.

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

At pass 162, 65 of 164 basin-dates had a flagged divide. Only 17 had a flagged basin total. The median basin increment was 2.82 mm. It ranged from −2.82 to 28.12 mm. For the decade pilots the median was 2.20 mm at the fitting basins and 3.18 mm at the probes. Across both panels the count below −0.6 mm fell from 24 to one. The count above 12.6 mm increased from 255 to 375.

Runoff over a finite interval can include earlier storage and a change in the fraction of subsequent rain released. The [interventions](verification/regional_trials/pulse_check.py) identify sensitivity worth inspecting. They provide no independent water-balance equation for the LSTM.

## A single fit amplified later storms

The largest 90-day basin response in the short pilots occurred on the Green River near Colrain (01170100). Repeat the April 1 intervention at three initializations of both models. Track the cumulative difference in hourly basin generation over the next 183 days. Repeat the control and the perturbed branch with zero precipitation after the six-hour addition, preserving the observed temperature.

![Cumulative Green River runoff after adding 12 mm upstream of the channel](verification/regional_report/response.png)

*Each solid line subtracts the unmodified weather trajectory from the trajectory receiving 12 extra millimetres. The dotted line gives the difference with subsequent precipitation removed from both trajectories at seed 101. The vertical scales differ. The horizontal line marks 12 mm.*

### The effect depends on later inputs and initial weights

At seed 101 the short fit produced an additional 7.34 mm in seven days, 35.03 mm in 30 days and 109.74 mm in 90 days. Removing later rain reduced the 90-day response to 23.22 mm. The original forcing contained 633.1 mm over 183 days. The 86.52 mm difference quantifies the interaction with later precipitation. It cannot identify the source of each millimetre released.

At the other two seeds, the 90-day increments were 2.82 and 9.15 mm. The three decade fits gave 3.04, 10.45 and 5.44 mm. These [replays](verification/regional_trials/pulse_path.csv) illustrate one extreme selected after screening. They show that a long-lived state can amplify an input perturbation enough to alter runoff from later storms.

## Horse Creek exposes an input conflict

The network above 02297310 contains the interior station 02297155 on Horse Creek. Its ten upstream divides drain 107.2 km², 18.82% of the modeled basin. A separate gauge measures this branch, which contributes directly to the downstream fitting target. Only the downstream record entered the 12-gauge panel fit. The decade model at pass 14 gave interior NSE −0.092 in WY2012. Replacing every local runoff series by the basin's hourly mean depth gave −0.093 after routing. The observations give little evidence of a benefit from the learned spatial pattern at that location.

### The two rain series cannot both describe these areas

If the outer basin receives mean depth P and the branch receives B, the remaining area must receive (P − 0.1882 B) / 0.8118. That value was negative in 229 hours of WY2012 using AORC. In 205 of the branch's 429 wet hours, the outer basin reported zero rain. Even allowing 0.05 mm rounding in each series, 161 hours remained inconsistent. Enforcing the outer hourly totals would remove 43.3% of recorded branch precipitation, or at least 38.2% with rounding. This checks the area-mean interpretation for these boundaries. It cannot locate the source of the discrepancy.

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

Run the full nonlinear channel from the beginning of each history. Sum the absolute changes in hourly volume across divides or at the outlet, then divide by the corresponding original total volume. These sums use every hour. NSE uses observed hours only. The final column subtracts control NSE from learned NSE at each station. A positive value favors the learned placement.

| WY2012 group | Control | Local change | Outlet change | NSE difference |
| --- | --- | --- | --- | --- |
| 20 fitting | Uniform | 15.09% | 1.02% | −0.0009 |
| 20 fitting | Reflection | 21.73% | 1.84% | −0.0008 |
| 13 probes | Uniform | 14.02% | 0.84% | −0.0026 |
| 13 probes | Reflection | 19.65% | 1.57% | −0.0033 |

*Entries are separate medians over stations. Local changes can exceed 100% because removing water in one place and adding it elsewhere both enter the absolute difference.*

### Every qualification survived both changes

For reflection, learned placement improved outlet NSE at nine of 20 fitting sites and five of 13 probes. Individual differences could be large. At 11176400, reflection changed local generation by 111.1% and outlet flow by 37.2%. NSE declined from −3.34 to −3.78. Both predictions missed the target.

The [first panel](verification/regional_trials/placement_pilot.csv) and [second panel](verification/regional_trials/placement_confirm.csv) also retained every qualification on fitting dates and across the two extra seeds on the first panel. A gauge supplies strong evidence about the total water passing that location. Local measurements are needed to distinguish patterns with similar routed flow.

## Longer histories improve repeatability

For each pair of seeds, compare hourly local depths at matching divides over all of WY2012. Multiply absolute differences by divide area, sum over space and time, then divide by the mean of the two generated volumes. Separately compare routed discharge with the analogous calculation at each gauge. Take the median of three seed pairs at a station before computing the median across stations.

| Station role | Fitting history | Local difference | Outlet difference | Spatial agreement |
| --- | --- | --- | --- | --- |
| Eight fitting | Short | 55.5% | 41.6% | 0.369 |
| Eight fitting | Decade | 30.9% | 26.7% | 0.756 |
| Four probes | Short | 71.8% | 64.7% | 0.367 |
| Four probes | Decade | 48.8% | 43.8% | 0.687 |

Spatial agreement is the cosine between the two models' hourly deviations from their respective basin means, weighting each divide by area. A value near one indicates similar placement and timing of local departures from the basin average. It permits different magnitudes.

### Some apparently stable hydrographs hide spatial disagreement

At 03455500 the decade fit reduced the median outlet difference to 14.8%. Local rates still differed by 30.3%. After removing the hourly basin mean, spatial deviations accounted for 73.7% of the squared local difference. This decomposition separates common changes from compensating changes within the basin.

At 03456500, one of the four probes, the paired annual deviations across divides had a median cosine of −0.350. Two seed pairs had negative cosines. The third had a cosine of +0.903. The median outlet difference across all three pairs was 15.7%. The annual and hourly calculations answer different questions because storm-by-storm deviations can cancel over the year.

The [per-gauge measurements](verification/regional_trials/stability_gauges.csv) cover final passes rather than selected exports. The decade fits showed lower group medians of local and outlet variation across seeds. Seeds change both initialization and dropout. The training gauges received a longer history during replay as well as fitting. All probes have the same December 2008 start. Measurements within a network would be needed to tell which local pattern is closest to the true response.

## Hourly NSE rose at 28 of 33 gauges

Use the screening travel curves and train for 51 passes over the short record or 14 over the decade. This gives 7,344 and 7,308 updates respectively. Use the last weights without selecting on performance. Replay all local and channel history. The two panels fit separate models. Each probe starts in December 2008 in both treatments. Use the common seed 101 for one pair per gauge.

![Paired efficiency at constant update budget](verification/regional_report/endpoints.png)

*Each point uses the same observed WY2012 hours on both axes. Tick labels show NSE at positions 1 / (2 − NSE), which keeps very negative values visible. Points above the diagonal improve. Dashed lines mark NSE of 0.50. Teal points also meet the volume criterion in the decade fit.*

| Group | Improved NSE | Smaller absolute bias | Median NSE | Both targets |
| --- | --- | --- | --- | --- |
| Fitting basins | 17 / 20 | 13 / 20 | 0.268 to 0.528 | 3 to 9 |
| Probe basins | 11 / 13 | 8 / 13 | 0.158 to 0.250 | 1 to 5 |

In the second panel, seven of nine probes improved. The median still fell from −0.130 to −0.363. The middle station changed from 02296500 to 04224775, which improved from −2.688 to −0.363. Median paired change in this group was +0.150. The [station table](verification/regional_report/endpoints.csv) preserves both values.

## Probe volume errors remain large

In the 13 spatial probes, median absolute bias was 51.7% after the short fit and 51.0% after the long fit. The median of the paired changes was −13.1 percentage points. The statistic obtained by pairing basins before taking a median describes changes at the same sites. Differences of separate group medians describe a change in the center of the distribution.

### The paired comparison varies across regions

Keep both forecasts and measurements at each gauge together. Draw eight hydrologic regions with replacement and include all their gauges each time a region is drawn. Repeat 20,000 times separately for the two groups at seed 101. The [central 95% ranges](verification/regional_report/composition.csv) describe sensitivity to regional composition in this one year.

| Metric for decade minus short fit | Training basins | Probes |
| --- | --- | --- |
| Median paired NSE change | +0.176 | +0.116 |
| Regional range | +0.097 to +0.531 | +0.036 to +0.202 |
| Median change in absolute bias | −6.3 points | −13.1 points |
| Regional range | −9.8 to −0.6 | −31.5 to +15.0 |
| Fraction qualifying | +30.0 points | +30.8 points |
| Regional range | +14.3 to +53.3 | +10.0 to +46.7 |

### Repeated initializations give related evidence

Three independent seeds on the first panel gave 24 paired results for the eight training basins. The longer fit improved NSE in 19 and absolute bias in 14. The number meeting both targets rose from one to eleven. For four probes the corresponding counts were eleven and seven improvements in twelve comparisons. Three qualified after short fitting and five after long fitting.

The five-minute comparison channel produced the same counts of improved NSE for those training basins and probes. The number meeting both criteria rose from two to eleven at the training basins and from three to five at the probes. The two channel methods agree on the direction of the aggregate change. The repeated scores share observations. They represent eight training basins and four probes.

## Two dry probes have large volume errors

For each probe, pair WY2012 with each of the previous ten water years on the same month, day and UTC hour. Exclude February 29 and require observed discharge in both years. Weight each matched WY2012 hour equally, dividing its historical weight across available reference years. The pilots used no probe discharge for fitting. This retrospective comparison uses the frozen terminal forecasts.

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

## More warm-up left probe decisions unchanged

The formal spatial run has 31 days of warm-up before the first reported hour in January 2009. The development probes have 34 months of weather before the first scored hour in October 2011. That short history could disadvantage a model trained with a full year of warm-up and continuous state carry. The following comparison measures the effect of adding more than eight years of initial conditions.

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

### Later probe errors survive the longer initialization

By WY2012, the largest absolute outlet difference was 0.032 mm over the entire year at 11151300. This station's volume bias changed from +1,523% to +1,522%. All 13 [joint decisions](verification/regional_trials/probe_memory.csv) agreed between initializations. The first months deserve separate attention when using the full-period scores. In the later year these weights retained little influence from the weather before December 2008.

## Four later years show uneven transfer

For a retrospective hindcast, change the last fitting date to September 30, 2008. Fit eight gauges at each of three initializations. Both histories have one full year of initialization. The shorter record starts fitting in January 2006 and runs 51 passes. The extended record starts fitting in October 2001 and runs 20 passes. This gives 7,344 and 7,320 updates respectively. Freeze the last weights and continue both the LSTM and nonlinear channel through September 2012. The four additional gauges use a common January 2005 start.

### Known locations benefited most in the first two years

| Water year | Short NSE | Extended NSE | Short qualify | Extended qualify | Extended absolute bias |
| --- | --- | --- | --- | --- | --- |
| 2009 | 0.473 | 0.578 | 5 / 24 | 9 / 24 | 18.7% |
| 2010 | 0.493 | 0.586 | 9 / 24 | 12 / 24 | 21.0% |
| 2011 | 0.574 | 0.343 | 11 / 24 | 5 / 24 | 27.3% |
| 2012 | 0.362 | 0.377 | 3 / 24 | 4 / 24 | 36.2% |

*Each year has eight training gauges at three seeds. Columns give median NSE, counts meeting both targets and median absolute bias. Each model uses the same weights throughout these four years.*

NSE improved in 59 of 96 paired gauge-year-seed comparisons. Absolute bias declined in 61. The joint count went from 28 to 30. The extended fit gained 15 successes and lost 13.

### Spatial transfer weakened in this experiment

At the four probes, NSE improved in 19 of 48 comparisons. Median paired change was −0.055. Absolute bias improved in 28. The joint count declined from nine to five. All six lost successes came from 03456500, and both gains came from 03364500.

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

### Averaging gives mixed results at the probes

Average hourly depth across the three models at each divide before routing. Start the complete nonlinear calculation from the beginning of each archive. In the 2008 extended fits the combined result qualified at just one of 16 probe-years. Three individual models together qualified five times in 48 attempts. For the 2011 decade fit the combined result qualified at two of four probes, compared with five of twelve individual attempts.

The [decomposition](verification/regional_trials/seed_error.csv) isolates differences across these fits. The remaining error can include input error, hydrologic response, channel assumptions and uncertainty in measured discharge. The three seeds characterize the observed variation. Achievable skill with a different training method remains open.

## More passes improved fitting and lost validation skill

For the first panel, use the same decade of fitting and seed 101. Vary the length of the cosine learning rate schedule. Take the last model in each schedule and evaluate with the same three-level projection used during training. At 14 passes the median fitting NSE reached 0.680. At 28 it rose to 0.800. Validation NSE fell from 0.568 to 0.359, median absolute bias grew from 20.7% to 57.9%, and the number qualifying fell from four to two. The 28-pass schedule had its best joint result at pass 21 with three successes. These are separate schedules from initialization.

### Model choice also depends on the water volume

For each trial below, choose the checkpoint on the eight sources using the joint objective with projected flow. Then score that checkpoint on the same sources with nonlinear hydraulics. All selected models in the table finished at 14 passes.

| Training change | WY2012 NSE | Absolute bias | Qualifying |
| --- | --- | --- | --- |
| Regional screening baseline | 0.544 | 20.7% | 4 |
| Shuffled windows, cached states | 0.631 | 33.8% | 2 |
| Remove dropout | 0.453 | 34.8% | 2 |
| Reduce scale offset to 0.01 mm/h | 0.515 | 34.6% | 2 |
| Smaller offset and weekly volume penalty | 0.662 | 26.7% | 2 |
| Double the preceding history to 672 h | 0.446 | 34.6% | 1 |
| Alternate AORC and NLDAS rainfall | 0.430 | 43.2% | 2 |

*All LSTM histories were continuous at inference. The first row includes the entire channel history. The other screens used the preceding 90 days for channel initialization. In 66 comparisons across four fits evaluated with both initializations, no qualification changed.*

In the second panel, doubled history and alternate rainfall each added one qualifying gauge, going from five to six of twelve. These [screening trials](verification/regional_trials/README.md) reuse stations and a validation year. Their results support keeping a single baseline and checking the frozen weights with the complete channel.

## A common multiplier increased later volume errors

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

Both [corrections](verification/regional_trials/gain_check.csv) increased water production by about one fifth. At the four spatial probes the number qualifying fell from two to zero in each case. The unadjusted LSTM output goes to the channel for all deployment comparisons.

## Distributed and lumped results depend on history

Give the lumped LSTM one weather record per gauge and one pair of terrain values formed by area-weighting all upstream divides. Compute its input means and standard deviations on the fitting record, with one row per gauge. Predict gauge depth directly. Keep the architecture, four predictor types, optimizer, residual scaling, station roles, dates and update budget of each distributed run. The distributed model carries one state pair per divide and its predictions enter the full channel. Both use frozen CPU inference and the December 2008 start at probes.

### Paired results at the final update

| History | Locations | Lumped NSE | Distributed NSE | Lumped qualify | Distributed qualify |
| --- | --- | --- | --- | --- | --- |
| Short | Fitting years | 0.828 | 0.789 | 16 / 20 | 17 / 20 |
| Short | WY2012 known | 0.277 | 0.268 | 4 / 20 | 3 / 20 |
| Short | WY2012 probes | 0.286 | 0.158 | 1 / 13 | 1 / 13 |
| Decade | Fitting years | 0.665 | 0.658 | 14 / 20 | 13 / 20 |
| Decade | WY2012 known | 0.510 | 0.528 | 7 / 20 | 9 / 20 |
| Decade | WY2012 probes | 0.132 | 0.250 | 3 / 13 | 5 / 13 |

*Use the two disjoint panels at seed 101. Compute NSE at every gauge, then take the median over gauges. Counts use both criteria. These matched experiments compare the original screening fits at fixed endpoints.*

With the decade history, distributed forecasts improved NSE over lumped forecasts at eight of 20 known outlets and nine of 13 probes. At the probes, median absolute bias was 51.0% for distributed and 34.6% for lumped. The distributed method improved bias at only six.

Across three seeds on the first panel, the decade fit qualified in 11 of 24 known cases for distributed versus six for lumped. The [paired scores](verification/regional_trials/lumped_pairs.csv) compare complete prediction systems. Several ingredients change together, including input scaling, terrain resolution and explicit travel. The comparison below isolates the loss calculation.

## Training with travel brings routed storms earlier

Fit two distributed LSTMs with the same initial weights, labels, divide rows, weather, recurrent history and optimizer. In one loss compare the instantaneous upstream area mean directly to the observations. In the other apply the three-level travel projection. Hold the update count at 7,308. Freeze each model, then route the generated water once through the full channel from the start of the archive.

![Difference in routed WY2012 timing when the training loss includes travel](verification/regional_report/timing.png)

*Each line connects two WY2012 forecasts at one gauge for seed 101. Order gauges by lag for the instantaneous loss. Shift predictions by each integer offset within ±24 hours and maximize correlation on common interior observed hours. Positive means late. A move closer to zero improves timing. The −24 h value at 09512280 reaches the search boundary.*

The median signed lag at known outlets moved from +6.5 to +1 hour. It moved from +6 to +1 hour at probes. Absolute timing error declined at 15 of 20 known outlets and ten of 13 probes.

At 09512280 the shift from the negative boundary to +4 hours coincided with NSE falling from −23.85 to −90.51. A lag compares timing after centering the series and scaling by its variation. A forecast can improve on that measure while generating far too much water.

## Both channels recover a timing benefit

Use the same paired local runoff outputs from the two training objectives. Route both sets independently with the nonlinear channel and the five-minute Muskingum–Cunge channel. Compute the change in absolute correlation lag, hourly NSE and qualification for each station. The table gives the median paired change in NSE obtained by including travel during training. Counts use WY2012 and seed 101.

| Outlets | Channel | Better timing | Higher NSE | NSE change | Joint count |
| --- | --- | --- | --- | --- | --- |
| 20 known | Nonlinear | 15 | 12 | +0.069 | 4 to 9 |
| 20 known | Five-minute | 15 | 12 | +0.068 | 4 to 9 |
| 13 probes | Nonlinear | 10 | 6 | −0.036 | 2 to 5 |
| 13 probes | Five-minute | 9 | 6 | −0.030 | 2 to 4 |

### Earlier generation accounts for travel

For the twenty known stations, the median lag of local generation against observed discharge in fitting went from zero to −6.5 hours. With nonlinear routing it went from +4 hours to zero. These [paired comparisons](verification/regional_trials/transport_summary.csv) hold the network architecture and optimizer fixed. They support the diagnosis that direct fitting makes the rainfall–runoff model absorb part of the observed delay.

On the first panel with three seeds the known WY2012 records qualified in 4 of 24 cases after instantaneous fitting and 11 of 24 with travel. Both routers gave those counts. Timing improved in 19 cases and NSE in 17. These are repeated runs at eight sites.

### Spatial skill depends on which stations gain

The nonlinear probe median NSE rose from 0.138 to 0.250. The median within-station change was negative because seven stations lost NSE. Three gained qualification and none lost it. Median absolute bias increased by 0.66 percentage points on paired records. The exact receiving channel remains to be tested.

## Slower initial gates improved fitting NSE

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

### More outlets met both targets with standard gates

At the same 7,308 updates, the slower initialization improved fitting NSE at 18 of 20 outlets. Median fitting NSE rose from 0.658 to 0.734. Joint qualifications rose from 13 to 15. In WY2012, the count fell from nine to seven at familiar stations and from five to three at the probes. Slower gates improved NSE at 12 of 20 familiar outlets and four of 13 probes. Absolute bias fell at nine probes.

Across three seeds of the eight-station panel, slower gates raised fitting qualifications from 15 to 20 of 24. In WY2012 they fell from 11 to eight. The [paired trials](verification/regional_trials/gates_summary.csv) support continuous state with standard initialization. A longer measurable influence from earlier weather can preserve errors as well as useful storage information.

## The full pilot selected pass 14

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

All eight underestimated fitting volume. Five overestimated volume in WY2012. Stations 01170100 and 08050800 met both objectives. At 03455500 and 11451100 good efficiency coincided with substantial volume errors in opposite directions.

The [four spatial probes](verification/regional_trials/workflow.csv) gave median NSE 0.496 and median absolute bias 22.8%. Two probes qualified, 03439000 and 03456500. Predictions were low at all four, by 4% to 65%.

## Most observed water supplied a training signal

A labeled week provides information to a divide when changing its runoff would change the loss. Record the derivative at every generated hour in the current and preceding windows. Count a divide-week as sensitive if any absolute derivative exceeds one hundred-millionth of the maximum for that divide in that window. Count it as active if a positive runoff prediction also occurs at a sensitive hour. The second condition checks whether the loss can pass back through the nonnegative output.

Average the active indicator across observed weeks. For water coverage, weight each week by its total observed depth. Average both percentages over divides using area fractions. The last column gives the lowest water coverage of any single divide. A single active hour can count an entire week, so the measure describes access to supervision.

| Eight fitting outlets | Median active | Lowest active | Median water | Lowest water | Lowest divide |
| --- | --- | --- | --- | --- | --- |
| Pass 1 | 91.95% | 78.23% | 98.28% | 97.67% | 93.63% |
| Pass 7 | 97.03% | 63.67% | 99.92% | 98.22% | 97.07% |
| Pass 14 | 98.86% | 68.57% | 99.96% | 98.72% | 97.61% |

The [pass records](verification/regional_trials/workflow_signal.csv) show that every divide had an active interval in every pass. None of 7,308 steps had a zero gradient. The cap of one applied at 1,372 steps, 18.8% of the total.

### Low-flow coverage still varies

At 09508300 the final active fraction was only 68.6%. The weeks with access covered 98.7% of observed water. Missing low-flow derivatives can still affect baseflow and recession skill. The outlet missed WY2012 volume by 57.4%.

After the chosen pass, all 116 divides produced runoff during at least 1% of fitting hours. The highest final-week dry stress rate was 0.0412 mm/h. No divide generated more than its precipitation over both fitting and validation. These diagnostics give context to the [local model outputs](verification/regional_trials/workflow_divides.csv). Each divide's true generated depth remains unmeasured.

## Routing improved all eight pilot hydrographs

For each saved pilot configuration, freeze the exported model and recompute the entire 12-year trajectory. Verify the generated volume for every divide against the fitting and validation totals. Sum incremental inflow directly at the gauge and compare this with discharge from the serial implementation of the hydraulic solver. Score both on the same observation mask.

| Period | Pass | Direct NSE | Routed NSE | Direct lag | Routed lag |
| --- | --- | --- | --- | --- | --- |
| Fitting | 7 | 0.410 | 0.513 | −4.0 h | 0.0 h |
| Fitting | 10 | 0.545 | 0.607 | −3.5 h | 0.0 h |
| Fitting | 14 | 0.586 | 0.672 | −3.0 h | 0.0 h |
| WY2012 | 7 | −0.067 | 0.100 | −5.0 h | 0.0 h |
| WY2012 | 10 | 0.253 | 0.374 | −5.0 h | 0.0 h |
| WY2012 | 14 | 0.346 | 0.514 | −4.5 h | +0.5 h |

*Station medians. Lag maximizes correlation on common hours at integer offsets within ±24 hours. Positive means late. Every gauge gained NSE after routing in both periods at all three checkpoints.*

### Residual timing errors concentrate at individual stations

At the selected pass, absolute lag declined at six of the eight validation stations. At 03455500 lag moved from one hour early to one hour late. At 08050800 lag moved from three hours early to four hours late. The response at 02465493 shifted from 23 to 14 hours early. Its NSE rose from −1.015 to −0.089.

The [paired histories](verification/regional_trials/workflow_timing.csv) agree with the original CUDA outlet scores at the three checkpoints. At the two record-setting checkpoints with archived hourly validation predictions, the largest difference was below 1.2 × 10⁻¹³ m³/s. A [repeat of the complete CUDA evaluation](verification/regional_trials/repeated_replay.csv) at pass 10 recovered the archived summary and the new timing columns. All 70,272 hourly outputs agreed with the serial replay within 1.0 × 10⁻¹³ m³/s. Each comparison disabled training gradients on the model. Future runs calculate these direct and routed diagnostics in the same pass through the data.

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

After training, run both sets of weights with both step controllers through the full nonlinear channel. For each period, sum absolute hourly discharge differences and divide by the baseline volume. Across the 40 comparisons with fixed weights the maximum was below 0.00388%. All 40 qualification decisions agreed.

Next fix the evaluation controller at 0.995 and compare the learned weights. Measure the absolute difference between paired hydrographs relative to their mean volume. For local depth, sum the absolute hourly volume differences over all divides before computing the fraction. Take medians over gauges.

| Period | Local difference | Outlet difference | Qualifying at 1.000 | At 0.995 |
| --- | --- | --- | --- | --- |
| Fitting | 26.23% | 21.49% | 4 / 8 | 7 / 8 |
| WY2012 known | 33.13% | 26.67% | 4 / 8 | 2 / 8 |
| WY2012 probes | 35.71% | 32.91% | 2 / 4 | 2 / 4 |

*The last two columns refer to the controller used to construct the training responses. Both have identical hydraulic evaluation settings.*

The [crossed runs](verification/regional_trials/controller_effect.csv) explain the different results reported for screening and production. The same initialization can yield substantially different forecasts after 7,308 updates. Save the calibrated curves with the optimizer state when resuming.

## Timing gains repeated across seeds

Use the same eight training stations and four probes at seeds 101, 211 and 353. Pair training on the existing response curves with training on the production curves. Keep the final weights after 14 passes in both cases. Compare all distributed outputs with continuous nonlinear routing under the same 0.995 proposal factor. The results below concern WY2012. Repeated seeds provide three estimates at each gauge from the same weather and observations.

### The calibration affected the joint success rate

| Seed | Known, screening | Known, regional | Probes, screening | Probes, regional |
| --- | --- | --- | --- | --- |
| 101 | 4 / 8 | 2 / 8 | 2 / 4 | 2 / 4 |
| 211 | 4 / 8 | 2 / 8 | 1 / 4 | 1 / 4 |
| 353 | 3 / 8 | 2 / 8 | 2 / 4 | 1 / 4 |

Across the 24 familiar-station pairs, the new calibration reduced absolute bias in eight and increased NSE in 11. The median change in local water between calibrations was 31.4% by the volume-weighted comparison. Across the 12 probe pairs, the median change was 39.3%. Of these, eight gained NSE and six improved absolute bias.

### Travel improved timing more reliably than volume

Relative to instantaneous distributed fitting, the production procedure reduced [absolute correlation lag](verification/regional_trials/paired_final.csv) in 19 of 24 familiar cases and nine of 12 probe cases. It increased NSE in 14 and nine respectively. At the familiar stations it improved absolute bias in nine cases. At the probes it did so in seven cases.

At 01170100 the production model met both criteria in all three repetitions. At 08050800 it did so twice, and at 03455500 once. Only one probe, 03456500, qualified at all three seeds. The [station pairs](verification/regional_trials/controller_seeds.csv) indicate how few watersheds account for multiple qualifying records.

These sensitivity tests use the last weights to isolate the training change. A full run compares three checkpoints using the routed source objective. A second set of stations tests how characteristic this sensitivity is of the first panel.

## Four of 13 probes met both targets

For each disjoint panel, take the final weights at seed 101 after 7,308 updates. Count every station once. The regional method uses the launch configuration. The earlier calibration uses the original step proposal in constructing the training responses. The instantaneous fit sums local runoff directly in its loss. Give all three distributed predictions a complete hydraulic replay with proposal factor 0.995. The lumped model predicts gauge discharge directly. Compare WY2012 on identical observed hours within each station.

| Locations | Training | Median NSE | Median absolute bias | Median lag | Qualify |
| --- | --- | --- | --- | --- | --- |
| Familiar | Lumped | 0.510 | 19.3% |  | 7 / 20 |
| Familiar | Instantaneous | 0.373 | 18.5% | +6.5 h | 4 / 20 |
| Familiar | Earlier calibration | 0.528 | 19.1% | +1 h | 9 / 20 |
| Familiar | Regional | 0.445 | 27.5% | +0.5 h | 7 / 20 |
| Probes | Lumped | 0.132 | 34.6% |  | 3 / 13 |
| Probes | Instantaneous | 0.138 | 49.8% | +6 h | 2 / 13 |
| Probes | Earlier calibration | 0.250 | 51.0% | +1 h | 5 / 13 |
| Probes | Regional | 0.274 | 27.3% | +1 h | 4 / 13 |

*The [paired scores](verification/regional_trials/paired_final.csv) include correlation lag for the three methods with explicit channel transport. These are source-only development results.*

### Two probes gained qualification and one lost it

Compared with the lumped model, regional NSE improved at 11 probes and absolute bias improved at nine. Stations 03439000 and 03346000 gained qualification. Station 02427250 lost it with +39.5% volume bias. A better NSE can still describe a poor forecast. At 11151300, NSE rose from −5,398 to −4,953 and regional bias reached +1,604%. On the second panel alone, both models qualified at two of nine probes.

The [comparison](verification/regional_trials/paired_summary.csv) supports an experiment with the full source sample. The earlier calibration qualified more stations while the regional configuration reduced median probe bias. Keep the 0.995 factor for its lower rate of hydraulic retries and consistent use in calibration and evaluation. Choosing a numerical step to optimize one year's score would couple channel numerics to incidental variation in neural optimization.

## The code separates runoff and channel flow

The regional workflow lives in [NeuralNgen](../README.md). Reusable classes are in `src/neuralngen/distributed/`. Experiment drivers are in `scripts/`. Paths below are relative to these directories. The source data remain in their existing CAMELS and NextGen locations.

### Inputs and state

- `train_owp_snow.py` verifies gauge roles and shared network identifiers before fitting. It locks the run directory and pins station order. The training and scoring processes use the same split.
- `owp_archive.py` builds the longer source chronology in memory. `data.py` and `camels.py` resolve the fabric, indexed catchments, attributes, clocks, units, observation masks and gauge faces. The model receives precipitation, air temperature, elevation and slope.
- `owp.py` implements the rainfall–runoff network, fitted input and output scaling, recurrent states, nonnegative output and OWP serialization. Separate hidden and cell vectors retain each divide's history.

### Training and hydraulics

- `routing.py` defines the channel geometry, water storage and momentum updates. `_cuda.py` and `_routing.cu` implement accelerated forward and reverse calculations. `travel.py` uses the channel derivatives to estimate three volume-preserving responses per divide.
- `owp_regional.py` arranges all sources in a fixed order, advances state, computes the projected outlet residuals and updates the shared weights. `optimization.py` supplies the area fractions and masked loss calculation.
- `training.py` groups hydraulic replays and calculates station scores. `owp_response.py` manages restarts and publishes frozen checkpoints. `diagnostics.py` ranks the checkpoints. `owp_diagnostics.py` checks the training signal and tests local behavior.

### Verification and transfer

`score_owp_snow.py` reconstructs the input inventory, checks the selected model and publishes holdout outputs together. `verify_coastal_holdout.py` supplies shared export checks. The verification directories under `development_logs_and_review/` contain the [experiments](verification/regional_trials/README.md) and their measurement tables. The trained OWP component uses only the local LSTM and its transforms. At deployment, the receiving channel takes the resulting lateral water once.

## All 2,348 divides received an initial derivative

The full-size rehearsal used the original 41 source gauges. Calculate the channel responses with the updated controller. Load all weather and labels through WY2012. Replace the optimizer with a recorder, then run the actual 522-window training loop. Verify that the model digest is identical before and after the pass. The regional model remains untrained in this experiment.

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

The input scaler uses one weather and terrain contribution per divide. Weighting the input statistics equally by basin and then by area within a basin slightly raised fitting NSE in both panels at the last step. With projected flow at seed 101, the number of later known outlets qualifying fell from nine to six and probes fell from five to three. The [sensitivity test](verification/regional_trials/moments.py) changes only the input transformation. The trainer retains the divide-based scaling.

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

### Larger groups help during evaluation

Take a high-inflow week per basin, a November 2011 week and a June 2012 week at v10 pass 162. Start each channel from zero. Combining eight groups into one for all 41 networks reduced [channel time](verification/regional_replay/batch_benchmark.csv) from 29.44 to 14.05 s. The discharge and step counts agreed. Frozen execution can use larger groups because it retains no derivative history. Groups retain independent state and time steps for each basin.

The full regional weather tensor for the training pass stored 41 distinct records, 63.2 MB. The trainer expands the current window by divide in the same order as the recurrent states. Peak PyTorch allocation during the [fixed-weight pass](verification/regional_trials/whole_summary.csv) reached 13.22 GB. The GB10 shares physical memory across CPU and GPU. This statistic covers PyTorch device allocations only.

A full fit has 7,308 optimizer updates, three complete source replays and a separate 26-station evaluation. The timings above give costs for observed workloads. Realized hydraulic speeds, channel sizes and CPU demand will influence total runtime.

## The workflow passed the integration checks

The [complete test run](verification/regional_report/integration.txt) on the GB10 passed all 567 checks in 197.59 seconds with no skips. The 14 warnings concern a deprecated PyTorch compilation interface. The environment included the installed OWP model, its BMI, NGIAB preprocessing modules and a native NextGen executable. The v10 archives remained in place.

### The code protects the experimental split

The regional driver checks the source and target manifests, network identifiers and time roles. It pins station order in an adjacent file. The restart state ties the model, optimizer and hydraulic responses to the training studies, parameter settings, numerical backend and progress. A new physical observation, a changed input file or an altered station order can invalidate a comparison. Retain the original files while a run is in progress.

A process interruption during an optimization pass repeats that pass from the last saved boundary. A failure in frozen replay returns to the saved model awaiting its evaluation. Test cases cover early interruptions and restoration through model selection. The baseline checks include the hidden and cell vectors, forecast values and optimizer history.

### A completed result has a separate validation path

After the three full source evaluations the workflow identifies the saved model associated with the winning pass. The scoring code rechecks the shared split, inputs and OWP handoff. It publishes the spatial scores and provenance together. A repeated launch checks an existing completed result against the recorded inventory. A failed check requires inspection of the affected files.

### Scientific acceptance follows engineering verification

For the next run, first inspect source histories and local flags. Compare generated depth, direct discharge, routed discharge and observations over the same hours. Review dry and wet stations separately. Record the joint target count, median efficiency, absolute bias, timing and error at large events. Inspect stations with good timing and poor volume. Preserve every holdout outcome before revising the model.

> **Decision.** The software is ready for the regional experiment. Local accuracy, robustness to the receiving channel and spatial transfer remain empirical questions. A passing software test measures consistency with an expected calculation.

## The next regional run starts in tmux

The [launch guide](../docs/distributed.md#launch-the-persistent-owp-regional-run-v11) describes the prepared GB10 workstation. Use the original CAMELS and NextGen files, the existing 41-source and 26-target manifest in `/data/ngen/owp_snow/` and the neuralhydrology environment. The launcher chooses its Python interpreter explicitly.

```bash
cd ~/NeuralNgen
tmux new-session -d -s owp-v11 -c "$PWD" 'bash scripts/run_owp_regional.sh'
tail -F runs/owp_snow_distributed_v11.log
```

The 14 passes over ten years give 7,308 updates. The shared manifest retains its original `epochs` value of 30. The regional schedule sets its own pass count and evaluations at passes 7, 10 and 14.

The session survives logout. Ctrl+C stops the log viewer. The adjacent `.status` file reports `running` or the workflow exit code. A zero exit reports completed execution or verification of an earlier completion. Skill is recorded separately. After an interruption, use the same command when that session has ended. Keep the adjacent split file, inputs and output directory intact.

### Read the source decision before interpreting the holdout

Within `runs/owp_snow_distributed_v11/`, inspect `passes.csv` for optimizer behavior. `history.csv` has the three frozen evaluations. `fitting_history.csv` and `validation_history.csv` retain individual source gauges. `best.json` identifies the winner. Review `source_audit.csv`, `review_divides.csv` and the corresponding `training_signal-*.csv` before releasing a local model.

`holdout/summary.csv` reports performance at the 26 spatial targets. Use `holdout/metrics.csv` for individual successes and failures. The test row also evaluates a later year. Nested target watersheds can share water. Treat the pass count as a count of gauges.

### Send local runoff to the receiving channel once

Use the three inference files in `handoff.json`. Keep the weight file, the configuration and the scaler under `train_data/` in their original layout. In a copy on the receiving machine, set `run_dir` to the new absolute directory. Verify `transfer_check.csv` one hour at a time with a zero start per site. Multiply BMI runoff depth in metres by 1,000 to compare with hourly millimetres. Multiply depth in mm/h by incremental area in km² and divide by 3.6 to obtain m³/s. Preserve recurrent states between calls.

## Local runoff still needs independent evidence

### The gauge constrains water passing a point

An hourly discharge record combines local generation, network transport and stored water. Compensating changes above a station can leave the gauge almost unchanged. The state and gradient checks show continuity and access to the loss. The timing comparisons establish how much of a measured delay the chosen channel can explain. Independent measurements within a network are needed to identify locally correct generation.

The current model gives every contributing divide a common precipitation and temperature series within its basin. Differences in local response emerge from elevation, slope and recurrent state. The next data preparation should give each divide a meteorological series from one common gridded product. Sum those series by area above every interior and terminal gauge. Resolve area and precipitation conflicts before interpreting differences among tributaries.

### The receiving router changes the forecast

OWP will supply the receiving routing system. Its effective drainage areas, junction faces, geometry, timing conventions and initial storage determine how each lateral volume contributes to a gauge. Compare the two systems first with isolated tributary pulses of known volume and then with the same continuous hourly runoff fields. Compare integrated volume, storm centroid, peak flow and lag at interior and terminal gauges. Confirm the receiving system uses the two verified polygon areas above 11151300.

### The next evaluation tests the full training sample

Freeze the station roles, predictor transformations, active objective and three decisions before fitting. Select only on WY2012 at the 41 sources. Inspect the 26 spatial stations after selection. Report the joint count, medians and individual errors for every period, including the later WY2013 test. Treat nested target records as related measurements.

The previous v10 workflow already reported these 26 stations. A new result there measures progress on an established benchmark. Independent confirmation will require additional watersheds or later years reserved before any subsequent model choice.

### Release requires a local model check

Review the dry-weather and runoff-volume flags, the spatial coverage of training derivatives and examples from contrasting terrain and flow regimes. Preserve the three inference files together. Test the hourly parity records through the receiving BMI before using those weights to supply its channel.

## The evidence can be checked station by station

The [scorebook](regional_scorebook.xlsx) is the fastest route to the underlying station values. Select a worksheet on its first tab. Filter by the eight-digit station ID. Compare the same observed periods, then compare models. Repeated initializations, periods and channels for the same gauge share observations.

### Reconstruct the calculations

- The [development journal](regional_iterations.md) records the experiments, verification failures, fixes and decisions in UTC.
- The [station and input review](regional_inputs.md) covers forcing gaps, volume ratios, recent weather, uncertainty and event concentration.
- The [source replay](verification/regional_replay/README.md) reconstructs the archived models, gradient comparisons and speed measurements.
- The [router review](regional_router.md) contains channel equations, step rejection, hydraulic tests, mass closure and tracer checks.
- The [alternative routing study](verification/regional_transfer/README.md) describes the comparison solver, station faces, source revision and checks against the upstream implementation.
- The [persistent-state review](regional_memory.md) includes restart controls, derivative checks, long recessions and hourly inference.
- The [credit analysis](verification/regional_review/credit/README.md) measures access to gauge supervision at the divide level. The [optimizer comparison](verification/regional_review/updates/README.md) measures the effects of shared updates.
- The [timing experiments](verification/regional_timing/README.md) test local generation against known synthetic fields and construct responses that look identical at an outlet.
- The [regional pilot instructions](verification/regional_trials/README.md) specify training, comparisons, historical periods and the OWP interface verification.
- The [build instructions](verification/regional_report/README.md) recreate the figures, station scorebook and report using the measurement tables.

### Read the files together

The PDF has a linked guide on page 2 and one bookmark per section. The Markdown edition preserves the relative links to code, calculations and data tables. Large weather records, saved network states and hourly scratch files remain on the workstation. The reference v10 results stay in their original directory.

