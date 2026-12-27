# Gauge timing can enter the learned runoff response

The controlled model trained directly on discharge learned much of each basin's channel delay. Routing those predictions again produced a second delay. Including channel travel in the training calculation largely removed the extra lag. This experiment isolates one mechanism that can make a model look accurate at its training outlet and mistime runoff after export.

The eight source networks and 116 contributing divides here are a small development panel. Synthetic outlet experiments have known local runoff. The separate experiment with measured streamflow has one observed target per basin, so it permits an assessment of **relative** timing between models.

## The controlled experiment separates local runoff and channel travel

The [teacher](../regional_trials/teacher.py) evolves snow, soil, fast runoff and baseflow at every divide. It takes hourly precipitation and temperature, elevation and slope. The channel model receives each local depth rate multiplied by incremental area in km² and divided by 3.6 to obtain m³/s. The synthetic gauge records the sum over terminal faces after nonlinear Saint-Venant routing. The local synthetic series remain available for scoring. The students train on the synthetic gauge alone.

Both [students](../regional_trials/recovery.py) start from seed 101 and share the OWP network, normalization, Adam schedule, chronological state carry, two weeks of differentiable history, weekly updates, data and loss. The intervention is the operator between predicted local runoff and loss.

- **Direct training**, labeled `identity` in the tables, compares the area-weighted mean of local runoff with gauge depth.
- **Training with travel times**, labeled `layers`, splits hourly local volumes at √0.001 and √0.1 mm/h. It convolves each increment with its nonnegative unit-sum, 336-hour hydraulic response for background runoff 0.01, 0.1 and 1 mm/h, respectively. Each divide has its own responses. The objective uses the area-weighted sum of these filtered series.

The fixed synthetic checkpoints are passes 1, 25, 50 and 100. Pass 100 supplies the terminal comparison. From a cold start on 1 December 2008, each frozen model receives 744 warm-up hours, 8,736 fitted hours beginning 1 January 2009 and 4,368 subsequent hours beginning 31 December 2009. The subsequent interval ends at 00 UTC on 1 July 2010, exclusive. Recurrent and hydraulic states continue through the boundary.

Three independent calculations apply to the same saved weights. Direct aggregation measures pre-channel runoff. The nonlinear solver propagates the local depths with adaptive internal steps capped at 120 seconds. A [pinned t-route Muskingum-Cunge kernel](../regional_transfer/mc.py) uses a five-minute step and the corresponding cross-slope convention. A positive control deliberately processes true runoff through the response kernels and then routes those filtered local series through the nonlinear solver. This puts each contribution through its path twice. This control approximates the first traversal and resolves the second with the nonlinear solver.

## Timing scores use common hours and paired networks

[signals.py](signals.py) maximizes Pearson correlation of reference flow at hour t and a candidate at t + k over integer k from −48 to +48. **Positive lag means late prediction.** Every offset uses the same finite reference hours, after trimming 48 hours at either end. A parabola through the best integer and its two neighbors interpolates the reported offset by at most half an hour. Hourly values define the information content. A separate calculation on first differences emphasizes changes in flow.

A reference peak must have prominence at least half a standard deviation, be highest within ±36 hours and have a complete 73-hour window. We choose the most prominent disjoint events, up to eight per year. Within each window we record the strongest simulated peak's offset and the time centroid above the window minimum. Peak ratio measures relative maximum flow, volume ratio measures the joint effect of discharge over all 73 hours, and concentration ratio divides the two. A concentration below one means a smaller fraction of the window volume occurs at the peak. Constant simulated windows have no timing score. The event tables flag boundary maxima, where matching is uncertain.

For a shape diagnostic, center and normalize the direct reference y, its channel-transformed version h and the prediction x to unit Euclidean norm. Remove the component of h parallel to y to get d = h − (h · y)y. The archived coefficient `shape_fraction` is (x · d)/(d · d). It is zero for the direct shape, one for the channel-transformed shape, and can lie outside that interval. It describes similarity, without a water-fraction interpretation. At network scale h comes from actual nonlinear routing. For individual divides h comes from that divide's hydraulic kernels because nonlinear channel flow mixes upstream contributions.

Scores in [basins.csv](basins.csv) distinguish the arithmetic mean of local scores weighted by divide area (`divide`), scores of the area-weighted hydrograph (`pooled`), and scores relative to gauge flow (`outlet`). The reference for synthetic divide and pooled scores is known local runoff. Each of the eight networks gets one vote in regional medians. Within-network event summaries use medians across the selected windows. The [paired table](summary.csv) reports the left score alone or left minus right within each network, followed by the network median. The difference between reported medians can differ from the paired median.

[summarize.py](summarize.py) enumerates the 6,435 distinct unordered draws of eight networks with replacement and weights them by their multiplicities among all 8⁸ ordered draws. Percentiles 2.5 and 97.5 describe sensitivity to the network sample. Leave-one-network-out extrema, individual values and counts retain the heterogeneity. These are descriptive resampling intervals from one training seed and eight pilot networks. Storms, hours and subcatchments within a network share weather and hydrologic histories.

## Direct training reproduces the basin delay under replicated rain

Each basin's hourly weather is applied uniformly to its divides. The left panels compare the pooled pre-channel hydrograph with known runoff. The grey marks show the delay introduced by routing that known runoff. The right panels compare routed predictions with synthetic outlet observations. Here the grey marks show the deliberate double traversal.

![Paired offsets before and after routing under replicated rainfall](replicated_timing.png)

| Calculation | Fitted lag, h | Subsequent lag, h | Fitted NSE | Subsequent NSE |
|---|---:|---:|---:|---:|
| Direct-trained runoff vs true runoff | +3.46 | +4.63 | 0.805 | 0.661 |
| Travel-trained runoff vs true runoff | −0.17 | +0.05 | 0.947 | 0.848 |
| Direct-trained runoff vs gauge, before routing | −0.05 | +0.42 | 0.979 | 0.882 |
| Direct-trained runoff vs gauge, nonlinear routing | +3.76 | +4.70 | 0.849 | 0.747 |
| Travel-trained runoff vs gauge, nonlinear routing | −0.10 | +0.09 | 0.962 | 0.855 |
| Direct-trained runoff vs gauge, five-minute t-route | +3.86 | +4.60 | 0.856 | 0.753 |
| Travel-trained runoff vs gauge, five-minute t-route | −0.18 | −0.06 | 0.959 | 0.854 |
| True runoff vs gauge, five-minute t-route | −0.07 | −0.11 | 0.999 | 0.999 |
| True runoff vs gauge, two traversals | +3.43 | +3.51 | 0.880 | 0.878 |

The actual nonlinear channel alone introduced a median 3.46 h lag in the fit period and 3.74 h in the subsequent period. Direct training produced later pre-channel runoff in every network relative to training with travel times. On the subsequent block the paired median difference was 4.39 h, with network resampling limits of 2.48 to 6.03 h. The first-difference lag contrast was 1.93 h and the peak lag contrast was 5.25 h. Changing the correlation search radius to 24 or 96 h and the peak window radius to 24 or 48 h left the median pre-channel estimates within 0.02 h of their original values.

The pooled channel-shape coefficient in the fit period rose from 0.42 to 0.71, 0.84 and 0.94 over the four direct-training checkpoints. The travel-trained coefficient ended at 0.02. Fitted pre-channel concentration ratios were 0.836 and 0.983, respectively. After nonlinear routing the fitted ratios were 0.934 and 1.003. In the subsequent period the corresponding routed ratios were 0.897 and 0.923. Peak magnitude and timing can move independently. Subsequent peak flow ratios were 0.891 and 0.847.

The [path table](paths.csv) approximates mean distance from distributed lateral entry as half the local reach plus every downstream reach. The rank correlation of pooled direct-trained delay with actual hydraulic delay was 1.00 across fitted networks and 0.976 subsequently. Within networks the median fitted rank correlation of local delay with distance was −0.183. As a positive control the analogous rank correlation for the local hydraulic kernels was +0.986. The median ratio of within-basin standard deviations of local lag to hydraulic lag was 0.062. The direct-trained student mainly learned a common delay across many divides in the same basin. See [within-network](within.csv) and [between-network](between.csv) associations.

## Phase alignment recovers part of the apparent skill loss

The [alignment calculation](replicated_101_100_alignment.csv) estimates the best integer shift on fitting hours and holds it fixed for the subsequent period. Both scores use the same trimmed windows. In the subsequent period the median direct-trained nonlinear NSE changed from 0.746 to 0.896. The median paired improvement was 0.074. The travel-trained scores were 0.855 and 0.854. Moving a late forecast earlier requires future model values, so the shift is a retrospective attribution test.

Training with travel times improved subsequent nonlinear NSE at seven of eight networks. At 08082700 the direct-trained and travel-trained scores were 0.29 and −0.24. To resolve the remaining error, define b as mean error divided by reference standard deviation, s as the predicted to reference standard-deviation ratio and r as correlation. Then 1 − NSE = b² + (s − 1)² + 2s(1 − r). The travel-trained prediction at that gauge on trimmed support had s = 1.92, r = 0.912 and contributions of 0.072 from mean error, 0.841 from amplitude and 0.338 from decorrelation. The training projection applied to true local runoff yielded NSE 0.991. Correcting phase alone leaves a substantial amplitude error.

## A rain perturbation changes the learned response lag

[pulses.py](pulses.py) picks the largest area-mean wet hours at temperatures of at least 276.15 K, at least 168 hours apart. It keeps eight such hours per year, with space for a complete 96-hour response. The synthetic fit and subsequent blocks contain 64 and 32 perturbations. Each independent branch adds 2 mm to that single hour at every divide. The remainder of the weather stays fixed. Each student begins from its existing recurrent state and each hydraulic branch begins from the corresponding saved channel state. The teacher recomputes the prefix and requires exact agreement until the pulse. No perturbation affects the next branch.

The extra runoff is the perturbed series minus its unperturbed counterpart. Peak time is the hour of the maximum positive response, where hour zero is the pulse hour. We record timing only for positive peaks above 0.00001 mm/h. The half-volume time and centroid use the positive portion of the response. Signed 96-hour volume and the magnitude of the negative portion appear separately. The table gives median peak times across networks after taking the event median in each network.

| Hours from extra rain to maximum response | Fitted, before | Subsequent, before | Fitted, routed | Subsequent, routed |
|---|---:|---:|---:|---:|
| Known synthetic runoff | 0 | 0 | 7.25 | 7.50 |
| Direct training | 5 | 8.75 | 14.75 | 14.00 |
| Training with travel times | 0 | 0 | 7.00 | 7.75 |

Across matched pulses, the direct-trained pre-channel response peaked later in all eight basin medians in both periods. This controlled perturbation supports the interpretation of the hydrograph offsets. Both models displaced part of the extra water toward later hours. Subsequent pre-channel positive-response centroids were 22.48 h under direct training, 18.80 h with travel times and 13.22 h for the teacher. Each student had one negative signed 96-hour volume at basin scale among 96 events (−0.000032 mm for direct training and −0.042 mm with travel times). The maximum absolute change caused by restarting the unperturbed calculation in a smaller computation batch was 9.54 × 10⁻⁷ mm/h.

## Alternating spatial rainfall retains the direct-training delay

The [spatial rainfall generator](../regional_review/spatial_rain.py) orders the divides by elevation and splits the area into equal halves. One half receives 1.8 times the hourly basin rain and the other receives 0.2 times that rain. A divide straddling the midpoint receives its weighted combination. The storm orientation reverses after 24 or more consecutive dry hours. The temperature series and hourly basin rainfall means remain fixed. The teacher recomputes local rates and outlet targets for this scenario. Its nonlinear reference reproduces the archived outlet within 4.69 × 10⁻¹³ m³/s across all eight networks.

![Offsets before and after routing for spatially varying rainfall](spatial_timing.png)

Fitted pre-channel median lags were +3.00 h with direct training and −0.16 h with travel times. The channel delay applied to known runoff was +3.03 h. Fitted pooled channel-shape coefficients were 0.934 and −0.082. After nonlinear routing the median subsequent lags were +3.14 and −0.01 h. The paired contrast was positive at all eight networks, with median +4.11 h and network resampling limits +1.38 to +5.22 h. The five-minute t-route result was +3.06 and −0.22 h. Fitted direct-training lag variation within networks reached 41.4% of the local hydraulic lag spread, up from 6.2% under replicated rain. The median within-network rank correlation with path length was +0.636 during fitting and +0.095 subsequently. This rainfall construction gives the model more opportunities to distinguish parts of the same basin. Elevation also directly controls the constructed rainfall contrast, so it can serve as a spatial cue.

The [crossed diagnostic](crossover.py) replays each final student with each weather history from the initial hour. Each score uses the synthetic channel output generated under the **evaluation** rainfall. The table reports regional medians over the subsequent 26 weeks after nonlinear routing.

| Training rain | Evaluation rain | Direct lag, h | With travel, h | Direct NSE | With travel NSE |
|---|---|---:|---:|---:|---:|
| Replicated | Replicated | +4.70 | +0.09 | 0.747 | 0.855 |
| Replicated | Spatial | +3.30 | +0.18 | 0.623 | 0.680 |
| Spatial | Replicated | +3.58 | −0.07 | 0.701 | 0.845 |
| Spatial | Spatial | +3.14 | −0.01 | 0.636 | 0.834 |

For the models trained with travel times, changing the training rain from replicated to spatial improved subsequent NSE in seven networks when evaluation used spatial rain. The median paired improvement was +0.132, with resampling limits +0.010 to +0.195. Evaluating replicated rain gave a median paired change of +0.001, with limits −0.045 to +0.073. The difference of those two changes was positive at all eight networks. These [paired contrasts](crossed_contrasts.csv) hold the evaluation rainfall fixed within each comparison. All 128 common pooled scores agree with [independent local scoring](../regional_trials/spatial_contrast.csv) within 1.35 × 10⁻⁷ NSE.

At the exact same [96 perturbation times](spatial_101_100_pulses.csv), we added 2 mm to every divide even where the background rain differed. The median peak pre-channel increment occurred at +7.5 h in the fit period and +6.5 h subsequently under direct training. The true and travel-trained increments both had median peak time zero in both periods. The subsequent nonlinear outlet peaks came 16.5 h after the perturbation with direct training, 6.25 h with travel times and 8 h in the teacher. The travel-trained pre-channel peak increment was 0.072 mm/h against a true 0.037 mm/h. After routing the corresponding increments were 0.041 and 0.043 mm/h. A close match at the gauge can coexist with a large local response error. The smallest positive peak across these spatial probes was 0.00264 mm/h, well above the largest baseline rebatching error of 0.0000093 mm/h.

## Calibration against measured streamflow shows a similar timing shift

The direct and travel-trained [pilot fits](../regional_trials/search.py) use the same eight source basins, seed 101, 14 passes and configuration except for the operator between runoff and the loss. The frozen replays start on 1 October 2000. The first water year initializes the states. Scores cover only water years 2002 through 2011. Future observations, spatial probes and formal held-out basins are outside this comparison.

![Observed gauge timing before and after nonlinear routing](real_timing.png)

| Training and evaluation | Median lag, h | Median first-difference lag, h | Median peak lag, h | Median NSE |
|---|---:|---:|---:|---:|
| Direct, before routing | +0.06 | −0.04 | −0.5 | 0.694 |
| Direct, nonlinear routing | +3.23 | +3.02 | +3.5 | 0.637 |
| Direct, five-minute t-route | +3.24 | +2.71 | +3.0 | 0.640 |
| With travel times, before routing | −3.23 | −2.23 | −4.0 | 0.626 |
| With travel times, nonlinear routing | +0.37 | +0.22 | 0.0 | 0.683 |
| With travel times, five-minute t-route | +0.26 | +0.45 | −0.5 | 0.684 |

The direct-trained prediction after nonlinear routing arrived later than the travel-trained prediction at each gauge. The median paired lag was +3.16 h, with resampling limits of +2.17 to +6.33 h. Omitting any single basin gave paired medians of +3.12 to +3.21 h. The same contrast for the strongest peaks was +4 h. All 487 selected events had a defined simulated peak after nonlinear routing. Of those, 15 direct-trained and nine travel-trained maxima were at a window boundary. The median peak ratios were 0.518 and 0.614, so both underestimated peak magnitudes. Concentration ratios were 0.766 and 0.828.

The median travel-trained NSE improvement after nonlinear routing was +0.056 across paired basins. Seven improved. At 02465493, direct training produced a +3.46 h correlation lag and NSE 0.721. Training with travel times produced −7.60 h and NSE 0.653. The corresponding median peak lags were −6 and −13 h. A single constant lag cannot summarize all events at that site.

Pooled and individual entries in [real fit timing](real_101_14_timing.csv) use the travel-trained runoff as the reference. Such entries measure agreement between two learned responses. The direct-trained pooled runoff lagged the travel-trained response by a median +2.95 h. The nonlinear channel itself delayed the travel-trained response by +3.52 h. Individual direct-trained responses lagged the corresponding travel-trained responses at all 116 divides. The common weather and common weights couple these responses strongly.

A [separate pulse test](real_101_14_pulses.csv) uses the same 2 mm warm-weather perturbation at 80 times per source network across the fitting years. Of 640 trials, 612 produced a measurable positive response in both models. In each of the eight networks the median paired direct-trained peak arrived two hours later. The median paired half-volume delay was five hours. The extra peak depth rate was lower by 0.043 mm/h under direct training. These are learned sensitivities. The observed outlet record alone cannot identify the true marginal response to hypothetical rain.

## Timing shifts exceed seed variation in most networks

[Three travel-trained seeds](real_seed_context.csv) allow a sensitivity check. The 101, 211 and 353 fits had median nonlinear lags of +0.372, +0.389 and +0.466 h. For each gauge we took the range of those three lags. The median range across gauges was 0.294 h. At every gauge the direct-trained 101 prediction arrived later than even the latest travel-trained seed, by 1.37 to 6.33 h. In each basin, individual model medians of the extra-rain peak occurred at hour zero for all three travel-trained seeds and hour two for direct training. The positive half-volume times were more variable, with regional medians 6.5, 6.5 and 11 hours across travel-trained seeds. Only seed 101 has a matched direct-training run.

[Water-year scores](real_fit_years.csv) hold the seed at 101 and repeat the offset calculation by water year. They require at least 1,000 valid interior hours, varying flow and a defined correlation. The direct-trained prediction after nonlinear routing was later than the travel-trained prediction in 72 of 74 usable gauge-years. The contrast reversed at 09508300 in water year 2006. Both predictions at 08082700 hit the −48 h search boundary in water year 2011. The six missing records were 08050800 in water years 2002 to 2007, with zero valid observations. Recomputing the decade with hours within 48 hours of each observed annual maximum masked out retained all eight positive contrasts. Their median was +3.87 h.

At 02465493 the apparent early travel-trained prediction was sensitive to both seed and event weighting. Replacing seed 101 with 211 or 353 changed the fitted nonlinear offset from −7.60 h to +0.21 h or +0.57 h. Keeping seed 101 and masking the annual peak windows changed it to −1.00 h. Even including the annual peaks, the correlation at this gauge increased by only 0.0045 when moving from zero to the best integer offset. Offsets on a broad correlation maximum carry little information about a unique channel velocity.

## Distinct local runoff histories can give the same projected gauge series

[zero_signal.py](zero_signal.py) constructs two possible local runoff histories for each network. They preserve the area-weighted runoff at every hour, the integrated runoff of every divide and nonnegativity. The calculation isolates information available from the routing operator. Both alternatives are freely specified input hydrographs. Whether a pair of trained LSTMs can realize those exact hydrographs is a separate question.

Take three divides with positive area fractions w₁, w₂, w₃. Let h₁, h₂, h₃ be the respective 336-hour unit-sum kernels for the active depth layers. Each divide keeps its own layer during the change. For a common 12-hour pulse v, let fᵢ = hᵢ ∗ v, where ∗ denotes convolution. Define three signed changes in area-weighted depth.

```text
z₁ = f₂ − f₃
z₂ = f₃ − f₁
z₃ = f₁ − f₂
```

The two alternatives are qᵢ ± a zᵢ / wᵢ. Their hourly basin means agree because the three changes sum to zero at each hour. Integrating each change gives zero because all kernels have unit sum. The projected response difference is proportional to h₁ ∗ z₁ + h₂ ∗ z₂ + h₃ ∗ z₃. After expansion, convolution commutes and each pair cancels. A control permutes the three z series cyclically before dividing by the original w values. This preserves the same instantaneous sum, the same total per divide and the same area-weighted absolute difference each hour. It changes which travel kernel receives each series.

The pulse is sin²(π(j + 0.5)/12) at j = 0 through 11. Its convolution with each kernel occupies 347 hours. We test both a smooth input of 0.1 mm/h with a 96-hour 0.05 mm/h raised-cosine increase and the replicated teacher runoff. For the teacher, each eligible starting hour lies in the fitting period and leaves at least 672 hours after the perturbation. Each divide receives a capacity equal to its area fraction times its minimum depth margin to zero or either adjacent layer boundary over 347 hours. A layer transition sets that capacity to zero. Sort by capacity, form successive triples, and use the interval maximizing the sum of triple minimum capacities. Selection uses only the baseline local series and areas. In each triple, a equals 80% of the smallest capacity divided by the largest absolute z value across the triple. This keeps both alternatives and the permutation control inside their respective depth intervals.

Every calculation starts from a cold channel with the same prior runoff. We evaluate the actual training operator in 168-hour windows with full preceding history. We run the nonlinear channel and the independent t-route kernel on both alternatives through 672 additional hours. To compare routing responses, sum the absolute outlet difference over all affected hours and divide by the sum of the area-weighted absolute local differences over the same hours. This ratio measures visibility of a perturbation in the gauge signal. It has no interpretation as a fraction of lost water.

![Conservative runoff alternatives in a single divide and the corresponding nonlinear outlet differences in eight networks](conservative_timing.png)

The left panels show the first gauge in numerical order and its most changed divide. The baseline here is synthetic runoff with weather from the eight-source study. The right panel summarizes complete hourly series. [The paired results](conservative_paired.csv) cover 108 changed divides in eight networks on each baseline. For the teacher, the median maximum local difference was 0.07791 mm/h. The maximum difference in projected outlet flow across networks was 1.25 × 10⁻¹⁶ mm/h. Maximum hourly basin-mean discrepancy was below 1.4 × 10⁻¹⁷ mm/h and maximum integrated divide discrepancy below 5.3 × 10⁻¹⁶ mm. All alternative rates remained positive.

| Baseline | Projected, constructed | Projected, permuted | Nonlinear, constructed | Nonlinear, permuted | Five-minute t-route, constructed | Five-minute t-route, permuted |
|---|---:|---:|---:|---:|---:|---:|
| Smooth | <0.001% | 30.50% | 0.246% | 30.37% | 3.21% | 29.71% |
| Teacher | <0.001% | 36.73% | 1.88% | 35.33% | 3.58% | 34.78% |

In the teacher example this nonlinear ratio ranged from 0.33% at 11451100 to 12.70% at 02465493. Both physical routing calculations gave smaller signals for the constructed alternatives than for the permuted alternatives in every network. The construction proves exact nonuniqueness for the projection in the space of admissible local flow histories. The nonlinear examples quantify how weakly a single outlet can constrain a particular redistribution among its contributing divides. Independent local information, multiple interior gauges or a learned response shared across other weather histories can constrain these alternatives.

## A small change in the proposed channel step suppresses numerical noise

[steady.py](steady.py) held the forcing at 0.1 mm/h for 744 hours before applying six amplitudes of the paired changes. The two tests use identical local histories and output hours. One begins each internal step at the nominal Courant limit and the second at 99.5% of that limit. Both retain the same acceptance rule. The original signed, unclipped sensitivity is a separate first-order reference. The unit-sum kernels used to design the changes are fixed throughout.

At the smallest amplitude, the median maximum local difference was 0.00342 mm/h. The [median nonlinear outlet ratio](conservative_steady.csv) fell from 0.2296% with the nominal proposal to 0.0017% with the 99.5% proposal. The median number of hours with different accepted step counts in the two branches fell from 24 to zero. Maximum deviation from the uniform 0.1 mm/h input over the final 72 warm-up hours fell from 1.66 × 10⁻⁷ to 7.36 × 10⁻¹⁶ mm/h. The larger residuals at the nominal proposal also appeared in the archived equilibrium checks at 08050800 and 11451100. At the largest amplitude both proposal settings yielded about 0.18% median visibility. Numerical step selection affects very small differences near steady flow. Nonlinear channel effects still remain at larger amplitudes.

## Replays match archived model scores despite local floating-point differences

[serial_channel.py](serial_channel.py) compiles the application's finite-volume step, acceptance logic, retries and hourly integrator for a single CPU thread. Serial cell loops and a scalar maximum replace cooperative GPU synchronization and reduction. The forward run uses double precision and the application mesh, channel sections and boundary conditions. A temporary shared object is built with g++ and removed after loading. The code checks positive accepted step counts, finite states and hourly water balance. The panel's primary results use the original proposal factor 1.0. The distinct steady-flow sensitivity test also evaluates 0.995.

[Reference comparisons](replicated_reference.csv) regenerate the replicated synthetic local runoff exactly. All eight archived GPU outlet hydrographs agree with the serial calculation to a maximum of 4.99 × 10⁻¹³ m³/s over 13,848 hours per network. The operator used to train the travel-aware student gives median NSE 0.993 in the fit period and 0.990 subsequently when supplied true runoff. [Archived student scores](replicated_audit_101_100.csv) provide local and routed error checks. The student archive contains scores for each location, while the local time-series checksums here identify the independently replayed predictions.

The measured pilot replays use one 116-divide batch and continuous 504-hour blocks. The archived [single-network replays](../regional_trials/independent.py) used smaller batches. Across all four real fits the maximum absolute local difference was 5.85 × 10⁻⁶ mm/h and the maximum root-mean-square difference was 2.56 × 10⁻⁸ mm/h. The projected training NSE differences were at most 2.12 × 10⁻⁶, with volume bias differences of at most 0.00319 percentage points.

[precision.py](precision.py) reruns the independent Muskingum-Cunge kernel on the original and rebatched local series. Exact archived local inputs reproduce the archived channel output within 10⁻¹² mm/h. Across the [matched pair](real_precision_matched.csv) and the [other seeds](real_precision_seeds.csv), eight of 3,085,056 hourly comparisons exceeded 0.01 mm/h in absolute outlet difference, with a maximum of 0.07766 mm/h. The largest NSE and best-lag changes were 0.000024 and 0.000067 h. Median peak timing remained unchanged. Repeating the three sensitive network and model combinations with a ten-minute step gave one discrepancy above 0.01 mm/h. The nonlinear finite-volume solver stayed within 9.87 × 10⁻⁸ mm/h on those cases. These results support the aggregate timing comparisons and indicate that isolated t-route hours are sensitive to roundoff.

## The exported model should produce local runoff before channel travel

The controlled timing and marginal-response results support retaining travel in the training objective. Export the rainfall-runoff weights and their exact scalers. Route the resulting incremental depths once using the receiving system's channel model. Check fitted and subsequent predictions with both the full solver and a separate channel implementation. Applying a fixed time shift during deployment would mix up local hydrologic delay, channel transport and basin-specific event errors.

### Limits of inference

The synthetic teacher defines one hydrologic response and one hydraulic target. The two spatial rainfall zones impose a specific elevation pattern. The observed experiment uses shared basin forcing and fitting years at eight gauges. Neither the number of contributing divides nor the number of storms increases the number of independent catchments. The synthetic travel-time results identify a failure mode that occurs with direct training. They do not establish how much of an earlier regional model's prediction error arose from that mechanism. Local amplitude, storage response, independent gauges and transfer to unseen catchments require separate evidence.

## Reproduction uses the archived source fits on CPU

The commands below start in the NeuralNgen repository in the neuralhydrology environment. They require the local v10 study metadata, eight source network databases, v11 history, saved hydraulic tangents, [pilot and synthetic archives](../regional_trials/) under `runs/regional_v11`, and the existing [t-route verification build](../regional_transfer/). The serial finite-volume verification uses g++. Python assertions are active. All generated files stay in this directory. The commands do inference and diagnostics only.

```bash
V=development_logs_and_review/verification/regional_timing
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/$V:$PWD/$V/../regional_review:$PWD/$V/../regional_transfer:$PWD/$V/../regional_trials:$PWD/$V/../regional_replay:$PWD/src:$PWD/scripts"

python "$V/check_signals.py"
for weather in replicated spatial
do
    python "$V/verify_outputs.py" "$weather" --reference --checkpoints 1 25 50 100
    python "$V/measure.py" "$weather"
    python "$V/pulses.py" "$weather"
    python "$V/evolution.py" "$weather"
done
python "$V/crossover.py"
python "$V/zero_signal.py"
python "$V/steady.py"
python "$V/conservative_plot.py"

pilot=(--checkpoint 14 --models pilot_decade_identity_101_14 pilot_decade_carried_101_14)
python "$V/measure.py" real "${pilot[@]}"
python "$V/pulses.py" real "${pilot[@]}"
python "$V/seed_context.py" --compute 211 353 --report
python "$V/water_years.py"
python "$V/precision.py" matched
python "$V/precision.py" seeds

python "$V/summarize.py" replicated_101_100 spatial_101_100 real_101_14
python "$V/figures.py" replicated spatial real
python "$V/check_tables.py"
```

The data-independent offset and attenuation controls are in [check_signals.py](check_signals.py). The lighter [check_tables.py](check_tables.py) reads the recorded CSVs without model weights and checks the panel membership, coverage, repeat scores, conservation and cross-treatment pairing. The tables called `*_events.csv.gz` contain one row per selected peak. `*_timing.csv` contains the trajectory summaries. `*_hydraulics.csv` identifies the input and output arrays by SHA-256, together with the application solver checksum and balance checks. The pulse summaries use medians of **paired event differences** within each network, so their paired differences need not equal differences of separate medians. The independent time-shift attribution files hold fitting offsets constant through the subsequent block.

### The verification record follows the experiment sequence

On 27 December 2026 UTC, replicated reference and saved student reconstruction preceded the paired phase analysis. The measured comparison fixed pass 14 before inspecting its fit scores. Repeating it after the single-network archives became available gave identical timing, event and hydraulic file checksums. An interrupted water-year calculation was rerun and checked against the full-record timing table. An interrupted batch-size test was split into the matched-seed and additional-seed groups. The first steady-flow check found two nonzero warm-up residuals, so the repeat checks consistency with the recorded equilibrium errors and exposes both step proposals. Spatial calculations began after the corresponding synthetic teacher and fitted archives were available. The four-way crossover used all final synthetic students. No fitting, tuning or full-scale forecast is performed by these diagnostics.
