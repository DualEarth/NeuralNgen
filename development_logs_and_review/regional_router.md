# Regional routing audit for the OWP runoff model

## The audit separates numerical accuracy from physical timing

The runoff model provides one hourly depth rate per divide. The conversion to channel inflow is local area in square kilometres times depth in millimetres per hour divided by 3.6. The resulting discharge in cubic metres per second enters along the corresponding reach. A gauge observes flow after storage, friction and interaction between tributaries. Matching an outlet hydrograph therefore constrains combinations of runoff and channel behavior.

The hydraulic checks use the source geometries in the v10 study and local runoff from epoch 3, the final saved model. An activation check compares all three saved models. The 41 source networks contain 2,348 reaches and 24,762 cells at production resolution. The numerical experiments use only the fitting period, extending from 2009-01-01 through 2011-09-30 UTC. They leave the spatial holdouts and the subsequent test year untouched. The event experiments use the CPU float64 solver. The mixed-clock comparison also exercises the CUDA kernel and its adjoint. The reference-flow derivatives used in the attribution comparison come from a separate GPU calculation. See [the verification directory](verification/regional_router/) for the scripts and tables.

## Hourly exchange contains many hydraulic advances

The [CPU solver](../src/neuralngen/distributed/routing.py) and [CUDA kernel](../src/neuralngen/distributed/_routing.cu) hold the lateral rates constant during an exchange. They integrate signed face discharges over every accepted substep and divide cumulative discharge volume by the exchange duration. A reach can receive and release water within the hour while its downstream neighbors advance on the same clock.

For each candidate step the v10 algorithm estimates a maximum rate over faces. It divides absolute face speed plus the larger adjacent gravity wave bound by an effective cell length. The gravity bound is the square root of gravity times water depth. The effective length uses the shorter adjacent cell and contracts at severe width changes. The step is the smallest of 120 seconds, remaining exchange duration and 0.4 divided by this maximum rate. A candidate must also satisfy a Courant limit of 0.4 at its end within the implementation tolerance. A failed trial restarts from the same state with a shorter step. Both implementations use the same rules for the clock and for the accepted transport.

A reach has equal-length cells no longer than 500 m in production. A signed face flux moves volume from the donor cell. The limiter caps the sum drained through all its faces. Upwind momentum mixing includes zero streamwise momentum for the lateral water. Friction uses an implicit quadratic update with separate channel and overbank conveyances. Confluences share the first downstream cell, with stage feedback to tributaries. The terminal boundary continues the local bed slope and sets the depth gradient to zero. Each terminal face can discharge independently. The solver checks continuity per reach and for the network.

## The selected branches match the OWP footprints

[Domain checks](verification/regional_router/domain.csv) compare each clipped case to the original national flowpath and nexus tables. The model gauge face set equals the terminal faces of its clipped network in all 41 cases. The sum of local divide areas matches the CAMELS OWP area to a relative tolerance of one part per million. The independent GAGES-II drainage areas differ from the modeled areas. Relative to GAGES-II, the footprint deviations range from −5.87% to +8.28%.

Eleven gauges include every incoming face at the national nexus. The other 30 use an area-matched subset of complete tributaries. For 14 gauges the nominal hydrofabric station tag sits on a sibling outside the selected set. The data preparation script identifies the nexus from the tag, then searches for the unique incoming branch combination that reproduces the OWP area. A deployment comparison should retain the exact selected face list. Summing every branch at the national nexus changes the comparison footprint in those 30 cases.

## A short channel passes a pulse through several junctions in one hour

The [regression tests](../tests/test_regional_router.py) use initially dry rectangular reaches, each 180 m long and 5 m wide with a 0.01 bed slope and Manning coefficient 0.025. A constant lateral rate of 4 m³/s enters only the first of eight consecutive reaches for one hour. The outlet exports 79.61% of the 14,400 m³ supplied that hour. The remaining 2,937 m³ are stored in the network. Splitting that input equally between two identical headwater reaches joining a six-reach downstream channel gives 81.28% delivery through seven reach ends. Each upstream cut balances its integrated outlet volume and cumulative storage against injected water.

The same tests check symmetric branches, agreement with five-minute exchange, and a first-hour gradient from the last reach all the way back to the first. A centered finite difference perturbs the upstream lateral rate by ±0.001 m³/s. This verifies a path for downstream loss information in a fast channel.

## Wave speed converges under grid refinement

[The wave test](verification/regional_router/wave.py) initializes a channel 80 km long, 8 m wide and 1.2 m deep on a horizontal bed. A nearly frictionless small-amplitude wave serves as an independent benchmark. Linearizing continuity and momentum for a rectangular channel at rest gives a right-going elevation perturbation η moving at c = √(gH), with velocity perturbation cη/H. The initial Gaussian elevation is 0.00001 m times exp(−((x − 16,000)/2,400)²), with x measured in metres. The code integrates the analytic profile over cell widths and samples velocities at faces. The comparison after 5,400 seconds remains far from the channel endpoints.

The reference speed is 3.43045 m/s. At 500 m spacing the simulated displacement centroid trails the reference by 89.96 m over 18.52 km. At 31.25 m the difference is 5.61 m. The absolute profile error divided by integrated analytic elevation decreases from 8.81% through 3.19%, 1.33%, 0.61% and 0.29% under successive halvings. Breaking the same channel into 40 equal reaches changes the 500 m centroid error by less than 0.001 m. [All ten runs](verification/regional_router/wave.csv) report accepted steps, retries, speeds, errors and mass residuals.

## Five-minute exchange makes little difference for fixed hourly runoff

The six source cases cover short steep networks, larger networks and two slow systems. For each, the event is centered on the largest inferred hourly sum of lateral flows with 192 preceding and 120 available fitting hours. Start from dry channels, use 168 hours to fill channel storage and compare 144 hours beginning 24 hours before that peak. The LSTM input series comes from the continuous replay. Channel storage is initialized separately for these bounded experiments. Every variant receives the same local hourly rates. The exchange tests repeat each hourly rate at finer intervals and average the resulting discharges back to hourly means.

Let Q be the 144 production hourly outlet flows and R the variant. Relative integrated absolute change is 100 Σ|R − Q| / ΣQ. Peak change uses the two independent maxima. The centroid is the flow-weighted hour over the window. A change in the largest peak can select a different storm. The centroid and full hydrograph differences help distinguish that change from a change in propagation time. [Hourly hydrographs](verification/regional_router/hydrographs.csv) and [event summaries](verification/regional_router/events.csv) retain the individual comparisons.

| Change | Largest integrated absolute change | Largest absolute peak change | Largest absolute centroid shift |
|---|---:|---:|---:|
| 10 minute exchange | 0.00091% | 0.00131% | 0.00004 h |
| 5 minute exchange | 0.00204% | 0.00277% | 0.00011 h |
| 60 second exchange | 0.00954% | 0.01263% | 0.00014 h |
| 15 second exchange | 0.05111% | 0.09315% | 0.00222 h |
| Courant limit 0.2 | 0.03716% | 0.06685% | 0.00152 h |
| 250 m cells | 1.12267% | 0.45742% | 0.03406 h |
| 125 m cells | 1.67627% | 0.70840% | 0.04986 h |
| Manning coefficients multiplied by 0.75 | 22.71231% | 30.15966% | 3.69515 h |
| Manning coefficients multiplied by 1.25 | 17.39311% | 14.13238% | 3.39675 h |

Across these six production events the mean internal step ranges from 20.57 to 60.83 seconds. The longest accepted step is 113.84 seconds or less. The largest hourly network continuity residual is 1.21 × 10⁻⁷ m³ or less. The 5 and 10 minute exchanges add alignment boundaries within the hour. A physical variation of input within an hour would constitute a separate forcing experiment.

Both channel and floodplain Manning coefficients change together in the roughness test. At 02472000 reducing them by 25% moves the maximum from hour 38 to hour 28 relative to the local maximum. Raising them by 25% moves it to hour 50. At 02297310 the higher roughness favors an earlier secondary peak while delaying the hydrograph centroid by 3.40 hours. These perturbations illustrate sensitivity. They supply no evidence to calibrate roughness from a single peak.

## Source location affects timing more than the exchange interval

The production lateral input is uniform along each reach. Three further tests put each divide's entire inflow at the first, middle or last cell while keeping its total fixed. For an even number of cells the middle test splits the volume evenly between the two central cells. The largest integrated absolute changes across the six events are 5.26%, 1.81% and 8.50%, respectively. Moving all input to the head of each reach delays the sampled centroid by 0.15 to 0.95 hours. Moving it to the downstream cell advances it by 0.15 to 1.73 hours. The position where an external router accepts lateral runoff therefore matters when interpreting the learned timing.

For each of the 11 complete national nexus closures, a second experiment appends the actual downstream receiving reach and moves the free boundary to its outlet. The added reach receives zero lateral input. All original terminal reaches can now exchange through the receiver's stage. Discharge is still summed over the original faces, and the independent budget includes only upstream storage. Over the same 144-hour event definition the largest relative integrated absolute change was 1.534%, the largest peak change 1.254% and the largest centroid change 0.159 hours. The [boundary results](verification/regional_router/boundary.csv) apply to these 11 selected geometries under their modeled storms. The other 30 closures would require neighboring tributary flows to make this comparison.

## Water delivery and marginal discharge have different timing

The [passive tracer](verification/regional_router/tracer.py) labels only water entering during the selected hour at each source. Incoming water joins its receiving cell after donor outflows for that step. Each accepted signed transfer takes the fraction of labeled water present in its donor cell. The end-of-hour progress is the origin's number of remaining reach ends minus the number still upstream of export at the current location. Each terminal face counts as one crossing. This definition tracks net downstream progress even where backflow occurs. Complete mixing within a cell introduces resolution-dependent tracer dispersion. The hydraulic discharge and final state must be bitwise identical to an independent run without tagging.

| Source | Volume crossing at least two faces within one hour at 500 m | Same at 250 m | Tagged volume exported in one hour at 500 m | Marginal discharge gain in one hour at 500 m |
|---|---:|---:|---:|---:|
| 03455500 | 13.94% | 13.51% | 11.06% | 15.39% |
| 02465493 | 0.24% | 0.07% | 4.58% | 6.17% |
| 01137500 | 14.63% | 13.91% | 4.33% | 6.43% |
| 11176400 | 3.19% | 2.69% | 6.21% | 6.81% |
| 02297310 | 0.12% | 0.11% | 0.09% | 0.15% |
| 02472000 | 0.26% | 0.23% | 0.20% | 0.21% |

The last column uses the derivative of integrated discharge with respect to a proportional change in that hour's local inputs, divided by the corresponding change in inflow. The automatic derivative holds the accepted clock fixed. A centered ±0.1% rerun lets the clock evolve independently. The largest discrepancy in one-hour gain was under 0.019 percentage points across both resolutions. At 03455500 about 5.17% of all tagged input exits through at least two reach ends within the hour at 500 m. By 48 hours 50.82% and 77.28% have left 02297310 and 02472000. Added water can displace earlier water, which makes the perturbation response a distinct diagnostic. [The full table](verification/regional_router/tracer.csv) includes delivery through 120 hours.

## High runoff usually shortens the discharge response

For each source gauge, choose two hours without using discharge observations. The peak hour has the largest sum of inferred local flows within the supported interval. For a second hour, take the median of modeled flows above 1% of this peak and find the hourly flow nearest that median. Here “typical” refers to this selected active-flow hour. The sum is weighted by local area through the depth-to-discharge conversion.

Starting 192 hours before the selected hour, run the production hydraulics from dry channels. Clone the same state into two simulations. Multiply that hour's modeled inflow at **every** reach by 1.1 in one branch and 0.9 in the other. Keep the following 119 hours of changing modeled inflows identical. For each lag k from 0 to 119, divide the signed difference in outlet discharge by 0.2 times the original local total. The resulting response T(k) measures how an incremental input alters downstream discharge. It includes feedback from channel storage and interaction with future runoff.

The summed response plus the final storage difference divided by the extra input volume equals one to within 1.23 × 10⁻¹² in all 82 trials. Negative response mass stays below 0.000036. The response centroid is ΣkT(k) / ΣT(k) over the displayed 120 hours. The largest remaining storage fraction at hour 120 is 2.53%. Centroids beyond this horizon would depend on subsequent inflows. [Case summaries](verification/regional_router/marginal.csv), [all response coefficients](verification/regional_router/responses.csv) and [the local perturbation weights](verification/regional_router/weights.csv) preserve the underlying comparisons.

The typical-hour response centroid comes later than the peak-hour centroid in 40 of 41 systems. The median paired difference is 4.55 hours. At 02472000, the centroid lag changes from 29.17 hours at peak input to 49.77 hours at typical input. By 48 hours 87.39% of the peak-hour marginal discharge response arrives versus 49.36% for typical input. The v10 approximation places 36.28% of its mass in the final tap at lag 47. Similar terminal concentrations are 25.82% for 02296500 and 25.52% for 02297310.

![Hydrograph sensitivity, cumulative response and discharge timing across 41 sources](verification/regional_router/routing.png)

**Figure 1.** Panel A uses the hourly runoff peak at 02472000 on 2011-03-09 at 14:00 UTC. The two n multipliers change both channel and floodplain roughness. Open circles show every sixth hourly mean reassembled from five-minute exchanges. Panel B accumulates the signed hourly response T(k) at the same site and compares it with the normalized v10 travel-time kernel. Panel C pairs response centroids at the peak and typical hour for every source. Each point above the diagonal has a later response at typical input.

These responses also quantify the influence of truncating derivatives at artificial time boundaries. Consider a pulse at a uniformly chosen hour of a 168-hour block and losses differentiated only inside that block. The chance that lag k falls beyond the block is k/168 for 0 ≤ k < 120. Weight this fraction by |T(k)| and divide by the sum of absolute coefficients. Across sites, the median share of the measured response crossing a block boundary would be 3.19% at peak flow and 6.53% at typical flow. The largest typical share is 29.63%. This calculation uses only the first 120 hours of response. It describes an isolated loss block. Overlap and a full-record backward pass change the available support.

The [sensitivity checks](verification/regional_router/sensitivity.csv) repeat both flow levels in seven slow systems with 744 hours of hydraulic warm-up. The largest integrated absolute change in the paired midpoint flow relative to a 192-hour warm-up is 0.013%. The largest response centroid difference is 0.00059 hours. Halving the pulse perturbation to ±5% in the six event-study networks changes the centroid by at most 0.009 hours across the 12 cases. All signs of the following squared-error comparison stay unchanged. These tests concern channel storage. The LSTM state used to produce each runoff series evolves continuously from the beginning of the source replay.

## Routing changes which runoff corrections reduce the outlet error

Let P and M be the plus and minus outlet hydrographs and O the observed flow. The midpoint residual R = (P + M)/2 − O. At each valid hour, half the difference in squared errors between the two runs equals (P − M)R. Therefore G = ΣR(k)T(k) is the exact centered finite change in the half-sum of squared errors per unit change in pulse discharge. A positive G favors a decrease in the pulse. A negative G favors an increase. A fixed positive per-gauge scaling leaves its sign unchanged.

For a common R, replace T with the immediate response at lag zero, the v10 48-tap kernel extended with zeros, or a fixed reference-flow derivative. The latter is the [336-hour hydraulic derivative](verification/regional_replay/tangents.py) evaluated after uniform 0.1 mm/h spin-up. Clip negative coefficients to zero, normalize each divide over 336 hours, crop to the first 120 hours, then weight rows by the fractions of the original input pulse. This isolates the downstream attribution approximation while keeping the same outlet residual. It represents a synchronized one-hour change of all contributing local rates.

Of 82 event windows, 72 have observations for all 120 hours. Retain those 72 for the comparison. The table gives the number of cases agreeing with the hydraulic sign and the median absolute difference in G divided by each case's root-mean-square midpoint residual.

| Approximation | Peak agreement | Typical agreement | Peak median scaled error | Typical median scaled error |
|---|---:|---:|---:|---:|
| Immediate | 24/35 | 33/37 | 2.022 | 0.114 |
| v10 kernel | 31/35 | 36/37 | 0.390 | 0.027 |
| Fixed 0.1 mm/h derivative | 31/35 | 37/37 | 0.455 | 0.014 |

The fixed derivative agrees on 68 of 72 signs. It gives smaller median errors on the selected typical events and larger ones at peaks than the v10 kernel. Peak cases at 02350900, 03346000 and 02427250 disagree under both delayed approximations. The 72 samples include two dependent events at many sites. These are local direction checks under prescribed modeled runoff. Distinct combinations of upstream runoff can yield a similar gauge response. [Directions](verification/regional_router/directions.csv) and [midpoint residuals](verification/regional_router/residuals.csv) include all 82 cases and observation coverage.

A [roughness repeat](verification/regional_router/roughness.csv) uses the same paired perturbations on the six selected networks with each roughness multiplier. The sign holds in all 22 complete comparisons, corresponding to 11 observed event windows and two multipliers. The magnitude varies substantially. At 11176400 peak runoff, G ranges from 0.31 to 10.68 m³/s around the original 4.49 m³/s. At 02472000 the typical response centroid spans 40.29 to 57.17 hours. The transfer of a local runoff model to another router depends on the receiving model's friction, lateral input locations and treatment of channel storage.

## A smaller first proposal reduces rejected advances

A rising wave frequently increases the maximum rate during a step. When the starting CFL already equals 0.4, even a small increase triggers a repeat. The six production windows recorded roughly 19 to 43 rejected advances per 100 accepted advances. The [proposal screen](verification/regional_router/substeps.csv) tested initial factors of 0.999, 0.995, 0.990, 0.980 and 0.950, a 0.99 factor only while the maximum rate rises, and an extrapolation of positive rate changes by 1.5 times the previous increment. Each keeps the 120 second cap, the 0.4 limit at both ends and the original rejection rule.

The factor 0.995 proposes 0.398 divided by the starting rate when the CFL bound is active. It reduced attempted steps by 21.93% averaged over the six sites. The more elaborate trend estimate saved 22.04%. The fixed factor needs only a scalar per network. Both CPU and CUDA apply it before making the first proposal. The production default stays at 1.0, which preserves the clock for existing model runs. New regional callers select the shared constant `TRAINING_CFL_FACTOR` when constructing a channel. A read-only public property on the host and a mesh check before CUDA launch protect gradient replay against a change of clock.

[The regional check](verification/regional_router/controller.csv) repeats the 120 hours from each fitting peak at 41 sites from the same 192-hour production warm-up. It alternates the evaluation order by network size rank. Each CPU simulation runs on one thread. Timings count process time during forward routing, including the numerical recorder, and omit warm-up and differentiation.

| Quantity across 41 peaks | Original proposal | Factor 0.995 |
|---|---:|---:|
| Accepted advances | 671,922 | 666,463 |
| Rejected advances | 176,162 | 162 |
| Total trials | 848,084 | 666,625 |
| CPU time | 263.20 s | 207.51 s |

All 41 sites use fewer trial evaluations. Total trial count falls by 21.40% and CPU forward time by 21.16%. The peak hour is unchanged at every site. The largest integrated absolute hydrograph difference is 0.00335%, the largest absolute peak change is 0.01443%, and the largest candidate CFL is 0.399975 to six decimals. The largest hourly network budget error is below 3.23 × 10⁻⁷ m³. The derivative of the first 12 hours' summed outlet flow with respect to every divide-hour input changes by at most 0.0243% in relative Euclidean norm. End-to-end training also includes data preparation, the LSTM and gradient computation, which have different costs.

## The same gauge can favor opposite changes in upstream runoff

For each of the 35 fully observed source peaks, backpropagate half the sum of 120 squared discharge residuals through the hydraulic state. Each divide-hour rate in m³/s is an independent input. The gradients condition on the initial channel state, all other lateral flows, and the accepted time-step sequence. Increasing a rate with a positive gradient increases the local objective to first order. Increasing a rate with a negative gradient decreases it.

At the pulse hour, 19 of 35 source networks contain both gradient signs. To measure how much the two signs cancel, multiply each derivative by its modeled local rate. Sum positive contributions and separately sum absolute negative contributions. The smaller sum divided by their combined magnitude is the share acting against a synchronized change. Twelve systems exceed 10%, five exceed 25%, and three exceed 40%. At 01181000, 16 divides have positive derivatives and 15 have negative derivatives, with 48.25% opposition. At 04197100 the corresponding counts are 36 and 17 with 47.86% opposition.

The sign of the rate-weighted hydraulic derivative agrees with the independent ±10% whole-domain experiment in all 35 cases. The [full comparison](verification/regional_router/gradient_check.csv) covers 2,107 divide inputs during the first hour. The original and accelerated proposals give the same sign for each, including a shared zero at one dry headwater. Looking across the full 120 hours, 135 of the 252,840 derivative signs change. Their combined absolute baseline derivative is at most 0.0000313% of any one case’s total absolute baseline derivative. Across the entire 120-hour gradient matrix the maximum relative change in Euclidean norm is 0.05052%, with minimum cosine similarity 0.999999878. Total CPU process time for forward and recomputed backward evaluations drops from 1,255.47 to 1,136.04 seconds, a 9.51% reduction. The additional work of differentiation reduces the fractional benefit obtained from avoiding rejected forward trials.

A [divide-specific perturbation test](verification/regional_router/local_credit.csv) changes only the pulse-hour input at one divide at a time. In five networks with mixed signs, select the largest positive and negative rate-weighted contributions. Use independent paired reruns at ±1% and ±5% of that selected local rate. All 20 centered differences have the corresponding adjoint sign. The largest relative discrepancy is 0.175%. For example, at 11176400 during the pulse hour, the derivatives for cat-3314899 and cat-3314924 are −8.055 and +17.009 m³/s. Their ±1% centered differences are −8.055 and +17.010 m³/s.

Each of these signs concerns an isolated change in simulated lateral inflow. A shared LSTM update changes many rates together. A single outlet residual can support different upstream corrections because the different paths place their marginal discharge into different hours of the hydrograph. The gauge alone cannot identify a unique field of true local runoff.

## A dry headwater can miss a beneficial finite pulse

[Activation counts](verification/regional_router/activity.csv) show that all 2,348 divides generate some runoff during the 24,072 fitting hours at every saved stage. The number producing positive output on fewer than 1% of these hours grows from 0 to 6 to 96. At the last stage these 96 divides all come from two source systems, 81 in 09484600 and 15 in 11151300. The count below 10% active hours grows from 24 to 53 to 245. Intermittency can be appropriate for a dry region. The rates describe the model outputs.

The one fully zero hydraulic derivative in the peak tests occurs at the [headwater cat-3309905](verification/regional_router/headwater.csv) upstream of 11473900. At the modeled peak on 2010-12-29 at 05:00 UTC, shared meteorological forcing supplies 5.8 mm/h of precipitation and temperature 279.1 K. The signed LSTM output at that divide is 1.513, 1.198 and −0.213 mm/h at the three saved stages. The last model produces a median 1.328 mm/h over the 279 divides at that hour. Its signed output at cat-3309905 stays below zero for all 192 preceding and 120 event hours. The delivery clamp produces zero throughout. Both time controllers give a zero local hydraulic derivative over the event.

The original spatial batch and temporal chunking reproduce the archived clamped series exactly for that headwater at all three stages. A separate single-row CPU replay through hour 18,317 differs by up to 0.00191 mm/h at the last stage. The multirow replay supplies the signed values reported here.

In the [one-sided experiment](verification/regional_router/dry_pulse.csv), add a single positive local pulse to the first event hour at cat-3309905. Keep all other inputs fixed. The gain is the change in half the sum of 120 squared outlet residuals divided by added local discharge. Positive values mean that adding the pulse increases the error. A 0.001 mm/h pulse produces peak marginal discharge at lag 46 hours with a gain of +7.75 m³/s. A 0.1 mm/h pulse produces its largest response at lag 7 hours and a gain of −60.52 m³/s. A 1.0 mm/h pulse peaks at lag 6 hours with gain −114.47 m³/s. The reference-flow derivatives for 0.01, 0.1 and 1.0 mm/h project gains of +41.21, −3.29 and −136.34 m³/s against the same baseline residual.

The same finite-pulse signs persist at [250 m spacing](verification/regional_router/dry_grid.csv) and with the [0.995 initial step factor](verification/regional_router/dry_margin.csv). The two smallest pulses of 0.001 and 0.01 mm/h increase the objective. The two larger pulses of 0.1 and 1.0 mm/h reduce it. At 0.1 mm/h, the largest response still occurs at lag 7 hours in both repeats.

The exact derivative at zero cannot capture this finite activation. The deployment clamp also suppresses the derivative of a negative signed LSTM output. Monitoring negative outputs during storms and checking bounded positive perturbations can distinguish a locally flat derivative from the outlet response to a physically finite runoff rate. Several upstream changes can reduce the same downstream error, so this experiment leaves the true local runoff unidentified.

## The accepted steps retain water in draining cells

The [cell audit](verification/regional_router/regimes.csv) recomputes each cell's storage change independently from signed incident face fluxes and local input on every accepted step of the 41 accelerated events. The largest absolute cell residual is below 1.17 × 10⁻¹⁰ m³. There are 621,551,631 cell-step combinations with more than 10⁻⁸ m³ in storage and a positive outward transport. The largest fraction removed from a donor in one step is 23.76% or less. No such donor fully drains in one step.

For each face with donor depth at least 1 cm, calculate the absolute speed divided by √(gA/T), using area A and water-surface width T in the section at that face. Weight the classified faces by accepted step duration. Donor depth exceeds bankfull for 22.35% of the resulting wet face-hours. The local Froude estimate exceeds one for 9.44%, with a maximum of 2.67. The largest wet speed is 3.57 m/s. Internal reach ends reverse during portions of events at 02296500, 02297310 and 02472000. Total reverse reach-end volume is 0.00165% of total forward internal reach-end volume, summing all such faces across these 41 events. The denominator counts a volume each time it crosses a reach end.

A [second refinement set](verification/regional_router/regime_events.csv) covers the six additional networks with at least one of the following characteristics after excluding the first six study cases. At least 45% of wet face-hours have an estimated Froude number above one, the maximum Froude number reaches 2.6, or internal reach-end backflow occurs. The largest integrated absolute hydrograph change is 0.0134% or less at 15 second exchange and 0.250% or less with 125 m cells. The finer grid changes peak magnitudes by at most 0.391% and centroid times by at most 0.097 hours. At 03456500 two nearly tied peaks at lags 3 and 8 hours switch order. Their production values are 103.38 and 103.47 m³/s. At 125 m the same two hours have flows of 103.87 and 103.57 m³/s. The [hourly series](verification/regional_router/regime_hydrographs.csv) shows the associated 5-hour change in the selected maximum while the centroid changes by 0.0076 hours.

## Transfer depends on physical inputs and gauge definitions

Keep the 500 m grid, 120 second step cap and end-of-step Courant check for these source systems. Use the 0.995 first proposal for the new regional recipe. Five-minute exchange adds few changes to hourly means when the lateral input remains fixed during the hour. The larger uncertainties here come from the assumed roughness, lateral input distribution, discharge-dependent delay and the exact set of tributaries represented at a station.

The OWP handoff should preserve the runoff head and scaling convention. A comparison of two routing systems should pair each output row with the same physical divide in both systems. An independent comparison can feed the same hourly lateral rates into both routing systems and compare discharge at the selected branch faces, including volume, timing and storm shape. This isolates differences introduced downstream of the LSTM. These event checks establish numerical behavior for the supplied geometry. Observations of outlet flow alone leave uncertainty in the physical travel times and spatial allocation of runoff.

## The verification runs use archived model outputs

From the repository root, the prerequisite files are the archived study in `runs/owp_snow_distributed_v10`, the source cases and national hydrofabric under `/data/ngen`, and the CAMELS area tables under `/data/CAMELS_US`. The [source replay](verification/regional_replay/replay.py) generates the 41 local runoff archives. The [reference-flow calculation](verification/regional_replay/tangents.py) requires CUDA. The archived study fingerprint is `c6248b5f30cfd98acfed96d4fcdf292b46a2f135b6a88cd4c00708fff25be766`. All 41 local input archives shared the model digest `b86a02cd527121254a5ed792db116e50c19a975dbbf4dbacda4de3d3c8600afe` and matched their individual study signatures.

The following commands reproduce the checks with the project environment active. They generate no training updates. Several commands reuse existing intermediates in `runs/regional_router`, which is dedicated to this archived study. The plot uses the tracked verification tables and the archived v10 `travel_time.csv` kernel table.

```bash
export PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
R=development_logs_and_review/verification/regional_replay
D=development_logs_and_review/verification/regional_router

python "$R/replay.py" local 1 2 3
python "$R/tangents.py"
python -m pytest -q tests/test_channel_cuda.py tests/test_regional_router.py tests/test_channel_routing.py
python "$D/domain.py"
python "$D/events.py"
python "$D/events.py" --gauge 02296500 03456500 11451100 11473900 09510200 03439000 --variant production exchange15 grid250 grid125
python "$D/summarize.py"
python "$D/boundary.py"
python "$D/tracer.py"
python "$D/wave.py"
python "$D/response.py"
python "$D/response.py" --collect
python "$D/response.py" --percent 5 --gauge 03455500 02465493 01137500 11176400 02297310 02472000
python "$D/directions.py"
for task in roughness sensitivity substeps controller gradient_check regimes
do
    python "$D/$task.py"
    python "$D/$task.py" --collect
done
python "$D/controller.py" --verify
python "$D/local_credit.py"
python "$D/local_credit.py" --collect
python "$D/dry.py"
python "$D/plot.py"
```

## Investigation record

Times below are UTC on 2026-12-27.

- 06:33 to 06:37. Read CPU and CUDA stepping, mesh geometry, terminal and gauge logic, existing tests and the v10 study. Established the 120 second maximum, two-ended CFL checks and source-only gauge list.
- 06:37 to 06:39. Started a CPU-only recorder. An incomplete replay cache and a name collision with the solver's previous-cell buffer stopped the first probes. Waited for the local files and renamed the recorder field before collecting any outputs. Checked isolated dry pulses and confluence transfers.
- 06:40 to 06:45. Implemented and reran passive tracers at two mesh resolutions, checked automatic gradients against clock-adaptive differences and added four CPU regression cases. All four passed.
- 06:43 onward. Started paired 120-hour perturbation curves for every source gauge at two flow levels. All dates selected solely from modeled training-period runoff.
- 06:45 to 06:48. Checked national gauge faces, OWP areas and GAGES-II drainage areas, launched receiving-reach tests for the 11 complete closures, and separated grid refinement, exchange alignment, roughness and lateral position effects. Completed analytic wave propagation and six source event comparisons.
- 06:49 onward. Investigated candidate step retries while keeping the same end-of-step stability checks.

- 06:50 to 06:55. Completed the 41 peak and 41 typical paired response windows. Used centered objective differences as an independent identity for each routed residual. The first recomputed-gradient probe called a PyTorch interface incompatible with reentrant checkpointing. The corrected probe uses ordinary backward propagation and reads the leaf input gradient, consistent with the training code.
- 06:55 to 06:59. Repeated 12 windows with ±25% roughness, compared central increments of 5% and 10%, and started the longer channel initialization checks. Created the figure from the tabulated hydrographs and response coefficients.
- 06:59 to 07:03. Checked the selected clock factor at every source. Began full 120-hour residual backpropagation on all source peaks with complete observations. Kept the original CPU and CUDA defaults for existing runs.
- 07:03 to 07:07. Added the fixed first-proposal margin to the CPU and CUDA implementations, including forward and adjoint launch arguments and stale-mesh guards. The CPU regression run of `test_regional_router.py` and `test_channel_routing.py` passed 47 tests. Two CUDA-specific tests were skipped with GPUs disabled. CPU-only NVRTC compilation for compute capability 12.0 succeeded. The PTX entry point contained the expected 19 arguments including the proposal factor as a double.

- 07:07 to 07:10. A fresh GPU run of the CUDA and regional routing files passed 28 tests. Replayed six source storms using the installed solver after the change. At each clock setting, the discharge, 12-hour input gradients, step counts and retry counts matched the independent pre-integration experiment bit for bit.
- 07:10 to 07:12. Added independent cell-scale continuity checks and mapped discharge regimes. Completed the 744-hour warm-up sensitivity checks on seven systems and verified the paired 5% input perturbations.

- 07:12 to 07:18. Completed all 35 fully observed residual-gradient windows under both proposal clocks, checked all 41 source-window cell ledgers, and verified opposing gradients with 20 individual finite perturbations.
- 07:18 to 07:21. Identified the sole completely zero gradient among the tested peak-hour inputs. Checked local runoff activity in all three fitting records. Started a second refinement set selected for hydraulic regime and reverse flow.
- 07:21 to 07:25. Replayed the dry headwater from the start of the archive. A single-row inference showed a small departure from the saved batch output. Matching the source replay's original batch, chunk boundaries and frozen parameters reproduced the archive exactly. Tested one-sided pulses at four magnitudes.
- 07:25 to 07:30. Checked every divide-hour sign for the 35 residual-gradient events. Verified the dry headwater under a finer grid and the accelerated clock. Completed the six additional refinement cases and examined the paired peak times for 03456500.
- 07:30. Reran the three routing test files with CUDA disabled. The result was 47 passing CPU tests and 15 skipped CUDA tests. The separate GPU run covered those CUDA cases. Verified all 35 local report links, the shape and field names of the 25 CSV tables and lint and formatting checks for the routing changes.
