# Covariates for the space-time ignition model: candidates, preliminary tests and cost

State 2026-11-23. Which environmental and contextual covariates could help `cnn3d_st`? For each candidate, this document asks which weakness of the model it would address, why that makes physical sense, how to check it cheaply before any training, and what it costs. It builds on `evaluation_cnn3d_st.md` (failure analysis and ceilings) and on `notes.md` (§6.20 cloud, §8.4 SGIF fields, §9.13 wind and cloud, §9.21 error analysis).

**Nothing was computed, trained or scored for this document.** The tests in §4–5 are designs, to be run later. Numbers from the project carry their section: "notes §x" is `notes.md`, "evaluation §x" is `evaluation_cnn3d_st.md`, other files are named, and a bare "§x" is a section of this document. External facts carry a source in §9. *[abstract]* marks sources read only as an abstract or a search summary. The others were read in the cited part (tables, dataset pages).

## 1. Bottom line

- **Covariates can only help the ranking, and only part of it.** Localisation is at the pixel floor, and recall with all points is at the ceiling of the target (evaluation §3). What is left is the score. Weak 50–100 ha fires are scored too low (42–48 % of the misses). Real activity that is not a new ≥ 50 ha record is scored too high (about 90 % of the false alarms). A covariate can supply what the first hours of FRP do not contain: how likely a fire is to grow (fire danger, fuel, access for suppression), and how likely a small or agricultural burn is at that place. It cannot repair the label definition (re-flares that ICNF does not record) or the resolution (pairs less than 1.5 h and 1 cell apart).
- **The best-supported candidates are cheap to test.**
  1. Human pressure and access: in Portugal, population density and distance to roads predict whether an ignition ends above 50 ha (Moreira et al. 2010).
  2. Fuel type and fuel continuity from land cover. Shrub and forest ignitions grow, agricultural ones stay small (Nunes et al. 2005; Moreira et al. 2010). Over Mediterranean Europe, 90 % of the SEVIRI fire events lasting more than 10 h were in forest or shrub (Amraoui et al. 2013).
  3. The Fire Weather Index system, which already predicts SEVIRI fire duration and energy in this region (DaCamara et al. 2014; Pinto et al. 2018).
  4. Time context (hour, season, period type), which costs nothing.
- **Already tested here and not worth repeating:** wind speed and cloud (no-go, notes §6.20, §9.13), and the satellite history before the window as a score feature (no gain, notes §9.21). Wind *direction* has never been tested. It is plausible only for new fires next to active ones, and a geometric check (§5.4) should decide it before any download of the full archive.
- **Expect a modest gain.** The closest test here was fire weather from the ICNF records as a re-scoring feature. It gave +0.007 / +0.009 AP @ 10 km, below the go rule (notes §9.13). In deep-learning spread models, single covariates are largely redundant once the fire observation is in the input (Huot et al. 2022), and adding all groups at once can lower AP (Gerard et al. 2023). **Estimate for the best combination: +0.01 to +0.03 AP @ 10 km on validation**, not the sum of the single gains.
- **Test before building.** Every candidate gets a re-scoring test on the cached validation points of `cnn3d_st_all`, with no training and no test years. The decision rule is fixed in advance, as in notes §6.20 and §9.13 (protocol T0, §4). Stage 1 needs no download; stage 2 needs the static maps and two years of fire danger (§7). Only covariates that pass go into a 3-seed input ablation. Objective (iv) of the proposal still needs at least one environmental ablation, whatever the tests say.
- **Four pitfalls would silently corrupt a covariate run** (§6):
  1. The half-pixel frame shift of the detections before December 2017.
  2. Flips that must change the sign of vector channels (wind, aspect).
  3. Land-cover maps imaged after the fire they should help predict.
  4. Static maps that let the network memorise places.

## 2. What a covariate would have to fix

| Weakness (evaluation §4) | Size | Missing information | Covariates that carry it | Fixable by covariates? |
|---|---|---|---|---|
| Weak fires scored low | 42 / 48 % of the misses (val / test). Recall at the threshold: 0.53 for 50–100 ha, 0.14–0.17 for fires with 1–5 detections | how likely the fire is to grow. The score follows FRE (Spearman 0.52), not the burned area (0.34) | fire danger, fuel type and continuity, access for suppression, terrain | partly |
| Small or unrecorded fires as false alarms | fires < 10 ha 16 / 4 %, no ICNF record 9 / 45 % of the false alarms | agricultural, pastoral and other small burns that never grow | land cover, population, season, fire danger | partly |
| Re-flares and rekindle records | earlier fire ≥ 10 ha 39 / 38 %, rekindle record 25 / 5 % of the false alarms | whether ICNF records the re-flare: a label question (evaluation §3.3) | only as inputs of a separate reactivation output (evaluation §6 #4): deep-layer dryness (Drought Code), afternoon humidity and wind | mostly no |
| New fire next to an active one | 22 / 23 % of the misses; time error 1.5–1.7 h | spread of the old fire vs. a new ignition | wind direction, slope and aspect | uncertain |
| Starts early or late in the period | recall 0.51 for starts in hours 0–3 (70 % in night periods) and 0.61 in hours 9–12, against 0.76 in hours 6–9. The start-hour distribution differs between day and night periods (notes §9.2) | what kind of period and hour the window covers. No channel says so | time context | partly |
| Residual southward offset | +0.74 km (evaluation §3.1), larger in mountain districts | terrain height (parallax) | DEM, through a label correction | yes, for the offset |
| Sensor omissions | 17–19 % of the fires ≥ 50 ha are not seen in their first 6 h | cloud (tested), water-edge mask, detection limit | water-edge flag, pixel area, finer polar-orbiting sensors | little |
| Merged pairs | pairs less than about 1.5 h and 1 cell apart | sub-pixel information | none (only finer sensors) | no |

## 3. What is already known here

1. **Fire weather and wind as re-scoring features** (notes §9.13, validation, `cnn3d_st_s0`):
   - Wind speed (noon value, from inverting the ISI equation): −0.003 [−0.013, +0.007] AP @ 10 km.
   - Wind plus the FWI of the ICNF records: +0.007 [−0.010, +0.022] with the national day value, +0.009 [−0.003, +0.023] with the records within 50 km.
   - The little signal came from dryness. Median FWI is 24 for the false alarms and 32 for the hits. Windy days are outbreak days. Wind direction was not tested.
2. **Cloud** (notes §6.20, §9.13): no-go for the scores (−0.002) and for the time. Cloudy hits are only 6 % of all hits.
3. **History before the window** (notes §9.21): −0.002 / −0.005 as score features for `cnn3d_st`.
4. **Strata from the SGIF fields** (notes §8.4; ICNF data, so for reporting only). Share of fires ≥ 50 ha that SEVIRI sees in their first 6 h:
   - by FWI quartile: 0.57, 0.75, 0.79, 0.81;
   - by land cover of the burned area: 60 % for mostly agricultural fires, 71 % shrub, 76 % forest, 87 % mixed;
   - natural (lightning) fires: 33 % (42 fires).

   On test, recall with all points rises from `cnn3d_final` to `cnn3d_st` from 0.88 to 0.95 in the top FWI quartile and from 0.86 to 0.95 for forest fires (notes §9.20).
5. **What the network uses** (notes §6.14): detections alone (`presence_only`) are within about 0.01 AP of FRP plus confidence. The model reads the space–time pattern of the detections, so a covariate adds context to that pattern, not a new fire signal.
6. **A static covariate already exists.** The persistent-pixel flag (142 cells, from the detections of 2004–2019) is a precedent for a static channel built without ICNF.
7. **Covariates in deep-learning fire models.** Both studies below are forward tasks (predicting tomorrow's fire from today's), where weather and fuel drive the outcome directly. Here the fire is observed and the task is inverse, so the gain from covariates should be smaller (`literature.md` §7).
   - Next-day spread prediction (Huot et al. 2022): AUC(PR) is 28.4 with all inputs and falls to 6.8 without the previous fire mask. Removing any one of the eleven other inputs gives 26.1–28.8. The fire mask alone gives 22.9.
   - WildfireSpreadTS (Gerard et al. 2023, 12-fold cross-validation over years): each covariate group together with the fire masks reaches 0.29–0.33 AP. The best model (U-TAE, 5 days) reaches 0.372 with vegetation only and 0.321 with all features. Adding weather forecast, ERC and drought to the best feature set lowered AP.

## 4. How every candidate is tested first (protocol T0)

- **Points.** The cached validation points of the three dev runs `ablations_all/cnn3d_st_all_s{0,1,2}`, in `outputs/compare_runs/ablations_all__cnn3d_st_all_s*.parquet`. Columns: period, lat, lon, score, `t_h`. There are about 5,000–6,300 points per seed (notes §9.15) and about 385 hits @ 10 km (notes §9.17). These runs never saw 2015–2016, and the test years stay unused.
- **Status.** `evaluate.match` at 10 km (and 5 km) labels each point a hit, a false alarm or ignored. False alarms also get their class from `src/error_analysis.py` (earlier fire, rekindle, fire < 10 ha, no record, ...).
- **Covariate value.** Taken at the point's position (true frame, as stored) and time (period start + `t_h`). It may only use information that exists before the end of the input window (§6 item 3).
- **Re-scoring.** A logistic regression of hit vs. false alarm on logit(score) plus the standardised covariates, fitted on 2015 and applied to 2016, and the reverse (as notes §9.13). Statistic: Δ AP @ 10 km (and 5 km) against the same regression with logit(score) only, as the mean of the three seeds, with a 95 % interval from resampling periods (2,000 resamples, as in `src/compare_runs.py`). The resolution of this test is about ±0.01–0.015 AP, the half-width of the intervals in notes §9.13.
- **Diagnostics.**
  - (a) The AUC of hit vs. each false-alarm class, with and without the covariate, shows which class the covariate separates.
  - (b) Recall at the operating point by quartile of the covariate.
  - (c) **Size check**, for covariates meant to predict growth; it needs no model. Take the fresh targets, i.e. those with no detection ≤ 1.5 cells in the 6 h before their start. Regress log burned area on the log FRE of their first 6 h (detections ≤ 1.5 cells), with and without the covariate, cross-year. Use all non-test years if the covariate is already downloaded for them, validation otherwise. This asks directly whether the covariate predicts size beyond early FRP (evaluation §4.3, reason 2). ICNF enters only as the outcome, as for the labels.
- **Decision rule, fixed before the run** (as in notes §6.20 and §9.13, with the WEAK criterion adapted per candidate):
  - **GO** (3-seed input ablation): Δ AP @ 10 km ≥ +0.02 with the interval above 0.
  - **WEAK** (only in the joint objective-(iv) ablation, §7): Δ AP @ 10 km ≥ +0.01, or the candidate's own criterion is met.
  - **NO-GO** otherwise.
- **Limits.** Re-scoring changes only the scores of existing points. It cannot show new peaks, better positions or a better time, and it tests a linear, point-wise use of the covariate. That fits the problem, because 86–93 % of the misses are found but scored too low (evaluation §1, §4.1). A GO shows that the information is present and not already in the score; it does not prove that a retrained network will use it. A NO-GO for a point feature does not rule out a spatial interaction. That is why wind and slope get a geometric test (§5.4).
- **Second stage, after a GO.** Train `cnn3d_st_all` plus the covariate channels with 3 seeds, about 37 min per seed on Colab (notes §9.15). Compare with `cnn3d_st_all` through the period bootstrap of `src/compare_runs.py`. Keep the covariate only if the gain exceeds the seed spread with the interval above 0. Confirm on leave-years-out folds, not on 2024–2025 again (evaluation §6 (a); notes §9.21, consequence 4).
- **Shared cost.** A single script, `src/covariate_checks.py`, built on the re-scoring and bootstrap code of `src/weather_cloud_checks.py`. About half a day, once.

## 5. Candidates

Each candidate below lists its data source, the weakness it targets, the physical basis, the evidence in this project, a preliminary test, the cost and the expected effect. All effects are estimates (§8).

### 5.1 Fire danger: the Canadian Fire Weather Index system, daily and gridded

**Data.** The CEMS fire danger reanalysis based on ERA5 (Vitolo et al. 2020), from the Copernicus EWDS (DOI 10.24381/cds.0e89c522).
- Variables: FFMC, DMC, DC, ISI, BUI, FWI and DSR, plus the US and Australian systems.
- Daily values on a 0.25° grid from 1940 to the present. 0.25° is about 28 × 21 km over Portugal, roughly 6 × 7 native cells.
- An alternative to check: the LSA SAF Fire Risk Map, which calibrates FWI with SEVIRI fire activity (DaCamara et al. 2014). Its archive start is not known here.

**Weakness.** Weak fires scored low; small fires as false alarms; part of the unexplained false alarms (winter burns on low-danger days).

**Physical basis.** The FWI system rates fuel moisture and fire behaviour from noon weather (Van Wagner 1987; component definitions on the CEMS dataset page):
- FFMC: moisture of litter and fine fuels, i.e. how easily they ignite.
- ISI: the expected rate of spread, from FFMC and wind.
- BUI: the fuel available for combustion, from DMC and DC.
- FWI: fire intensity, from ISI and BUI.
- DSR: how hard the fire is to control.

A weak detection on a day of high ISI and BUI is much more likely to grow past 50 ha.
- In Portugal, weather and FWI explain 61–80 % of the variance of the monthly burned area per district (Carvalho et al. 2008).
- Large fires seldom occur without severe fire weather (Fernandes et al. 2016a).
- On the same sensor and region, FWI as a covariate significantly improves models of SEVIRI fire duration per pixel, and no fire activity was recorded in the low-danger class (DaCamara et al. 2014).
- A model of daily SEVIRI fire energy conditioned on FWI puts 72 % of the events releasing more than 10,000 GJ per day into its "extreme" class (Pinto et al. 2018).
- The Drought Code rates the moisture of deep, compact organic layers and indicates the amount of smouldering in deep duff and large logs (Canadian Forest Service, CWFIS). That makes it a natural input for the reactivation output of evaluation §6 #4.

**Evidence here.** The re-scoring with the FWI of the ICNF records gave +0.007 / +0.009, below the go rule (notes §9.13). Median FWI is 24 for false alarms and 32 for hits. The seen share of fires ≥ 50 ha rises from 0.57 to 0.81 across the FWI quartiles (notes §8.4). The gridded product differs from that test in two ways: it exists at every point, not only where ICNF recorded fires, and it is independent of ICNF.

**Test T1.** T0 with log(1 + x) of FWI, ISI, BUI and DC.
- Value: the day of the point; for points before 12 UTC, the previous day (the most recent noon).
- Add the size check (c).
- Own WEAK criterion: the size check gains ≥ +0.03 in cross-year R² with the interval above 0.

**Cost.**
- Test: 1–2 h of data (two years, a few MB; needs a free EWDS account and `cdsapi`) and half a day for the features.
- Integration: the whole archive is small (about 0.1 GB for 2004–2025 at 0.25°). Build a daily cube on the native grid (about 0.3 GB per variable in float16) by bilinear interpolation. Each hourly step takes the value of the most recent noon. About 1 day, plus 3 seeds.

**Expected effect.** +0.00 to +0.015 AP @ 10 km. The ICNF-record test gave +0.007 / +0.009. FWI acts more on the size ranking than on any one false-alarm class. It is needed for objective (iv) anyway (meteorology).

### 5.2 Fuel type and fuel continuity (land cover)

**Data.**
- CORINE Land Cover (CLC): reference years 1990, 2000, 2006, 2012 and 2018; 100 m raster; 44 classes; minimum mapping unit 25 ha; free from the Copernicus Land Monitoring Service. It matches the planned European extension.
- The Portuguese alternative is the COS series of DGT (1995, 2007, 2010, 2015, 2018 and 2023; vector, 1 ha minimum unit). Its nomenclature separates forest by dominant species (for example eucalyptus and maritime pine in COS2007), and COS2018 has 83 classes at its most detailed level.
- A single-epoch European fuel map exists at 1 km with 20 fuel categories (Aragoneses et al. 2023).

Derived per native cell:
- the fractions of forest, shrub and sclerophyllous vegetation, agriculture (annual crops, permanent crops, pasture), artificial surfaces and water;
- the **flammable fraction** (forest + shrub + natural grassland) in a 3 × 3-cell neighbourhood, as a proxy of fuel continuity.

**Weakness.** Weak fires scored low (forest and shrub fires grow, crop fires stay small); small and agricultural fires as false alarms; industrial or urban heat sources.

**Physical basis.** Fuel type sets fuel load, structure and continuity.
- Small Portuguese fires burn shrubland preferentially and avoid agriculture (Nunes et al. 2005).
- Shrubland and pine burn more than their share of the landscape, annual crops and evergreen oak woodland less, and this selectivity decreases as fires get larger (Barros & Pereira 2014).
- Ignitions in shrubland and forest are more likely to end above 5, 50, 100, 250 or 500 ha (Moreira et al. 2010).
- Among fires that are already large (≥ 100 ha), size depends on fuel connectivity and fire history and is "essentially indifferent" to land-cover composition (Fernandes et al. 2016a). Hence both the fractions, for the 50 ha threshold, and a continuity measure, for growth beyond it.
- For SEVIRI over Mediterranean Europe, about half of the fire pixels were in cropland, but 90 % of the events lasting more than 10 h were in forest and shrub (Amraoui et al. 2013). Part of this reaches the model already, through the short, weak signal of crop fires. The covariate helps where that signal is still ambiguous, in the first hours of a weak fire.

**Evidence here.** The seen share of fires ≥ 50 ha is 60 % for mostly agricultural fires, 71 % shrub, 76 % forest, 87 % mixed (notes §8.4). On test, forest targets reach recall 0.95 with `cnn3d_st` (notes §9.20).

**Test T2.** T0 with the fractions and the flammable fraction at the point. Use CLC 2012 for 2015–2016, following the epoch rule of §6 item 3. Add diagnostics (a) and (c). Own WEAK criterion: the AUC of hits vs. the false-alarm classes "fire < 10 ha" and "no ICNF record" rises by ≥ 0.03 with the interval above 0, or the size check gains ≥ +0.03.

**Cost.**
- Test: half a day for the data (one CLC raster) and half a day for the cell fractions. Each 100 m pixel goes to its native cell with `grid.native_rc`, then the pixels are counted.
- Integration: four epochs, a year-to-epoch table and 5–6 static channels; about 1 day, plus 3 seeds. COS instead of CLC adds about a day (vector rasterisation, larger files).

**Expected effect.** +0.005 to +0.02 AP @ 10 km. It also gives explanations for objective (v), e.g. "a weak fire in shrubland is ranked higher".

### 5.3 Topography (DEM)

**Data.** Copernicus DEM GLO-30: 30 m, derived from TanDEM-X, free in a public AWS bucket, and also the DEM of Mesogeos. Derived per native cell:
- mean elevation;
- standard deviation of elevation (roughness);
- mean slope;
- aspect as an (east, north) vector.

**Weakness.**
- (a) The residual southward offset of +0.74 km (evaluation §3.1), fixed through a terrain-parallax correction of the labels (evaluation §6 #7).
- (b) Weak fires scored low: slope speeds up spread, and rough terrain slows down access.
- (c) New fires next to active ones: spread runs uphill.

**Physical basis.**
- Rate of spread rises with slope as it does with wind (Rothermel 1972).
- A fire at height h appears displaced away from the sub-satellite point by about h · tan(VZA). GOES fire tracking corrects this parallax over elevated terrain (Liu et al. 2024).
- Elevation is among the determinants of where ignitions occur in Portugal (Catry et al. 2009).
- Ground access decides whether initial attack contains a fire (Rodrigues et al. 2019).

**Evidence here.** The north–south offset is larger in the mountain districts (Guarda 0.28 px; Vila Real, Bragança and Castelo Branco 0.25) than in the lowlands (Beja 0.14, Porto and Leiria 0.15) (`model_review.md` §6.1). On the corrected data, `noflip` kept +0.03 AP @ 5 km (notes §6.13), which fits a small fixed offset.

**Test T3.**
- (i) Parallax, data only (`model_review.md` §6.1). Take the fresh, isolated targets (the 294 of evaluation §3.1, or all fresh targets). Regress their north–south offset (ICNF point minus the first detected cell) on h · tan(VZA). Take h from the DEM at the ICNF point and VZA from the geostationary geometry, or `PIXEL_VZA` of the 2020–2025 files (notes §9.5). GO for a label correction if the interval of the slope contains 1 and excludes 0.
- (ii) T0 with roughness, slope and elevation at the point.
- (iii) The uphill check inside the geometric test of §5.4.

**Cost.**
- Test: half a day for the data (about thirty 1° tiles; `rasterio` is not in `requirements.txt` yet) and half a day for the cell statistics. The parallax regression is evaluation §6 #7, estimated there at 1 day including the label correction.
- Integration: static channels; aspect needs flip-aware signs (§6 item 2). About half a day, plus 3 seeds.

**Expected effect.** If the parallax correction holds, −0.1 to −0.3 km median error (the estimate of evaluation §6 #7). Slope and roughness: +0.00 to +0.01 AP.

### 5.4 Hourly near-surface weather: wind vector and vapour-pressure deficit

**Data.** ERA5-Land (Muñoz-Sabater et al. 2021): hourly values on a 0.1° grid (native resolution 9 km), January 1950 to the present.
- 10 m wind components u10 and v10.
- 2 m temperature and dew point, which give relative humidity and the vapour-pressure deficit (VPD).
- Precipitation.

**Weakness.** New fires next to active ones (22–23 % of the misses) and their time error (1.5–1.7 h). Possibly weak fires, through VPD.

**Physical basis.**
- A fire spreads fastest downwind and upslope (Rothermel 1972), and lofted firebrands start spot fires downwind (Koo et al. 2010).
- Inside a burning area, the model has to decide whether a new hotspot is the old fire spreading or a new ignition. Spread should run downwind at a plausible rate. A hotspot that appears upwind, across the wind, or farther away than any plausible spread is more likely a separate ignition. The detection window does not contain this information.
- Atmospheric dryness (VPD) controls the moisture of dead fuel. At the time of ignition, VPD and spruce cover alone sort Alaskan fires into three final-size classes with 50 % accuracy (Coffield et al. 2019).
- In Catalonia, weather and fire simultaneity explained when initial attack failed during the fire season. Fires igniting above the 85th percentile of temperature and wind speed, during more than 10 simultaneous fires and 12.5 km from the nearest fire station, will probably escape (Rodrigues et al. 2019).

**Evidence here.** Wind *speed* is a no-go (notes §9.13). Windy days are outbreak days, so speed mostly measures how busy a day is. Direction has not been tested.

**Test T4** (three steps; stop at the first that fails).
1. *Does ERA5-Land wind explain the spread that SEVIRI sees?* This step needs no model and no ICNF. For detections that continue a nucleus (born ≤ 3 h before, ≤ 2 cells from its previous detections), take the angle between the displacement from the previous centroid and the wind of that hour. If the angles are not skewed downwind (the interval of the mean cos θ includes 0), the 9 km wind is too coarse for 3–5 km cells: stop. There are thousands of such spread steps, so this step has power.
2. *Does direction separate hits from false alarms next to active fires?* Take the validation points with a detection ≤ 3 cells away in the 6 h before (the already-burning context). Compute three features:
   - cos θ between the wind and the vector from the nearest earlier detection to the point;
   - the apparent spread rate: distance divided by the time since that detection;
   - the uphill component, from §5.3.

   Statistics: the difference of the mean cos θ between hits and false alarms, and the cross-year AUC of hit vs. false alarm in this subset, with and without the features.
3. T0 with these features and VPD.

Own GO criterion for hourly channels: the step-2 AUC gains ≥ 0.05 with the interval above 0, or T0 is GO.

**Cost.**
- Test: data for 2015–2016 only, a few hundred MB through the CDS queue (about half a day, unattended), and 1 day for the geometry.
- Integration: 2004–2025 is about 2 GB per variable at 0.1° in float32. Keep it on the 0.1° grid and interpolate per crop. u and v must change sign with the flips (§6 item 2). About 2–3 days, plus 3 seeds, and data loading gets slower.

**Expected effect.** +0.00 to +0.01 AP overall; any gain would show in the already-burning subgroup. ERA5-Land cannot resolve winds below its 9 km grid (for example channelling in valleys) or winds created by the fire itself. At 3–5 km cells that limits what it can add.

### 5.5 Fuel age and fire history

**Data.** MODIS burned area MCD64A1: 500 m, monthly, from November 2000 (Giglio et al. 2018). Derived per native cell: the fraction burned 1, 2–5 and 6–10 years before the period, and the years since the last burn. Only burns of earlier years count, so that the covariate measures fuel accumulation, not the current fire (notes §9.21 already tested the days before the window).

Alternatives:
- ICNF burned-area maps, from 1975 and finer, but they would put ICNF information into the input (§6 item 4);
- SEVIRI detections of earlier seasons, from 2004, which only cover fires above the SEVIRI detection limit.

**Weakness.** Weak fires scored low: a new fire in recently burned fuel tends to stay small.

**Physical basis.** Fires consume fuel, so recent burns resist new spread.
- In Portugal, the hazard of burning rises roughly linearly with the time since the last fire. Fire return intervals are 23–52 years depending on the region, and severe weather weakens the effect (Fernandes et al. 2012).
- Fuels younger than 9 years slowed the spread of extremely large Portuguese fires (Fernandes et al. 2016b).
- Large fires grow larger in landscapes with low pyrodiversity, i.e. a uniform fire history (Fernandes et al. 2016a).
- In the western US, earlier burns limit new spread for 6–18 years (Parks et al. 2015).

**Evidence here.** None yet.

**Test T5.** T0 with the burned fractions and the years since the last burn, plus the size check (c). For 2015–2016, MCD64A1 gives 14–15 years of history. Own WEAK criterion: the size check gains ≥ +0.03.

**Cost.**
- Test: about 1 day for MODIS tiles h17v04 and h17v05 for 2000–2016 (free NASA Earthdata login; HDF4 files or an Earth Engine export).
- Integration: half a day, plus 3 seeds.
- Limitation: 2004–2005 have only 3–4 full years of history, so the feature is censored in the first training years. Cap it at 3 years or add a flag.

**Expected effect.** +0.00 to +0.01 AP.

### 5.6 Vegetation state and live fuel moisture

**Data.** MODIS vegetation indices (NDVI or EVI, 16-day composites, 250 m–1 km; Huete et al. 2002), as anomalies from the training-year climatology of the same composite. Live fuel moisture products where they exist (review: Yebra et al. 2013).

**Weakness.** Weak fires scored low; off-season burns where the vegetation is green.

**Physical basis.** Live fuel moisture gates large fires.
- In southern Californian chaparral, large fires occurred below a live fuel moisture threshold near 79 % (Dennison & Moritz 2009).
- In central Spain, the fuel moisture of grasses and shrubs predicted the number of fires and the burned area (Chuvieco et al. 2009).
- In Portugal, summer drought and heat drive the year-to-year burned area (Turco et al. 2019).

**Evidence here.** None. DC and BUI (§5.1) integrate the same long-term drying. In spread models, vegetation was the strongest single covariate group (Gerard et al. 2023; Huot et al. 2022, Table V).

**Test T6.** Only if T1 is GO or WEAK. Run T0 with the anomaly added to the FWI features. Criterion: Δ AP ≥ +0.01 beyond T1, i.e. does it add anything that DC and BUI do not?

**Cost.** About 1–1.5 days for data and gap handling (two tiles, 16-day composites, quality flags, a climatology from the training years only). Integration about 1 day, plus 3 seeds.

**Expected effect.** +0.00 to +0.005 AP beyond §5.1.

### 5.7 Human pressure and access for suppression

**Data.**
- Population density: GHS-POP of the JRC (100 m, epochs every 5 years from 1975 to 2030; Pesaresi et al. 2024). Use the log value per native cell, from the epoch nearest to the year.
- Distance to the nearest road: OpenStreetMap, one snapshot (roads change slowly).
- Distance to the nearest fire station: OpenStreetMap `amenity=fire_station`. Its completeness for Portugal must be checked first.

**Weakness.** Weak fires scored low (remote fires grow); small and unrecorded fires as false alarms (dense rural populations, agricultural burns).

**Physical and behavioural basis.**
- Fires in Mediterranean Europe are mostly human-caused, and distance to roads and to urban areas are among the human factors used most often in ignition models (Ganteaume et al. 2013).
- Ignitions follow people. Population density, accessibility, land cover and elevation determine where they occur in Portugal (Catry et al. 2009).
- Whether an ignition *grows* follows the opposite gradient. Of 71,618 Portuguese ignitions, those in sparsely populated parishes, in shrub or forest, and far from roads were more likely to exceed 5, 50, 100, 250 or 500 ha. Population density was the most important variable (Moreira et al. 2010).
- In Catalonia, early detection, ground access and aerial support set the spatial pattern of initial-attack success. Distance to the nearest fire station is part of the escape condition quoted in §5.4 (Rodrigues et al. 2019).

The ≥ 50 ha label is partly a record of initial attack that failed, and these covariates measure how likely that is.

**Evidence here.** Ignitions are densest in the north-west and around Lisbon, while large fires concentrate in the centre, the north-east and the Algarve hills (notes §2.2, fig. 03). Population density encodes exactly that contrast.

**Test T7.** T0 with log population density, road distance and fire-station distance; add diagnostics (a) and (c). Own WEAK criterion: as T2.

**Cost.**
- Test: half a day for the data (GHS-POP tiles; an OpenStreetMap extract of Portugal and the Spanish border area, read with `osmium` or `pyrosm`) and half a day for the distances on the native grid.
- Integration: static channels; about half a day, plus 3 seeds.

**Caveats.**
- ICNF records small fires more densely where people live, and the false-alarm classes change with that density (evaluation §4.1). Part of the covariate's effect may be "where ICNF records small fires" rather than fire behaviour.
- Inland population has declined (Moreira et al. 2010), so use the epochs.

**Expected effect.** +0.005 to +0.02 AP @ 10 km.

### 5.8 Suppression load: how many fires burn at once

**Data.** Nothing to download: the number of SEVIRI nuclei born in mainland Portugal in the 24 h before the period start, from `seviri_nuclei.parquet` (no ICNF).

**Weakness.** Ranking on busy days. Misses concentrate in busy periods: recall is about 1.00 in quiet periods and 0.77–0.89 in busy ones (notes §6.20). The training crops (about 100 × 145 km) never show the national load.

**Physical and operational basis.**
- Together with weather, fire simultaneity was crucial for whether initial attack succeeded; more than 10 simultaneous fires is part of the escape condition (Rodrigues et al. 2019).
- In Portugal, the share of rekindles rises on days with more occurrences. This is consistent with crews leaving mop-up early to attack new fires (Pacheco et al. 2012).

Both raise the chance that a weak detection ends as a ≥ 50 ha record or a rekindle record.

**Test T8.** T0 with log(1 + nuclei in the 24 h before the period), plus diagnostic (b).

**Cost.** A few hours for the test. Integration: one broadcast channel, half a day, plus 3 seeds.

**Expected effect.** Uncertain, ±0.01, and the sign is not obvious: the same days also bring more re-flares.

### 5.9 Time context: hour, season and period type

**Data.** Nothing to download. Per hourly step:
- the sine and cosine of the local solar hour (UTC + longitude / 15 h, about UTC − 0.5 h over Portugal);
- the sine and cosine of the day of the year;
- a `day` flag for 06–18 UTC periods (planned in notes §9.4, item 10, never run).

**Weakness.**
- Starts early and late in the period. Recall is 0.51 for the first 3 h and 0.61 for the last 3 h, against 0.76 for hours 6–9 (evaluation §4.1).
- The start-hour distribution depends on the period type, and no channel tells the model which type a window is (notes §9.2). 73 % of the day-period starts fall in hours 5–9; 51 % of the night-period starts fall in hours 0–3.
- Off-season burns as false alarms.

**Physical basis.**
- Fire behaviour follows the diurnal cycle of temperature, humidity and fine-fuel moisture. SEVIRI detections over the domain peak at 16 UTC and median FRP at 12 UTC (notes §2.2, fig. 04).
- Human-caused fires peak in the afternoon (Ganteaume et al. 2013).
- The season separates the summer fire season from winter and spring burning in the north. There is a small March peak, and 72 % of the January detections have no ICNF fire nearby (notes §2.2).

**Test T9.** T0 with the time features of each point, plus diagnostic (b) by period type and month. In the input ablation, also report the model's time error by period type: the gain may show more in the time than in AP.

**Cost.** Hours for the test; half a day for the channels, plus 3 seeds. Risk: a seasonal prior learned on 2004–2023 may not transfer to unusual years such as 2025 (evaluation §2.4).

**Expected effect.** +0.00 to +0.01 AP, and possibly a smaller time error for night-period starts (not quantified).

### 5.10 Sensor geometry and water-edge cells

**Data.** From the existing grid and Quality files:
- the pixel area per cell, which grows northward (3.2 × 4.3–4.8 km over Portugal; `data_pipeline.md` §3.1);
- the water-edge flag (1,469 of 6,760 cells; notes §6.20).

**Weakness.** Sensor omissions, and misses and false alarms on water-edge cells.

**Physical basis.**
- SEVIRI misses fires below a certain size and intensity (Freeborn et al. 2014).
- Against MODIS, SEVIRI's omission errors and its underestimation of FRP are largest over Europe, where its pixels are largest (Roberts et al. 2015).
- The water-edge test also hides true fires (notes §7.1).

**Evidence here.** Fires ≥ 50 ha on water-edge cells are seen 46–60 % of the time, against 75–85 % elsewhere. AP @ 10 km would rise by at most +0.007 if every false alarm on these cells vanished (notes §6.20).

**Test T10.** T0 with the flag and the pixel area.

**Cost.** Hours.

**Expected effect.** At most +0.007 AP (the known upper bound); low priority.

### 5.11 Polar-orbiting active fires: an extra observation, not a covariate

**Data.** Active fires from FIRMS:
- MODIS on Terra and Aqua, 1 km, from November 2000 (Giglio et al. 2016);
- VIIRS on S-NPP, 375 m, from January 2012 (Schroeder et al. 2014).

The equator-crossing local times are about 10:30 and 22:30 for Terra, and 13:30 and 01:30 for Aqua and S-NPP.

**Weakness.** Weak fires, which the finer sensors may see where SEVIRI sees them only marginally, and localisation (375 m positions). This only works for fires burning at an overpass.

**Physical basis.**
- SEVIRI's omission is a resolution effect (Freeborn et al. 2014; Roberts et al. 2015).
- The probability that MODIS detects a fire is driven by fire size (Giglio et al. 2016).

**Test T11.**
- (i) Coverage, no model: the share of validation targets, and of the weak-signal misses, with a MODIS or VIIRS detection ≤ 2 km away in [ICNF start, start + 6 h]. Stop if fewer than a third of the weak-signal misses are covered.
- (ii) T0 with two features: whether there is a polar detection ≤ 1.5 cells away in the window, and its FRP.

**Cost.**
- Test: about 1 day (FIRMS archive request; free Earthdata login).
- Integration: 3–4 days for sub-pixel rasterisation onto the native grid, the sparse overpasses, and channel dropout for 2004–2011, which have no VIIRS.

**Expected effect.** Uncertain. It is the only candidate that adds fire information rather than context.

### 5.12 Considered and not recommended now

| Candidate | Why not now |
|---|---|
| Cloud mask (LSA SAF Quality product) | tested no-go for the scores and for the time (notes §6.20, §9.13) |
| Wind speed alone | tested no-go (notes §9.13); speed measures busy days |
| Lightning | lightning causes about 5 % of the forest fires in the Mediterranean Basin and is one of the most important precursors of the largest summer fires (Pérez-Invernón et al. 2021). Here, 42 natural-cause fires ≥ 50 ha, seen 33 % of the time (notes §8.4). No lightning data in the free archives used so far. Too few targets for the cost |
| Atmospheric stability (Haines index, CAPE) | aims at extreme-fire days, where recall is already high (≥ 1,000 ha: 0.99 on test, notes §9.20) |
| Drought indices (SPEI, soil moisture) | they drive the annual burned area (Turco et al. 2019); at the daily scale they are largely contained in DC and BUI (§5.1) |
| SEVIRI radiances and product fields (`BT_MIR`, background statistics) | only in the 2020–2025 files (notes §9.5) |
| ICNF ignition density as a static prior | puts ICNF into the input (`data_pipeline.md` §0, thesis.md §12) |
| Mesogeos as the source for training | a 1 km daily cube of 27 variables, but only from 2006-04-01 to 2022-09-29 (Kondylatos et al. 2023): no 2004–2005, 2023 or test years. Useful for the *tests* of §5.2, §5.3, §5.6 and §5.7 (land-cover fractions, DEM, NDVI, population, road distance), which can be read for 2015–2016 from Colab without separate downloads. It has no FWI and no CLC classes |

## 6. Pitfalls that apply to every covariate

1. **Frame.** Before 2017-12-01 the detections are in a frame shifted half a pixel north-west (`data_pipeline.md` §3.3), while covariates are geographic. For those periods, sample the static maps at (i + 0.5, j + 0.5), i.e. keep two versions of each map. Otherwise a misalignment of 1.6 km east–west and 2.2–2.4 km north–south remains. That is negligible for 0.25° weather but not for the DEM, land cover or roads.
2. **Flips.** `train.flip` mirrors every channel. That is right for scalar maps and wrong for vectors:
   - an east–west flip must negate the east components (wind u, aspect east);
   - a north–south flip must negate the north components (wind v, aspect north).

   Otherwise the augmentation teaches the model that wind blows the wrong way. Add a check like notes §9.4 item 3: after an east–west flip, the u channel must equal minus the mirrored original.
3. **Only information that exists before the end of the window.**
   - Land cover: CLC class 3.3.4 marks natural woody vegetation burnt within about a year of image acquisition, so an epoch imaged after a fire shows that fire. For each period, use an epoch imaged before its year.
   - Burned area (§5.5): earlier years only.
   - Vegetation composites: ending before the period.
   - Fire danger: day values up to the end of the window are fine, because they are weather, not labels.
4. **No ICNF in the input** (thesis.md §12, `data_pipeline.md` §0). ICNF burned-area maps (§5.5) would need an explicit decision. The FWI values of the SGIF records cannot be an input (notes §8.4).
5. **Location memory.** Static covariates make cells recognisable, and with a chronological split the same landscapes burn again, so a static channel can act as a place identifier. Report results by region (north, centre, south). For a final claim, add a spatial block check (for example leaving districts out) next to the leave-years-out folds.
6. **One group at a time, few channels.** Standardise with training-year statistics stored in the checkpoint configuration. Without covariates, old checkpoints must load unchanged (`config_from`). In WildfireSpreadTS the multi-day models scored lower with all features than with a subset (Gerard et al. 2023), and gains have not stacked in this project before (notes §6.15).
7. **Code touch points.**
   - `train.ALL_CHANNELS` and `DEFAULT_CHANNELS`.
   - `features()`, which takes the static maps as a fixed pair `(pt, persistent)` and needs a dictionary instead; `static_crop()`.
   - `CropSet.__getitem__`, for the flip signs.
   - `iter_maps` and `predict`, for full-grid inference.
   - `build_dataset.static()`: new keys in `static.npz`, existing keys unchanged.
   - A new `src/covariates.py` for download and regridding.
   - `requirements.txt`: `rasterio`, `xarray`, `netCDF4` or `cfgrib`, `cdsapi`.
8. **Storage.**
   - Static maps: a few MB in `static.npz`.
   - Daily maps on the native grid: about 0.3 GB per variable for 2004–2025 in float16.
   - Hourly maps: keep the 0.1° grid (about 2 GB per variable in float32) and interpolate per crop.

## 7. Gain vs. cost

| # | Covariate | Weakness it targets | Evidence here | Test (cost) | Integration | Expected effect (estimate) | Source of the idea |
|---|---|---|---|---|---|---|---|
| 1 | Time context: hour, season, period type | early and late starts; off-season burns | start hours differ by period type (notes §9.2); recall 0.51 in the first 3 h | T9 (hours) | 0.5 day | +0.00 to +0.01 AP; time error at night | Ganteaume et al. 2013; notes §9.4 item 10 |
| 2 | Population density; road and fire-station distance | weak fires; small and unrecorded fires | ignition geography vs. large-fire geography (notes §2.2) | T7 (1 day) | 0.5 day | +0.005 to +0.02 | Moreira et al. 2010; Catry et al. 2009; Rodrigues et al. 2019 |
| 3 | Land cover: fuel-type fractions and fuel continuity | weak fires; small and agricultural fires | seen share 60–87 % by cover (notes §8.4) | T2 (1 day) | 1 day | +0.005 to +0.02 | Nunes et al. 2005; Barros & Pereira 2014; Moreira et al. 2010; Amraoui et al. 2013; Fernandes et al. 2016a |
| 4 | Fire Weather Index system (CEMS, daily) | weak fires; small fires on low-danger days | +0.007 / +0.009 with ICNF-record FWI (notes §9.13) | T1 (0.5–1 day) | 1 day | +0.00 to +0.015 | Van Wagner 1987; Carvalho et al. 2008; DaCamara et al. 2014; Pinto et al. 2018 |
| 5 | DEM: parallax, slope, roughness, aspect | southward offset; weak fires; spread vs. new fire | offset larger in mountain districts (`model_review.md` §6.1) | T3 (1.5 days, incl. evaluation #7) | 0.5 day | −0.1 to −0.3 km if the parallax holds; +0.00 to +0.01 AP | Liu et al. 2024; Rothermel 1972 |
| 6 | Suppression load (simultaneous SEVIRI fires) | ranking on busy days | recall about 1.00 quiet vs. 0.77–0.89 busy (notes §6.20) | T8 (hours) | 0.5 day | ±0.01, sign unclear | Rodrigues et al. 2019; Pacheco et al. 2012 |
| 7 | Hourly wind vector and VPD (ERA5-Land) | new fire next to an active one | speed no-go (notes §9.13); direction untested | T4 (1.5 days) | 2–3 days | +0.00 to +0.01 overall; subgroup only | Rothermel 1972; Koo et al. 2010; Coffield et al. 2019 |
| 8 | Polar-orbiting active fires (MODIS, VIIRS) | weak fires; localisation | none | T11 (1 day) | 3–4 days | uncertain; limited by overpass coverage | Freeborn et al. 2014; Roberts et al. 2015; Schroeder et al. 2014 |
| 9 | Fuel age (MCD64A1) | weak fires | none | T5 (1–1.5 days) | 0.5 day | +0.00 to +0.01 | Fernandes et al. 2012, 2016a, 2016b; Parks et al. 2015 |
| 10 | Vegetation state (NDVI anomaly) | weak fires; off-season burns | none; overlaps DC and BUI | T6 (1.5 days, after T1) | 1 day | +0.00 to +0.005 beyond #4 | Dennison & Moritz 2009; Chuvieco et al. 2009 |
| 11 | Pixel area and water-edge flag | sensor omissions | at most +0.007 AP (notes §6.20) | T10 (hours) | 0.5 day | ≤ +0.007 | Roberts et al. 2015 |

Every input ablation adds 3 seeds of `cnn3d_st_all`: about 2 h on Colab in total, about 7 h on the M1 (notes §9.15). The shared test script (§4) costs half a day, once.

**Order of work.**
1. **Stage 1, no download** (about 1 day): the shared script, then T9 (time), T8 (load) and T10 (sensor).
2. **Stage 2, static maps and fire danger** (about 4 days, of which about 1.5 days of downloads): the static set (DEM, CLC 2012, GHS-POP, OpenStreetMap) and the CEMS FWI for 2015–2016. Then T7, T2, T3 (with the parallax regression of evaluation #7) and T1. Shortcut: Mesogeos, read from Colab, gives the 2015–2016 values needed for T2, T3, T6 and T7 without separate downloads. It has neither FWI nor CLC classes.
3. **Stage 3, only if stage 2 leaves a reason:** T4 (wind geometry) if the already-burning misses remain the target; T11 (polar fires) for the weak fires; T5 and T6 last.
4. **Stage 4: input ablations.** One per GO group. For objective (iv), run at least `+ static environment` (DEM, land cover, human factors) and `+ fire danger`, 3 seeds each, and use leave-years-out folds before any claim.

**What not to expect.**
- No covariate moves the localisation, except the DEM through the labels.
- None separates pairs less than 1.5 h apart.
- None decides whether ICNF records a re-flare.

The re-flare and size problems also need the label changes of evaluation §6 (#2–#4). Covariates can feed those outputs; they cannot replace them.

## 8. Caveats

- Every effect in §5 and §7 is an estimate. Each rests on one comparable test in this project (notes §9.13) and on literature about forward tasks. Nothing was measured for this document.
- Most physical sources were read as abstracts (§9). Their numbers are quoted as the abstracts state them.
- Several sources are not from Portugal (Alaska, western US, California, Catalonia, US benchmarks). They support the mechanism, not the size of the effect here.
- The ICNF positions are uncertain by up to 1.1–1.5 km (evaluation §3.1), and covariates at 30–100 m are aggregated to cells of 3–5 km. Only cell-scale effects can be tested.
- The re-scoring tests use validation 2015–2016 only (403 targets). Subgroup tests, such as the 94 already-burning targets, have little power.
- Re-scoring cannot show what a retrained network would learn from a covariate's interaction with the space–time pattern. A NO-GO is therefore strong evidence against a point-wise covariate and weaker evidence against a spatial one.

## 9. Sources

Physical basis and fire regime:
- Amraoui, M. et al. (2013). Fire activity over Mediterranean Europe based on information from Meteosat-8. *For. Ecol. Manage.* 294, 62–75, doi:10.1016/j.foreco.2012.08.032 — about half of the SEVIRI fire pixels (July–August 2007–2009) in cropland; 90 % of the events lasting more than 10 h in forest and shrub *[abstract]*
- Barros, A. M. G., Pereira, J. M. C. (2014). Wildfire selectivity for land cover type: does size matter? *PLoS ONE* 9(1), e84760, doi:10.1371/journal.pone.0084760 — shrubland and pine more fire-prone than annual crops and evergreen oak; selectivity decreases with fire size *[abstract]*
- Carvalho, A. et al. (2008). Fire activity in Portugal and its relationship to weather and the Canadian Fire Weather Index System. *Int. J. Wildland Fire* 17(3), 328–338, doi:10.1071/WF07014 — 60.9–80.4 % of the variance of monthly burned area per district *[abstract]*
- Catry, F. X. et al. (2009). Modeling and mapping wildfire ignition risk in Portugal. *Int. J. Wildland Fire* 18(8), 921–931, doi:10.1071/WF07123 — population density, human accessibility, land cover and elevation determine where ignitions occur *[abstract]*
- Chuvieco, E. et al. (2009). Prediction of fire occurrence from live fuel moisture content measurements in a Mediterranean ecosystem. *Int. J. Wildland Fire* 18(4), 430–441, doi:10.1071/WF08020 *[abstract]*
- Coffield, S. R. et al. (2019). Machine learning to predict final fire size at the time of ignition. *Int. J. Wildland Fire* 28(11), 861–873, doi:10.1071/WF19023 — vapour-pressure deficit and spruce cover; three size classes, 50.4 ± 5.2 % accuracy (Alaska) *[abstract]*
- DaCamara, C. C. et al. (2014). Calibration of the Fire Weather Index over Mediterranean Europe based on fire activity retrieved from MSG satellite imagery. *Int. J. Wildland Fire* 23(7), 945–958, doi:10.1071/WF13157 — FWI as covariate significantly improves models of SEVIRI fire duration; no fire activity in the low-danger class *[abstract]*
- Dennison, P. E., Moritz, M. A. (2009). Critical live fuel moisture in chaparral ecosystems: a threshold for fire activity and its relationship to antecedent precipitation. *Int. J. Wildland Fire* 18(8), 1021–1027, doi:10.1071/WF08055 — threshold near 79 % *[abstract]*
- Fernandes, P. M. et al. (2012). Fuel age, weather and burn probability in Portugal. *Int. J. Wildland Fire* 21(4), 380–384, doi:10.1071/WF10063 — near-linear rise of the burn hazard with fuel age; fire return interval 23–52 years by region *[abstract]*
- Fernandes, P. M., Monteiro-Henriques, T., Guiomar, N., Loureiro, C., Barros, A. M. G. (2016a). Bottom-up variables govern large-fire size in Portugal. *Ecosystems* 19(8), 1362–1375, doi:10.1007/s10021-016-0010-2 — 609 fires of 100–23,219 ha; fuel-related vs. weather importance 85 : 15 %; size indifferent to land-cover composition, larger with fuel connectivity and low pyrodiversity *[abstract]*
- Fernandes, P. M., Pacheco, A. P., Almeida, R., Claro, J. (2016b). The role of fire-suppression force in limiting the spread of extremely large forest fires in Portugal. *Eur. J. For. Res.* 135(2), 253–262, doi:10.1007/s10342-015-0933-8 — fuels younger than 9 years among the factors limiting spread *[abstract]*
- Ganteaume, A. et al. (2013). A review of the main driving factors of forest fire ignition over Europe. *Environ. Manage.* 51(3), 651–662, doi:10.1007/s00267-012-9961-z — mostly human-caused fires; road and urban distances; human-caused fires peak in the afternoon *[abstract]*
- Koo, E., Pagni, P. J., Weise, D. R., Woycheese, J. P. (2010). Firebrands and spotting ignition in large-scale fires. *Int. J. Wildland Fire* 19(7), 818–843, doi:10.1071/WF07119 *[abstract]*
- Moreira, F., Catry, F. X., Rego, F., Bação, F. (2010). Size-dependent pattern of wildfire ignitions in Portugal: when do ignitions turn into big fires? *Landscape Ecol.* 25(9), 1405–1417, doi:10.1007/s10980-010-9491-0 — 71,618 ignitions 2001–2003; population density (inverse), shrub and forest, distance to roads *[abstract]*
- Nunes, M. C. S. et al. (2005). Land cover type and fire in Portugal: do fires burn land cover selectively? *Landscape Ecol.* 20(6), 661–673, doi:10.1007/s10980-005-0070-8 — small fires prefer shrubland and avoid agriculture *[abstract]*
- Pacheco, A. P., Claro, J., Oliveira, T. (2012). Rekindle dynamics: validating the pressure on wildland fire suppression resources and implications for fire management in Portugal. *WIT Trans. Ecol. Environ.*, doi:10.2495/FIVA120191 — the share of rekindles rises on days with more occurrences *[abstract]*
- Parks, S. A. et al. (2015). Wildland fire as a self-regulating mechanism: the role of previous burns and weather in limiting fire progression. *Ecol. Appl.* 25(6), 1478–1492, doi:10.1890/14-1430.1 — 6–18 years (western US) *[abstract]*
- Pérez-Invernón, F. J. et al. (2021). Lightning-ignited wildfires and long continuing current lightning in the Mediterranean Basin: preferential meteorological conditions. *Atmos. Chem. Phys.* 21, 17529–17557, doi:10.5194/acp-21-17529-2021 — about 5 % of the forest fires *[abstract]*
- Pinto, M. M. et al. (2018). Fire danger rating over Mediterranean Europe based on fire radiative power derived from Meteosat. *Nat. Hazards Earth Syst. Sci.* 18, 515–529, doi:10.5194/nhess-18-515-2018 — 72 % of the events above 10,000 GJ per day in the "extreme" class *[abstract]*
- Rodrigues, M., Alcasena, F., Vega-García, C. (2019). Modeling initial attack success of wildfire suppression in Catalonia, Spain. *Sci. Total Environ.* 666, 915–927, doi:10.1016/j.scitotenv.2019.02.323 — early detection, ground access and aerial support set the spatial pattern; weather and simultaneity matter within the season; escape likely above the 85th percentile of temperature and wind, during more than 10 simultaneous fires and 12.5 km from the nearest station *[abstract]*
- Rothermel, R. C. (1972). A mathematical model for predicting fire spread in wildland fuels. USDA Forest Service Research Paper INT-115. https://www.fs.usda.gov/rm/pubs_int/int_rp115.pdf — wind and slope in the spread model *[abstract]*
- Turco, M. et al. (2019). Climate drivers of the 2017 devastating fires in Portugal. *Sci. Rep.* 9, 13886, doi:10.1038/s41598-019-50281-2 *[abstract]*
- Van Wagner, C. E. (1987). Development and structure of the Canadian Forest Fire Weather Index System. Canadian Forestry Service, Forestry Technical Report 35 *[abstract]*
- Canadian Forest Service, CWFIS, Fire Weather Index System background: the Drought Code rates the moisture of deep, compact organic layers and indicates the amount of smouldering in deep duff and large logs. https://cwfis.cfs.nrcan.gc.ca/background/summary/fwi *[abstract]*
- Yebra, M. et al. (2013). A global review of remote sensing of live fuel moisture content for fire danger assessment: moving towards operational products. *Remote Sens. Environ.* 136, 455–468, doi:10.1016/j.rse.2013.05.029 (title and metadata only)

Sensors and satellite products:
- Freeborn, P. H. et al. (2014). Evaluating the SEVIRI fire thermal anomaly detection algorithm across the Central African Republic using the MODIS active fire product. *Remote Sens.* 6, 1890–1917, doi:10.3390/rs6031890 — omission from the inability to detect fires below a certain size and intensity *[abstract]*
- Giglio, L., Schroeder, W., Justice, C. O. (2016). The collection 6 MODIS active fire detection algorithm and fire products. *Remote Sens. Environ.* 178, 31–41, doi:10.1016/j.rse.2016.02.054 *[abstract]*
- Giglio, L. et al. (2018). The Collection 6 MODIS burned area mapping algorithm and product. *Remote Sens. Environ.* 217, 72–85, doi:10.1016/j.rse.2018.08.005; MCD64A1 from 2000-11-01 (https://developers.google.com/earth-engine/datasets/catalog/MODIS_061_MCD64A1) *[abstract]*
- Huete, A. et al. (2002). Overview of the radiometric and biophysical performance of the MODIS vegetation indices. *Remote Sens. Environ.* 83, 195–213, doi:10.1016/S0034-4257(02)00096-2 (metadata only)
- Liu, T. et al. (2024). Systematically tracking the hourly progression of large wildfires using GOES satellite observations (GOFER). *Earth Syst. Sci. Data* 16, 1395–1424, doi:10.5194/essd-16-1395-2024 — includes a correction for the parallax of elevated terrain *[abstract]*
- Roberts, G. et al. (2015). LSA SAF Meteosat FRP products, Part 2. *Atmos. Chem. Phys.* 15, 13241–13267, doi:10.5194/acp-15-13241-2015 — omission and FRP underestimation against MODIS highest over Europe, from SEVIRI's larger pixel area there *[abstract]*
- Schroeder, W. et al. (2014). The new VIIRS 375 m active fire detection data product. *Remote Sens. Environ.* 143, 85–96, doi:10.1016/j.rse.2013.12.008 *[abstract]*
- NASA ARSET and Earthdata material on FIRMS: MODIS records from November 2000, VIIRS from January 2012; equator-crossing times. https://www.earthdata.nasa.gov/s3fs-public/2026-01/arset-2026-advfirms-part1-qa.pdf, https://www.earthdata.nasa.gov/data/instruments/viirs/near-real-time-data/viirs-i-band-375-m-active-fire-data *[abstract]*

Datasets:
- Copernicus EWDS: Fire danger indices historical data from the Copernicus Emergency Management Service, doi:10.24381/cds.0e89c522 — 0.25°, daily, 1940–present, component definitions. https://ewds.climate.copernicus.eu/datasets/cems-fire-historical-v1 (dataset page read)
- Vitolo, C. et al. (2020). ERA5-based global meteorological wildfire danger maps. *Sci. Data* 7, 216, doi:10.1038/s41597-020-0554-z *[abstract]*
- Copernicus CDS: ERA5-Land hourly data from 1950 to present — 0.1°, native 9 km, hourly. https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land (dataset page read)
- Muñoz-Sabater, J. et al. (2021). ERA5-Land: a state-of-the-art global reanalysis dataset for land applications. *Earth Syst. Sci. Data* 13, 4349–4383, doi:10.5194/essd-13-4349-2021 (metadata only)
- Copernicus Land Monitoring Service: CORINE Land Cover — 44 classes, 100 m raster, 25 ha minimum mapping unit, six-yearly updates, latest 2018. https://land.copernicus.eu/en/products/corine-land-cover (product page read). Reference years 1990, 2000, 2006, 2012 and 2018 (Copernicus Land Monitoring Service), and class 3.3.4 "burnt areas" (natural woody vegetation burnt within about a year of image acquisition; https://land.copernicus.eu/content/corine-land-cover-nomenclature-guidelines/html/index-clc-334.html) *[abstract]*
- DGT: Carta de Uso e Ocupação do Solo, technical specifications of COS 1995–2018 and COS2023 — 1 ha minimum mapping unit. https://www.dgterritorio.gov.pt/sites/default/files/documentos-publicos/ET-COS-1995-2007-2010-2015-2018-v1.pdf *[abstract]*
- Aragoneses, E. et al. (2023). Classification and mapping of European fuels using a hierarchical, multipurpose fuel classification system. *Earth Syst. Sci. Data* 15, 1287–1315, doi:10.5194/essd-15-1287-2023 — 1 km, 20 fuel categories *[abstract]*
- Copernicus DEM GLO-30 — Registry of Open Data on AWS. https://registry.opendata.aws/copernicus-dem/ *[abstract]*
- Pesaresi, M. et al. (2024). Advances on the Global Human Settlement Layer by joint assessment of Earth Observation and population survey data. *Int. J. Digit. Earth* 17(1), doi:10.1080/17538947.2024.2390454; GHS-POP R2023A, 1975–2030 in 5-year epochs, 100 m (https://data.jrc.ec.europa.eu/dataset/2ff68a52-5b5b-4a22-8f40-c41da8332cfe) *[abstract]*
- Kondylatos, S., Prapas, I., Camps-Valls, G., Papoutsis, I. (2023). Mesogeos: a multi-purpose dataset for data-driven wildfire modeling in the Mediterranean. *NeurIPS* 36 (Datasets and Benchmarks), arXiv:2306.05144 — Table 3 (variables) and the repository README (temporal extent, access) read. https://github.com/Orion-AI-Lab/mesogeos

Deep-learning fire models with covariates:
- Huot, F. et al. (2022). Next Day Wildfire Spread: a machine learning dataset to predict wildfire spreading from remote-sensing data. *IEEE TGRS* 60, doi:10.1109/TGRS.2022.3192974; arXiv:2112.02447v2 — Tables II, IV, V read
- Gerard, S., Zhao, Y., Sullivan, J. (2023). WildfireSpreadTS: a dataset of multi-modal time series for wildfire spread prediction. *NeurIPS* 36 (Datasets and Benchmarks) — §5.4–5.5, Tables 3–5 read. https://papers.neurips.cc/paper_files/paper/2023/file/ebd545176bdaa9cd5d45954947bd74b7-Paper-Datasets_and_Benchmarks.pdf
