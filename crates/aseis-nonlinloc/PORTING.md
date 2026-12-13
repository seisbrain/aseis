# Porting notes: NonLinLoc

Port of the core of NonLinLoc 7.1.07 (A. Lomax and contributors, GPL-3; vendored in `vendor/nonlinloc`): Vel2Grid for 1D layered models, Grid2Time, NLLoc with the oct-tree and grid searches, and the NonLinLoc file formats. All numbers are computed in `f64`. The Python layer is `aseis.nonlinloc` (bindings in `crates/aseis-py/src/nonlinloc.rs`).

## Scope

Ported:

- `TRANS`: `NONE`, `SIMPLE`, `SDC`, `AZIMUTHAL_EQUIDIST` (`src/projection.rs`), also parsed from the `TRANSFORM` lines of grid headers and hyp files.
- Vel2Grid: `LAYER` models with gradients; `VGTYPE P/S`; `VGGRID` with `VELOCITY`, `VELOCITY_METERS`, `SLOWNESS`, `VEL2`, `SLOW2`, `SLOW2_METERS` and `SLOW_LEN` (`src/velocity.rs`).
- Grid2Time: `GTMODE GRID3D/GRID2D ANGLES_YES/ANGLES_NO` with an independent fast-marching solver (below) and take-off angles (`CalcAnglesGradient`). Stations run in parallel under a working-memory budget (`src/fmm.rs`, `src/grid2time.rs`, `src/angles.rs`).
- NLLoc (`src/locate/`):
  - `NLLOC_OBS` observations, `LOCPHASEID`, `LOCQUAL2ERR`, `LOCGAU`, `LOCGAU2`, `LOCANGLES`, `LOCDELAY` and `LOCEXCLUDE`.
  - `LOCMETH`: `EDT`, `EDT_OT_WT`, `EDT_OT_WT_ML` and `GAU_ANALYTIC`, with the arrival-count limits, station-distance limits and the three duplicate-arrival modes.
  - `LOCSEARCH`: `OCT` and `GRID`.
  - 2D/3D travel-time and angle interpolation from borrowed `f32` or `f64` grids.
  - Outputs: maximum-likelihood hypocentre and origin time; expectation, covariance, 68% ellipsoid and ellipse, the QuakeML confidence ellipsoid; the scatter sample and (opt-in) the pdf (oct-tree leaves or the grid-search likelihood grid); RMS, gaps, station counts and distances; the Vp/Vs estimate; per-arrival predicted times, residuals, weights, distances, azimuths and take-off angles. Events run in parallel.
- Formats: grid `.hdr`/`.buf` (all grid types, `FLOAT` and `DOUBLE`, angle grids), `.scat`, `NLLOC_OBS`, control files (parse and write back), and the `NLL_FORMAT_VER_2` hyp format (write; parse single and multi-event files) (`src/io.rs`, `src/obs.rs`, `src/control.rs`, `src/hyp.rs`).

Not ported:

- Programs: GMT plotting (Grid2GMT), Vel2Grid3D, PhsAssoc, Loc2ssst/SSST and double difference (NLDiffLoc, Loc2ddct), format converters, Time2EQ, Time2Angles, LocSum, GridCascadingDecimate and the other grid utilities.
- Control statements: `LOCSEARCH MET`; `LOCMETH` methods other than the four above (`L1_NORM`, `OT_STACK`, `GAU_TEST`, ...); `LOCSEARCH OCT` with `useStationsDensity` ≠ 0 (rejected); the `LOCMETH` `VpVsRatio` S-from-P grids and `mean_cell_velocity` options; `LOCSTAWT`, `LOCELEVCORR`, `LOCTOPO_SURFACE`, `LOCALIAS`, `LOCINCLUDE`, `LOCMAG`, `LOCCMP`, `LOCPHSTAT`, `LOCTIME`, `LOCFILES` options and `MaxNum3DGridMemory`. Unknown statements are kept as text by the control-file parser.
- Search and grid options: priors, `LOCGRID MISFIT`, the `SAVE` switches (statistics are always computed).
- Projections: `LAMBERT`, `TRANS_MERC`, `GLOBAL` (`MapProjection::parse` returns an error).
- Other inputs and outputs: velocity formats other than `LAYER`, multi-source and plane-wave Grid2Time sources, observation formats other than `NLLOC_OBS`, magnitudes (written as `Mamp -9.90 0 Mdur -9.90 0`).

## Eikonal solver

The travel-time solver (`src/fmm.rs`) is an independent fast-marching implementation, validated against NonLinLoc's C Grid2Time and analytic solutions. It is built from the published literature:

- fast marching ordering: Sethian (1996), PNAS 93, 1591-1595; Sethian (1999), *Level Set Methods and Fast Marching Methods*;
- multiplicative factorization of the point-source singularity: Fomel, Luo & Zhao (2009), J. Comput. Phys. 228, 6440-6455; Treister & Haber (2016), J. Comput. Phys. 324, 210-225 (doi:10.1016/j.jcp.2016.08.012). Updates are factored where every upwind node's `tau` is within a factor 2.5 of the cell slowness (a front centred on the source) and unfactored second-order Godunov updates elsewhere (fronts refracted through much faster or slower cells, e.g. head waves);
- second-order upwind differences where two upwind nodes are known: Sethian (1999); Rickett & Fomel (1999), SEP-100;
- exact source-cell initialization and one level of local refinement around the source (×4, radius 4 cells, 2 halo cells): Rawlinson & Sambridge (2004), Geophys. J. Int. 156, 631-647. The refined times stay correctable by edge paths from outside the refined grid, so a path around a slow body that leaves the box is found (`fmm::tests::paths_leaving_the_refined_box`);
- cell slowness as in NonLinLoc's `SLOW_LEN` grids, with through-cell updates and an edge-path bound (a node is never later than its neighbour plus the fastest cell along the edge), which carries head waves along interfaces.

Times are stored in single precision, as in NonLinLoc's time grids; angles are computed from them and packed (0.1°) as the original does.

Accuracy against exact solutions on 0.5 km grids, for both solvers on the same models (`tests/accuracy.rs`, which runs the C Grid2Time from `ASEIS_BIN_DIR`; signed error = computed − exact, s):

| Case | C Grid2Time (min / max) | fast marching (min / max) | Fast marching vs C |
| --- | --- | --- | --- |
| Homogeneous 3D: interior, node, corner and near-edge sources; 2D | 0 / 0 | 0 / 0 | not worse |
| Constant gradient 3D | −0.0002 / +0.0591 | −0.0151 / +0.0171 | not worse |
| Constant gradient 3D, source at a surface corner | −0.0083 / +0.0582 | −0.0141 / +0.0266 | not worse |
| Constant gradient 2D | −0.0032 / +0.0408 | −0.0222 / +0.0327 | not worse |
| Two layers, source 0.25 km above the interface (inside the refined box) | 0 / +0.0428 | −0.0190 / +0.0167 | not worse |
| Two layers, source 1.00 km above | −0.0043 / +0.0349 | −0.0227 / +0.0262 | not worse |
| Two layers, source 2.00 km above (interface at the box face) | −0.0079 / +0.0300 | −0.0186 / +0.0269 | not worse |
| Two layers, source 2.25 km above (in the halo) | −0.0085 / +0.0279 | −0.0187 / +0.0253 | not worse |
| Two layers, source 2.75 km above | −0.0040 / +0.0258 | −0.0188 / +0.0224 | not worse |
| Two layers, source 3.75 km above | −0.0014 / +0.0234 | −0.0173 / +0.0024 | not worse |
| Two layers, source 4.75 km above | −0.0001 / +0.0206 | −0.0138 / +0.0026 | not worse |
| Two layers, source 5.75 km above | 0 / +0.0160 | −0.0114 / +0.0033 | not worse |
| Two layers, source 8.00 km above | 0 / +0.0076 | −0.0101 / +0.0013 | worse by 0.0025 |
| Two layers, interface on each face of the refined box (±x, ±y, ±z) | −0.0062 / +0.0282 | −0.0199 / +0.0057 | not worse (all six) |
| Two layers 2D | −0.0046 / +0.0203 | −0.0152 / +0.0050 | not worse |
| High contrast 1:5 | 0 / +0.0468 | −0.0481 / +0.0109 | worse by 0.0013 |
| Low-velocity layer | −0.0092 / +0.0191 | −0.0202 / +0.0196 | worse by 0.0011 |
| Source in the fast layer near a corner | 0 / +0.0221 | 0 / 0 | not worse |
| Source in the slow layer near a corner | −0.0088 / +0.0333 | −0.0197 / +0.0054 | not worse |

"Worse" compares the largest |error|. Both solvers converge at first order where wavefronts cross (direct and head wave): on the two-layer head-wave case fast marching is early by 0.036, 0.017 and 0.008 s at 1, 0.5 and 0.25 km spacing, Grid2Time late by 0.034, 0.023 and 0.011 s (`head_wave_convergence`). Second-order updates halve the error (two layers 0.017 vs 0.039 s first order; low-velocity layer 0.020 vs 0.046 s; `second_order_matters`). Take-off angles against analytic rays (degrees, median / p99 / max): homogeneous 0.04 / 0.27 / 0.71 for both; constant gradient 1.69 / 3.85 / 7.27 for Grid2Time and 0.07 / 2.35 / 2.56 for fast marching (`take_off_angles`).

Cost (241×241×81 nodes, one station with angles, one thread, same machine, interleaved runs): Grid2Time 0.63 s and 59 MB peak; fast marching 2.9-3.2 s (about 4.6-5 times as long; measured at a load of 8) and 98 MB peak (1.65 times; of which 38 MB is the shared f64 model grid). Working memory is about 28 bytes per node per station plus 5 MB for the refined grid (`grid2time::station_bytes`); `TimeGridOptions::max_memory` bounds the stations solved at once, and `grid2time_each` hands each grid to a sink (e.g. a file writer) as it finishes.

## Deliberate differences

Each item gives the original location, the reason, and the test that shows it. `legacy_nonlinloc=True` (Rust `LocateConfig::legacy_nonlinloc`) reproduces the items marked *legacy*.

### Eikonal solver

1. **Independent solver.**
    - Original: `Time_3d_NLL.c`, `Time_3d_NLL_multiSource.c` (Podvin & Lecomte, 1991).
    - Reason: the port's solver is an independent fast-marching implementation (see Eikonal solver); its times differ from the original's by the two methods' discretization errors.
    - Tests: `fmm::tests::homogeneous_is_exact_for_node_face_edge_and_interior_sources`, `fmm::tests::homogeneous_random_sources` (proptest); `tests/accuracy.rs` (both solvers against analytic solutions); `tests/grids.rs` (against the Grid2Time binary) and `tests/nlloc.rs::locations_with_own_grids` (NLLoc locations on fast-marching grids against the original's).
2. **Null angles are NaN.**
    - Original: `AnglesNULL` (azimuth 400°, dip 200°, quality 0) at grid-edge nodes, which reach hyp files and NLLoc's take-off angles.
    - Reason: "no value" is NaN in the API: unpacked angle grids, interpolated take-off angles and located arrivals report NaN (quality 0) where the original reports the null angles. Packed grids and files keep the original words; packing NaN gives the null word.
    - Tests: `angles::tests::split_round_trip`; `tests/nonlinloc/test_grid.py::test_null_angles_are_nan`, `tests/nonlinloc/test_reference.py::test_grid_files_round_trip`.
3. **Per-station errors.**
   - Original: Grid2Time main loop (a failing source is reported and skipped).
   - Reason: a station outside the model grid, or with non-finite coordinates, fails alone with a typed error; the other stations' grids are returned.
   - Test: `grid2time::tests::errors`.
4. **2D default mode.**
   - Original: `GTMODE` has no default.
   - Reason: `TimeGridOptions::default()` uses `GRID2D`, since Vel2Grid models here are 1D.
   - Test: `grid2time::tests::two_d_grids`.

### Grid files and interpolation (`GridLib.c`)

5. **Interpolation bounds.**
   - Original: `ReadAbsInterpGrid3d` / `ReadAbsInterpGrid2d`.
   - Reason: a point within one cell beyond the last node makes the original extrapolate with corners outside the grid, or read past the buffer. The port returns "no value" (NaN) there and for NaN coordinates. Offsets within 1e-9 cells outside the first or last node plane are roundoff and are clamped onto it. Inside the grid the result is identical.
   - Tests: `interp::tests::trilinear_is_exact_for_linear_fields`, `interp::tests::roundoff_on_the_boundary_planes_is_clamped`, `angles::tests::interpolation_rules`.
6. **Two-sheet GRID2D buffers.**
   - Original: `WriteGrid3dBuf` for GRID2D.
   - Reason: Grid2Time writes two x sheets while the header says `numx 1`. The readers (Rust and `aseis.nonlinloc.read_grid`) accept trailing data and use the declared size; the writers write the declared size.
   - Tests: `tests/grids.rs::grid2d_matches_original`, `tests/nonlinloc/test_reference.py::test_grid_files_round_trip`.
7. **Byte order.** The original reads and writes host floats (`ReadGrid3dBuf`); the port always uses little-endian, the order of every supported wheel platform. Test: `io::tests::float_and_double_round_trip`.
8. **Header validation.**
   - Original: `ReadGrid3dHdr` (unknown grid types and non-numeric source lines are not checked).
   - Reason: unknown grid types and non-finite source coordinates are parse errors, so a header that parses can be written back. `TRANSFORM  NONE` reads as no projection. A spacing below 5e-7, which the original's `%lf` writes as 0 (an invalid header), is written in exponent form (found by the `grid_header` fuzz target).
   - Tests: `io::tests::header_errors`, `io::tests::tiny_spacing_round_trips`, `tests/nonlinloc/test_files.py::test_fuzz_grid_header`.
9. **Control-file numbers must be finite.** The original's `sscanf` also reads `nan` and `inf`. Tests: `control::tests::errors_and_defaults`, `tests/nonlinloc/test_files.py::test_fuzz_control`.

### Take-off angles (`GridLib.c`: `CalcAnglesGradient`, `InterpCubeAngles`, `SetTakeOffAngles`)

10. **Oct-tree cells without travel times.**
    - Original: `LocOctree` / `NLLocLib.c` evaluates every cell, also where `getTravelTimes` rejects arrivals (no time in a grid), and can rank such a cell first.
    - Reason: a cell where an arrival has no travel time is not a candidate, as in the grid search: it gets zero probability, so the location has times for every arrival (no NaN predicted times with weight 1). An event with no complete cell is `not_located`, `no_travel_times`.
    - Test: `locate::tests::octree_skips_cells_without_times` (a NaN hole around the true hypocentre, EDT).
11. **Flat or non-finite gradients.** A flat neighbourhood gives a NaN quality, which the original converts to an int (undefined behaviour). The port gives quality 0, or the null angles when the direction is undefined. Test: `angles::tests::quality_rules`.
12. **2D toward/away flag interpolation.**
    - Original: `InterpCubeAngles` and `ReadTakeOffAnglesFile` on 2D angle grids.
    - Reason: the original decodes the "reversed" flag (65535) as an azimuth of 6553.5°, interpolates it with the 1° "toward" flags, and calls the result reversed above 360.0001°, so a small weight on reversed corners reads as reversed. The port interpolates a ±1 flag and uses its sign. Rays differ only in cells where the flag changes.
    - Tests: `angles::tests::interpolation_rules`; `tests/nlloc.rs::octree_edt_ot_wt_2d_matches_original` (RAz within 1°).

### Location (`NLLoc1.c`, `NLLocLib.c`, `octtree.c`)

13. **Random streams.**
    - Original: the global `rand` across all events (`GenEventScatterOcttree`, `GenEventScatterGrid`).
    - Reason: each event draws from `aseis_core::rng::Rng::for_stream(seed, stream)`; Python sets `stream` to a BLAKE2b hash of the event's resource id. Results do not depend on thread count, event order or the rest of the batch. Scatter samples, and sample statistics, differ from the original in their random realization only.
    - Tests: `locate::tests::deterministic_across_thread_counts_and_batches`; `tests/nonlinloc/test_bindings.py::test_thread_count_does_not_change_results`, `tests/nonlinloc/test_api.py::test_same_event_alone_or_in_a_catalog_gives_the_same_scatter`.
14. **Stable sorts.** `SortArrivalsTime`, `SortArrivalsIgnore`, `SortArrivalsDist` use `qsort`, which orders ties differently per platform; the port uses stable sorts. Test: `locate::tests::station_counts_and_distances`.
15. **Epoch times.**
    - Original: `HomogDateTime`, `StdDateTime`, `IsDuplicateArrival`.
    - Reason: picks are float seconds since 1970. The original handles a pick set that crosses one day boundary or the 1 January boundary only; the port measures times from the earliest pick day and normalizes output dates. The `same_time` duplicate rule (same minute, times within the mean error) is evaluated on epoch seconds.
    - Tests: `time::tests::day_time_normalizes`, `locate::tests::duplicates_and_relative_picks`.
16. **Typed failures instead of undefined results.**
    - Original: `NLLoc` main loop, `LocOctree`, `LocGridSearch`.
    - Reason: every event gets a status (`located`, `rejected`, `not_located`, `invalid`) and a reason. Grids without a valid time anywhere give `no_travel_times`; a singular data covariance gives `singular_covariance`; picks whose origin time cannot be formed (only relative picks that cannot be paired, or |OT| ≥ 1e12 s) give `origin_time`, where the original prints an undefined time; an invalid pick (NaN time, error or weight) fails only its event with `invalid_pick` and the offending pick index.
    - Tests: `locate::tests::not_located_and_invalid_events`, `tests/nonlinloc/test_bindings.py::test_invalid_pick_fails_only_its_event`.
17. **Origin-time scan loop bound.**
    - Original: `CalcSolutionQuality_GAU` / EDT origin-time search (steps of rms/100 out to 3 rms).
    - Reason: when the step is below the resolution of the time, the original loops forever; the port stops after 300 steps each way, the count the range implies.
    - Test: `locate::eval::tests::origin_time_scan_ends_below_time_resolution`.
18. **Undefined oct-tree values.** A NaN likelihood would corrupt the result tree (`addResult`, `getHighestLeafValue`); the port stores it as −∞. Test: `locate::octree::tests::tree_operations`.
19. **Oct-tree search with no subdivision.** If no cell is subdivided, the original reports an uninitialized hypocentre (`LocOctree`); the port returns the best initial cell. Test: `locate::tests::boundary_rejection_and_minimal_search`.
20. **Oct-tree statistics without scatter.** With `num_scatter = 0` the original has no samples to compute expectation and covariance from; the port integrates over the leaves (each a uniform cell). Test: `locate::tests::octree_statistics_without_scatter`.
21. **Grid-search maximum likelihood** (*legacy*).
    - Original: `LocGridSearch` keeps the node of minimum misfit.
    - Reason: for `EDT_OT_WT` and `GAU_ANALYTIC` with `LOCGAU2`, the likelihood also depends on the per-node origin-time variance, so the minimum-misfit node is not the most likely one; the port keeps the maximum-likelihood node.
    - Test: `locate::tests::grid_search_selects_maximum_likelihood`.
22. **Grid-search pdf normalization and scatter values.** The port subtracts the maximum log-likelihood before exponentiating (`CalcConfidenceIntrvl`, `GenEventScatterGrid`, `CalcExpectation`, `CalcCovariance`) to avoid underflow for many or precise picks, keeps grid values in f64 and computes node coordinates as `origin + i·d`. Scatter samples carry the ln pdf of their cell for both searches (the original's grid search stores the pdf, its oct-tree the log value); `.scat` files are read and written as given. Tests: `tests/nlloc.rs::grid_gau_analytic_3d_matches_original` (expectation within 1e-3 σ, variances within 2e-3); `tests/nonlinloc/test_api.py::test_scatter_values`.
23. **Station counts and distances** (*legacy*).
    - Original: `CalcArrivalCounts`, `CalcArrivalDistances`.
    - Reason: the original counts label changes between consecutive arrivals in distance order, so a station is counted twice when another station's arrival sorts between its two phases, and it scans only the first `NumArrivalsLocation` entries, missing used stations. The port counts distinct labels over all used arrivals; the median keeps the original's station-ordinal rule.
    - Tests: `locate::tests::station_counts_and_distances`; `tests/nlloc.rs` (counts and distances against the original's hyp files).
24. **Azimuthal gap with fewer than two azimuths.** The original reads before the start of the azimuth array (`CalcAzimuthGap`); the port returns 360° for both gaps. Test: `locate::tests::azimuth_gaps`.
25. **Ellipsoid axis signs.** Eigenvector signs are arbitrary in the original's SVD (`CalcErrorEllipsoid`); the port orients each axis with dip ≥ 0, so azimuths can differ by 180° from the original. Tests: `locate::stats::tests::ellipsoid_of_oracle_covariance`; `tests/nlloc.rs` (`canonical_axes`).
26. **QuakeML confidence ellipsoid rotation** (*legacy*).
    - Original: `nllEllipsiod2QMLConfidenceEllipsoid`.
    - Reason: the plunge rotation is built with equal-sign sine terms, which is not a rotation and is singular at a 45° plunge. The port uses the orthogonal rotation.
    - Test: `locate::stats::tests::qml_rotation_round_trip`.
27. **Vp/Vs estimate** (*legacy*).
    - Original: `CalculateVpVsEstimate` (NLLocLib.c; Lahr, 1989).
    - Reason: the original leaves the first P-S pair out of the sums and weights `ts − B·tp` by `1/(es² + B·ep²)` instead of `1/(es² + B²·ep²)`. The port uses all pairs and the variance of `ts − B·tp`.
    - Tests: `locate::tests::vp_vs_ratio`; `tests/nlloc.rs::grid_gau_analytic_3d_matches_original` (legacy reproduces the original's 1.05609, the fix gives 1.5053 on the same event); `tests/nonlinloc/test_api.py::test_legacy_flag_changes_only_the_documented_values`.
28. **Station delays and exclusions.** `LOCDELAY` uses the first matching delay (station label and phase or mapped phase); `LOCEXCLUDE` matches station prefixes as `isExcluded` does, without `LOCINCLUDE`. Test: `locate::tests::station_delays_and_exclusions`.
29. **No fixed limits.** Array limits (`MAX_NUM_ARRIVALS`, grid memory, oct-tree nodes) are replaced by documented allocation limits checked before allocating: `MAX_GRID_NODES` 2^27, `MAX_SEARCH_NODES` 2^24 (grid search), `MAX_OCTREE_NODES` 2^22, `MAX_SCATTER` 10^6, `MAX_ARRIVALS` 2000 per event, `MAX_EVENTS` 2^20. Tests: `locate::tests::parameter_errors`, `velocity::tests::grid_values`, `grid2time::tests::errors`, `io::tests::header_errors`, `tests/nonlinloc/test_bindings.py::test_validation`.
30. **Longitude wrapping in closed form.** `azeqdist` (`map_project.c`) adds or subtracts 360° in a loop, which never ends for huge longitudes (found by the `control` fuzz target); the port wraps by whole turns in one step. Test: `projection::tests::wrap_and_poles`.

### Python layer (`aseis.nonlinloc`)

- Station labels are `NET_STA_LOC` (`--` for an empty location), as in `aseis.reference.nonlinloc`.
- The rectangular frame of a rotated projection is converted to geographic values in catalogs: arrival azimuths (as NLLoc does), the horizontal-ellipse and ellipsoid azimuths and the east/north errors (the array API and hyp files keep the rectangular frame, as the original). Test: `tests/nonlinloc/test_api.py::test_rotation_does_not_change_geographic_results`.
- QuakeML units: confidence ellipsoid and horizontal uncertainties in m, distances in degrees. obspy's hyp reader, used by `aseis.reference.nonlinloc`, leaves the ellipsoid in km.
- Hyp `RQual` is parsed as an integer (0-10); other values are a parse error.
- `locate` (in `src/aseis/nonlinloc/_catalog.py`, the only module that handles ObsPy events) checks every parameter before touching the catalog (a location call without events validates the Rust parameters). Without `inplace` it returns a new Catalog of shallow event copies that share picks and other children with the input and differ only in their origin lists. Per-pick a priori weights (`use_prior_weights`, `weight`, `instrument`) are only in `locate_arrays`. Tests: `tests/nonlinloc/test_api.py::test_copy_or_inplace`, `::test_parameters_are_checked_before_the_catalog`.

- `locate`'s search volume, projection and default depth come from all the given stations and the parameters, never from the events' picks, epicentres or depths; default travel-time grids (top, reach) likewise. An event gets the same origin alone as in any batch. Tests: `tests/nonlinloc/test_api.py::test_catalog_events_alone_or_together`, `::test_default_grids_ignore_which_stations_are_picked`.
- A pick's own phase code (`Pn`, `Pg`...) selects grids, phase ids, delays and exclusions when a grid or phase id knows it, else its P/S phase. Picks not used are reported in one `PickSkippedWarning`. Test: `tests/nonlinloc/test_api.py::test_phase_codes_select_grids`.
- Renamed keywords raise a `TypeError` naming the new keyword. The file parsers take a path or `text=` (exactly one); a missing path raises `FileNotFoundError`. Tests: `tests/nonlinloc/test_api.py::test_invalid_arguments`, `tests/nonlinloc/test_files.py::test_paths_and_text_are_explicit`.
- Grid files are written to a temporary file and renamed, so a memory-mapped grid can be written back to its own files. Memory-mapped grids hold no file descriptor (the map outlives the closed file) and are read-only. `travel_time_grids(directory=...)` writes each station's grid as it finishes and returns them memory-mapped; rewriting a directory without angles removes the old angle grids. Tests: `tests/nonlinloc/test_grid.py::test_writing_a_mapped_grid`, `::test_failed_write_leaves_no_temporary_file`, `::test_many_mapped_grids_hold_no_file_descriptors`, `tests/nonlinloc/test_api.py::test_travel_time_grids_to_a_directory`, `io::tests::time_grid_round_trip`.

## Differential tests

`tests/grids.rs`, `tests/accuracy.rs`, `tests/nlloc.rs` (Rust) and `tests/nonlinloc/test_reference.py` (Python) run the original binaries from `ASEIS_BIN_DIR` (Vel2Grid, Grid2Time, NLLoc). They skip with a reason when the binaries are missing, and fail instead with `ASEIS_REQUIRE_REFERENCE` set to anything but empty or `0`. "FMM" is the port's fast-marching solver; "original grids" means the port runs on Grid2Time's own grid files.

| Quantity | Solver | Tolerance | Measured | Reason |
| --- | --- | --- | --- | --- |
| Model grid | - | exact after f32 cast | exact | same arithmetic |
| Travel times, 2D and 3D | FMM | max \|dt\|/(1+t) ≤ 0.015, mean ≤ 5e-3 | 2D max 4.2e-3–6.2e-3; 3D max 7.0e-3–1.12e-2 (0.09 s), mean ≤ 3.8e-3 | the two methods' discretization errors (table above) |
| Travel times, low-velocity zone with boreholes | FMM | max ≤ 0.04, mean ≤ 0.012 | max 3.1e-2 (0.117 s), mean ≤ 9.6e-3 | head waves on both faces of the zone, errors of opposite sign |
| Take-off angles | FMM | ≤ 4% of nodes > 5° (10% in the LVZ); qualities ≤ 5% differ | 2D median 0.2–0.4°, p99 ≤ 2.7°; 3D median ≤ 1.0°, p99 ≤ 3.8°; LVZ p99 ≤ 6.5° | gradients of different times |
| Take-off angles from Grid2Time's own times | `angles_from_times` | bit-identical words | identical | same algorithm on the same times |
| Projections (SIMPLE, SDC, AZ_EQ WGS-84/GRS-80, rotated) | - | 1.5e-6 km at 6 stations | | `%f` in the Grid2Time header |
| Oct-tree 2D ML hypocentre, OT | original grids | 0.175 km, 0.02 s | identical, 0 s | |
| Oct-tree expectation, variances | original grids | 0.2 σ, 25% | ≤ 0.008 km, ≤ 9% | different random streams |
| Grid search 3D (GAU_ANALYTIC) | original grids | hypocentre exact; OT, RMS 2e-3; expectation 1e-3 σ; variances 2e-3; Pmax 1e-3 | within 1e-6 | deterministic |
| Hyp text | original grids | keywords identical, numbers to printed precision (+2e-3 relative) | | |
| Locations on own grids | FMM | hypocentre 0.1 km, OT 0.05 s, RMS 40%, expectation 0.35 σ | ≤ 0.044 km, ≤ 0.021 s, RMS within 22% | travel-time differences |
| Python catalog `locate` vs reference `locate` | FMM vs Grid2Time | 0.1 km horizontal, 0.15 km depth, 0.03 s, ellipsoid 35%; horizontal-ellipse azimuth 10° (axis); major axis direction 8° | | travel-time differences, nearly round ellipses |
| Python latitude/longitude errors (deg) | FMM vs Grid2Time | 10% per event, 5% mean \|log ratio\| | | obspy's hyp reader omits cos(latitude) for the longitude error; compared after that factor |
| Python ellipsoid rotation, `legacy_nonlinloc` | FMM vs Grid2Time | 12° modulo 180 where the major axis plunges < 85° | | rotation and azimuth trade off for steep axes |
| Python `locate_arrays` on the original's memory-mapped grids | original grids | hypocentre 1e-3 km, OT 1e-3 s, RMS 1e-3, residuals 2e-3 s, take-off 0.11° | | printed precision |
| Python travel times at random points | FMM vs Grid2Time | \|dt\|/(1+t) < 8e-3, mean < 2e-3; take-off within 5° at 98% | | interpolation added to the 2D bound |
