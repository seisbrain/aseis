# Porting notes: PyOcto 0.2.2 to Rust

The original is PyOcto 0.2.2 by Jannes Münchmeyer (MIT; Münchmeyer, 2024, Seismica 3(1)), the PyPI package `pyocto==0.2.2`: a C++ core (`src/OctoAssociator.cpp`, `src/VelocityModel.cpp`, `src/types.cpp`) behind pybind11, and a Python layer (`src/pyocto/associator.py`). It is not vendored. The differential oracle is the package itself, installed into the test environment (`pip install pyocto==0.2.2`, which compiles the C++ core; `ASEIS_PYOCTO=1 scripts/build_reference.sh`) and wrapped by `aseis.reference.pyocto`. The MIT notice is kept in `LICENSE-PYOCTO` and in the header of `src/lib.rs`.

## What is ported

| Original (file: function) | Rust / Python |
|---|---|
| `OctoAssociator.cpp`: `associate` (time slices, sorting, threads) | `associate::associate`, `associate::slices` (private) |
| `OctoAssociator.cpp`: `process_tree`, `node_status`, `queue_choice`, `Node::push_nodes` | `Search::slice` (private) |
| `OctoAssociator.cpp`: `create_event`, `locate_edt`, `edt_loss` | `Search::create_event`, `Search::locate`, `Search::edt_loss`, `exponential_edt`, `pairwise_edt`, `centred_edt` (private) |
| `OctoAssociator.cpp`: `filter_distance_criterion`, `filter_used_picks`, `min_max_hypo_dist`, `picks_sufficient`, `PickContainer` | `Search::filter_distance` and helpers, `picks::Counts`, `picks::Stations` (private) |
| `OctoAssociator.cpp`: `deduplicate_events` | `associate::deduplicate` (private) |
| `OctoAssociator.cpp`: `PickGroupCache`, `PickGrouper` | `picks::GroupCache`, `picks::Grouper` (private) |
| `types.cpp`/`types.h`: `Volume`, `split_*`, `multisplit`, `grouped_multisplit` | `volume::Volume` |
| `VelocityModel.cpp`: `VelocityModel0D` | `model::Homogeneous` |
| `VelocityModel.cpp`: `VelocityModel1D` (table, interpolation, elevation correction, `contains` with precomputed extrema) | `table::TravelTimeTable`, `model::TableModel` |
| `VelocityModel.cpp`: `StationSpecificVelocityModel1D` | `model::StationTables` |
| `VelocityModel.cpp`: `min_max_dist` | `volume::min_max_dist` |
| libstdc++ `std::priority_queue` (`__push_heap`, `__adjust_heap`) | `heap::StdHeap` |
| `associator.py`: `VelocityModel0D`, `VelocityModel1D` (with `create_model`, `_adjust_depth_velocity`), `StationSpecificVelocityModel1D` | `aseis.pyocto.models` (tables by `TravelTimeTable::from_velocities`, below) |
| `associator.py`: `OctoAssociator` (`associate`, second passes, `associate_seisbench`, `associate_gamma`, `associate_real`, `inventory_to_df`, `get_crs`, `from_area`, `transform_stations`, `transform_events`, `to_nonlinloc`) | `aseis.pyocto.compat` |
| `python_bindings.cpp` | `crates/aseis-py/src/pyocto.rs` (`aseis._aseis.pyocto`) |

New: `aseis.pyocto.associate` (unassociated picks of an aseis pick table and an inventory in, an ObsPy or pydantic catalog or event tables out), `associate_df`, `associate_arrays`, `resolve_model` and `travel_time_table` (tables from an aseis `VelocityModel`).

## Out of scope

- `node_log_interval` logging and the SIGINT checks in `process_tree` (the Python binding releases the GIL; interrupting waits for the call to finish). `node_log_interval` is accepted and ignored by `OctoAssociator`.
- `n_threads`: the slices run on aseis's rayon pool (`RAYON_NUM_THREADS`). It is accepted and ignored by `OctoAssociator`.
- pyrocko: tables are computed by aseis's 2D eikonal solvers (deviation 8).
- pyproj: projections are aseis `Projection`s (deviation 9).

## Deviations

Each entry gives the original location, the change, the reason and the tests that show it. `Config::legacy_pyocto` (Python `legacy_pyocto=True`) reverts deviations 1 and 2 and the NaN guard of 3, reproducing PyOcto 0.2.2's results exactly; it is off by default. The differential tests run both modes.

1. **The cache of tried pick groups skips the wrong groups (bug fix).** `OctoAssociator.cpp` `PickGroupCache::contains_group` returns true when the hash bucket of a group holds a *different* group (the comparison `!=` is inverted), so `create_event` skips a group whose bucket collides with an earlier group and retries a group it has already tried. With the default 10000 buckets, collisions are rare, which is why results usually agree. The rewrite records the tried groups exactly (a hash set of their sorted pick rows) and skips a group only when it was tried before. On the benchmark synthetics this changes a few events (deviation 1 in the table below: 99.99% of assignments shared, the same number of events, a few events moved). `pick_cache_hash_size` sizes the legacy cache only. Tests: `picks::tests::legacy_cache_skips_collisions_not_repeats`, `picks::tests::exact_cache_skips_repeats`, `tests/pyocto/test_pyocto_reference.py`.

2. **The EDT loss is computed in O(n) (speed).** `OctoAssociator.cpp` `edt_loss` sums the squared difference of predicted and observed arrival-time differences over all pick pairs, O(n²) per trial location. The rewrite uses the identity Σ_{i<j} (d_i − d_j)² = n Σ (d_i − mean)² with d_i = tt_i − (t_i − t_0); the differences t_i − t_0 of arrival times in one slice are exact in floating point, so d_i keeps full precision. Results agree with the pairwise sum to rounding (relative 1e-12), which can move a location by one search cell when two cells tie. The exponential loss (`exponential_edt`) has no such identity and is summed pairwise in both modes; unlike the original, the exponential is only evaluated when it is used. Tests: `associate::tests::centred_edt_is_the_pairwise_sum`, `associate::tests::edt_examples`.

3. **Input checks instead of undefined behaviour.** The original checks nothing. The rewrite returns `PyOctoError` (`ValueError` in Python) for: non-finite station coordinates or residuals and pick times; station indices outside the stations (the original indexes out of bounds) and phases other than P and S (`associate.py` passes the first byte of any phase string; the C++ code counts a phase that is neither P nor S as neither but gives it S travel times); limits that are not finite or reversed; `time_slicing`, `min_node_size`, `min_node_size_location` and `edt_pick_std` that are not positive and finite; `time_before`, `pick_match_tolerance` and `min_pick_fraction` that are negative or not finite; `refinement_iterations` and `n_picks` of 0 (the original then emits events with no picks or divides by zero); `location_split_return` not below `location_split_depth`, which is at most 20 (the original's `grouped_multisplit` loops or allocates 2^(3·depth) children); `pick_cache_hash_size` of 0 (division by zero); models with non-positive velocities, negative tolerances, NaN cutoffs, tables with fewer than 2 nodes per axis or non-finite times; a station-specific model without a table per station. A time span needing more than `MAX_SLICES` (2^24) slices is an error rather than an endless loop. A location whose origin time is NaN (a node from which no pick has a travel time) creates no event (the original matches picks to NaN times; legacy mode keeps that). In the Python layers, picks at unknown stations and of other phases are left out with a warning (`MissingStationWarning`, `PickSkippedWarning`). Tests: `config::tests::rejects_invalid_settings`, `model::tests::checks_values`, `tests/associate.rs::rejects_bad_inputs`, `tests/pyocto/test_pyocto_bindings.py` (`test_rejects_*`, the hypothesis fuzzing), `tests/pyocto/test_pyocto_api.py::TestArraysAndFrames::test_unknown_stations_and_phases_warn`.

4. **Stable orders.** The original sorts picks by time and events by (time, x, y, z) with `std::sort`, whose order of equal elements is unspecified; it pushes the events of all threads into one vector under a mutex in completion order before that sort. The rewrite sorts stably (ties keep row order for picks, slice order for events), so the result is a function of the input alone, and concatenates the slices' events in slice order. The priority queues of the octree search and of the distance criterion reproduce libstdc++'s heap exactly (`heap::StdHeap`), as their tie order decides which nodes are visited. Tests: `heap::tests::pops_in_order` and its proptest against a reference heap, `tests/associate.rs::the_same_for_any_thread_count`.

5. **Threads.** The original runs slices on `n_threads` threads, each with its own state, and merges under a mutex. The rewrite runs slices with rayon (`par_iter` over slices, results collected in slice order), each with its own search state, so the output is identical for any number of threads, and identical to the original's (which is also thread-independent: checked with `n_threads` 1, 2, 4 and 16 on its test data). The table solves (P and S) run in parallel with `rayon::join`. Tests: `tests/associate.rs::the_same_for_any_thread_count` (pools of 1, 2 and 5 threads), `tests/pyocto/test_pyocto_bindings.py::test_same_results_for_any_thread_count` (`RAYON_NUM_THREADS` 1, 3 and default, both modes, both model kinds), `test_runs_on_aseis_pool`.

6. **No fixed limits, typed limits instead.** The original has no fixed array limits; its limits are memory and `int` overflow. The rewrite caps tables at `MAX_TABLE_NODES` (2^27 nodes per phase) checked before allocating (a table file's header cannot claim more data than the file holds), picks at 2^32 − 1 rows (pick indices are `u32`), and slices at `MAX_SLICES`. Tests: `table::tests::checks_shapes_and_values`, the `table_file` fuzz target.

7. **Table files.** `VelocityModel1D` reads `int32 nx, int32 nz, float64 delta`, then `nx·nz` P and `nx·nz` S float64 times (distance major), in native byte order without checks. The rewrite reads and writes little-endian (the byte order of every platform PyOcto builds on), checks the header and that the file holds the times, and rejects non-finite times; bytes after the S times are ignored, as by the original. Tests: `table::tests::files_round_trip`, `table::tests::checks_shapes_and_values`, `tests/pyocto/test_pyocto_bindings.py::TestTable`.

8. **Tables come from aseis's eikonal solvers, not pyrocko.** `associator.py` `VelocityModel1D.create_model` and `StationSpecificVelocityModel1D.create_model` call pyrocko's first-order fast marching (`eikonal_solver_fmm_cartesian`) on node velocities. The rewrite builds the same node velocities (linear between the rows of the DataFrame, constant above the first and below the last, `_adjust_depth_velocity` kept) and solves on cells whose slowness is the mean of their two nodes' slownesses, with aseis-nonlinloc's 2D Podvin-Lecomte solver (`solver="plfd"`, default) or second-order fast marching (`"fmm"`). For an aseis `VelocityModel` (constant layers) each cell takes the velocity at its centre. Station-specific tables put the source at the padding node, as the original. pyrocko's first-order scheme overestimates oblique travel times: in a 6 km/s half-space (400 x 250 km, 1 km nodes) it is up to 1.19 s (2.4%) slow, while both aseis solvers are within 1e-3 s of the exact times. On the original's test model (`tests/data/graeber.csv`, a gradient model), aseis's tables differ from pyrocko's by at most 0.25 s (plfd) and 0.28 s (fmm) at travel times up to 60 s. Building the 400 x 250 km table takes 0.01 s (plfd) and 0.02 s (fmm) against 0.03 to 0.56 s for pyrocko. Tests: `table::tests::eikonal_tables_of_a_half_space_are_close_to_straight_rays`, `table::tests::a_buried_source_is_at_its_node`, `tests/pyocto/test_pyocto_api.py::TestTables` (half-space, two layers against the head-wave formula), `tests/pyocto/test_pyocto_reference.py::test_tables_against_pyrocko` (pyrocko installed).

9. **Projections.** `associator.py` uses pyproj (`CRS`, `Transformer`): `get_crs` and `from_area` make a transverse Mercator CRS in km. The rewrite uses `aseis.core.proj.Projection` (transverse Mercator in Rust; the same PROJ ellipsoids) wrapped in `compat.LocalCRS` with false easting and northing. A pyproj `CRS` (anything with `to_dict()`), a PROJ string or dict of a `tmerc` or `utm` projection, an `EPSG:326xx`/`EPSG:327xx` code, an aseis `Projection` or its text are accepted; they project like pyproj to 1e-9 km. Datum transformations are not applied: pyproj transforms WGS84 coordinates to a CRS on another datum (e.g. EPSG:9155, SIRGAS-Chile 2016) with a datum shift (13 m there), the rewrite projects them as given. `from_area` takes the bounds of the box's projected edges (21 points per edge, like pyproj's `transform_bounds`). Messages that the original logs are `PyOctoCompatWarning`s. Tests: `tests/pyocto/test_pyocto_api.py::TestOctoAssociator::test_crs_*`, `tests/pyocto/test_pyocto_reference.py` (the original's stations projected both ways).

## Kept behaviour

- PyOcto's arithmetic order in the travel-time windows (`contains`) and the travel times, including the 1D model's precomputed extrema, and its tie-breaking in the location search, so that legacy mode is bit-identical to the original.
- `PickGrouper::pick_at_time` includes the lower window edge only for the first pick of the window and excludes the upper edge.
- The 1D model's elevation correction uses the surface velocities (default 5.3 and 3.1 km/s) and the station's z; table models do not support events above the datum (NaN travel times), as the original.
- Events closer than `min_interevent_time` and events sharing more than `max_pick_overlap` picks are removed as `deduplicate_events` does.

## Differential tests and tolerances

`tests/pyocto/test_pyocto_reference.py` runs both on the same inputs (it skips when `pyocto==0.2.2` is not installed):

- The original's test data (`tests/data` of the sdist: 49 events, 958/1089 assignments; read from `ASEIS_PYOCTO_SDIST`, the unpacked sdist, when set) with the 0D model and the 1D model of its `graeber.csv` table, both modes: identical events and assignments, event times and coordinates bit-identical (0.0).
- Synthetic networks generated in the test (grid stations, events, noise and false picks), 0D and 1D: legacy mode bit-identical; default mode identical on the test's data.
- Tables against pyrocko (when installed): within 2.5% of the time plus 0.05 s (pyrocko's first-order error, deviation 8).

## Performance

PERFORMANCE_TABLE
