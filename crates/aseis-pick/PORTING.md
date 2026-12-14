# Porting notes: aseis-pick

`aseis-pick` ports two originals:

- **FilterPicker** from M. Bagagli's NumPy implementation, PyPI `filterpicker==1.1.0` (MIT; `filterpicker/filterpicker.py`, class `FilterPicker`). That implementation follows Lomax, Satriano & Vassallo (2012), SRL 83(3), and the published erratum to eq. 5. The algorithm was checked against the paper; Lomax's own C and Java code was not used.
- **ObsPy's triggers and pickers**, from `obspy.signal.trigger` 1.5.2 (LGPL-3.0). The Python functions are in `obspy/signal/trigger.py`. The C functions are in `obspy/signal/src/` (`stalta.c`, `recstalta.c`, `pk_mbaer.c`, `arpicker.c`, `aic_simple.c`, and `filt_util.c` via `arpicker.c`).

Everything runs in f64. Windows given in seconds become samples by rounding (`DEFAULTS` are in seconds). There are two exceptions:

- AR-AIC truncates, as `arpicker.c` does.
- FilterPicker uses `round_ties_even(t / Δt + 0.00111)`, as `FilterPicker._sec2sample` does.

The originals are the differential oracles in `tests/pick/test_pick_reference.py`. ObsPy always runs there; FilterPicker 1.1.0 runs when it is installed. Tolerances are stated at the top of that file.

`legacy_filterpicker110=True` reproduces FilterPicker 1.1.0. `legacy_obspy=True` reproduces ObsPy's AR-AIC. The other ObsPy deviations below only fix crashes, NaN, undefined behaviour or an off-by-one, so they have no switch.

## FilterPicker

| # | Original location | Difference | Reason | Test |
|---|---|---|---|---|
| 1 | `_loopOverBands`, first high-pass `cHP*(yHP1p + y[i] - y[i-1])` | The data are first differenced (eq. 2, with `y(-1)` = the mean over the first `T_long`), then high-passed. The original high-passes `y` itself. | Lomax et al. eqs. 2 and 3 filter the differenced signal, which whitens typical (red) seismic noise. On white synthetic noise this makes the fixed mode somewhat less sensitive; on red noise both modes pick the same events. | `filterpicker::tests::picks_an_impulsive_onset_with_its_polarity` (both modes); `test_filterpicker_legacy_matches_filterpicker110` (legacy) |
| 2 | `_loopOverBands`, `for n in range(1, self.numBnd)` | Band 0 (`T_0 = Δt`) is included. | The paper's bands run `n = 0 .. Nband-1`. | `filterpicker::tests::band_counts` |
| 3 | `_loopOverBands`, `convVec = [0, ones(Tup-2), 0] / Tup`; `_analyzeTrigger` drops triggers after `numSMP - Tup` | A trigger at `t` is confirmed when `sum(F[t .. t+Tup-1]) > S2 · Tup`, summing only the samples that exist near the end of the data. | The kernel averages `Tup - 2` samples over `Tup`. That makes `Tup = 2` never pick, and `Tup = 1` crashes NumPy. It also ignores triggers in the last `Tup` samples, where the paper confirms "if and when" the integral exceeds the threshold. | `filterpicker::tests::legacy_window_and_blocking` |
| 4 | `_analyzeTrigger`, `limT = base**bandTrg / 20` | The uncertainty floor is `T_k / 40`. The paper delays `t_trig` to meet the floor; here only the uncertainty grows, and the reported trigger, strength and polarity stay at the first sample above `S1`. | Lomax et al., p. 534. The polarity window would otherwise need filtered values beyond the trigger, and the trigger stays the detection sample. | `filterpicker::tests::uncertainty_floor_and_polarity` |
| 4a | `_analyzeTrigger`, `pickIDX = tmpTrg - firstPot` (the last sample with `Fn < FnL`) | The pick is the next sample, where the trigger band's function rose past its level. | The paper stores "the sample time" at which `F_n` rises past `<F_n>`. A step at sample 1500 is picked at 1500, not 1499. | `filterpicker::tests::a_step_is_picked_at_its_first_sample` |
| 5 | `_analyzeTrigger`, `if idxDrop:` after `np.where(FnS[tmpTrg:] < 2)` | When the summary function never drops below 2 after a pick, the rest of the trace is blocked. The original blocks nothing then, and picks again at every later confirmed trigger. | The paper allows no new pick until the function drops below 2. | `filterpicker::tests::legacy_window_and_blocking` |
| 6 | `_setup`, `numBnd = ceil(log(base**ceil(log(tf)/log(base)))/log(base))` | The number of bands is the smallest integer `N` with `r^N ≥ T_filter/Δt`. | The floating-point formula adds a band for some ratios; base 5 with 26 samples gives 4 instead of 3. With base 2 the formulas agree below 200000 samples. The legacy mode keeps the original formula. | `filterpicker::tests::band_counts` |
| 7 | (not computed) | Picks carry a polarity and a strength in both modes. | Polarity is the sign of the summed first differences of the trigger band between pick and trigger when they exceed 66% of their absolute sum, else undecidable. Strength is the summary function at the trigger. Both are from the paper. | `filterpicker::tests::uncertainty_floor_and_polarity`, `picks_an_impulsive_onset_with_its_polarity` |
| 8 | (none) | Data whose max \|y\| is outside `[2^-60, 2^60]` are scaled by a power of two first. | `E_n = Y_n²` and its variance overflow or underflow otherwise. Power-of-two scaling is exact and the function is scale-invariant, so data in range are processed bit-identically. | `filterpicker::tests::scale_does_not_change_the_result` |
| 9 | `__init__` / `run` on empty data | Empty data give no picks. | The original raises an IndexError. | `filterpicker::tests::noise_and_short_data_give_no_picks` |
| 10 | `get_evaluation_function` | The returned characteristic function is 0 over the first `T_long` samples, where no trigger counts. The legacy mode returns the original's values. | Triggering on the function (`aseis.pick.trigger(method="filterpicker")`) would otherwise fire on the start-up transient. The STA/LTA functions are likewise 0 before their long window. | `filterpicker::tests::picks_an_impulsive_onset_with_its_polarity` |

The following are kept from 1.1.0:

- `F_n` and `E_n` are clipped at `5·S1`.
- `F_n < 1` is set to 0.
- The running level `<F_n>` is clamped to `[0.5, S1/2]`.
- Triggers in the first `T_long` are excluded.
- Comparisons are strict (`>`).

In legacy mode the picks, uncertainties and bands equal the original's on random synthetics and on the original's own test data. The characteristic function agrees to 1e-12 relative (`test_filterpicker_original_test_data`, which needs `ASEIS_FILTERPICKER_TESTS` pointing at a copy of the original repository's `tests` directory).

## ObsPy

| Function | Original location | Difference | Reason | Test |
|---|---|---|---|---|
| classic | `stalta.c`, `stalta` | 0 where the LTA is 0. All zeros for data shorter than `nlta`, where the original raises. | Zero data give 0/0 = NaN. | `test_obspy_nan_for_zero_data_ours_zero`; `sta_lta::tests::classic_is_a_ratio_of_window_means` |
| recursive | `recstalta.c`, `recstalta` | `charfct[0]` is 0, and so is the ratio where the LTA is 0. The first `min(nlta, n)` samples are zeroed even when `nlta ≥ n`. | `charfct[0]` is never written (the loop starts at 1). Zero data give NaN. `if (nlta < ndat)` skips the zeroing for short data. | `sta_lta::tests::recursive_matches_its_recursion`; `test_obspy_nan_for_zero_data_ours_zero` |
| delayed | `trigger.py`, `delayed_sta_lta` | `sta[i] = (x[i]² − x[i−nsta]²)/nsta + sta[i−1]`, with samples before the start taken as 0. | ObsPy adds the leaving sample (`+` for `−`), so its STA is a running sum and its ratio tends to about `nlta/nsta` on stationary noise. Negative indices also wrap around to the end of the trace. | `test_delayed_matches_its_definition_and_fixes_obspy`; `sta_lta::tests::delayed_is_a_ratio_of_disjoint_window_means` |
| carl | `trigger.py`, `carl_sta_trig` | Same definition, including the one-sample LTA delay. Running sums are recomputed exactly every window (`util::window_sums`). Requires `nsta ≤ nlta`. | Prevents round-off drift on long traces. | `test_characteristic_matches_obspy` (1e-9 relative) |
| classic, recursive, delayed, z | (none) | Data whose largest \|value\| is outside `[2^-60, 2^60]` are scaled by a power of two first. | Squares overflow to inf (NaN ratios) or underflow to 0 far from unit scale. The functions are scale-invariant and the scaling is exact, so data in range are processed bit-identically. | `sta_lta::tests::huge_and_tiny_data_are_scaled` |
| z | `trigger.py`, `z_detect` | 0 where the standard deviation of the STA is 0. | ObsPy returns NaN. | `sta_lta::tests::z_detect_standardizes_the_short_term_energy` |
| trigger_onset | `trigger.py`, `trigger_onset` | Requires `off ≤ on`. | With `off > on`, and no value at or above `off`, the original raises an IndexError. | `onset::tests::trigger_onset_matches_obspy`; `test_trigger_onset_matches_obspy` |
| pk_baer | `trigger.py`, `pk_baer`, `return pptime.value + 1` | Returns the pick sample itself. | ObsPy adds one: a sinusoid starting at sample 2000 is returned as 2001. | `test_baer_matches_obspy_one_sample_earlier` |
| pk_baer | `pk_mbaer.c`, `ppick` | No bonus samples for very strong values: the same as ObsPy. | Not a deviation, recorded because the code suggests one: Baer's Fortran adds two to the trigger duration for values above `4·thr1`, but `pk_mbaer.c` has that line commented out, and so does this port. | `test_baer_short_strong_pulse_is_not_a_pick` |
| pk_baer | `pk_mbaer.c`, `ppick` | No pick returns nothing. | ObsPy returns 1 (0 + 1), which reads as a pick at sample 1. | `test_baer_obspy_returns_one_for_no_pick`; `baer::tests::trigger_at_the_end_and_none` |
| pk_baer | `pk_mbaer.c`, `preset` | `noise_window` is clamped to the data length. `ω = 1` when the derivative's energy is 0. | Reading past the end is undefined behaviour, and `preset_len = 0` gives `ω = 0/0`. | `baer::tests::trigger_at_the_end_and_none` |
| pk_baer | `pk_mbaer.c`, `ppick` | The same power-of-two scaling as the STA/LTA functions. | The envelope is a fourth power of the data, which overflows above about 1e77. | `baer::tests::scale_does_not_change_the_pick` |
| pk_baer | `pk_mbaer.c`, `ppick` | f64 instead of f32. | Precision. The function agrees to 1e-4 relative and the picks are equal. | `test_baer_matches_obspy_one_sample_earlier` |
| ar_pick | `arpicker.c`, `ar_picker`, the prediction loops `f -= buff1[i+k-j]*ar_f[j]` (j from 1) | The prediction of `buf[t]` uses `buf[t-1-j]`, `j = 0..m-1`. | `spr_coef_paz` (Numerical Recipes `memcof`) fits `buf[t] ≈ Σ a_j buf[t-j]`, `j = 1..m`. With the 1-based offset ObsPy's loop includes the predicted sample. `legacy_obspy` keeps it. | `test_ar_aic_legacy_matches_obspy_and_fix_is_closer` (mean pick error over 20 synthetics is lower) |
| ar_pick | `arpicker.c`, `aic_mini = 0.` | The criterion minimum starts at +inf. | ObsPy only accepts negative values, which works only because `trace.py` scales data to 1e6 (below). `legacy_obspy` keeps it. | as above; `ar::tests::picks_p_and_s` (both modes) |
| ar_pick | `trigger.py`, `ar_pick`, `if data_max < 100: a *= 1e6 / data_max` | The vertical, and the horizontals together, are scaled by a power of two to unit amplitude. `legacy_obspy` uses ObsPy's scaling. | ObsPy scales to avoid f32 underflow but leaves large data unscaled; f32 overflows when the data are cubed. | `ar::tests::degenerate_data`; `test_ar_aic_legacy_matches_obspy_and_fix_is_closer` (amplitudes 1e-2 to 1e4) |
| ar_pick | `arpicker.c`, S search `buf_sta[i-nlta]` with `i` from `i5+nlta` down to `i4` | Indices below 0 are skipped. | Negative indices are undefined behaviour in C. | `ar::tests::never_panics` (proptest) |
| ar_pick | `arpicker.c`, return value | No pick is reported as `None` (-1 in the bindings). | ObsPy returns a negative P time on failure. | `ar::tests::degenerate_data` |
| ar_pick | `arpicker.c`, `spr_bp_fast_bworth` | Requires `0 < low < high < Nyquist`. | Corners outside that range give an unstable filter. | `ar::tests::validation`; `test_invalid_input_raises_value_error` |
| ar_pick | `arpicker.c` | f64 instead of f32. | Precision. The P and S picks equal ObsPy's on 20 of 20 synthetics; the test allows 1 sample. | `test_ar_aic_legacy_matches_obspy_and_fix_is_closer` |
| aic_simple | `aic_simple.c` | Same definition, computed with Welford sums. | Prevents cancellation. Agrees to 1e-10. | `test_aic_matches_obspy` |

AIC refinement (`onset::refine`, Maeda 1985) has no ObsPy counterpart. It cuts a window around a pick and moves the pick to the first sample after the AIC minimum, searching only finite values in `k ∈ [1, len-3]`.

## Not ported

- ObsPy's `energy_ratio` and `modified_energy_ratio`.
- ObsPy's `coincidence_trigger`: the pick tables go to an associator instead.
- The plotting helpers of both originals.
