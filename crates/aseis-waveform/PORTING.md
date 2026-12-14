# Porting notes: ObsPy trace processing to Rust

The originals are the trace and stream methods of ObsPy 1.5.2 (`obspy/core/trace.py`, `obspy/core/stream.py`, `obspy/signal/filter.py`, `obspy/signal/detrend.py`, `obspy/signal/invsim.py`; LGPL-3.0) and the SciPy and NumPy functions they call (`scipy.signal` filter design, `sosfilt`, `detrend` and windows, `scipy.integrate.cumulative_trapezoid`, `numpy.gradient`, `numpy.polyfit`; BSD-3-Clause). There is no compiled oracle: the differential tests run ObsPy itself on a copy of the same data.

`aseis.Trace` and `aseis.Stream` subclass ObsPy's classes. The methods below are overridden; every other method is ObsPy's.

## What is ported

| Original | Rust | Python |
|---|---|---|
| `Trace.detrend` `simple` (`obspy.signal.detrend.simple`), `linear`/`constant`/`demean` (`scipy.signal.detrend` with `bp`), `polynomial` (`np.polyfit`/`np.polyval`) | `detrend::detrend` | `Trace.detrend`, `Stream.detrend` |
| `Trace.taper` (half-lengths, sides, the warning), `scipy.signal.windows` (barthann, bartlett, blackman, blackmanharris, bohman, boxcar, flattop, gaussian, general_gaussian, hamming, hann, kaiser, nuttall, parzen, triang; `sym`), `obspy.signal.invsim.cosine_taper` (`halfcosine`, `sactaper`) | `taper::taper`, `window::Window` | `Trace.taper`, `Stream.taper` |
| `Trace.filter` with `bandpass`, `bandstop`, `lowpass`, `highpass` (`obspy.signal.filter`, `corners`, `zerophase`); `scipy.signal.iirfilter` for Butterworth (`buttap`, `lp2lp_zpk`, `lp2hp_zpk`, `lp2bp_zpk`, `lp2bs_zpk`, `bilinear_zpk`, `zpk2sos` with `_cplxreal` and nearest pairing); `sosfilt` | `filter::design`, `filter::sosfilt`, `filter::filter` | `Trace.filter`, `Stream.filter` |
| `Trace.differentiate` (`np.gradient`), `Trace.integrate` (`cumulative_trapezoid`, `initial=0`) | `calculus::differentiate`, `calculus::integrate` | `Trace.differentiate`, `Trace.integrate`, Stream versions |
| `Trace.normalize`, `Stream.normalize(global_max)`, `Trace.max` | `normalize::normalize`, `normalize::trace_max` | `Trace.normalize`, `Stream.normalize` |
| `Trace.trim` (`_ltrim`, `_rtrim`: `nearest_sample`, `pad`, `fill_value`, float offsets), `Trace.slice`, `Stream.trim`, `Stream.slice`; `UTCDateTime` nanosecond arithmetic and comparisons | `trim::trim_plan`, `trim::slice_range`, `time` | `Trace.trim`, `Trace.slice`, `Stream.trim`, `Stream.slice` |
| `Stream.merge` with `Stream._cleanup` (`misalignment_threshold`), `Trace.__add__` (methods -1, 0, 1; fills `None`, number, `latest`, `interpolate`; `interpolation_samples`; masked arrays), `create_empty_data_chunk` | `merge::merge` | `Stream.merge` |
| `np.sum`/`np.mean` (pairwise summation, so `demean` is bit-identical) | `sum` | |

A stream's traces are processed by one Rust call, in parallel (`for_each`, rayon on aseis's pool), with the GIL released. Merge groups traces by id and merges the groups in parallel. Results do not depend on the number of threads (`tests/waveform/test_waveform_bindings.py::test_thread_count_does_not_change_results`).

## Not yet in Rust

These methods are ObsPy's, unchanged (inherited): `remove_response`, `remove_sensitivity`, `simulate`, `resample`, `decimate`, `interpolate`, `max`, `std`, `split`, `rotate`, `trigger`, `spectrogram`, `attach_response`, `times`, `plot`, `write`, `__add__` (`+` of traces), and the rest of the long tail. `aseis.read` is `obspy.read`.

Options of the overridden methods that run ObsPy's code (on a copy, unless `inplace=True`):

- `detrend("spline")`, `detrend` with non-integer `order` or breakpoints, `detrend("polynomial", plot=True)`;
- `filter` types `lowpass_cheby_2`, `lowpass_fir`, `remez_fir`, `highpass` etc. with `ftype` other than `butter` (or Chebyshev `rp`/`rs`), and non-numeric frequencies or corners;
- `taper` with `chebwin`, `dpss` or other windows not listed above, or with missing or non-numeric window parameters;
- `integrate("spline")`; `differentiate` with another method (ObsPy raises);
- `detrend`, `differentiate` and `integrate` on masked arrays (ObsPy raises for masked samples in `detrend`; its masked results of `differentiate` and `integrate` come from its code);
- data of other dtypes than float64, float32, int64, int32 and int16 in native byte order (for example uint8, bool, float16, big-endian, complex);
- `merge` with fills other than `None`, a number, `latest` and `interpolate`, a non-integer method, other dtypes, or `method=-1` on traces whose sampling rates or dtypes differ (ObsPy's clean-up does not check them);
- `normalize` of masked arrays where numpy's masked division would mask samples (an infinite sample, or `|sample| * tiny >= |norm|`);
- `trim` and `slice` with a `UTCDateTime` bound whose `precision` is not the default 6 (ObsPy rounds time differences to it);
- `trim` padding of object, string or other non-numeric data, and of non-native byte order (numpy assembles those, as in ObsPy).

## Deviations

`legacy_obspy=True` (every overridden method) runs ObsPy's own code, reproducing ObsPy exactly, including deviations 2 to 4.

1. **No in-place processing unless asked (design).** ObsPy's processing methods modify the trace and return it. The aseis methods return a new `Trace` or `Stream` whose data is a new array allocated by Rust and moved into numpy, and leave the input (data, stats and `stats.processing`) unchanged. `inplace=True` modifies the input and returns it; float64 data is then processed in its own memory without a copy (other dtypes get a new array, as ObsPy converts them). Calls from ObsPy's own code (inherited methods such as `resample`, `decimate`, `Stream.cutout`, `obspy.signal` helpers and clients, which call `trim`, `filter` and the others for their effect) get `inplace=True`, so ObsPy keeps working on aseis objects. Empty traces: ObsPy's `detrend`, `taper`, `differentiate` and `integrate` return `None` for them; aseis returns the (empty) trace. `trim` with `inplace=False` copies the data; `slice` returns views, as in ObsPy. Tests: `tests/waveform/test_waveform_api.py::test_input_unchanged_by_default`, `test_inplace_float64_is_zero_copy`, `test_obspy_internals_still_work_in_place`, `test_empty_traces`.

2. **`detrend("simple")` of one sample (bug fix).** `obspy/signal/detrend.py` `simple` divides by `ndat - 1` = 0 and returns NaN. The line through one sample is the sample, so aseis returns 0. Test: `tests/waveform/test_waveform_reference.py::test_detrend_simple_single_sample`.

3. **`integrate` of integer data does not overflow (bug fix).** For int32 data ObsPy's cumulative trapezoid accumulates in the integer type and wraps around; aseis integrates in float64. Test: `test_waveform_reference.py::test_integrate_integers_do_not_overflow`.

4. **`filter` input checks.** `obspy/signal/filter.py`: non-finite frequencies give SciPy's "attempt to get argmin of an empty sequence" and a sampling rate of 0 a `ZeroDivisionError`; aseis raises `ValueError` naming the problem. Low-pass and band-stop corners at or above Nyquist raise `ValueError` as in ObsPy (SciPy's message), without ObsPy's preceding warning that it will use Nyquist. More than 1000 corners raise `ValueError`. An empty trace is returned unchanged (SciPy's `sosfilt` fails inside ObsPy). Tests: `test_waveform_api.py::test_filter_errors`, `test_waveform_reference.py::test_filter_invalid_corners_raise_like_obspy`, `test_filter_empty_trace`.

5. **`merge` checks its parameters and orders its output.** A method other than -1, 0 and 1, or `interpolation_samples` below -1, raises `ValueError` before merging; ObsPy only fails (or silently does something else) when an overlap needs the method. ObsPy restores the input order of merged traces with `id()` of the input traces, and CPython reuses the ids of traces freed while merging, so the place of merged traces in ObsPy's output varies from run to run; aseis puts traces joined by the merge first, in id order, then the others, as ObsPy's comment intends. Tests: `test_waveform_api.py::test_merge_errors`, `test_waveform_reference.py::test_merge_order`, `merged` in the same file (comparisons with ObsPy sort by id and start).

6. **Batches are atomic.** A stream method validates every trace before changing any (filter designs, taper lengths, detrend breakpoints, differentiate lengths), so an error (named with the trace index) leaves an `inplace=True` stream unchanged; ObsPy stops part way. Tests: `test_waveform_api.py::test_stream_error_names_the_trace`, `test_failing_batch_changes_nothing_in_place`.

7. **Numerics.** `detrend("polynomial")` projects onto orthonormal discrete polynomials (three-term recurrence) instead of solving numpy's scaled Vandermonde least-squares problem, which loses accuracy as `n**order` grows; the results agree within the tolerances below and aseis's are closer to exact. `detrend("linear")` uses the closed-form least-squares line per segment instead of LAPACK's `gelsd`. float32 data is processed in float64 and rounded once (ObsPy computes some steps in float32). Int64 values beyond 2^53 are rounded to float64, as numpy does.

## Tolerances

From `tests/waveform/test_waveform_reference.py`, relative to the largest absolute reference sample (and, for detrending, also to the largest input sample):

| Method | Tolerance | Why |
|---|---|---|
| `detrend` simple/constant/demean, `taper` (hann, hamming, boxcar, triang, bartlett, cosine), `differentiate`, `integrate`, `normalize`, `trim`, `slice`, `merge` | exact | same operations in the same order (pairwise sums as numpy) |
| `filter` (Butterworth) | 1e-11 | numpy's SIMD `tan` (pre-warping) can differ from the C library's by one ulp; sections then agree to 4e-15 (`test_butterworth_sections_match_scipy`) and the recursive filter carries this to at most 1.5e-13 measured for orders up to 10 |
| `detrend` linear | 1e-12 | closed form versus `gelsd`; measured 2e-16 |
| `detrend` polynomial (order up to 5) | 1e-9 | conditioning of `np.polyfit` (deviation 7); measured up to 1e-11 |
| `taper` with exp/sin/pow/Bessel windows | 1e-13 | libm versus numpy, power series versus Cephes `i0` |
| float32 data | 8 float32 ulps of the largest input | ObsPy computes parts in float32 |

## Speed

Measured with `crates/aseis-waveform/benches/bench_vs_obspy.py` (ObsPy 1.5.2, numpy 2.5.5, 16 CPUs; best of 3, wall clock). aseis runs with the default `inplace=False`, so its times include allocating the new arrays and copying the stats; ObsPy's exclude the copy it needs to keep the input. Traces are processed in parallel, so one long trace runs on one thread. aseis is slower than ObsPy for `normalize`, padded `trim` and the taper of one long trace.

| shape | method | ObsPy (s) | aseis 1 thread (s) | aseis all threads (s) | speed-up 1 / all |
|---|---|---:|---:|---:|---:|
| 1 x 1e6 | detrend linear | 0.0418 | 0.0023 | 0.0027 | 18.3x / 15.3x |
| 1 x 1e6 | detrend demean | 0.0016 | 0.0011 | 0.0012 | 1.5x / 1.3x |
| 1 x 1e6 | taper 5% hann | 0.0044 | 0.0059 | 0.0059 | 0.7x / 0.7x |
| 1 x 1e6 | filter bandpass zerophase | 0.0134 | 0.0112 | 0.0113 | 1.2x / 1.2x |
| 1 x 1e6 | differentiate | 0.0022 | 0.0010 | 0.0010 | 2.2x / 2.2x |
| 1 x 1e6 | integrate | 0.0044 | 0.0015 | 0.0014 | 3.0x / 3.1x |
| 1 x 1e6 | normalize | 0.0010 | 0.0026 | 0.0027 | 0.4x / 0.4x |
| 1 x 1e6 | trim with padding | 0.0006 | 0.0013 | 0.0034 | 0.4x / 0.2x |
| 1 x 1e6 | merge (gaps, overlaps) | 0.0016 | 0.0006 | 0.0005 | 3.0x / 3.3x |
| 500 x 1e5 | detrend linear | 1.0877 | 0.2299 | 0.0541 | 4.7x / 20.1x |
| 500 x 1e5 | detrend demean | 0.2312 | 0.1697 | 0.0501 | 1.4x / 4.6x |
| 500 x 1e5 | taper 5% hann | 0.2264 | 0.2078 | 0.0854 | 1.1x / 2.7x |
| 500 x 1e5 | filter bandpass zerophase | 1.1194 | 0.6787 | 0.0839 | 1.6x / 13.3x |
| 500 x 1e5 | differentiate | 0.1758 | 0.1697 | 0.0502 | 1.0x / 3.5x |
| 500 x 1e5 | integrate | 0.3111 | 0.1903 | 0.0498 | 1.6x / 6.2x |
| 500 x 1e5 | normalize | 0.0734 | 0.2454 | 0.0505 | 0.3x / 1.5x |
| 500 x 1e5 | trim with padding | 0.0737 | 0.1007 | 0.0741 | 0.7x / 1.0x |
| 500 x 1e5 | merge (gaps, overlaps) | 0.2506 | 0.0505 | 0.0467 | 5.0x / 5.4x |
