//! The element-wise kernels (detrend, taper, calculus, normalize) over
//! random data and options, several traces at once in parallel.

#![no_main]

mod common;

use aseis_waveform::calculus::{differentiate, integrate};
use aseis_waveform::detrend::{Detrend, detrend};
use aseis_waveform::for_each;
use aseis_waveform::normalize::{normalize, trace_max};
use aseis_waveform::taper::{Side, Taper, taper};
use aseis_waveform::window::{Window, WindowParams};
use common::Bytes;
use libfuzzer_sys::fuzz_target;

const WINDOWS: [&str; 16] = [
    "barthann", "bartlett", "blackman", "blackmanharris", "bohman", "boxcar", "cosine",
    "flattop", "gaussian", "general_gaussian", "hamming", "hann", "kaiser", "nuttall",
    "parzen", "triang",
];

fuzz_target!(|data: &[u8]| {
    let mut b = Bytes(data);
    let mut traces: Vec<Vec<f64>> = (0..b.below(4))
        .map(|_| {
            let n = b.below(100);
            b.floats(n, -1e6, 1e6)
        })
        .collect();
    let mask_seed = b.u8();
    match b.below(5) {
        0 => {
            let method = match b.below(4) {
                0 => Detrend::Simple,
                1 => Detrend::Constant,
                2 => Detrend::Linear {
                    breakpoints: (0..b.below(4)).map(|_| b.below(120) as i64 - 10).collect(),
                },
                _ => Detrend::Polynomial { order: b.below(60) as i64 - 2 },
            };
            let legacy = b.bool();
            let _ = for_each(&mut traces, |_, t| detrend(t, &method, legacy));
        }
        1 => {
            let params = WindowParams {
                std: Some(b.f64(-5.0, 50.0)),
                p: Some(b.f64(-5.0, 5.0)),
                sig: Some(b.f64(-5.0, 50.0)),
                beta: Some(b.f64(-5.0, 20.0)),
                halfcosine: b.bool(),
                sactaper: b.bool(),
            };
            let Ok(window) = Window::from_name(WINDOWS[b.below(16)], &params) else {
                return;
            };
            let spec = Taper {
                max_percentage: b.bool().then(|| b.f64(-1.0, 1.0)),
                max_length: b.bool().then(|| b.f64(-1.0, 100.0)),
                window,
                sym: b.bool(),
                side: [Side::Both, Side::Left, Side::Right][b.below(3)],
            };
            let rate = b.f64(0.0, 200.0);
            let _ = for_each(&mut traces, |_, t| {
                let mask: Vec<bool> = (0..t.len()).map(|i| (i as u8 ^ mask_seed) & 3 == 0).collect();
                taper(t, Some(&mask), rate, &spec)
            });
        }
        2 => {
            let dx = b.f64(-1.0, 1.0);
            let _ = for_each(&mut traces, |_, t| differentiate(t, dx));
        }
        3 => {
            let dx = b.f64(-1.0, 1.0);
            let _ = for_each(&mut traces, |_, t| {
                integrate(t, dx);
                Ok(())
            });
        }
        _ => {
            let fixed = b.bool().then(|| b.f64(-10.0, 10.0));
            let _ = for_each(&mut traces, |_, t| {
                let mask: Vec<bool> = (0..t.len()).map(|i| (i as u8 ^ mask_seed) & 1 == 0).collect();
                if let Some(norm) = fixed.or_else(|| trace_max(t, Some(&mask)).map(|m| m.0)) {
                    normalize(t, Some(&mask), norm);
                }
                Ok(())
            });
        }
    }
});
