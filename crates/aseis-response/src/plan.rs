//! How a response is evaluated: the stages taking part, each stage's
//! scalar factor and shape, and the unit conversion, following evalresp's
//! rules as established by black-box probes through ObsPy (see
//! `PORTING.md`, "Stage normalization").

use crate::error::{ResponseError, Result};
use crate::model::{CfTransfer, Filter, PzTransfer, Response, Stage, Symmetry};
use crate::shape::Shape;
use crate::spline::{Spline, unwrap_degrees};
use crate::units::{Motion, UnitKind};

/// The units of the evaluated response.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Output {
    /// From displacement (``"DISP"``).
    Displacement,
    /// From velocity (``"VEL"``).
    Velocity,
    /// From acceleration (``"ACC"``).
    Acceleration,
    /// From the response's own input units (``"DEF"``).
    Default,
}

impl Output {
    /// ``"DISP"``, ``"VEL"``, ``"ACC"`` or ``"DEF"`` (case-insensitive).
    pub fn parse(name: &str) -> Result<Self> {
        match name.to_ascii_uppercase().as_str() {
            "DISP" => Ok(Self::Displacement),
            "VEL" => Ok(Self::Velocity),
            "ACC" => Ok(Self::Acceleration),
            "DEF" => Ok(Self::Default),
            _ => Err(ResponseError::invalid(format!(
                "output must be one of 'DISP', 'VEL', 'ACC' or 'DEF', not {name:?}"
            ))),
        }
    }

    fn motion(self) -> Option<Motion> {
        match self {
            Self::Displacement => Some(Motion::Displacement),
            Self::Velocity => Some(Motion::Velocity),
            Self::Acceleration => Some(Motion::Acceleration),
            Self::Default => None,
        }
    }
}

/// What to evaluate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// The output units.
    pub output: Output,
    /// The first stage (sequence number) taking part.
    pub start_stage: Option<i64>,
    /// The last stage (sequence number) taking part.
    pub end_stage: Option<i64>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            output: Output::Velocity,
            start_stage: None,
            end_stage: None,
        }
    }
}

/// A response as a scalar times a product of shapes times `(2 pi i f)^power`.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// The product of the stages' scalar factors and the unit scale.
    pub scalar: f64,
    /// The stages' shapes, in stage order.
    pub shapes: Vec<Shape>,
    /// The power of `2 pi i f` that converts the units (negative: divide,
    /// and 0 at 0 Hz).
    pub power: i32,
    /// `|response(f_sens)|` without the unit scale and conversion differs
    /// from the reported sensitivity by more than 5% (evalresp's warning).
    pub sensitivity_mismatch: bool,
    /// A two-coefficient polynomial stage has a constant term, which a
    /// frequency response ignores (ObsPy warns).
    pub polynomial_offset: bool,
}

fn finite(what: &str, v: f64) -> Result<f64> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(ResponseError::invalid(format!(
            "{what} is not finite ({v})"
        )))
    }
}

fn all_finite(what: &str, v: &[f64]) -> Result<()> {
    match v.iter().find(|x| !x.is_finite()) {
        Some(x) => Err(ResponseError::invalid(format!("{what} include {x}"))),
        None => Ok(()),
    }
}

fn rate(stage: &Stage) -> Result<f64> {
    match stage.decimation {
        Some(d) if d.input_rate.is_finite() && d.input_rate > 0.0 => Ok(d.input_rate),
        _ => Err(ResponseError::invalid(
            "a digital filter needs a finite, positive decimation input sample rate",
        )),
    }
}

fn correction(stage: &Stage) -> Result<f64> {
    finite(
        "the decimation correction",
        stage.decimation.map_or(0.0, |d| d.correction),
    )
}

/// The scalar of a stage whose gain `g` is normalized at its gain
/// frequency `gf`: `g / |h(gf)|`, which needs `|h(gf)| > 0` (and
/// `|h(sf)| > 0` when `check_sf`, as evalresp).
fn normalized(g: f64, gf: f64, sf: Option<f64>, h: &dyn Fn(f64) -> f64) -> Result<f64> {
    let at_gf = h(gf);
    let ok = |v: f64| v.is_finite() && v > 0.0;
    if !ok(at_gf) || sf.is_some_and(|sf| !ok(h(sf))) {
        return Err(ResponseError::invalid(format!(
            "cannot normalize the stage at its gain frequency {gf} Hz: its response there (or \
             at the sensitivity frequency) is {at_gf}"
        )));
    }
    Ok(g / at_gf)
}

/// The scalar and shape of one stage. `sf` is the frequency the gain
/// frequency is compared with: the sensitivity frequency, or the stage's
/// own gain frequency without a sensitivity. `has_sens` says whether a
/// sensitivity is given.
fn stage_factor(
    stage: &Stage,
    gain: Option<(f64, f64)>,
    sf: Option<f64>,
    has_sens: bool,
) -> Result<(f64, Option<Shape>, bool)> {
    let gain = gain
        .map(|(g, f)| {
            Ok::<_, ResponseError>((
                finite("the stage gain", g)?,
                finite("the stage gain frequency", f)?,
            ))
        })
        .transpose()?;
    // The gain frequency equals the one it is compared with.
    let at_sf = |gf: f64| sf.is_none_or(|sf| sf == gf);
    let check_sf = if has_sens { sf } else { None };
    match &stage.filter {
        Filter::Gain => match gain {
            Some((g, _)) => Ok((g, None, false)),
            None => Err(ResponseError::invalid(
                "the stage has neither a filter nor a gain",
            )),
        },
        Filter::Polynomial { coefficients } => {
            all_finite("the polynomial coefficients", coefficients)?;
            let g = gain.map_or(1.0, |(g, _)| g);
            match coefficients.as_slice() {
                [_] => Ok((g, None, false)),
                [c0, c1] if *c1 != 0.0 => Ok((g * (1.0 / c1), None, *c0 != 0.0)),
                [_, _] => Err(ResponseError::invalid(
                    "the polynomial's linear coefficient is 0",
                )),
                c => Err(ResponseError::invalid(format!(
                    "polynomial stages with {} coefficients are not implemented (only 1 or 2, \
                     as ObsPy)",
                    c.len()
                ))),
            }
        }
        Filter::List {
            frequency,
            amplitude,
            phase,
        } => {
            // The phase is unwrapped before the spline (ObsPy PR #3803).
            let shape = Shape::List {
                amplitude: Spline::new(frequency, amplitude)?,
                phase: Spline::new(frequency, &unwrap_degrees(phase))?,
            };
            Ok((gain.map_or(1.0, |(g, _)| g), Some(shape), false))
        }
        Filter::PolesZeros {
            transfer,
            normalization_factor,
            normalization_frequency,
            zeros,
            poles,
        } => {
            for z in zeros.iter().chain(poles) {
                finite("the poles and zeros", z.re)?;
                finite("the poles and zeros", z.im)?;
            }
            let (zeros, poles) = (zeros.clone(), poles.clone());
            let shape = match transfer {
                PzTransfer::LaplaceRadians | PzTransfer::LaplaceHertz => Shape::Laplace {
                    hertz: *transfer == PzTransfer::LaplaceHertz,
                    zeros,
                    poles,
                },
                PzTransfer::Digital => Shape::ZPlane {
                    rate: rate(stage)?,
                    zeros,
                    poles,
                },
            };
            let a0 = || finite("the normalization factor A0", *normalization_factor);
            let scalar = match gain {
                None => a0()?,
                Some((g, gf)) if *normalization_frequency == gf && at_sf(gf) => a0()? * g,
                Some((g, gf)) => normalized(g, gf, check_sf, &|f| shape.at(f).norm())?,
            };
            Ok((scalar, Some(shape), false))
        }
        Filter::Fir {
            symmetry,
            coefficients,
        } => fir(stage, *symmetry, coefficients, gain, &at_sf),
        Filter::Coefficients {
            transfer,
            numerator,
            denominator,
        } => {
            all_finite("the coefficients", numerator)?;
            all_finite("the coefficients", denominator)?;
            if *transfer == CfTransfer::Digital && denominator.is_empty() {
                return fir(stage, Symmetry::None, numerator, gain, &at_sf);
            }
            if numerator.is_empty() {
                return Err(ResponseError::invalid(
                    "a coefficients stage with denominators needs numerators",
                ));
            }
            let shape = match transfer {
                CfTransfer::Digital => Shape::Rational {
                    rate: rate(stage)?,
                    numerator: numerator.clone(),
                    denominator: denominator.clone(),
                },
                CfTransfer::AnalogRadians | CfTransfer::AnalogHertz => Shape::AnalogRational {
                    hertz: *transfer == CfTransfer::AnalogHertz,
                    numerator: numerator.clone(),
                    denominator: denominator.clone(),
                },
            };
            let scalar = match gain {
                None => 1.0,
                Some((g, gf)) if at_sf(gf) => g,
                Some((g, gf)) => normalized(g, gf, None, &|f| shape.at(f).norm())?,
            };
            Ok((scalar, Some(shape), false))
        }
    }
}

/// A FIR stage: coefficients not declared symmetric are normalized to a
/// sum of 1 when it differs from 1 by more than 0.02 (and is not 0);
/// symmetric (declared, or exactly palindromic) filters are zero-phase,
/// the others are shifted by the decimation correction.
fn fir(
    stage: &Stage,
    symmetry: Symmetry,
    listed: &[f64],
    gain: Option<(f64, f64)>,
    at_sf: &dyn Fn(f64) -> bool,
) -> Result<(f64, Option<Shape>, bool)> {
    all_finite("the FIR coefficients", listed)?;
    let g = gain.map_or(1.0, |(g, _)| g);
    if listed.is_empty() {
        return Ok((g, None, false));
    }
    let taps: Vec<f64> = match symmetry {
        Symmetry::None => listed.to_vec(),
        Symmetry::Odd => listed
            .iter()
            .chain(listed.iter().rev().skip(1))
            .copied()
            .collect(),
        Symmetry::Even => listed.iter().chain(listed.iter().rev()).copied().collect(),
    };
    let palindrome = symmetry == Symmetry::None && taps.iter().eq(taps.iter().rev());
    let sum_norm = if symmetry == Symmetry::None {
        let sum = taps.iter().fold(0.0, |s, &t| s + t);
        if (sum - 1.0).abs() > 0.02 && sum != 0.0 {
            1.0 / sum
        } else {
            1.0
        }
    } else {
        1.0
    };
    let zero_phase = symmetry != Symmetry::None || palindrome;
    let shape = Shape::Fir {
        rate: rate(stage)?,
        taps,
        zero_phase,
        correction: if zero_phase { 0.0 } else { correction(stage)? },
    };
    let scalar = match gain {
        Some((_, gf)) if !at_sf(gf) => {
            // g h / |h(gf)| with h the sum-normalized filter.
            let at_gf = normalized(1.0, gf, None, &|f| shape.at(f).norm() * sum_norm.abs())?;
            g * sum_norm * at_gf
        }
        _ => g * sum_norm,
    };
    Ok((scalar, Some(shape), false))
}

/// The plan of `response` for `opts` (see the module docs).
pub fn plan(response: &Response, opts: &Options) -> Result<Plan> {
    let mut stages: Vec<&Stage> = response
        .stages
        .iter()
        .filter(|s| opts.start_stage.is_none_or(|a| s.sequence >= a))
        .filter(|s| opts.end_stage.is_none_or(|b| s.sequence <= b))
        .collect();
    stages.sort_by_key(|s| s.sequence);
    if stages.is_empty() {
        return Err(ResponseError::invalid(
            "no stages to evaluate (none, or none between start_stage and end_stage)",
        ));
    }
    if let Some(w) = stages.windows(2).find(|w| w[0].sequence == w[1].sequence) {
        return Err(ResponseError::invalid(format!(
            "stage {} appears more than once",
            w[0].sequence
        )));
    }
    let unit = stages[0].input_units;
    // A gain-only stage numbered 0 is the sensitivity to evalresp.
    stages.retain(|s| {
        !(s.sequence == 0 && matches!(s.filter, Filter::Gain | Filter::Polynomial { .. }))
    });
    let sens = response.sensitivity;
    if let Some(s) = sens {
        finite("the sensitivity", s.value)?;
        finite("the sensitivity frequency", s.frequency)?;
    }
    let lone = stages.len() == 1;
    let mut scalar = 1.0;
    let mut shapes = Vec::with_capacity(stages.len());
    let mut polynomial_offset = false;
    for stage in &stages {
        let mut gain = stage.gain.map(|g| (g.value, g.frequency));
        // A lone stage without a gain takes the sensitivity's.
        if gain.is_none() && lone {
            gain = sens.map(|s| (s.value, s.frequency));
        }
        let sf = match sens {
            Some(s) => Some(s.frequency),
            None => gain.map(|(_, gf)| gf),
        };
        let (s, shape, offset) = stage_factor(stage, gain, sf, sens.is_some()).map_err(|e| {
            ResponseError::invalid(format!("stage {}: {}", stage.sequence, e.message()))
        })?;
        scalar *= s;
        shapes.extend(shape);
        polynomial_offset |= offset;
    }
    let sensitivity_mismatch = sens.is_some_and(|s| {
        let h = shapes
            .iter()
            .fold(scalar, |acc, sh| acc * sh.at(s.frequency).norm())
            .abs();
        (h - s.value.abs()).abs() > 0.05 * s.value.abs()
    });
    let power = match (opts.output.motion(), unit.kind) {
        (None, _) => 0,
        (Some(out), UnitKind::Motion(m)) => m.order() - out.order(),
        (Some(Motion::Velocity), _) => 0,
        (Some(_), kind) => {
            return Err(ResponseError::invalid(format!(
                "the response's input unit is {} and cannot be converted to {}; use \
                 output='DEF' (or legacy_obspy=True for ObsPy's conversion as if it were \
                 velocity)",
                if kind == UnitKind::Other {
                    "not a motion"
                } else {
                    "unknown"
                },
                if opts.output == Output::Displacement {
                    "displacement"
                } else {
                    "acceleration"
                }
            )));
        }
    };
    Ok(Plan {
        scalar: scalar * unit.scale,
        shapes,
        power,
        sensitivity_mismatch,
        polynomial_offset,
    })
}
