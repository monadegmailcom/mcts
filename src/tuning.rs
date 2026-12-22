//! Hyperparameter tuning by multivariate, multi-objective TPE (Tree-structured Parzen Estimator,
//! as Optuna's `TPESampler(multivariate=True)` with several objectives).
//!
//! A [`Tuner`] proposes settings ([`Tuner::ask`]) and learns from what they achieved
//! ([`Tuner::tell`]): one or more objectives, all maximised, e.g. cubes solved and minus the
//! compute it took (`examples/tune_beam.rs`). After `startup` random trials it splits the trials
//! into good and bad ones and models both as densities over the search space; it then samples
//! many candidates from the good density and tries the one most likely good rather than bad. So
//! the trials gather where the good ones lie instead of covering a grid.
//!
//! - **Several objectives.** Good means Pareto-optimal: trials are sorted into fronts by
//!   non-dominated sorting, and the best fronts fill the good share; within the last front that
//!   fits only partly, trials that spread the front (larger crowding distance, as in NSGA-II) come
//!   first. With one objective this is the usual split by score. [`Tuner::front`] returns the
//!   trials no other trial beats in every objective: the trade-off, not a single winner.
//! - **Multivariate.** Each kernel of a density is a whole trial, so a candidate perturbs all
//!   parameters of one good trial together, where one density per parameter
//!   ([`Sampling::Independent`], the classic TPE) may combine values of different trials. On a
//!   narrow diagonal ridge in 4 parameters both did equally well at 40–160 trials (and both far
//!   better than random): the kernels, about a sixth of each range wide and axis-aligned, are
//!   wider than such a ridge either way. Which one tunes better on a real problem is an
//!   experiment; `examples/tune_beam.rs` can run both.
//!
//! The search space is the unit cube: each parameter is mapped linearly (or by its logarithm)
//! onto `0..=1`, so one bandwidth fits all; integers are rounded only in the values handed out.
//!
//! [`Spsa`] tunes online instead, while something runs: simultaneous perturbation stochastic
//! approximation, for settings whose effect can be measured often but noisily (as the self-play
//! settings of a training run, `examples/train_rubiks.rs`).

use std::fmt;
use std::str::FromStr;

use rand::rngs::StdRng;
use rand::{RngExt, SeedableRng};

/// A tuned parameter: its name and range `low..=high`, searched on a log scale or linearly,
/// rounded to integers or not.
#[derive(Clone, Debug, PartialEq)]
pub struct Param {
    pub name: String,
    pub low: f64,
    pub high: f64,
    pub log: bool,
    pub integer: bool,
}

impl Param {
    /// The parameter `name` from a range `low..high[:log][:int]` (e.g. `64..2048:log:int`).
    pub fn parse(name: &str, range: &str) -> Result<Self, String> {
        let bad = || format!("{name}={range} is not <low>..<high>[:log][:int]");
        let mut parts = range.split(':');
        let (low, high) = parts.next().and_then(|r| r.split_once("..")).ok_or_else(bad)?;
        let (low, high): (f64, f64) = (low.parse().map_err(|_| bad())?, high.parse().map_err(|_| bad())?);
        let (mut log, mut integer) = (false, false);
        for flag in parts {
            match flag {
                "log" => log = true,
                "int" => integer = true,
                _ => return Err(bad()),
            }
        }
        if !low.is_finite() || !high.is_finite() || low >= high || (log && low <= 0.0) {
            return Err(bad());
        }
        Ok(Self { name: name.to_string(), low, high, log, integer })
    }

    fn scale(&self, v: f64) -> f64 {
        if self.log { v.ln() } else { v }
    }

    /// The value at `u` of the unit interval.
    fn value(&self, u: f64) -> f64 {
        let (low, high) = (self.scale(self.low), self.scale(self.high));
        let x = low + u.clamp(0.0, 1.0) * (high - low);
        let v = if self.log { x.exp() } else { x }.clamp(self.low, self.high);
        if self.integer { v.round() } else { v }
    }

    /// Where `value` lies in the unit interval.
    fn unit(&self, value: f64) -> f64 {
        let (low, high) = (self.scale(self.low), self.scale(self.high));
        ((self.scale(value.clamp(self.low, self.high)) - low) / (high - low)).clamp(0.0, 1.0)
    }
}

impl FromStr for Param {
    type Err = String;

    /// `name=low..high[:log][:int]`.
    fn from_str(s: &str) -> Result<Self, String> {
        let (name, range) = s.split_once('=').ok_or_else(|| format!("{s} is not name=<low>..<high>"))?;
        Self::parse(name, range)
    }
}

impl fmt::Display for Param {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}={}..{}{}{}", self.name, self.low, self.high, if self.log { ":log" } else { "" }, if self.integer { ":int" } else { "" })
    }
}

/// A finished trial: the values of the parameters (in [`Tuner::params`] order) and what it
/// achieved, one number per objective, higher is better.
#[derive(Clone, Debug, PartialEq)]
pub struct Trial {
    pub values: Vec<f64>,
    pub objectives: Vec<f64>,
}

impl Trial {
    /// Whether `self` is at least as good as `other` in every objective and better in one.
    pub fn dominates(&self, other: &Trial) -> bool {
        let pairs = || self.objectives.iter().zip(&other.objectives);
        pairs().all(|(a, b)| a >= b) && pairs().any(|(a, b)| a > b)
    }
}

/// How the densities treat the parameters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sampling {
    /// A kernel spans all parameters: a candidate perturbs one trial as a whole.
    Joint,
    /// One density per parameter (the classic TPE): each parameter of a candidate may come from
    /// a different trial.
    Independent,
}

/// Proposes settings by TPE and learns from what they achieved, maximising every objective.
pub struct Tuner {
    params: Vec<Param>,
    objectives: usize,
    startup: usize,
    sampling: Sampling,
    rng: StdRng,
    trials: Vec<Trial>,
}

/// Candidates drawn from the good density per proposal (Optuna's default).
const CANDIDATES: usize = 24;

impl Tuner {
    /// A tuner of `params` for trials with `objectives` objectives; the first `startup` trials
    /// are sampled at random (uniformly in the search space), the rest by TPE.
    pub fn new(params: Vec<Param>, objectives: usize, startup: usize, seed: u64) -> Result<Self, String> {
        if params.is_empty() || objectives == 0 {
            return Err("tuning needs a parameter and an objective".into());
        }
        Ok(Self { params, objectives, startup, sampling: Sampling::Joint, rng: StdRng::seed_from_u64(seed), trials: Vec::new() })
    }

    pub fn with_sampling(mut self, sampling: Sampling) -> Self {
        self.sampling = sampling;
        self
    }

    pub fn params(&self) -> &[Param] {
        &self.params
    }

    pub fn trials(&self) -> &[Trial] {
        &self.trials
    }

    /// The values to try next, in [`Self::params`] order.
    pub fn ask(&mut self) -> Vec<f64> {
        let unit: Vec<f64> = if self.trials.len() < self.startup.max(2) {
            (0..self.params.len()).map(|_| self.rng.random_range(0.0..=1.0)).collect()
        } else {
            let points: Vec<Vec<f64>> = self.trials.iter().map(|t| self.params.iter().zip(&t.values).map(|(p, &v)| p.unit(v)).collect()).collect();
            let good = good_trials(&self.trials);
            let (good_points, bad_points): (Vec<_>, Vec<_>) = points.into_iter().enumerate().partition(|(i, _)| good.contains(i));
            let strip = |v: Vec<(usize, Vec<f64>)>| v.into_iter().map(|(_, p)| p).collect::<Vec<_>>();
            let (l, g) = (Parzen::new(strip(good_points), self.sampling), Parzen::new(strip(bad_points), self.sampling));
            (0..CANDIDATES)
                .map(|_| l.sample(&mut self.rng))
                .map(|x| (l.log_density(&x) - g.log_density(&x), x))
                .max_by(|a, b| a.0.total_cmp(&b.0))
                .expect("candidates")
                .1
        };
        self.params.iter().zip(unit).map(|(p, u)| p.value(u)).collect()
    }

    /// Learns that `values` (in [`Self::params`] order) achieved `objectives` (higher is better).
    pub fn tell(&mut self, values: Vec<f64>, objectives: Vec<f64>) -> Result<(), String> {
        if values.len() != self.params.len() || objectives.len() != self.objectives {
            return Err(format!(
                "{} values and {} objectives for {} parameters and {} objectives",
                values.len(),
                objectives.len(),
                self.params.len(),
                self.objectives
            ));
        }
        if values.iter().chain(&objectives).any(|x| !x.is_finite()) {
            return Err(format!("not finite: {values:?} → {objectives:?}"));
        }
        self.trials.push(Trial { values, objectives });
        Ok(())
    }

    /// The trials no other trial dominates, by their first objective (best first).
    pub fn front(&self) -> Vec<&Trial> {
        let mut front: Vec<&Trial> = fronts(&self.trials).into_iter().next().unwrap_or_default().into_iter().map(|i| &self.trials[i]).collect();
        front.sort_by(|a, b| b.objectives[0].total_cmp(&a.objectives[0]));
        front
    }
}

/// How many of `n` trials count as good (Optuna's default: a tenth, at most 25).
fn good_count(n: usize) -> usize {
    n.div_ceil(10).clamp(1, 25)
}

/// The indices of the good trials: the best fronts, the last one by crowding distance.
fn good_trials(trials: &[Trial]) -> Vec<usize> {
    let wanted = good_count(trials.len());
    let mut good = Vec::with_capacity(wanted);
    for front in fronts(trials) {
        if good.len() + front.len() <= wanted {
            good.extend(front);
        } else {
            let distance = crowding(trials, &front);
            let mut order: Vec<usize> = (0..front.len()).collect();
            order.sort_by(|&a, &b| distance[b].total_cmp(&distance[a]));
            good.extend(order.into_iter().take(wanted - good.len()).map(|k| front[k]));
        }
        if good.len() == wanted {
            break;
        }
    }
    good
}

/// The trials sorted into fronts by non-dominated sorting: the first front is dominated by none,
/// the second only by the first, and so on.
fn fronts(trials: &[Trial]) -> Vec<Vec<usize>> {
    let n = trials.len();
    let mut dominated_by = vec![0usize; n];
    let mut dominates: Vec<Vec<usize>> = vec![Vec::new(); n];
    for i in 0..n {
        for j in 0..n {
            if trials[i].dominates(&trials[j]) {
                dominates[i].push(j);
                dominated_by[j] += 1;
            }
        }
    }
    let mut fronts = Vec::new();
    let mut current: Vec<usize> = (0..n).filter(|&i| dominated_by[i] == 0).collect();
    while !current.is_empty() {
        let mut next = Vec::new();
        for &i in &current {
            for &j in &dominates[i] {
                dominated_by[j] -= 1;
                if dominated_by[j] == 0 {
                    next.push(j);
                }
            }
        }
        fronts.push(std::mem::replace(&mut current, next));
    }
    fronts
}

/// NSGA-II's crowding distance of each trial of `front`: how far its neighbours lie in each
/// objective, relative to the front's range; the ends are infinitely far.
fn crowding(trials: &[Trial], front: &[usize]) -> Vec<f64> {
    let mut distance = vec![0.0; front.len()];
    for m in 0..trials[front[0]].objectives.len() {
        let value = |k: usize| trials[front[k]].objectives[m];
        let mut order: Vec<usize> = (0..front.len()).collect();
        order.sort_by(|&a, &b| value(a).total_cmp(&value(b)));
        let range = value(order[order.len() - 1]) - value(order[0]);
        distance[order[0]] = f64::INFINITY;
        distance[order[order.len() - 1]] = f64::INFINITY;
        if range > 0.0 {
            for w in order.windows(3) {
                distance[w[1]] += (value(w[2]) - value(w[0])) / range;
            }
        }
    }
    distance
}

/// A Parzen estimator over the unit cube: a truncated Gaussian kernel at each point plus a broad
/// prior kernel at the centre (so no region has density 0), with Scott's-rule bandwidth.
struct Parzen {
    points: Vec<Vec<f64>>,
    sigma: f64,
    sampling: Sampling,
}

/// Bandwidth of the prior kernel at the centre of the cube (Optuna's: the whole range).
const PRIOR_SIGMA: f64 = 1.0;

impl Parzen {
    fn new(mut points: Vec<Vec<f64>>, sampling: Sampling) -> Self {
        let dims = points.first().map_or(1, Vec::len);
        let n = points.len() + 1;
        let sigma = (0.2 * (n as f64).powf(-1.0 / (dims as f64 + 4.0))).max(0.01);
        // The prior is the last kernel, with its own bandwidth.
        points.push(vec![0.5; dims]);
        Self { points, sigma, sampling }
    }

    fn kernel_sigma(&self, k: usize) -> f64 {
        if k + 1 == self.points.len() { PRIOR_SIGMA } else { self.sigma }
    }

    /// A sample: with joint kernels one kernel for all dimensions, else one per dimension.
    fn sample(&self, rng: &mut StdRng) -> Vec<f64> {
        let dims = self.points[0].len();
        let joint = rng.random_range(0..self.points.len());
        (0..dims)
            .map(|d| {
                let k = match self.sampling {
                    Sampling::Joint => joint,
                    Sampling::Independent => rng.random_range(0..self.points.len()),
                };
                truncated_normal(self.points[k][d], self.kernel_sigma(k), rng)
            })
            .collect()
    }

    fn log_density(&self, x: &[f64]) -> f64 {
        let kernels = self.points.len() as f64;
        let kernel = |k: usize, d: usize| truncated_normal_pdf(x[d], self.points[k][d], self.kernel_sigma(k));
        let density = match self.sampling {
            Sampling::Joint => (0..self.points.len()).map(|k| (0..x.len()).map(|d| kernel(k, d)).product::<f64>()).sum::<f64>() / kernels,
            Sampling::Independent => (0..x.len()).map(|d| (0..self.points.len()).map(|k| kernel(k, d)).sum::<f64>() / kernels).product(),
        };
        density.max(f64::MIN_POSITIVE).ln()
    }
}

/// A sample of the normal distribution `N(mean, sigma)` truncated to `0..=1`.
fn truncated_normal(mean: f64, sigma: f64, rng: &mut StdRng) -> f64 {
    // Inverse transform within the truncated range of the CDF.
    let (a, b) = (normal_cdf((0.0 - mean) / sigma), normal_cdf((1.0 - mean) / sigma));
    let p = a + rng.random_range(0.0..1.0) * (b - a);
    (mean + sigma * normal_quantile(p.clamp(1e-12, 1.0 - 1e-12))).clamp(0.0, 1.0)
}

fn truncated_normal_pdf(x: f64, mean: f64, sigma: f64) -> f64 {
    let z = (x - mean) / sigma;
    let mass = normal_cdf((1.0 - mean) / sigma) - normal_cdf((0.0 - mean) / sigma);
    (-0.5 * z * z).exp() / (sigma * (2.0 * std::f64::consts::PI).sqrt() * mass.max(1e-300))
}

fn normal_cdf(z: f64) -> f64 {
    0.5 * (1.0 + erf(z / std::f64::consts::SQRT_2))
}

/// The error function (Abramowitz & Stegun 7.1.26, error below 1.5e-7).
fn erf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let poly = t * (0.254_829_592 + t * (-0.284_496_736 + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
    (1.0 - poly * (-x * x).exp()).copysign(x)
}

/// The standard normal quantile (Acklam's rational approximation, relative error below 1.2e-9).
fn normal_quantile(p: f64) -> f64 {
    const A: [f64; 6] = [-3.969683028665376e1, 2.209460984245205e2, -2.759285104469687e2, 1.38357751867269e2, -3.066479806614716e1, 2.506628277459239];
    const B: [f64; 5] = [-5.447609879822406e1, 1.615858368580409e2, -1.556989798598866e2, 6.680131188771972e1, -1.328068155288572e1];
    const C: [f64; 6] = [-7.784894002430293e-3, -3.223964580411365e-1, -2.400758277161838, -2.549732539343734, 4.374664141464968, 2.938163982698783];
    const D: [f64; 4] = [7.784695709041462e-3, 3.224671290700398e-1, 2.445134137142996, 3.754408661907416];
    let tail = |q: f64| (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5]) / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0);
    if p < 0.02425 {
        tail((-2.0 * p.ln()).sqrt())
    } else if p > 1.0 - 0.02425 {
        -tail((-2.0 * (1.0 - p).ln()).sqrt())
    } else {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    }
}

/// Online tuning by simultaneous perturbation stochastic approximation (SPSA, as chess engines
/// tune their search): around a centre in the unit cube, each round tries pairs of settings
/// `centre ± sigma × Δ`, `Δ` a random sign per parameter, measures each setting's yield (higher is
/// better, e.g. solved cubes per simulation), and estimates the gradient from them. A pair's
/// yields count as their relative difference `(y+ - y-) / (y+ + y-)`, so the rate does not depend
/// on the yield's scale.
///
/// Noisy yields would make the centre wander at random, so it moves only on evidence: by `rate`
/// times the mean gradient of the last [`Spsa::WINDOW`] rounds, in each parameter whose mean is
/// more than twice its standard error away from 0.
pub struct Spsa {
    pub params: Vec<Param>,
    center: Vec<f64>,
    pub sigma: f64,
    pub rate: f64,
    /// The gradient estimates of the last rounds, newest last.
    gradients: std::collections::VecDeque<Vec<f64>>,
    rng: StdRng,
}

/// A setting to try: the parameter values (in [`Spsa::params`] order), and the perturbation it
/// came from, `centre + sign × sigma × direction`.
#[derive(Clone, Debug, PartialEq)]
pub struct SpsaArm {
    pub values: Vec<f64>,
    direction: Vec<f64>,
    sign: f64,
}

impl Spsa {
    /// Starts at `start` (one value per parameter).
    pub fn new(params: Vec<Param>, start: &[f64], sigma: f64, rate: f64, seed: u64) -> Self {
        assert_eq!(params.len(), start.len(), "a start value per parameter");
        let center = params.iter().zip(start).map(|(p, &v)| p.unit(v)).collect();
        Self { params, center, sigma, rate, gradients: Default::default(), rng: StdRng::seed_from_u64(seed) }
    }

    /// Rounds whose gradient estimates the centre's moves average.
    pub const WINDOW: usize = 10;

    /// The centre's parameter values.
    pub fn center(&self) -> Vec<f64> {
        self.params.iter().zip(&self.center).map(|(p, &u)| p.value(u)).collect()
    }

    /// Moves parameter `i`'s centre to `value`.
    pub fn set_center(&mut self, i: usize, value: f64) {
        self.center[i] = self.params[i].unit(value);
    }

    /// `pairs` pairs of settings to try, each pair's two next to each other.
    pub fn arms(&mut self, pairs: usize) -> Vec<SpsaArm> {
        let mut arms = Vec::with_capacity(2 * pairs);
        for _ in 0..pairs {
            let direction: Vec<f64> = self.center.iter().map(|_| if self.rng.random_bool(0.5) { 1.0 } else { -1.0 }).collect();
            for sign in [1.0, -1.0] {
                let values = (self.params.iter().zip(&self.center).zip(&direction))
                    .map(|((p, &u), &d)| p.value(u + sign * self.sigma * d))
                    .collect();
                arms.push(SpsaArm { values, direction: direction.clone(), sign });
            }
        }
        arms
    }

    /// Learns from `arms` (from [`Self::arms`]) having yielded `yields`, and moves the centre where
    /// the evidence suffices; returns the step in the unit cube.
    pub fn tell(&mut self, arms: &[SpsaArm], yields: &[f64]) -> Vec<f64> {
        assert_eq!(arms.len(), yields.len(), "a yield per arm");
        let mut gradient = vec![0.0; self.center.len()];
        let pairs = arms.len() / 2;
        for ([first, _], &[a, b]) in arms.as_chunks::<2>().0.iter().zip(yields.as_chunks::<2>().0) {
            let (plus, minus) = if first.sign > 0.0 { (a, b) } else { (b, a) };
            let difference = if plus + minus > 0.0 { (plus - minus) / (plus + minus) } else { 0.0 };
            for (g, d) in gradient.iter_mut().zip(&first.direction) {
                *g += difference * d / pairs as f64;
            }
        }
        if self.gradients.len() == Self::WINDOW {
            self.gradients.pop_front();
        }
        self.gradients.push_back(gradient);
        let n = self.gradients.len() as f64;
        let step: Vec<f64> = (0..self.center.len())
            .map(|i| {
                let mean = self.gradients.iter().map(|g| g[i]).sum::<f64>() / n;
                let variance = self.gradients.iter().map(|g| (g[i] - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
                let significant = n >= 3.0 && mean.abs() > 2.0 * (variance / n).sqrt();
                if significant { self.rate * mean } else { 0.0 }
            })
            .collect();
        for (u, s) in self.center.iter_mut().zip(&step) {
            *u = (*u + s).clamp(0.0, 1.0);
        }
        step
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tune(params: &[&str], objectives: usize, sampling: Sampling, seed: u64, n: usize, f: impl Fn(&[f64]) -> Vec<f64>) -> Tuner {
        let params = params.iter().map(|p| p.parse().unwrap()).collect();
        let mut tuner = Tuner::new(params, objectives, 10, seed).unwrap().with_sampling(sampling);
        for _ in 0..n {
            let values = tuner.ask();
            let achieved = f(&values);
            tuner.tell(values, achieved).unwrap();
        }
        tuner
    }

    #[test]
    fn params_parse_and_map_the_unit_interval() {
        let width: Param = "width=64..2048:log:int".parse().unwrap();
        assert_eq!(width, Param { name: "width".into(), low: 64.0, high: 2048.0, log: true, integer: true });
        assert_eq!(width.to_string(), "width=64..2048:log:int");
        assert_eq!((width.value(0.0), width.value(0.5), width.value(1.0)), (64.0, 362.0, 2048.0), "log scale, rounded");
        assert_eq!(width.value(width.unit(300.0)), 300.0);
        assert_eq!(width.unit(1e6), 1.0, "values are kept in range");
        for bad in ["width=64", "width=2..1", "width=0..10:log", "width=1..2:sqrt", "1..2"] {
            assert!(bad.parse::<Param>().is_err(), "{bad}");
        }
    }

    #[test]
    fn the_normal_helpers_are_accurate() {
        for (z, cdf) in [(-1.96, 0.024_997_9), (0.0, 0.5), (1.0, 0.841_344_7), (2.5, 0.993_790_3)] {
            assert!((normal_cdf(z) - cdf).abs() < 1e-6, "Φ({z})");
            assert!((normal_quantile(cdf) - z).abs() < 1e-5, "Φ⁻¹({cdf})");
        }
        let mut rng = StdRng::seed_from_u64(1);
        let samples: Vec<f64> = (0..20_000).map(|_| truncated_normal(0.9, 0.3, &mut rng)).collect();
        assert!(samples.iter().all(|x| (0.0..=1.0).contains(x)));
        // The density integrates to 1 over the unit interval.
        let integral: f64 = (0..1000).map(|i| truncated_normal_pdf((i as f64 + 0.5) / 1000.0, 0.9, 0.3) / 1000.0).sum();
        assert!((integral - 1.0).abs() < 1e-3, "{integral}");
    }

    #[test]
    fn fronts_sort_by_dominance_and_crowding_prefers_the_ends() {
        let trial = |a: f64, b: f64| Trial { values: vec![], objectives: vec![a, b] };
        let trials = [trial(1.0, 5.0), trial(3.0, 3.0), trial(5.0, 1.0), trial(2.0, 2.0), trial(2.5, 1.5), trial(1.0, 1.0)];
        assert_eq!(fronts(&trials), vec![vec![0, 1, 2], vec![3, 4], vec![5]]);
        assert!(trials[1].dominates(&trials[3]) && !trials[0].dominates(&trials[2]));
        let d = crowding(&trials, &[0, 1, 2]);
        assert!(d[0].is_infinite() && d[2].is_infinite() && d[1].is_finite());
        // Of 6 trials one is good: the first front's best spread, an end.
        assert!([0, 2].contains(&good_trials(&trials)[0]));
    }

    #[test]
    fn the_trials_gather_around_the_optimum() {
        let objective = |v: &[f64]| vec![-((v[0] - 1.5).powi(2) + (v[1].log10() - 1.0).powi(2))];
        let tuner = tune(&["x=-5..5", "y=0.01..100:log"], 1, Sampling::Joint, 1, 80, objective);
        let best = tuner.front()[0];
        assert!((best.values[0] - 1.5).abs() < 0.5 && (best.values[1].log10() - 1.0).abs() < 0.5, "{best:?}");
        let mean = |t: &[Trial]| t.iter().map(|t| t.objectives[0]).sum::<f64>() / t.len() as f64;
        assert!(mean(&tuner.trials()[60..]) > mean(&tuner.trials()[..10]), "later trials lie nearer to the optimum");
        let mut tuner = tuner;
        assert!(tuner.tell(vec![0.0], vec![0.0]).is_err() && tuner.tell(vec![0.0, 1.0], vec![0.0, 0.0]).is_err());
        assert!(tuner.tell(vec![0.0, 1.0], vec![f64::NAN]).is_err());
    }

    #[test]
    fn joint_kernels_keep_a_trials_values_together() {
        let points = vec![vec![0.2, 0.8], vec![0.8, 0.2]];
        let mut rng = StdRng::seed_from_u64(1);
        // The share of samples near the diagonal x = y, between the two points: off it for whole
        // trials, often on it when each value comes from a different trial.
        let mut mixed = |sampling| {
            let parzen = Parzen::new(points.clone(), sampling);
            (0..4000).map(|_| parzen.sample(&mut rng)).filter(|x| (x[0] - x[1]).abs() < 0.2 && (x[0] - 0.5).abs() > 0.2).count() as f64 / 4000.0
        };
        let (joint, independent) = (mixed(Sampling::Joint), mixed(Sampling::Independent));
        assert!(joint < 0.5 * independent, "joint {joint} vs independent {independent}");
    }

    /// Distance from the peak of a narrow ridge along the diagonals of two parameter pairs, which
    /// rises to its peak at `x = y = 0.7`, `z = w = 0.3`.
    fn ridge(v: &[f64]) -> Vec<f64> {
        vec![-(200.0 * ((v[0] - v[1]).powi(2) + (v[2] - v[3]).powi(2)) + (v[0] + v[1] - 1.4).powi(2) + (v[2] + v[3] - 0.6).powi(2))]
    }

    #[test]
    fn both_samplings_climb_a_ridge_far_better_than_random() {
        let params = ["x=0..1", "y=0..1", "z=0..1", "w=0..1"];
        // The median over seeds of the distance of the best trial after 80 (0 is the peak).
        let median = |trials: &dyn Fn(u64) -> Tuner| {
            let mut gaps: Vec<f64> = (1..=9).map(|seed| -trials(seed).front()[0].objectives[0]).collect();
            gaps.sort_by(f64::total_cmp);
            gaps[4]
        };
        let random = median(&|seed| tune(&params, 1, Sampling::Joint, seed, 0, ridge).with_random_trials(80, ridge));
        for sampling in [Sampling::Joint, Sampling::Independent] {
            let gap = median(&|seed| tune(&params, 1, sampling, seed, 80, ridge));
            assert!(gap < 0.5 * random, "{sampling:?}: {gap} vs random {random}");
        }
    }

    #[test]
    fn two_objectives_find_their_front() {
        // ZDT1 with two parameters, both objectives minimised (so negated): the front is y = 0,
        // f2 = 1 - √f1 for f1 in 0..=1.
        let zdt1 = |v: &[f64]| {
            let g = 1.0 + 9.0 * v[1];
            vec![-v[0], -g * (1.0 - (v[0] / g).sqrt())]
        };
        // Mean distance of a front above the true one, and the share of 0..=1 its f1 spans.
        let quality = |tuner: &Tuner| {
            let front = tuner.front();
            let gap = front.iter().map(|t| -t.objectives[1] - (1.0 - (-t.objectives[0]).sqrt())).sum::<f64>() / front.len() as f64;
            let f1: Vec<f64> = front.iter().map(|t| -t.objectives[0]).collect();
            (gap, f1.iter().cloned().fold(0.0, f64::max) - f1.iter().cloned().fold(1.0, f64::min))
        };
        let (gap, span) = quality(&tune(&["f1=0..1", "y=0..1"], 2, Sampling::Joint, 3, 80, zdt1));
        let (random_gap, _) = quality(&tune(&["f1=0..1", "y=0..1"], 2, Sampling::Joint, 3, 0, zdt1).with_random_trials(80, zdt1));
        assert!(gap < 0.5 * random_gap && span > 0.7, "gap {gap} vs random {random_gap}, span {span}");
    }

    impl Tuner {
        /// Adds `n` uniformly random trials of `f`: the baseline TPE has to beat.
        fn with_random_trials(mut self, n: usize, f: impl Fn(&[f64]) -> Vec<f64>) -> Self {
            self.startup = usize::MAX;
            for _ in 0..n {
                let values = self.ask();
                let achieved = f(&values);
                self.tell(values, achieved).unwrap();
            }
            self
        }
    }

    /// SPSA climbs a noisy yield to its peak, from far away, in each parameter at once.
    #[test]
    fn spsa_finds_the_peak_of_a_noisy_yield() {
        let params: Vec<Param> = ["sims=16..1024:log:int", "c=0.5..4:log", "eps=0..0.5"].iter().map(|p| p.parse().unwrap()).collect();
        let peak = [0.7, 0.3, 0.5];
        let mut spsa = Spsa::new(params, &[16.0, 4.0, 0.0], 0.1, 0.3, 1);
        let mut noise = StdRng::seed_from_u64(2);
        for _ in 0..400 {
            let arms = spsa.arms(2);
            let yields: Vec<f64> = arms
                .iter()
                .map(|arm| {
                    let distance: f64 = arm.values.iter().zip(&spsa.params).zip(peak).map(|((&v, p), c)| (p.unit(v) - c).powi(2)).sum();
                    (1.0 - distance).max(0.0) * (1.0 + 0.2 * (noise.random::<f64>() - 0.5))
                })
                .collect();
            spsa.tell(&arms, &yields);
        }
        for ((p, v), c) in spsa.params.iter().zip(spsa.center()).zip(peak) {
            assert!((p.unit(v) - c).abs() < 0.1, "{} at {v}, peak at {:.0}", p.name, p.value(c));
        }
    }

    /// With equal settings (sigma 0) the centre moves only by noise: an A/A check.
    #[test]
    fn spsa_does_not_drift_on_equal_settings() {
        let params: Vec<Param> = vec!["c=0.5..4:log".parse().unwrap()];
        let mut spsa = Spsa::new(params, &[1.5], 0.0, 0.3, 3);
        let mut noise = StdRng::seed_from_u64(4);
        for _ in 0..400 {
            let arms = spsa.arms(2);
            assert!(arms.iter().all(|a| a.values == spsa.center()), "equal settings");
            let yields: Vec<f64> = arms.iter().map(|_| 1.0 + 0.2 * (noise.random::<f64>() - 0.5)).collect();
            spsa.tell(&arms, &yields);
        }
        assert!((spsa.center()[0] / 1.5).ln().abs() < 0.25, "drifted to {}", spsa.center()[0]);
    }
}
