//! Poisson–Boltzmann (mean-field) reference for the slit.
//!
//! Same walls and counterions as the simulation, but no ion–ion correlations, so the
//! difference to MC isolates them. Counterions only (no co-ions), as in the simulation.
//! Exchange equilibrium holds locally: c_Ca(z) / c_Na(z)² = K' everywhere, because the
//! electrostatic terms cancel in μ_Ca − 2μ_Na.

const GRID: usize = 2000;

/// Mean-field profiles on the half gap 0 ≤ z ≤ a (symmetric about the midplane).
pub struct PbSolution {
    half_gap: f64,
    n: f64,       // midplane Na⁺ density, Å⁻³
    k: f64,       // c_Ca/c_Na², Å³
    u: Vec<f64>,  // −βeψ at z = i·a/GRID; densities follow from it, so exchange equilibrium stays exact
    na: Vec<f64>, // number densities on the same grid
    ca: Vec<f64>,
}

impl PbSolution {
    /// `bjerrum` [Å]; `sigma` = wall charge [e/Å²]; `half_gap` = a [Å];
    /// `k_exchange` = c_Ca/c_Na² in number densities [Å³] (0 = Na⁺ only).
    pub fn solve(bjerrum: f64, sigma: f64, half_gap: f64, k_exchange: f64) -> Option<Self> {
        // Gauss: field at the wall fixed by σ. With u = −βeψ (0 at midplane),
        // c_Na = n·e^u, c_Ca = K'·n²·e^{2u}, u'' = 4π l_B (c_Na + 2 c_Ca).
        // u'(a) rises monotonically with the midplane density n, so bisect on ln n.
        let target = 4.0 * std::f64::consts::PI * bjerrum * sigma;
        let shoot = |n: f64| integrate(bjerrum, half_gap, k_exchange, n, false).map(|(slope, _)| slope);
        let (mut lo, mut hi) = (1e-30_f64.ln(), 0.0_f64); // n ∈ [1e-30, 1] Å⁻³
        for _ in 0..60 { // ln-range 69 / 2⁶⁰ is below f64 resolution
            let mid = 0.5 * (lo + hi);
            match shoot(mid.exp()) {
                Some(slope) if slope < target => lo = mid,
                _ => hi = mid, // overshoot, or u diverged (density far too high)
            }
        }
        let n = (0.5 * (lo + hi)).exp();
        let (_, u) = integrate(bjerrum, half_gap, k_exchange, n, true)?;
        let mut s = Self { half_gap, n, k: k_exchange, u, na: Vec::new(), ca: Vec::new() };
        (s.na, s.ca) = s.u.iter().map(|&u| s.densities(u)).unzip();
        Some(s)
    }

    /// Closed slit: solve for the K' whose mean Ca²⁺ charge fraction is `ca_fraction`.
    /// The fraction rises monotonically and smoothly with ln K', so Illinois regula falsi
    /// converges in ~10 solves where bisection needs ~45; scans solve this per curve point.
    pub fn solve_fraction(bjerrum: f64, sigma: f64, half_gap: f64, ca_fraction: f64) -> Option<Self> {
        if ca_fraction <= 0.0 {
            return Self::solve(bjerrum, sigma, half_gap, 0.0);
        }
        let solve = |ln_k: f64| Self::solve(bjerrum, sigma, half_gap, ln_k.exp());
        let residual = |s: &Self| {
            let (na, ca) = s.mean();
            2.0 * ca / (na + 2.0 * ca) - ca_fraction
        };
        // K' in Å³; the ends are ≈ pure Na⁺ and pure Ca²⁺, so they bracket any 0 < x < 1.
        let (mut a, mut b) = (1e-10_f64.ln(), 1e15_f64.ln());
        let (mut fa, mut fb) = (residual(&solve(a)?), residual(&solve(b)?));
        if fb <= 0.0 {
            return solve(b); // x ≈ 1: as much Ca²⁺ as the bracket allows
        }
        let mut best = solve(a)?;
        let mut side = 0;
        for _ in 0..60 {
            let c = b - fb * (b - a) / (fb - fa);
            let s = solve(c)?;
            let fc = residual(&s);
            best = s;
            if fc.abs() < 1e-9 {
                break;
            }
            // Keep the root bracketed; halve the stale end's weight so it cannot stall.
            if fc * fb < 0.0 {
                (a, fa) = (b, fb);
                side = 0;
            } else if side == 1 {
                fa *= 0.5;
            } else {
                side = 1;
            }
            (b, fb) = (c, fc);
        }
        Some(best)
    }

    /// c_Ca/c_Na² in number densities [Å³]: the exchange constant this slit is in equilibrium with.
    pub fn exchange_constant(&self) -> f64 {
        self.k
    }

    fn densities(&self, u: f64) -> (f64, f64) {
        (self.n * u.exp(), self.k * self.n * self.n * (2.0 * u).exp())
    }

    /// (c_Na, c_Ca) in Å⁻³ at position z, measured from the midplane.
    pub fn at(&self, z: f64) -> (f64, f64) {
        let x = (z.abs() / self.half_gap).min(1.0) * GRID as f64;
        let i = (x as usize).min(GRID - 1);
        let t = x - i as f64;
        self.densities(self.u[i] * (1.0 - t) + self.u[i + 1] * t)
    }

    /// Midplane total density [Å⁻³]; equals p/kT in mean field (no field at the midplane).
    pub fn pressure(&self) -> f64 {
        self.na[0] + self.ca[0]
    }

    /// Volume-averaged (c_Na, c_Ca) over the slit [Å⁻³].
    pub fn mean(&self) -> (f64, f64) {
        (grid_average(&self.na), grid_average(&self.ca))
    }
}

/// RK4 from the midplane; returns u'(a) and, if `keep`, u on the grid. None if u diverges.
fn integrate(bjerrum: f64, a: f64, k: f64, n: f64, keep: bool) -> Option<(f64, Vec<f64>)> {
    let four_pi_lb = 4.0 * std::f64::consts::PI * bjerrum;
    let rhs = |u: f64| four_pi_lb * (n * u.exp() + 2.0 * k * n * n * (2.0 * u).exp());
    let h = a / GRID as f64;
    let (mut u, mut v) = (0.0_f64, 0.0_f64);
    let mut out = if keep { Vec::with_capacity(GRID + 1) } else { Vec::new() };
    if keep {
        out.push(u);
    }
    for _ in 0..GRID {
        let (k1u, k1v) = (v, rhs(u));
        let (k2u, k2v) = (v + 0.5 * h * k1v, rhs(u + 0.5 * h * k1u));
        let (k3u, k3v) = (v + 0.5 * h * k2v, rhs(u + 0.5 * h * k2u));
        let (k4u, k4v) = (v + h * k3v, rhs(u + h * k3u));
        u += h / 6.0 * (k1u + 2.0 * k2u + 2.0 * k3u + k4u);
        v += h / 6.0 * (k1v + 2.0 * k2v + 2.0 * k3v + k4v);
        if !(u.is_finite() && v.is_finite()) || u > 300.0 {
            return None;
        }
        if keep {
            out.push(u);
        }
    }
    Some((v, out))
}

/// Simpson average of grid values over the half gap (GRID is even); trapezoid's O(h²)
/// error was visible in the charge balance.
fn grid_average(v: &[f64]) -> f64 {
    let weighted: f64 = v[1..GRID].iter().enumerate().map(|(i, x)| if i % 2 == 0 { 4.0 * x } else { 2.0 * x }).sum();
    (v[0] + v[GRID] + weighted) / (3.0 * GRID as f64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    // Single valence z: c(x) = c0/cos²(Kx), K² = 2π l_B z² c0, K·tan(Ka) = 2π l_B z σ.
    // Choosing Ka = π/4 (tan = 1) makes c0 and σ closed-form.
    const LB: f64 = 7.0;
    const A: f64 = 10.0;
    const K: f64 = PI / 40.0;

    fn rel(a: f64, b: f64) -> f64 {
        ((a - b) / b).abs()
    }

    #[test]
    fn monovalent_matches_analytic() {
        let sigma = K / (2.0 * PI * LB);
        let c0 = K * K / (2.0 * PI * LB);
        let pb = PbSolution::solve(LB, sigma, A, 0.0).unwrap();
        assert!(rel(pb.pressure(), c0) < 1e-6, "c0 {} vs {}", pb.pressure(), c0);
        // At the wall cos²(π/4) = 1/2, so contact density is 2·c0.
        assert!(rel(pb.at(A).0, 2.0 * c0) < 1e-6);
        assert!(rel(pb.at(-A / 2.0).0, c0 / (K * A / 2.0).cos().powi(2)) < 1e-6);
        assert_eq!(pb.mean().1, 0.0, "no Ca²⁺ when K' = 0");
    }

    #[test]
    fn divalent_limit_matches_analytic() {
        let sigma = K / (2.0 * PI * LB * 2.0);
        let c0 = K * K / (2.0 * PI * LB * 4.0);
        let pb = PbSolution::solve(LB, sigma, A, 1e12).unwrap();
        let (_, ca0) = pb.at(0.0);
        assert!(rel(ca0, c0) < 1e-3, "c0 {ca0} vs {c0}");
        let (na, ca) = pb.mean();
        assert!(na < 1e-3 * 2.0 * ca, "Na⁺ should be negligible");
    }

    #[test]
    fn mixture_neutralizes_wall() {
        let sigma = 0.014;
        let pb = PbSolution::solve(LB, sigma, A, 50.0).unwrap();
        let (na, ca) = pb.mean();
        // Counterion charge per wall area over the half gap equals σ.
        let err = rel((na + 2.0 * ca) * A, sigma);
        assert!(err < 1e-6, "charge error {err:e}");
        assert!(na > ca * 0.05 && 2.0 * ca > na * 0.05, "expected a genuine mixture: Na {na:e}, Ca {ca:e}");
    }
}
