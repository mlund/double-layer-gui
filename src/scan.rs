//! Parameter scan: a sequence of simulation runs over one input, with a Poisson–Boltzmann
//! curve for comparison.

use crate::sim::{pb_summary, Derived, Inputs, PbSummary, Sim, Summary};

const PB_CURVE_POINTS: usize = 40;

#[derive(Clone, Copy, PartialEq)]
pub enum ScanVariable {
    /// Plate separation 2a [Å].
    Separation,
    /// Surface charge density σ [e/Å²].
    Sigma,
}

#[derive(Clone, PartialEq)]
pub struct ScanSpec {
    pub variable: ScanVariable,
    pub from: f64,
    pub to: f64,
    pub points: usize,
    /// All other inputs, including sweeps per point.
    pub base: Inputs,
}

/// One finished point: the scanned value and the run's results.
pub struct ScanPoint {
    pub x: f64,
    pub summary: Summary,
}

pub struct Scan {
    spec: ScanSpec,
    points: Vec<ScanPoint>,
    current: Option<(f64, Sim)>,
    pb_curve: Vec<(f64, PbSummary)>,
}

impl Scan {
    pub fn new(spec: ScanSpec) -> Self {
        let mut scan = Self { spec, points: Vec::new(), current: None, pb_curve: Vec::new() };
        scan.pb_curve = scan.solve_pb_curve();
        scan
    }

    /// Run up to `max_sweeps` sweeps, moving on to the next point whenever one finishes.
    pub fn advance(&mut self, max_sweeps: usize) -> anyhow::Result<()> {
        let mut budget = max_sweeps;
        while budget > 0 && !self.is_finished() {
            let (_, sim) = match self.current.as_mut() {
                Some(current) => current,
                None => {
                    let x = self.requested(self.points.len());
                    self.current.insert((x, Sim::build(&self.inputs_at(x))?))
                }
            };
            let before = sim.steps_done;
            let done = sim.advance(budget)?;
            budget -= sim.steps_done - before;
            if done {
                let summary = sim.summary();
                // Report what was simulated: σ is rounded to a whole number of ions.
                let x = match self.spec.variable {
                    ScanVariable::Separation => 2.0 * summary.half_gap,
                    ScanVariable::Sigma => summary.sigma_eff,
                };
                let point = ScanPoint { x, summary };
                self.points.push(point);
                self.current = None;
            }
        }
        Ok(())
    }

    pub fn spec(&self) -> &ScanSpec {
        &self.spec
    }

    pub fn is_finished(&self) -> bool {
        self.points.len() >= self.spec.points
    }

    /// Fraction of all sweeps done, 0..=1.
    pub fn progress(&self) -> f64 {
        let per_point = self.spec.base.n_sweeps.max(1) as f64;
        let current = self.current.as_ref().map_or(0, |(_, sim)| sim.steps_done) as f64;
        (self.points.len() as f64 * per_point + current) / (self.spec.points.max(1) as f64 * per_point)
    }

    pub fn points(&self) -> &[ScanPoint] {
        &self.points
    }

    /// Finished points as CSV (plain ASCII for spreadsheets); missing values are empty.
    pub fn csv(&self) -> String {
        let b = &self.spec.base;
        let x_name = match self.spec.variable {
            ScanVariable::Separation => "2a_A",
            ScanVariable::Sigma => "sigma_eff_e_per_A2",
        };
        let mut out = format!(
            "# double-layer-gui {} scan: Lxy={} A, sigma={} e/A2, 2a={} A, {}, sweeps/point={}\n\
             {x_name},samples,p_ideal_mM,p_ideal_err,p_corr_mM,p_corr_err,p_osm_mM,p_osm_err,Na_mM,Ca_mM,\
             Ca_charge_fraction,K_sel,PB_p_mM,PB_Na_mM,PB_Ca_mM,PB_Ca_charge_fraction,PB_K_sel\n",
            env!("CARGO_PKG_VERSION"),
            b.lxy,
            b.sigma,
            b.lz,
            // Separation scans simulate one rounded composition; σ scans re-round per point.
            match self.spec.variable {
                ScanVariable::Separation => Derived::from(b).composition,
                ScanVariable::Sigma => b.composition(),
            }
            .describe(),
            b.n_sweeps,
        );
        let num = |v: Option<f64>| v.map_or(String::new(), |v| format!("{v:.6}"));
        let pair = |v: Option<(f64, f64)>| format!("{},{}", num(v.map(|v| v.0)), num(v.map(|v| v.1)));
        for p in &self.points {
            let s = &p.summary;
            let pb = s.pb;
            out.push_str(&format!(
                "{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
                p.x,
                s.samples,
                pair(s.p_ideal),
                pair(s.p_corr),
                pair(s.p_osm),
                num(s.na_mm),
                num(s.ca_mm),
                num(s.ca_fraction),
                num(s.selectivity),
                num(pb.map(|p| p.p)),
                num(pb.map(|p| p.na_mm)),
                num(pb.map(|p| p.ca_mm)),
                num(pb.map(|p| p.ca_fraction)),
                num(pb.map(|p| p.selectivity)),
            ));
        }
        out
    }

    /// Smooth PB comparison curve over the scan range (MC-free, computed once).
    pub fn pb_curve(&self) -> &[(f64, PbSummary)] {
        &self.pb_curve
    }

    fn requested(&self, i: usize) -> f64 {
        linspace(self.spec.from, self.spec.to, self.spec.points, i)
    }

    fn solve_pb_curve(&self) -> Vec<(f64, PbSummary)> {
        (0..PB_CURVE_POINTS)
            .filter_map(|i| {
                let x = linspace(self.spec.from, self.spec.to, PB_CURVE_POINTS, i);
                let inp = self.inputs_at(x);
                // Separation scans keep the simulated (ion-rounded) σ and composition, as the MC
                // points do; σ scans use the requested values for a smooth curve.
                let (sigma, composition) = match self.spec.variable {
                    ScanVariable::Separation => {
                        let d = Derived::from(&inp);
                        (d.sigma_eff, d.composition)
                    }
                    ScanVariable::Sigma => (x, inp.composition()),
                };
                pb_summary(composition, sigma, inp.lz / 2.0).map(|pb| (x, pb))
            })
            .collect()
    }

    fn inputs_at(&self, x: f64) -> Inputs {
        let mut inp = self.spec.base.clone();
        match self.spec.variable {
            ScanVariable::Separation => inp.lz = x,
            ScanVariable::Sigma => inp.sigma = x,
        }
        inp
    }
}

/// i-th of n evenly spaced values from `from` to `to` inclusive (n = 1 gives `from`).
fn linspace(from: f64, to: f64, n: usize, i: usize) -> f64 {
    let last = n.max(2) - 1;
    from + (to - from) * i as f64 / last as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::{Exchange, Inputs};

    fn run_to_end(scan: &mut Scan) {
        while !scan.is_finished() {
            scan.advance(1000).expect("advance");
        }
    }

    #[test]
    fn separation_scan_visits_evenly_spaced_gaps() {
        let base = Inputs { n_sweeps: 1000, ..Inputs::default() };
        let mut scan = Scan::new(ScanSpec { variable: ScanVariable::Separation, from: 10.0, to: 20.0, points: 3, base });
        run_to_end(&mut scan);
        let xs: Vec<f64> = scan.points().iter().map(|p| p.x).collect();
        assert_eq!(xs, vec![10.0, 15.0, 20.0]);
        for p in scan.points() {
            assert_eq!(p.summary.half_gap, p.x / 2.0);
            assert!(p.summary.p_osm.is_some(), "each point was sampled");
        }
    }

    #[test]
    fn closed_separation_scan_holds_the_simulated_composition() {
        // 0.33 rounds to 7 of 20 Ca²⁺ per wall = 0.35; MC and the PB curve must both use that.
        let base = Inputs { exchange: Exchange::FixedFraction, ca_fraction: 0.33, n_sweeps: 1000, ..Inputs::default() };
        let mut scan = Scan::new(ScanSpec { variable: ScanVariable::Separation, from: 10.0, to: 30.0, points: 2, base });
        run_to_end(&mut scan);
        for p in scan.points() {
            let x = p.summary.ca_fraction.expect("sampled");
            assert!((x - 0.35).abs() < 1e-12, "2a={}: MC fraction {x}", p.x);
        }
        assert!(!scan.pb_curve().is_empty());
        for (gap, pb) in scan.pb_curve() {
            assert!((pb.ca_fraction - 0.35).abs() < 1e-6, "2a={gap}: PB fraction {}", pb.ca_fraction);
        }
        assert!(scan.csv().contains("Ca_fraction=0.35"), "provenance names the fixed composition");
    }

    #[test]
    fn sigma_scan_reports_the_simulated_sigma() {
        // In a 53.44 Å box both requests round to 80 ions, so both points are the same σ_eff.
        let base = Inputs { n_sweeps: 1000, lxy: 53.44, ..Inputs::default() };
        let mut scan = Scan::new(ScanSpec { variable: ScanVariable::Sigma, from: 0.0140, to: 0.0141, points: 2, base });
        run_to_end(&mut scan);
        let expected = 80.0 / (2.0 * 53.44 * 53.44);
        for p in scan.points() {
            assert!((p.x - expected).abs() < 1e-15, "x = {} vs {expected}", p.x);
        }
    }

    #[test]
    fn sweep_budget_carries_across_points_regardless_of_chunk_size() {
        let spec = ScanSpec {
            variable: ScanVariable::Separation,
            from: 10.0,
            to: 20.0,
            points: 3,
            base: Inputs { n_sweeps: 1000, ..Inputs::default() },
        };
        let mut whole = Scan::new(spec.clone());
        whole.advance(1500).expect("advance");
        let mut chunked = Scan::new(spec);
        for _ in 0..214 {
            chunked.advance(7).expect("advance"); // 1498 sweeps
        }
        chunked.advance(2).expect("advance");
        for scan in [&whole, &chunked] {
            assert_eq!(scan.points().len(), 1, "only the first point is complete");
            assert_eq!(scan.progress(), 0.5);
            assert!(!scan.is_finished());
        }
    }

    #[test]
    fn pb_curve_matches_closed_form_and_decays_with_separation() {
        use crate::sim::{COULOMB_PREFACTOR, EPS_R, MOLAR_TO_INV_ANGSTROM3, R_IN_KJ_PER_MOL, TEMPERATURE};
        use std::f64::consts::PI;
        // Monovalent PB at 2a = 20 Å with Ka = π/4: c0 = K²/(2π l_B), σ = K/(2π l_B).
        let lb = COULOMB_PREFACTOR / (EPS_R * R_IN_KJ_PER_MOL * TEMPERATURE);
        let k = PI / 40.0;
        let sigma = k / (2.0 * PI * lb);
        let base = Inputs { sigma, lxy: (2.0 / sigma).sqrt(), dg: 60.0, ..Inputs::default() };
        let scan = Scan::new(ScanSpec { variable: ScanVariable::Separation, from: 10.0, to: 20.0, points: 3, base });
        let curve = scan.pb_curve();
        assert!(curve.windows(2).all(|w| w[1].0 > w[0].0 && w[1].1.p < w[0].1.p), "p falls as the gap opens");
        let (x_end, pb_end) = curve.last().copied().expect("non-empty");
        assert_eq!(x_end, 20.0);
        let c0_mm = k * k / (2.0 * PI * lb) / MOLAR_TO_INV_ANGSTROM3 * 1e3;
        assert!((pb_end.p / c0_mm - 1.0).abs() < 1e-6, "{} vs {c0_mm}", pb_end.p);
    }

    #[test]
    fn csv_has_one_row_per_finished_point() {
        let base = Inputs { n_sweeps: 1000, ..Inputs::default() };
        let mut scan = Scan::new(ScanSpec { variable: ScanVariable::Separation, from: 12.0, to: 18.0, points: 2, base });
        scan.advance(1000).expect("advance"); // first point only
        assert_eq!(scan.csv().lines().count(), 3, "provenance + header + 1 row");
        run_to_end(&mut scan);
        let csv = scan.csv();
        let lines: Vec<&str> = csv.lines().collect();
        assert!(lines[0].starts_with('#'));
        assert!(lines[1].starts_with("2a_A,"));
        let width = lines[1].split(',').count();
        for (row, x) in lines[2..].iter().zip([12.0, 18.0]) {
            assert_eq!(row.split(',').count(), width);
            assert_eq!(row.split(',').next().unwrap().parse::<f64>().unwrap(), x);
        }
    }
}

