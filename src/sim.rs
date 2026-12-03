//! One simulation run: inputs, the faunus Markov chain, sampled analysis and the
//! Poisson–Boltzmann reference for the same system.

use crate::pb;
use faunus::analysis::{Analyze, DoubleLayerPressure, DoubleLayerPressureBuilder};
use faunus::backend::{get_medium_str, Backend};
use faunus::cell::Shape;
use faunus::group::GroupCollection;
use faunus::histogram::Histogram;
use faunus::montecarlo::MarkovChain;
use faunus::propagate::Propagate;
use faunus::selection::Selection;
use faunus::{ParticleSystem, WithCell};
pub use faunus::{MOLAR_TO_INV_ANGSTROM3, R_IN_KJ_PER_MOL};

pub const EPS_R: f64 = 78.05; // ε_r·T = 2.327e4 K at 298.15 K (Guldbrand water)
pub const TEMPERATURE: f64 = 298.15;
pub const COULOMB_PREFACTOR: f64 = 1389.3545764438197; // TO_CHEMISTRY_UNIT, kJ·Å/mol
pub const N_BINS: usize = 100;
pub const EQUIL_FRACTION: f64 = 0.2; // discard this fraction of the run before sampling
pub const TABLE_ROWS: usize = 20; // N_BINS must be a multiple, so every row averages equally many bins

/// Physical inputs the user controls.
#[derive(Clone, PartialEq)]
pub struct Inputs {
    pub sigma: f64,   // surface charge density |σ|, e/Å²
    pub lxy: f64,     // lateral box length, Å
    pub lz: f64,      // plate separation 2a, Å
    pub dg: f64,      // 2 Na⁺ ⇌ Ca²⁺ standard free energy, kJ/mol (Exchange::DeltaG)
    pub exchange: Exchange,
    pub a_na_mm: f64, // bulk activities × c°, mM (Exchange::BulkActivities)
    pub a_ca_mm: f64,
    pub ca_fraction: f64, // requested Ca²⁺ share of the counterion charge (Exchange::FixedFraction)
    pub n_sweeps: usize,
}

/// How the Na⁺/Ca²⁺ mix is specified. Activities avoid any activity-coefficient model:
/// the user supplies them, and only a(Ca²⁺)/a(Na⁺)² enters.
#[derive(Clone, Copy, PartialEq)]
pub enum Exchange {
    DeltaG,
    BulkActivities,
    /// Closed slit, e.g. a lamellar phase whose surfactant mix fixes Na:Ca.
    FixedFraction,
}

/// The two physical ensembles behind the input modes.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Composition {
    /// Slit exchanges 2 Na⁺ ⇌ Ca²⁺ with a bulk at this ΔG° [kJ/mol].
    Open { delta_g: f64 },
    /// Fixed Ca²⁺ charge fraction; no exchange.
    Closed { ca_fraction: f64 },
}

impl Default for Inputs {
    fn default() -> Self {
        // Guldbrand monovalent reference: σ₀=0.2244 C/m², 80 ions, 2a=21 Å, high dG ⇒ pure Na.
        Self {
            sigma: 0.014006,
            lxy: 53.44,
            lz: 21.0,
            dg: 20.0,
            exchange: Exchange::DeltaG,
            a_na_mm: 10.0,
            a_ca_mm: 1.0,
            ca_fraction: 0.2,
            n_sweeps: 20000,
        }
    }
}

impl Inputs {
    /// The requested composition (before rounding to whole ions; see `Derived`).
    pub fn composition(&self) -> Composition {
        match self.exchange {
            Exchange::DeltaG => Composition::Open { delta_g: self.dg },
            Exchange::BulkActivities => {
                let (na, ca) = (self.a_na_mm / 1e3, self.a_ca_mm / 1e3); // relative to c° = 1 M
                Composition::Open { delta_g: -R_IN_KJ_PER_MOL * TEMPERATURE * (ca / (na * na)).ln() }
            }
            Exchange::FixedFraction => Composition::Closed { ca_fraction: self.ca_fraction },
        }
    }

}

impl Composition {
    /// Provenance for exported data.
    pub fn describe(&self) -> String {
        match self {
            Self::Open { delta_g } => format!("dG={delta_g:.4} kJ/mol"),
            Self::Closed { ca_fraction } => format!("Ca_fraction={ca_fraction:.4} (closed)"),
        }
    }
}

/// Display unit for σ; the simulation always works in e/Å².
#[derive(Clone, Copy, PartialEq, Default)]
pub enum SigmaUnit {
    #[default]
    EPerA2,
    CPerM2,
}

impl SigmaUnit {
    pub const C_PER_M2_PER_E_PER_A2: f64 = 16.021_766_34; // e / (1 Å²) in C/m²

    pub fn factor(self) -> f64 {
        match self {
            Self::EPerA2 => 1.0,
            Self::CPerM2 => Self::C_PER_M2_PER_E_PER_A2,
        }
    }
    pub fn to_e_per_a2(self, value: f64) -> f64 {
        value / self.factor()
    }
    pub fn from_e_per_a2(self, sigma: f64) -> f64 {
        sigma * self.factor()
    }
}

/// Parameters derived from the inputs via electroneutrality (2·σ·area = total charge).
pub struct Derived {
    pub total_charge: usize, // = number of monovalent ions; multiple of 4
    pub sigma_eff: f64,      // n/(2·Lxy²), so the walls exactly neutralize the integer ions
    pub k: usize,            // counterions per half
    pub ca_slots: usize,     // max Ca²⁺ per half
    pub ca_per_half: usize,  // Ca²⁺ per half at the start (fixed if Closed)
    /// What is simulated: a Closed fraction is rounded to whole Ca²⁺, as σ is to whole ions.
    pub composition: Composition,
}

impl Derived {
    pub fn from(inp: &Inputs) -> Self {
        let raw = 2.0 * inp.sigma * inp.lxy * inp.lxy;
        let total_charge = (((raw / 4.0).round() as usize) * 4).max(4);
        let sigma_eff = total_charge as f64 / (2.0 * inp.lxy * inp.lxy);
        let ca_slots = total_charge / 4;
        let (ca_per_half, composition) = match inp.composition() {
            open @ Composition::Open { .. } => (0, open),
            Composition::Closed { ca_fraction } => {
                let n = (ca_fraction.clamp(0.0, 1.0) * ca_slots as f64).round() as usize;
                (n, Composition::Closed { ca_fraction: n as f64 / ca_slots as f64 })
            }
        };
        Self { total_charge, sigma_eff, k: total_charge / 2, ca_slots, ca_per_half, composition }
    }
}

/// A concrete (no-Jinja) double-layer input YAML built from the inputs.
pub fn make_yaml(inp: &Inputs, d: &Derived) -> String {
    let c_wall = -4.0 * COULOMB_PREFACTOR / EPS_R * d.sigma_eff;
    let cutoff = (inp.lxy * 10.0 * 1000.0).round() / 1000.0;
    let half_box = inp.lxy / 2.0;
    let half_lz = inp.lz / 2.0;
    let dp = ((inp.lz / 4.0) * 100.0).round() / 100.0;
    let spec_weight = (d.total_charge / 10).max(1);
    // A closed slit has no bulk to exchange with, so no exchange move.
    let speciation = match d.composition {
        Composition::Open { delta_g } => format!(
            r#"        - !SpeciationMove
          temperature: {TEMPERATURE}
          weight: {spec_weight}
          reactions:
            - ["na_lo + na_lo = ca_lo", !dG {delta_g}]
            - ["na_up + na_up = ca_up", !dG {delta_g}]
"#
        ),
        Composition::Closed { .. } => String::new(),
    };
    format!(
        r#"atoms:
  - {{ name: Na, charge: 1.0, sigma: 0.0, mass: 23.0 }}
  - {{ name: Ca, charge: 2.0, sigma: 0.0, mass: 40.0 }}
molecules:
  - {{ name: na_lo, atoms: [Na] }}
  - {{ name: na_up, atoms: [Na] }}
  - {{ name: ca_lo, atoms: [Ca] }}
  - {{ name: ca_up, atoms: [Ca] }}
system:
  cell: !Slit [{lxy}, {lxy}, {lz}]
  medium: {{ permittivity: !Fixed {eps_r}, temperature: {temp} }}
  energy:
    nonbonded:
      default:
        - !Coulomb {{ cutoff: {cutoff} }}
    customexternal:
      - selection: "all"
        constants: {{ c: {c_wall}, b: {half_box}, hg: {half_lz} }}
        function: >-
          c * q * (
          2*b*asinh(b/sqrt(b*b+(z+hg)*(z+hg)))
          - (z+hg)*atan(b*b/((z+hg)*sqrt(2*b*b+(z+hg)*(z+hg))))
          + 2*b*asinh(b/sqrt(b*b+(hg-z)*(hg-z)))
          - (hg-z)*atan(b*b/((hg-z)*sqrt(2*b*b+(hg-z)*(hg-z))))
          )
      - {{ selection: "molecule na_lo ca_lo", function: "1000000.0 if z > 0 else 0.0" }}
      - {{ selection: "molecule na_up ca_up", function: "1000000.0 if z < 0 else 0.0" }}
  blocks:
    - {{ molecule: na_lo, N: {k}, active: {na_active}, insert: !RandomAtomPos {{ directions: xy }} }}
    - {{ molecule: na_up, N: {k}, active: {na_active}, insert: !RandomAtomPos {{ directions: xy }} }}
    - {{ molecule: ca_lo, N: {ca_slots}, active: {ca_active}, insert: !RandomAtomPos {{ directions: xy }} }}
    - {{ molecule: ca_up, N: {ca_slots}, active: {ca_active}, insert: !RandomAtomPos {{ directions: xy }} }}
propagate:
  seed: !Fixed 42
  criterion: Metropolis
  repeat: {n_sweeps}
  collections:
    - !Stochastic
      repeat: {total_charge}
      moves:
        - !TranslateMolecule {{ molecule: na_lo, dp: {dp}, weight: {k} }}
        - !TranslateMolecule {{ molecule: na_up, dp: {dp}, weight: {k} }}
        - !TranslateMolecule {{ molecule: ca_lo, dp: {dp}, weight: {ca_slots} }}
        - !TranslateMolecule {{ molecule: ca_up, dp: {dp}, weight: {ca_slots} }}
{speciation}"#,
        lxy = inp.lxy,
        lz = inp.lz,
        eps_r = EPS_R,
        temp = TEMPERATURE,
        cutoff = cutoff,
        c_wall = c_wall,
        half_box = half_box,
        half_lz = half_lz,
        k = d.k,
        ca_slots = d.ca_slots,
        n_sweeps = inp.n_sweeps,
        total_charge = d.total_charge,
        dp = dp,
        na_active = d.k - 2 * d.ca_per_half,
        ca_active = d.ca_per_half,
        speciation = speciation,
    )
}

/// A live simulation: the Markov chain plus the analysis state the GUI accumulates.
pub struct Sim {
    pub mc: MarkovChain<Backend>,
    pub dlp: DoubleLayerPressure,
    pub sel_na: Selection,
    pub sel_ca: Selection,
    pub rho_na: Histogram, // counts per z-bin, summed over samples
    pub rho_ca: Histogram,
    pub count_na_sum: f64,
    pub count_ca_sum: f64,
    pub samples: usize,
    pub bin_width: f64,
    pub area: f64,
    pub volume: f64,
    pub steps_done: usize,
    pub n_sweeps: usize,
    pub equil: usize,
    /// Kept so exported data can say what produced it; the GUI inputs may have changed since.
    pub inputs: Inputs,
    pub sigma_eff: f64,
    /// Mean-field reference; None if the solver failed to converge.
    pub pb: Option<pb::PbSolution>,
}

impl Sim {
    pub fn build(inp: &Inputs) -> anyhow::Result<Self> {
        let d = &Derived::from(inp);
        // wasm32 has no working std::fs, so build straight from the in-memory YAML
        // string instead of round-tripping through a temp file.
        let yaml = make_yaml(inp, d);
        let mut rng = rand::thread_rng();
        let context = Backend::from_yaml_str(&yaml, None, &mut rng)?;
        let medium = get_medium_str(&yaml)?;
        let rt = R_IN_KJ_PER_MOL * TEMPERATURE;
        let propagate = Propagate::from_str(&yaml, &context)?;
        let mc = MarkovChain::new(context, propagate, rt, vec![])?;

        let builder: DoubleLayerPressureBuilder =
            serde_yml::from_str("selection: \"atomtype Na Ca\"\ndensity_bins: 50\nfrequency: !Every 1\n")?;
        let dlp = builder.build(mc.context(), Some(&medium))?;

        let bbox = mc
            .context()
            .cell()
            .bounding_box()
            .ok_or_else(|| anyhow::anyhow!("cell has no bounding box"))?;
        let area = bbox.x * bbox.y;
        let half_gap = bbox.z / 2.0;
        let bin_width = bbox.z / N_BINS as f64;
        let volume = mc.context().cell().volume().unwrap_or(f64::INFINITY);

        Ok(Self {
            sel_na: Selection::parse("atomtype Na")?,
            sel_ca: Selection::parse("atomtype Ca")?,
            rho_na: Histogram::new(-half_gap, half_gap, bin_width)?,
            rho_ca: Histogram::new(-half_gap, half_gap, bin_width)?,
            count_na_sum: 0.0,
            count_ca_sum: 0.0,
            samples: 0,
            bin_width,
            area,
            volume,
            steps_done: 0,
            n_sweeps: inp.n_sweeps,
            equil: (inp.n_sweeps as f64 * EQUIL_FRACTION) as usize,
            inputs: inp.clone(),
            sigma_eff: d.sigma_eff,
            pb: pb_reference(d.composition, d.sigma_eff, inp.lz / 2.0),
            mc,
            dlp,
        })
    }

    /// Sample the pressure analysis and accumulate per-species density + molarity.
    pub fn summary(&self) -> Summary {
        let delta_g = match self.inputs.composition() {
            Composition::Open { delta_g } => Some(delta_g),
            Composition::Closed { .. } => None,
        };
        let sampled = self.samples > 0;
        let report = if sampled { Analyze::<Backend>::to_yaml(&self.dlp) } else { None };
        let p = |key| report.as_ref().and_then(|r| stat(r, key));
        let na_mm = sampled.then(|| self.molarity_mm(self.count_na_sum));
        let ca_mm = sampled.then(|| self.molarity_mm(self.count_ca_sum));
        let both = na_mm.zip(ca_mm);
        Summary {
            sigma_eff: self.sigma_eff,
            half_gap: self.inputs.lz / 2.0,
            samples: self.samples,
            p_ideal: p("p_ideal/mM"),
            p_corr: p("p_corr/mM"),
            p_osm: p("p_osm/mM"),
            na_mm,
            ca_mm,
            ca_fraction: both.map(|(na, ca)| ca_charge_fraction(na, ca)),
            selectivity: both.zip(delta_g).map(|((na, ca), dg)| selectivity(na, ca, dg)),
            delta_g,
            pb: self.pb.as_ref().map(PbSummary::from),
        }
    }

    /// Run up to `max_sweeps` more sweeps (never past `n_sweeps`), sampling after the
    /// equilibration cut. Returns true once the run is complete.
    pub fn advance(&mut self, max_sweeps: usize) -> anyhow::Result<bool> {
        for _ in 0..max_sweeps {
            if self.steps_done >= self.n_sweeps {
                break;
            }
            self.mc.run_n_steps(1)?;
            self.steps_done += 1;
            if self.steps_done > self.equil {
                self.sample()?;
            }
        }
        Ok(self.steps_done >= self.n_sweeps)
    }

    fn sample(&mut self) -> anyhow::Result<()> {
        self.dlp.perform_sample(self.mc.context(), self.steps_done, 1.0)?;
        let ctx = self.mc.context();
        for group in ctx.groups() {
            for i in group.iter_active() {
                let z = ctx.position(i).z;
                if ctx.atom_charge(i) < 1.5 {
                    self.rho_na.add(z);
                } else {
                    self.rho_ca.add(z);
                }
            }
        }
        self.count_na_sum += ctx.resolve_atoms_live(&self.sel_na).len() as f64;
        self.count_ca_sum += ctx.resolve_atoms_live(&self.sel_ca).len() as f64;
        self.samples += 1;
        Ok(())
    }

    /// Density profile of a species (bin-center z, density in mM) averaged over samples.
    pub fn profile(&self, hist: &Histogram) -> Vec<[f64; 2]> {
        if self.samples == 0 {
            return Vec::new();
        }
        let scale = 1e3 / (self.samples as f64 * self.bin_width * self.area * MOLAR_TO_INV_ANGSTROM3);
        hist.iter().map(|(z, count)| [z, count * scale]).collect()
    }

    /// Profiles merged into `TABLE_ROWS` wider bins: a short table people can read and paste.
    /// Rows: (z, distance from lower wall, Na⁺, Ca²⁺, Na⁺ PB, Ca²⁺ PB), concentrations in mM.
    pub fn coarse_table(&self) -> Vec<[f64; 6]> {
        let (na, ca) = (self.profile(&self.rho_na), self.profile(&self.rho_ca));
        let group = (na.len() / TABLE_ROWS).max(1);
        let half_gap = N_BINS as f64 * self.bin_width / 2.0;
        na.chunks(group)
            .zip(ca.chunks(group))
            .map(|(a, b)| {
                let n = a.len() as f64;
                let z = a.iter().map(|p| p[0]).sum::<f64>() / n;
                let c_na = a.iter().map(|p| p[1]).sum::<f64>() / n;
                let c_ca = b.iter().map(|p| p[1]).sum::<f64>() / n;
                let (pb_na, pb_ca) = self.pb_mm(z);
                [z, z + half_gap, c_na, c_ca, pb_na, pb_ca]
            })
            .collect()
    }

    /// PB (Na⁺, Ca²⁺) in mM at z; NaN if PB failed, which shows as "NaN" rather than a fake zero.
    pub fn pb_mm(&self, z: f64) -> (f64, f64) {
        let to_mm = 1e3 / MOLAR_TO_INV_ANGSTROM3;
        self.pb.as_ref().map_or((f64::NAN, f64::NAN), |pb| {
            let (na, ca) = pb.at(z);
            (na * to_mm, ca * to_mm)
        })
    }

    /// PB curves across the whole gap for plotting, `points` samples each; empty if PB failed.
    pub fn pb_profiles(&self, points: usize) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
        if self.pb.is_none() {
            return (Vec::new(), Vec::new());
        }
        let a = self.inputs.lz / 2.0;
        (0..=points)
            .map(|i| {
                let z = -a + 2.0 * a * i as f64 / points as f64;
                let (na, ca) = self.pb_mm(z);
                ([z, na], [z, ca])
            })
            .unzip()
    }

    pub fn table_csv(&self) -> String {
        let i = &self.inputs;
        let mut s = format!(
            "# double-layer-gui {}: sigma_eff={:.6} e/A2, Lxy={} A, 2a={} A, {}, sweeps={}/{}, samples={}\n\
             z_A,x_from_wall_A,Na_mM,Ca_mM,Na_PB_mM,Ca_PB_mM\n",
            env!("CARGO_PKG_VERSION"),
            self.sigma_eff,
            i.lxy,
            i.lz,
            Derived::from(i).composition.describe(),
            self.steps_done,
            i.n_sweeps,
            self.samples,
        );
        for [z, x, na, ca, pb_na, pb_ca] in self.coarse_table() {
            s.push_str(&format!("{z:.3},{x:.3},{na:.2},{ca:.2},{pb_na:.2},{pb_ca:.2}\n"));
        }
        s
    }

    pub fn molarity_mm(&self, count_sum: f64) -> f64 {
        if self.samples == 0 {
            return 0.0;
        }
        let mean = count_sum / self.samples as f64;
        1e3 * mean / (self.volume * MOLAR_TO_INV_ANGSTROM3)
    }
}

/// Everything a caller reads from a run, in user units: concentrations in mM, pressures as
/// p/kT in mM. MC fields are None until the first sample.
#[derive(Clone)]
pub struct Summary {
    pub sigma_eff: f64,
    pub half_gap: f64,
    pub samples: usize,
    pub p_ideal: Option<(f64, f64)>, // (mean, error)
    pub p_corr: Option<(f64, f64)>,
    pub p_osm: Option<(f64, f64)>,
    pub na_mm: Option<f64>,
    pub ca_mm: Option<f64>,
    pub ca_fraction: Option<f64>,
    pub selectivity: Option<f64>,
    /// Input ΔG° if Open; None if Closed (MC gives no bulk equilibrium, PB does).
    pub delta_g: Option<f64>,
    pub pb: Option<PbSummary>,
}

/// Poisson–Boltzmann counterpart of the MC results; p_corr is zero in mean field.
#[derive(Clone, Copy)]
pub struct PbSummary {
    pub p: f64,
    pub na_mm: f64,
    pub ca_mm: f64,
    pub ca_fraction: f64,
    pub selectivity: f64,
    /// ΔG° [kJ/mol] of a bulk in exchange equilibrium with the slit: the input if Open,
    /// solved for if Closed.
    pub delta_g: f64,
}

impl PbSummary {
    fn from(pb: &pb::PbSolution) -> Self {
        let to_mm = 1e3 / MOLAR_TO_INV_ANGSTROM3;
        let (na, ca) = pb.mean();
        let (na_mm, ca_mm) = (na * to_mm, ca * to_mm);
        // K' is in Å³; K = K'·c° is dimensionless with c° = 1 M.
        let delta_g = -R_IN_KJ_PER_MOL * TEMPERATURE * (pb.exchange_constant() * MOLAR_TO_INV_ANGSTROM3).ln();
        Self {
            p: pb.pressure() * to_mm,
            na_mm,
            ca_mm,
            ca_fraction: ca_charge_fraction(na_mm, ca_mm),
            selectivity: selectivity(na_mm, ca_mm, delta_g),
            delta_g,
        }
    }
}

/// Mean-field reference for walls of charge `sigma` [e/Å²] a distance 2·`half_gap` [Å] apart.
pub fn pb_reference(composition: Composition, sigma: f64, half_gap: f64) -> Option<pb::PbSolution> {
    let bjerrum = COULOMB_PREFACTOR / (EPS_R * R_IN_KJ_PER_MOL * TEMPERATURE);
    match composition {
        Composition::Open { delta_g } => {
            // K is dimensionless with c° = 1 M; the solver wants c_Ca/c_Na² in number densities.
            let k_exchange = (-delta_g / (R_IN_KJ_PER_MOL * TEMPERATURE)).exp() / MOLAR_TO_INV_ANGSTROM3;
            pb::PbSolution::solve(bjerrum, sigma, half_gap, k_exchange)
        }
        Composition::Closed { ca_fraction } => pb::PbSolution::solve_fraction(bjerrum, sigma, half_gap, ca_fraction),
    }
}

/// PB results; pass unrounded σ and composition to trace a smooth theory curve.
pub fn pb_summary(composition: Composition, sigma: f64, half_gap: f64) -> Option<PbSummary> {
    pb_reference(composition, sigma, half_gap).map(|pb| PbSummary::from(&pb))
}

/// Fraction of the counterion charge carried by Ca²⁺.
pub fn ca_charge_fraction(na_mm: f64, ca_mm: f64) -> f64 {
    2.0 * ca_mm / (na_mm + 2.0 * ca_mm)
}

/// Selectivity coefficient from mean slit molarities: ([Ca²⁺]/c°)/([Na⁺]/c°)² divided by
/// K = exp(−ΔG°/RT). 1 = ideal mixing; > 1 = the slit takes up more Ca²⁺ than that.
pub fn selectivity(na_mm: f64, ca_mm: f64, delta_g: f64) -> f64 {
    let (na, ca) = (na_mm / 1e3, ca_mm / 1e3);
    ca / (na * na) * (delta_g / (R_IN_KJ_PER_MOL * TEMPERATURE)).exp()
}

/// Read `{mean, error}` (mM) for a key from an already-built analysis report.
pub fn stat(report: &serde_yml::Value, key: &str) -> Option<(f64, f64)> {
    let m = report.get(key)?;
    Some((m.get("mean")?.as_f64()?, m.get("error")?.as_f64()?))
}


#[cfg(test)]
mod tests {
    use super::*;

    fn open_dg(c: Composition) -> f64 {
        match c {
            Composition::Open { delta_g } => delta_g,
            Composition::Closed { .. } => panic!("expected an open slit"),
        }
    }

    #[test]
    fn input_modes_reduce_to_open_or_closed_composition() {
        let rt = R_IN_KJ_PER_MOL * TEMPERATURE;
        let with = |na, ca| Inputs { exchange: Exchange::BulkActivities, a_na_mm: na, a_ca_mm: ca, ..Inputs::default() };
        // a(Ca)/a(Na)² = 0.01/0.1² = 1 ⇒ ΔG° = 0.
        assert!(open_dg(with(100.0, 10.0).composition()).abs() < 1e-12);
        // 0.001/0.01² = 10 ⇒ ΔG° = −RT ln 10.
        assert!((open_dg(with(10.0, 1.0).composition()) + rt * 10f64.ln()).abs() < 1e-12);
        // Direct mode ignores the activities.
        assert_eq!(open_dg(Inputs { exchange: Exchange::DeltaG, dg: 3.0, ..with(10.0, 1.0) }.composition()), 3.0);
        // Fixed composition ignores ΔG° and activities alike.
        let closed = Inputs { exchange: Exchange::FixedFraction, ca_fraction: 0.3, dg: 3.0, ..with(10.0, 1.0) };
        assert!(closed.composition() == Composition::Closed { ca_fraction: 0.3 });
    }

    #[test]
    fn sigma_units_match_guldbrand() {
        // Guldbrand et al.: 0.2244 C/m² is the 0.014006 e/Å² default.
        assert!((SigmaUnit::CPerM2.to_e_per_a2(0.2244) - 0.014006).abs() < 1e-6);
        assert!((SigmaUnit::CPerM2.from_e_per_a2(0.014006) - 0.2244).abs() < 1e-4);
        assert_eq!(SigmaUnit::EPerA2.to_e_per_a2(0.01), 0.01);
    }

    #[test]
    fn slit_composition_measures() {
        let rt = R_IN_KJ_PER_MOL * TEMPERATURE;
        // Equal molarities: Ca²⁺ carries 2 of every 3 charges.
        assert!((ca_charge_fraction(100.0, 100.0) - 2.0 / 3.0).abs() < 1e-12);
        // Ideal mixing reproduces K = 0.1/0.1² = 10 exactly ⇒ K_sel = 1.
        assert!((selectivity(100.0, 100.0, -rt * 10f64.ln()) - 1.0).abs() < 1e-12);
        // Twice the ideal Ca²⁺ ⇒ K_sel = 2.
        assert!((selectivity(100.0, 200.0, -rt * 10f64.ln()) - 2.0).abs() < 1e-12);
    }

    #[test]
    fn pb_reference_uses_input_units() {
        let rt = R_IN_KJ_PER_MOL * TEMPERATURE;
        let inp = Inputs { dg: -rt * 10f64.ln(), ..Inputs::default() };
        let d = Derived::from(&inp);
        let pb = pb_reference(d.composition, d.sigma_eff, inp.lz / 2.0).expect("PB converges");
        // Local exchange equilibrium in molar units: (c_Ca/c°)/(c_Na/c°)² = K = 10 at every z.
        for z in [0.0, 4.0, -9.0] {
            let (na, ca) = pb.at(z);
            let (na, ca) = (na / MOLAR_TO_INV_ANGSTROM3, ca / MOLAR_TO_INV_ANGSTROM3);
            assert!((ca / (na * na) - 10.0).abs() < 1e-9, "z={z}: {}", ca / (na * na));
        }
        // Counterions in the half gap neutralize one wall of charge σ_eff.
        let (na, ca) = pb.mean();
        assert!(((na + 2.0 * ca) * inp.lz / 2.0 - d.sigma_eff).abs() < 1e-6 * d.sigma_eff);
    }

    #[test]
    fn pb_closed_slit_holds_composition_and_reports_equilibrium_bulk() {
        let (sigma, a) = (0.014, 10.0);
        let closed = pb_summary(Composition::Closed { ca_fraction: 0.3 }, sigma, a).expect("PB converges");
        assert!((closed.ca_fraction - 0.3).abs() < 1e-6, "fraction {}", closed.ca_fraction);
        // Counterions over the half gap neutralize the wall: (c_Na + 2 c_Ca)·a = σ.
        let charge = (closed.na_mm + 2.0 * closed.ca_mm) * 1e-3 * MOLAR_TO_INV_ANGSTROM3 * a;
        assert!((charge / sigma - 1.0).abs() < 1e-6, "charge ratio {}", charge / sigma);
        // An open slit at the reported ΔG° is the same state.
        let open = pb_summary(Composition::Open { delta_g: closed.delta_g }, sigma, a).expect("PB converges");
        assert!((open.ca_fraction - 0.3).abs() < 1e-6 && (open.p / closed.p - 1.0).abs() < 1e-6);
        // No Ca²⁺ at all is the pure-Na⁺ limit.
        let na_only = pb_summary(Composition::Closed { ca_fraction: 0.0 }, sigma, a).expect("PB converges");
        assert_eq!(na_only.ca_mm, 0.0);
    }

    #[test]
    fn advance_runs_exact_sweeps_and_samples_after_equilibration() {
        let inp = Inputs { n_sweeps: 1000, ..Inputs::default() };
        let mut sim = Sim::build(&inp).expect("build");
        // An odd chunk size must not overshoot the requested sweeps.
        while !sim.advance(7).expect("advance") {}
        assert_eq!(sim.steps_done, 1000);
        assert_eq!(sim.samples, 800, "first 20 % are equilibration");
        assert!(sim.advance(7).expect("advance"), "stays finished");
        assert_eq!(sim.steps_done, 1000);
    }

    #[test]
    fn summary_reports_pb_closed_form_and_no_mc_before_sampling() {
        use std::f64::consts::PI;
        // Monovalent PB: K·tan(Ka) = 2π l_B σ, p/kT = c0 = K²/(2π l_B). Pick Ka = π/4 (tan = 1).
        let lb = COULOMB_PREFACTOR / (EPS_R * R_IN_KJ_PER_MOL * TEMPERATURE);
        let a = 10.0;
        let k = PI / (4.0 * a);
        let sigma = k / (2.0 * PI * lb);
        // 4 ions in total ⇒ σ_eff = 4/(2·Lxy²) = σ exactly.
        let inp = Inputs { sigma, lxy: (2.0 / sigma).sqrt(), lz: 2.0 * a, dg: 60.0, n_sweeps: 1000, ..Inputs::default() };
        let sim = Sim::build(&inp).expect("build");
        let s = sim.summary();
        assert!((s.sigma_eff - sigma).abs() < 1e-12);
        assert_eq!(s.half_gap, a);
        assert!(s.p_osm.is_none() && s.na_mm.is_none() && s.ca_fraction.is_none(), "no MC data yet");
        let pb = s.pb.expect("PB converges");
        let c0_mm = k * k / (2.0 * PI * lb) / MOLAR_TO_INV_ANGSTROM3 * 1e3;
        assert!((pb.p / c0_mm - 1.0).abs() < 1e-6, "PB p {} vs {c0_mm}", pb.p);
        assert!(pb.ca_fraction < 1e-9, "ΔG° = 60 kJ/mol is Na⁺ only");
    }

    #[test]
    fn default_is_guldbrand_monovalent() {
        let d = Derived::from(&Inputs::default());
        assert_eq!(d.total_charge, 80, "Guldbrand default should be 80 charges");
        assert_eq!(d.k, 40);
        assert_eq!(d.ca_slots, 20);
    }

    #[test]
    fn closed_slit_keeps_composition_when_the_gap_changes() {
        // Olle's case: fixed surfactant mix, water changes 2a; the Ca²⁺ share must not move.
        for lz in [21.0, 10.0] {
            let inp = Inputs { exchange: Exchange::FixedFraction, ca_fraction: 0.5, lz, n_sweeps: 1000, ..Inputs::default() };
            let mut sim = Sim::build(&inp).expect("build");
            while !sim.advance(500).expect("advance") {}
            let s = sim.summary();
            let x = s.ca_fraction.expect("sampled");
            assert!((x - 0.5).abs() < 1e-12, "2a={lz}: MC fraction {x}");
            assert!(s.selectivity.is_none() && s.delta_g.is_none(), "no bulk equilibrium in a closed MC run");
            let pb = s.pb.expect("PB converges");
            assert!((pb.ca_fraction - 0.5).abs() < 1e-6 && pb.delta_g.is_finite(), "2a={lz}: PB {}", pb.ca_fraction);
        }
    }

    #[test]
    fn closed_fraction_rounds_to_whole_ca_per_wall() {
        // 20 Ca²⁺ slots per wall: 0.33·20 = 6.6 → 7 Ca²⁺, i.e. 14 of 40 charges = 0.35.
        let inp = Inputs { exchange: Exchange::FixedFraction, ca_fraction: 0.33, ..Inputs::default() };
        let d = Derived::from(&inp);
        assert_eq!(d.ca_per_half, 7);
        assert!(d.composition == Composition::Closed { ca_fraction: 0.35 });
        // Open slits start Na⁺-only and let the exchange move set the mix.
        let open = Derived::from(&Inputs::default());
        assert_eq!(open.ca_per_half, 0);
        assert!(open.composition == Composition::Open { delta_g: 20.0 });
    }

    #[test]
    fn build_run_and_report() {
        // Short run that still exercises build → step → sample → results extraction.
        let inp = Inputs { n_sweeps: 3000, ..Inputs::default() };
        let d = Derived::from(&inp);
        let mut sim = Sim::build(&inp).expect("build");
        while !sim.advance(500).expect("advance") {}
        assert!(sim.samples > 0);
        let table = sim.coarse_table();
        assert_eq!(table.len(), TABLE_ROWS);
        assert!((table[0][1] - inp.lz / (2.0 * TABLE_ROWS as f64)).abs() < 1e-9, "first row at half a coarse bin from the wall");
        assert_eq!(sim.table_csv().lines().count(), TABLE_ROWS + 2, "provenance + header + rows");
        // PB columns: midpoint sum of the counterion charge over the gap neutralizes both walls.
        let row_width = inp.lz / TABLE_ROWS as f64;
        let to_density = 1e-3 * MOLAR_TO_INV_ANGSTROM3; // mM → Å⁻³
        let charge: f64 = table.iter().map(|r| (r[4] + 2.0 * r[5]) * to_density * row_width).sum();
        // Midpoint rule on 20 rows of a steep profile (contact ≈ 25× midplane) undershoots by a few %;
        // unit or valence mistakes would be off by factors of 2–1000.
        assert!((charge / (2.0 * d.sigma_eff) - 1.0).abs() < 0.05, "PB charge ratio {}", charge / (2.0 * d.sigma_eff));
        let report = Analyze::<Backend>::to_yaml(&sim.dlp).expect("report");
        let (p, e) = stat(&report, "p_osm/mM").expect("p_osm");
        assert!(p.is_finite() && e.is_finite(), "p_osm = {p} ± {e}");
        let na = sim.molarity_mm(sim.count_na_sum);
        let ca = sim.molarity_mm(sim.count_ca_sum);
        assert!(na > ca, "dG=20 should be Na-dominated: Na={na:.1} Ca={ca:.1} mM");
        let prof = sim.profile(&sim.rho_na);
        assert!(!prof.is_empty() && prof.iter().all(|p| p[1].is_finite()));
        eprintln!("p_osm = {p:.1} ± {e:.1} mM | Na = {na:.1} mM, Ca = {ca:.1} mM | samples = {}", sim.samples);
    }
}
