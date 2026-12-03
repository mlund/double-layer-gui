//! Native egui front-end for the Guldbrand electric double-layer simulation.
//!
//! Set the physical inputs (surface charge density, box dimensions, the 2 Na⁺ ⇌ Ca²⁺
//! swap free energy `dG`, and the number of MC sweeps), press Start, and watch the
//! osmotic pressure, ion molarities, and density profiles converge live. The simulation
//! engine is the `faunus` library, driven on the main thread in chunks so the UI stays
//! responsive.

mod pb;
mod scan;
mod sim;

use eframe::egui;
use egui_plot::{HLine, Legend, Line, LineStyle, MarkerShape, Plot, PlotPoints, Points};
use scan::{Scan, ScanSpec, ScanVariable};
use sim::*;

const SWEEPS_PER_FRAME: usize = 80; // chunk size; tune for responsiveness
const DG_TOOLTIP: &str = "Standard reaction Gibbs energy of 2 Na⁺ → Ca²⁺:\n\
    K = exp(−ΔG°/RT) = a(Ca²⁺) / a(Na⁺)²,  a(B) = γ(B)·[B]/c°,  c° = 1 mol/L,  RT = 2.479 kJ/mol.\n\
    Standard state: ideal 1 M solution of the model ions. In the slit, non-ideality is simulated explicitly.\n\n\
    Equilibrium with a bulk electrolyte (NaCl + CaCl₂; co-ions neglected in the slit, valid for dilute bulk salt) requires\n\
    ΔG° = −RT ln[a(Ca²⁺)/a(Na⁺)²]_bulk = −RT ln[a(CaCl₂)/a(NaCl)²]_bulk,\n\
    an electroneutral, measurable combination. Ideal example (γ = 1): 10 mM Na⁺ + 1 mM Ca²⁺ → ΔG° = −5.7 kJ/mol.\n\n\
    Fixed ΔG° is therefore not a fixed Na/Ca ratio in the slit: raising σ concentrates the counterions, \
    and both ideal mixing and electrostatics then favour Ca²⁺.\n\
    High ΔG° → Na⁺; low ΔG° → Ca²⁺.";
const NA_COLOR: egui::Color32 = egui::Color32::from_rgb(70, 130, 220);
const CA_COLOR: egui::Color32 = egui::Color32::from_rgb(230, 120, 40);

/// One labelled, tooltipped numeric input row in a 2-column grid; returns whether it changed.
fn input_field<N: egui::emath::Numeric>(
    ui: &mut egui::Ui,
    label: &str,
    value: &mut N,
    speed: f64,
    range: std::ops::RangeInclusive<N>,
    tip: &str,
) -> bool {
    ui.label(label);
    let changed = ui
        .add(egui::DragValue::new(value).speed(speed).range(range))
        .on_hover_text(tip)
        .changed();
    ui.end_row();
    changed
}

// Pressures come out as kT·concentration; labels say so, or "mM" reads as an ion concentration.
const HELP_P_IDEAL: &str = "Entropic term kT·Σ c(0): the total ion concentration at the midplane. 1 mM·kT ≈ 2.48 kPa at 298 K.";
const HELP_P_CORR: &str = "Electrostatic force across the midplane; negative = attraction from ion–ion correlations. Zero in mean field. 1 mM·kT ≈ 2.48 kPa.";
const HELP_P_OSM: &str = "Total osmotic (disjoining) pressure. Positive = repulsive, negative = attractive. 1 mM·kT ≈ 2.48 kPa.";
const HELP_CA_FRACTION: &str = "Share of the counterion charge carried by Ca²⁺: 2[Ca²⁺]/([Na⁺] + 2[Ca²⁺]).";
const HELP_SELECTIVITY: &str = "([Ca²⁺]/c°)/([Na⁺]/c°)² in the slit divided by K = exp(−ΔG°/RT).\n\
    1 = slit composition as in an ideal solution with the bulk's exchange equilibrium;\n\
    > 1 = the slit takes up more Ca²⁺ (electrostatics and the uneven profile both raise it).";

const HELP_DG_EQ: &str = "ΔG° (2 Na⁺ ⇌ Ca²⁺) of a bulk solution in exchange equilibrium with the slit.\n\
    Open slit: the input. Fixed composition: solved for in Poisson–Boltzmann; the simulation gives none (–).";
const HELP_FIXED_FRACTION: &str = "Share of the counterion charge carried by Ca²⁺, held fixed: a closed slit, as in a \
    lamellar phase whose surfactant mix sets Na:Ca and water only changes 2a. No exchange with a bulk.";

fn fmt_num(v: Option<f64>, digits: usize) -> String {
    match v {
        Some(v) if v.is_finite() => format!("{v:.digits$}"),
        _ => "–".to_owned(),
    }
}

/// `sig` significant figures; scientific outside 10⁻³..10⁵ so selectivities near pure
/// Na⁺ or Ca²⁺ (which span decades) stay readable.
fn fmt_sig(v: f64, sig: usize) -> String {
    if v == 0.0 {
        return "0".to_owned();
    }
    let mag = v.abs().log10().floor() as i32;
    if (-3..5).contains(&mag) {
        let decimals = (sig as i32 - 1 - mag).max(0) as usize;
        format!("{v:.decimals$}")
    } else {
        format!("{v:.prec$e}", prec = sig - 1)
    }
}

fn fmt_err(v: Option<(f64, f64)>) -> String {
    v.map_or_else(|| "–".to_owned(), |(m, e)| format!("{m:.1} ± {e:.1}"))
}

fn autoscale_button(ui: &mut egui::Ui) -> bool {
    ui.small_button("Autoscale")
        .on_hover_text("Fit the axes to the data again (same as double-clicking the plot).")
        .clicked()
}

/// Shared plot setup: room for the y label beside wide tick numbers, and an optional view reset.
fn plot_frame(plot: Plot<'_>, reset: bool) -> Plot<'_> {
    let plot = plot.y_axis_min_width(56.0);
    if reset { plot.reset() } else { plot }
}

/// Simulation vs Poisson–Boltzmann side by side for one run.
fn results_grid(ui: &mut egui::Ui, s: &Summary) {
    let pb = s.pb;
    egui::Grid::new("results").num_columns(3).striped(true).show(ui, |ui| {
        ui.label("");
        ui.strong("simulation").on_hover_text("Monte Carlo: explicit ions, includes ion–ion correlations.");
        ui.strong("Poisson–Boltzmann").on_hover_text("Mean-field theory for the same walls and Na⁺/Ca²⁺ mix: no correlations.");
        ui.end_row();
        let mut row = |name: &str, mc: String, pb: String, hover: &str| {
            ui.label(name).on_hover_text(hover);
            ui.label(mc);
            ui.label(pb);
            ui.end_row();
        };
        row("p_ideal / kT [mM]", fmt_err(s.p_ideal), fmt_num(pb.map(|p| p.p), 1), HELP_P_IDEAL);
        row("p_corr / kT [mM]", fmt_err(s.p_corr), fmt_num(pb.map(|_| 0.0), 1), HELP_P_CORR);
        row("p_osm / kT [mM]", fmt_err(s.p_osm), fmt_num(pb.map(|p| p.p), 1), HELP_P_OSM);
        row("[Na⁺] [mM]", fmt_num(s.na_mm, 1), fmt_num(pb.map(|p| p.na_mm), 1), "Mean Na⁺ concentration over the slit.");
        row("[Ca²⁺] [mM]", fmt_num(s.ca_mm, 1), fmt_num(pb.map(|p| p.ca_mm), 1), "Mean Ca²⁺ concentration over the slit.");
        row("Ca²⁺ charge fraction", fmt_num(s.ca_fraction, 3), fmt_num(pb.map(|p| p.ca_fraction), 3), HELP_CA_FRACTION);
        row("selectivity K_sel", fmt_num(s.selectivity, 2), fmt_num(pb.map(|p| p.selectivity), 2), HELP_SELECTIVITY);
        row("bulk ΔG° in equilibrium [kJ/mol]", fmt_num(s.delta_g, 2), fmt_num(pb.map(|p| p.delta_g), 2), HELP_DG_EQ);
    });
}

/// Ubuntu-Light (proportional default) has Greek, Å, ² and subscripts but lacks ⁺ ⁻ ⇌ → ⟨⟩;
/// the bundled Hack has those, so appending it as a fallback covers chemistry notation at no size cost.
fn fonts_with_symbol_fallback() -> egui::FontDefinitions {
    let mut fonts = egui::FontDefinitions::default();
    if let Some(family) = fonts.families.get_mut(&egui::FontFamily::Proportional) {
        family.push("Hack".to_owned());
    }
    fonts
}

#[derive(Clone, Copy, PartialEq, Default)]
enum Tab {
    #[default]
    Single,
    Scan,
}

/// Quantity plotted against the scanned variable.
#[derive(Clone, Copy, PartialEq, Default)]
enum ScanQuantity {
    #[default]
    Pressure,
    CaFraction,
    Selectivity,
}

/// Scan settings as edited in the UI; σ limits are stored in e/Å².
#[derive(Clone)]
struct ScanControls {
    variable: ScanVariable,
    from: f64,
    to: f64,
    points: usize,
}

impl Default for ScanControls {
    fn default() -> Self {
        Self { variable: ScanVariable::Separation, from: 10.0, to: 30.0, points: 9 }
    }
}

#[derive(Default)]
struct App {
    inputs: Inputs,
    sigma_unit: SigmaUnit, // display only; changing it must not mark inputs dirty
    tab: Tab,
    sim: Option<Sim>,
    running: bool,
    dirty: bool, // inputs changed since the current sim was built
    scan_controls: ScanControls,
    scan_quantity: ScanQuantity,
    scan: Option<Scan>,
    scan_running: bool,
    error: Option<String>,
}

impl App {
    fn new(cc: &eframe::CreationContext<'_>) -> Self {
        cc.egui_ctx.set_fonts(fonts_with_symbol_fallback());
        Self::default()
    }

    fn start(&mut self) {
        let finished = self.sim.as_ref().is_some_and(|s| s.steps_done >= s.n_sweeps);
        if self.sim.is_none() || self.dirty || finished {
            match Sim::build(&self.inputs) {
                Ok(sim) => {
                    self.sim = Some(sim);
                    self.dirty = false;
                    self.error = None;
                }
                Err(e) => {
                    self.error = Some(e.to_string());
                    return;
                }
            }
        }
        self.scan_running = false; // one job at a time: wasm is single-threaded
        self.running = true;
    }

    fn scan_spec(&self) -> ScanSpec {
        let c = &self.scan_controls;
        ScanSpec { variable: c.variable, from: c.from, to: c.to, points: c.points, base: self.inputs.clone() }
    }

    /// Resume a paused scan only if nothing it depends on changed; otherwise start afresh.
    fn start_scan(&mut self) {
        let spec = self.scan_spec();
        let resumable = self.scan.as_ref().is_some_and(|s| *s.spec() == spec && !s.is_finished());
        if !resumable {
            self.scan = Some(Scan::new(spec));
        }
        self.running = false; // one job at a time: wasm is single-threaded
        self.scan_running = true;
        self.error = None;
    }

    /// Advance whichever job is running by one frame's worth of sweeps.
    fn step(&mut self, ctx: &egui::Context) {
        if self.running {
            if let Some(sim) = self.sim.as_mut() {
                match sim.advance(SWEEPS_PER_FRAME) {
                    Ok(finished) => self.running = !finished,
                    Err(e) => {
                        self.running = false;
                        self.error = Some(e.to_string());
                    }
                }
            }
        }
        if self.scan_running {
            if let Some(scan) = self.scan.as_mut() {
                match scan.advance(SWEEPS_PER_FRAME) {
                    Ok(()) => self.scan_running = !scan.is_finished(),
                    Err(e) => {
                        self.scan_running = false;
                        self.error = Some(e.to_string());
                    }
                }
            }
        }
        ctx.request_repaint();
    }
}

impl eframe::App for App {
    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let d = Derived::from(&self.inputs);

        egui::TopBottomPanel::top("inputs").show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.heading("Double Layer");
                ui.separator();
                ui.selectable_value(&mut self.tab, Tab::Single, "Single run")
                    .on_hover_text("One simulation with profiles and the full result table.");
                ui.selectable_value(&mut self.tab, Tab::Scan, "Scan")
                    .on_hover_text("A series of runs over plate separation or σ; all other inputs as set below.");
                // egui convention: view controls at the right of the top bar.
                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    egui::widgets::global_theme_preference_switch(ui);
                    ui.separator();
                    let ctx = ui.ctx().clone();
                    if ui.small_button("+").on_hover_text("Zoom in (Cmd/Ctrl +)").clicked() {
                        egui::gui_zoom::zoom_in(&ctx);
                    }
                    if ui
                        .small_button(format!("{:.0} %", 100.0 * ctx.zoom_factor()))
                        .on_hover_text("Reset zoom (Cmd/Ctrl 0)")
                        .clicked()
                    {
                        ctx.set_zoom_factor(1.0);
                    }
                    if ui.small_button("−").on_hover_text("Zoom out (Cmd/Ctrl −)").clicked() {
                        egui::gui_zoom::zoom_out(&ctx);
                    }
                });
            });
            ui.label("Osmotic pressure between two charged planes (Guldbrand et al. 1984).")
                .on_hover_text("Two uniformly charged walls with explicit point-charge counterions; the mono/divalent mix is set either by exchange with a bulk (ΔG°) or held fixed.");
            egui::Grid::new("input_grid").num_columns(2).show(ui, |ui| {
                let mut changed = false;
                ui.label("surface charge σ");
                ui.horizontal(|ui| {
                    let unit = self.sigma_unit;
                    let mut shown = unit.from_e_per_a2(self.inputs.sigma);
                    let speed = 0.0001 * unit.from_e_per_a2(1.0);
                    let range = unit.from_e_per_a2(0.0001)..=unit.from_e_per_a2(0.1);
                    if ui
                        .add(egui::DragValue::new(&mut shown).speed(speed).range(range).max_decimals(6))
                        .on_hover_text("Surface charge density of each wall. Guldbrand: 0.2244 C/m² = 0.014006 e/Å².")
                        .changed()
                    {
                        self.inputs.sigma = unit.to_e_per_a2(shown);
                        changed = true;
                    }
                    egui::ComboBox::from_id_salt("sigma_unit")
                        .selected_text(match unit {
                            SigmaUnit::EPerA2 => "e/Å²",
                            SigmaUnit::CPerM2 => "C/m²",
                        })
                        .show_ui(ui, |ui| {
                            ui.selectable_value(&mut self.sigma_unit, SigmaUnit::EPerA2, "e/Å²");
                            ui.selectable_value(&mut self.sigma_unit, SigmaUnit::CPerM2, "C/m²");
                        })
                        .response
                        .on_hover_text("Unit for σ (1 e/Å² = 16.022 C/m²). Display only.");
                });
                ui.end_row();
                changed |= input_field(ui, "lateral box length [Å]", &mut self.inputs.lxy, 0.5, 10.0..=300.0,
                    "Side of the periodic x–y box. With σ it fixes the ion count via electroneutrality.");
                changed |= input_field(ui, "plate separation 2a [Å]", &mut self.inputs.lz, 0.5, 4.0..=60.0,
                    "Wall-to-wall distance. Guldbrand: 21 Å (monovalent), 12 Å (divalent attraction).");

                ui.label("Na⁺/Ca²⁺ mix set by");
                ui.horizontal(|ui| {
                    changed |= ui
                        .radio_value(&mut self.inputs.exchange, Exchange::DeltaG, "ΔG°")
                        .on_hover_text("Enter the standard reaction Gibbs energy directly.")
                        .changed();
                    changed |= ui
                        .radio_value(&mut self.inputs.exchange, Exchange::BulkActivities, "bulk activities")
                        .on_hover_text("Enter bulk ion activities; ΔG° = −RT ln[a(Ca²⁺)/a(Na⁺)²]. Exact, no activity-coefficient model.")
                        .changed();
                    changed |= ui
                        .radio_value(&mut self.inputs.exchange, Exchange::FixedFraction, "fixed composition")
                        .on_hover_text(HELP_FIXED_FRACTION)
                        .changed();
                });
                ui.end_row();
                match self.inputs.exchange {
                    Exchange::DeltaG => {
                        changed |= input_field(ui, "ΔG° (2 Na⁺ ⇌ Ca²⁺) [kJ/mol]", &mut self.inputs.dg, 0.5, -60.0..=60.0, DG_TOOLTIP);
                    }
                    Exchange::BulkActivities => {
                        let tip = "Bulk activity × c°, i.e. γ·[B] in mM. Only a(Ca²⁺)/a(Na⁺)² = a(CaCl₂)/a(NaCl)² matters, \
                                   an electroneutral and measurable combination.";
                        changed |= input_field(ui, "bulk a(Na⁺) [mM]", &mut self.inputs.a_na_mm, 0.1, 1e-3..=5000.0, tip);
                        changed |= input_field(ui, "bulk a(Ca²⁺) [mM]", &mut self.inputs.a_ca_mm, 0.1, 1e-6..=5000.0, tip);
                        ui.label("⇒ ΔG°");
                        if let Composition::Open { delta_g } = self.inputs.composition() {
                            ui.label(format!("{delta_g:.3} kJ/mol")).on_hover_text(DG_TOOLTIP);
                        }
                        ui.end_row();
                    }
                    Exchange::FixedFraction => {
                        changed |= input_field(ui, "Ca²⁺ charge fraction", &mut self.inputs.ca_fraction, 0.01, 0.0..=1.0,
                            HELP_FIXED_FRACTION);
                        let d = Derived::from(&self.inputs);
                        if let Composition::Closed { ca_fraction } = d.composition {
                            ui.label("⇒ simulated");
                            let text = format!("{} Ca²⁺ per wall, fraction {ca_fraction:.3}", d.ca_per_half);
                            // Whole ions only: small boxes cannot hit small fractions.
                            let off = (ca_fraction - self.inputs.ca_fraction).abs() > 0.005;
                            let label = if off {
                                ui.colored_label(ui.visuals().warn_fg_color, text)
                            } else {
                                ui.label(text)
                            };
                            label.on_hover_text(format!(
                                "Rounded to whole Ca²⁺: steps of {:.3} with {} Ca²⁺ slots per wall. \
                                 Enlarge the lateral box for a finer composition.",
                                1.0 / d.ca_slots as f64,
                                d.ca_slots
                            ));
                            ui.end_row();
                        }
                    }
                }
                changed |= input_field(ui, "number of sweeps", &mut self.inputs.n_sweeps, 500.0, 1000..=2_000_000,
                    "MC sweeps per run (1 sweep = one move per ion); in a scan, per point. The first 20 % are equilibration, not sampled.");
                if changed {
                    self.dirty = true;
                }
            });

            ui.separator();
            ui.horizontal(|ui| {
                ui.label(format!("total charge = {}", d.total_charge))
                    .on_hover_text("Total counterion charge = number of Na⁺ (or twice the number of Ca²⁺). 80 for the Guldbrand default.");
                ui.separator();
                ui.label(format!("σ_eff = {:.5} e/Å²", d.sigma_eff))
                    .on_hover_text("Effective surface charge after rounding the ion count to a multiple of 4 (keeps the cell electroneutral).");
            });

            if self.tab == Tab::Single {
            ui.horizontal(|ui| {
                let label = if self.running { "Stop" } else { "Start" };
                if ui
                    .button(label)
                    .on_hover_text("Start/resume or pause the simulation. Editing an input and pressing Start rebuilds.")
                    .clicked()
                {
                    if self.running {
                        self.running = false;
                    } else {
                        self.start();
                    }
                }
                let frac = self
                    .sim
                    .as_ref()
                    .map(|s| s.steps_done as f64 / s.n_sweeps.max(1) as f64)
                    .unwrap_or(0.0);
                ui.add(egui::ProgressBar::new(frac as f32).show_percentage())
                    .on_hover_text("Fraction of the requested sweeps completed.");
            });
            if self.dirty && self.sim.is_some() {
                ui.label("Inputs changed: press Start to restart with the new values.");
            }
            }
            if let Some(err) = &self.error {
                ui.colored_label(egui::Color32::RED, err);
            }
        });

        if self.tab == Tab::Scan {
            egui::CentralPanel::default().show(ctx, |ui| self.scan_tab(ui));
            if self.running || self.scan_running {
                self.step(ctx);
            }
            return;
        }

        // Side panel, not below the plot: the central panel doesn't scroll, so the table got clipped.
        egui::SidePanel::right("profile_panel").resizable(true).show(ctx, |ui| {
            ui.horizontal(|ui| {
                ui.strong("Profile table");
                if let Some(sim) = self.sim.as_ref() {
                    if ui
                        .button("Copy CSV")
                        .on_hover_text("Copy the table as CSV to the clipboard, for pasting into a spreadsheet.")
                        .clicked()
                    {
                        ui.ctx().copy_text(sim.table_csv());
                    }
                }
            });
            let Some(sim) = self.sim.as_ref() else {
                ui.label("Appears after Start.");
                return;
            };
            egui::ScrollArea::vertical().show(ui, |ui| {
                egui::Grid::new("profile_table").num_columns(6).striped(true).show(ui, |ui| {
                    ui.label("z [Å]").on_hover_text("Position relative to the midplane.");
                    ui.label("x [Å]").on_hover_text("Distance from the lower wall.");
                    ui.label("[Na⁺]").on_hover_text("Simulation, mM.");
                    ui.label("[Ca²⁺]").on_hover_text("Simulation, mM.");
                    ui.label("[Na⁺] PB").on_hover_text("Poisson–Boltzmann (mean field), mM.");
                    ui.label("[Ca²⁺] PB").on_hover_text("Poisson–Boltzmann (mean field), mM.");
                    ui.end_row();
                    for row in sim.coarse_table() {
                        ui.label(format!("{:.2}", row[0]));
                        ui.label(format!("{:.2}", row[1]));
                        for c in &row[2..] {
                            ui.label(format!("{c:.1}"));
                        }
                        ui.end_row();
                    }
                });
            });
        });

        egui::CentralPanel::default().show(ctx, |ui| {
            if let Some(sim) = self.sim.as_ref() {
                ui.label(format!("samples: {}", sim.samples));
                results_grid(ui, &sim.summary());

                ui.separator();
                let reset = ui
                    .horizontal(|ui| {
                        ui.label("Concentration profiles c(z) [mM]")
                            .on_hover_text("Time-averaged ion concentration across the gap; midplane at z = 0, walls at z = ±a.");
                        autoscale_button(ui)
                    })
                    .inner;
                plot_frame(Plot::new("density"), reset)
                    .legend(Legend::default())
                    .x_axis_label("z [Å]")
                    .y_axis_label("c [mM]")
                    .height(320.0)
                    .show(ui, |plot| {
                        plot.line(Line::new(PlotPoints::from(sim.profile(&sim.rho_na))).color(NA_COLOR).name("Na⁺"));
                        plot.line(Line::new(PlotPoints::from(sim.profile(&sim.rho_ca))).color(CA_COLOR).name("Ca²⁺"));
                        let (na_pb, ca_pb) = sim.pb_profiles(200);
                        plot.line(Line::new(PlotPoints::from(na_pb)).color(NA_COLOR).style(LineStyle::dashed_loose()).name("Na⁺ PB"));
                        plot.line(Line::new(PlotPoints::from(ca_pb)).color(CA_COLOR).style(LineStyle::dashed_loose()).name("Ca²⁺ PB"));
                    });
            } else {
                ui.label("Set the inputs above and press Start.");
            }
        });

        if self.running || self.scan_running {
            self.step(ctx);
        }
    }
}

impl App {
    fn scan_tab(&mut self, ui: &mut egui::Ui) {
        let unit = self.sigma_unit;
        let c = &mut self.scan_controls;
        egui::Grid::new("scan_controls").num_columns(2).show(ui, |ui| {
            ui.label("scan over");
            ui.horizontal(|ui| {
                let before = c.variable;
                ui.radio_value(&mut c.variable, ScanVariable::Separation, "plate separation 2a")
                    .on_hover_text("Force curve p(2a): Guldbrand's repulsion → attraction with Ca²⁺.");
                ui.radio_value(&mut c.variable, ScanVariable::Sigma, "surface charge σ")
                    .on_hover_text("Against σ at fixed bulk exchange equilibrium, or at fixed composition.");
                if c.variable != before {
                    (c.from, c.to) = match c.variable {
                        ScanVariable::Separation => (10.0, 30.0),
                        ScanVariable::Sigma => (0.005, 0.03),
                    };
                }
            });
            ui.end_row();
            let (label, speed, range) = match c.variable {
                ScanVariable::Separation => ("range [Å]".to_owned(), 0.5, 4.0..=60.0),
                ScanVariable::Sigma => (
                    format!("range [{}]", if unit == SigmaUnit::CPerM2 { "C/m²" } else { "e/Å²" }),
                    0.0001 * unit.from_e_per_a2(1.0),
                    unit.from_e_per_a2(0.0001)..=unit.from_e_per_a2(0.1),
                ),
            };
            ui.label(label);
            ui.horizontal(|ui| {
                for (bound, name) in [(&mut c.from, "from"), (&mut c.to, "to")] {
                    let is_sigma = c.variable == ScanVariable::Sigma;
                    let mut shown = if is_sigma { unit.from_e_per_a2(*bound) } else { *bound };
                    ui.label(name);
                    if ui
                        .add(egui::DragValue::new(&mut shown).speed(speed).range(range.clone()).max_decimals(5))
                        .on_hover_text("Scan limits, both included. σ points are rounded to whole ions; the table shows the simulated σ_eff.")
                        .changed()
                    {
                        *bound = if is_sigma { unit.to_e_per_a2(shown) } else { shown };
                    }
                }
            });
            ui.end_row();
            ui.label("points");
            ui.add(egui::DragValue::new(&mut c.points).range(2..=50))
                .on_hover_text("Number of runs, evenly spaced. Each runs \"number of sweeps\" from scratch.");
            ui.end_row();
        });

        ui.horizontal(|ui| {
            let label = if self.scan_running { "Stop" } else { "Start scan" };
            if ui
                .button(label)
                .on_hover_text("Start, pause or resume. Changing any setting and pressing Start begins a new scan.")
                .clicked()
            {
                if self.scan_running {
                    self.scan_running = false;
                } else {
                    self.start_scan();
                }
            }
            if let Some(scan) = self.scan.as_ref() {
                if ui
                    .button("Copy CSV")
                    .on_hover_text("Copy all finished points, with error estimates and PB values, as CSV.")
                    .clicked()
                {
                    ui.ctx().copy_text(scan.csv());
                }
            }
            // Fixed width and last in the row: a full-width bar pushed later widgets off-screen.
            let progress = self.scan.as_ref().map_or(0.0, |s| s.progress());
            let done = self.scan.as_ref().map_or(0, |s| s.points().len());
            ui.add(egui::ProgressBar::new(progress as f32).desired_width(220.0).show_percentage())
                .on_hover_text(format!("{done} of {} points finished.", self.scan_controls.points));
        });

        let Some(scan) = self.scan.as_ref() else {
            ui.label("Choose a range and press Start scan. Other inputs come from the panel above.");
            return;
        };

        ui.separator();
        let mut reset = false;
        ui.horizontal(|ui| {
            reset = autoscale_button(ui);
            ui.separator();
            ui.label("plot");
            ui.selectable_value(&mut self.scan_quantity, ScanQuantity::Pressure, "p_osm / kT")
                .on_hover_text(HELP_P_OSM);
            ui.selectable_value(&mut self.scan_quantity, ScanQuantity::CaFraction, "Ca²⁺ charge fraction")
                .on_hover_text(HELP_CA_FRACTION);
            ui.selectable_value(&mut self.scan_quantity, ScanQuantity::Selectivity, "K_sel")
                .on_hover_text(HELP_SELECTIVITY);
        });
        let separation = scan.spec().variable == ScanVariable::Separation;
        let x_of = |x: f64| if separation { x } else { unit.from_e_per_a2(x) };
        let x_label = if separation {
            "2a [Å]".to_owned()
        } else {
            format!("σ [{}]", if unit == SigmaUnit::CPerM2 { "C/m²" } else { "e/Å²" })
        };
        let quantity = self.scan_quantity;
        let (y_label, mc_y, pb_y): (&str, fn(&Summary) -> Option<(f64, f64)>, fn(&PbSummary) -> f64) = match quantity {
            ScanQuantity::Pressure => ("p_osm / kT [mM]", |s| s.p_osm, |p| p.p),
            ScanQuantity::CaFraction => ("Ca²⁺ charge fraction", |s| s.ca_fraction.map(|v| (v, 0.0)), |p| p.ca_fraction),
            ScanQuantity::Selectivity => ("K_sel", |s| s.selectivity.map(|v| (v, 0.0)), |p| p.selectivity),
        };
        plot_frame(Plot::new("scan_plot"), reset)
            .legend(Legend::default())
            .x_axis_label(x_label.clone())
            .y_axis_label(y_label)
            .height(300.0)
            .show(ui, |plot| {
                if quantity == ScanQuantity::Pressure {
                    plot.hline(HLine::new(0.0).color(egui::Color32::GRAY));
                }
                let pb: Vec<[f64; 2]> = scan.pb_curve().iter().map(|(x, p)| [x_of(*x), pb_y(p)]).collect();
                plot.line(Line::new(PlotPoints::from(pb)).color(CA_COLOR).style(LineStyle::dashed_loose()).name("Poisson–Boltzmann"));
                let mc: Vec<(f64, (f64, f64))> =
                    scan.points().iter().filter_map(|p| mc_y(&p.summary).map(|y| (x_of(p.x), y))).collect();
                // Hollow markers drawn first, bars and caps on top: block-averaged errors are often
                // only a few pixels and would otherwise hide under the marker.
                let markers: Vec<[f64; 2]> = mc.iter().map(|(x, (y, _))| [*x, *y]).collect();
                plot.points(
                    Points::new(PlotPoints::from(markers))
                        .shape(MarkerShape::Circle)
                        .radius(4.0_f32)
                        .filled(false)
                        .color(NA_COLOR)
                        .name("simulation"),
                );
                let cap = 0.01 * (x_of(scan.spec().to) - x_of(scan.spec().from)).abs();
                for (x, (y, err)) in &mc {
                    if *err > 0.0 {
                        let (lo, hi) = (y - err, y + err);
                        for seg in [[[*x, lo], [*x, hi]], [[x - cap, lo], [x + cap, lo]], [[x - cap, hi], [x + cap, hi]]] {
                            plot.line(Line::new(PlotPoints::from(seg.to_vec())).color(NA_COLOR).width(1.5_f32));
                        }
                    }
                }
            });

        egui::ScrollArea::vertical().auto_shrink([false, true]).show(ui, |ui| {
            egui::Grid::new("scan_table").num_columns(7).striped(true).spacing([16.0, 4.0]).show(ui, |ui| {
                ui.strong(&x_label);
                ui.strong("p_osm MC").on_hover_text(format!("Simulation, p/kT in mM.\n{HELP_P_OSM}"));
                ui.strong("p_osm PB").on_hover_text("Poisson–Boltzmann, p/kT in mM.");
                ui.strong("Ca²⁺ frac MC").on_hover_text(HELP_CA_FRACTION);
                ui.strong("Ca²⁺ frac PB").on_hover_text("Poisson–Boltzmann Ca²⁺ charge fraction.");
                ui.strong("K_sel MC").on_hover_text(HELP_SELECTIVITY);
                ui.strong("K_sel PB").on_hover_text("Poisson–Boltzmann selectivity.");
                ui.end_row();
                // Monospace so digits line up down each column.
                let cell = |ui: &mut egui::Ui, text: String| {
                    ui.label(egui::RichText::new(text).monospace());
                };
                for p in scan.points() {
                    let s = &p.summary;
                    let pb = s.pb;
                    let sig = |v: Option<f64>| v.filter(|v| v.is_finite()).map_or("–".to_owned(), |v| fmt_sig(v, 3));
                    cell(ui, fmt_sig(x_of(p.x), 4));
                    cell(ui, fmt_err(s.p_osm));
                    cell(ui, fmt_num(pb.map(|p| p.p), 1));
                    cell(ui, fmt_num(s.ca_fraction, 3));
                    cell(ui, fmt_num(pb.map(|p| p.ca_fraction), 3));
                    cell(ui, sig(s.selectivity));
                    cell(ui, sig(pb.map(|p| p.selectivity)));
                    ui.end_row();
                }
            });
        });
    }
}


#[cfg(not(target_arch = "wasm32"))]
fn main() -> eframe::Result<()> {
    let options = eframe::NativeOptions::default();
    eframe::run_native(
        "Double Layer",
        options,
        Box::new(|cc| Ok(Box::new(App::new(cc)))),
    )
}

// Browser entry: eframe drives the `<canvas id="the_canvas_id">` declared in index.html.
#[cfg(target_arch = "wasm32")]
fn main() {
    use eframe::wasm_bindgen::JsCast as _;

    let canvas = web_sys::window()
        .and_then(|w| w.document())
        .and_then(|d| d.get_element_by_id("the_canvas_id"))
        .and_then(|e| e.dyn_into::<web_sys::HtmlCanvasElement>().ok())
        .expect("missing <canvas id=\"the_canvas_id\"> in index.html");

    wasm_bindgen_futures::spawn_local(async move {
        eframe::WebRunner::new()
            .start(
                canvas,
                eframe::WebOptions::default(),
                Box::new(|cc| Ok(Box::new(App::new(cc)))),
            )
            .await
            .expect("failed to start eframe");
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn significant_figures() {
        assert_eq!(fmt_sig(953.17, 4), "953.2");
        assert_eq!(fmt_sig(1.0, 3), "1.00");
        assert_eq!(fmt_sig(0.0123456, 3), "0.0123");
        assert_eq!(fmt_sig(-0.0123456, 3), "-0.0123");
        assert_eq!(fmt_sig(123456.0, 3), "1.23e5");
        assert_eq!(fmt_sig(0.0, 3), "0");
    }
}
