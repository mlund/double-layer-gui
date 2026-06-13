# Double Layer

A small [egui](https://github.com/emilk/egui) application that runs the
Guldbrand *et al.* electric double-layer Monte Carlo simulation from
[faunus](https://github.com/mlund/faunus-rs) and reports the osmotic pressure,
ion molarities, and density profiles between two charged surfaces.

It runs both as a native desktop app (macOS, Windows, Linux) and in the browser
via WebAssembly.

## Run natively

```sh
cargo run --release
```

## Run in the browser

Build the WASM bundle with [Trunk](https://trunkrs.dev):

```sh
rustup target add wasm32-unknown-unknown
cargo install --locked trunk
trunk serve --release      # then open http://localhost:8080
```

## Deploy to GitHub Pages

The `Deploy to GitHub Pages` workflow (`.github/workflows/deploy.yml`) builds
the WASM bundle with `trunk build --release` and publishes it. Trigger it from
the repository's **Actions** tab (it runs on `workflow_dispatch`); the app is
then served at `https://mlund.github.io/double-layer-gui/`.

## Inputs

Surface charge density, x–y box length, z gap (= 2a), the `2 Na⁺ ⇌ Ca²⁺` swap
free energy `dG`, and the number of sweeps. Defaults reproduce the Guldbrand
monovalent case.
