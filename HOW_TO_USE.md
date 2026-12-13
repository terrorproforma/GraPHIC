# How to Set Up, Use, and Run Simulations with GraPHIC

**GraPHIC** (*Graph-Captured Plasma Hybrid-Implicit Code*) is a GPU-native, CUDA-graph-captured kinetic plasma simulator (PIC-MCC/DSMC, Exact ECsim-MG, 3D3V spectral-azimuthal spokes, and hybrid 3D GPU P3M) spanning the electric-propulsion spectrum.

This guide is written for **both humans and AI agents** so you can install, verify, run any built-in thruster benchmark, write custom parameter sweeps or new thruster simulations in Python, visualize outputs, and scale out to cloud GPUs without guesswork.

> **AI Agents:** For a compact, machine-scannable contract of repository paths, exact APIs, invariants, and test gates, also read [`AGENTS.md`](AGENTS.md).

---

New to Studio? [Install Studio](#ai-twin-and-pic-validation) → [Try a 60-step CPU run](#first-studio-run) → [Read the comparison](#read-the-comparison) → [Plan a GPU run](#plan-a-gpu-run).

## 1. Prerequisites

| Component | Recommended (Production GPU) | Minimum (CPU / Smoke Testing) |
| :--- | :--- | :--- |
| **OS** | Linux (Ubuntu 22.04+) or Windows 10/11 | Linux, Windows, or macOS |
| **Python** | 3.10 – 3.12 | 3.10+ |
| **GPU** | NVIDIA CUDA GPU (RTX 3090/4090/5090, L4, A100, H100; CUDA 12+) | None required for CPU inference or quick CPU PIC runs |
| **Core packages** | `numpy>=1.24,<3`, `warp-lang>=1.14,<2`, `scipy>=1.11` | Same dependencies |
| **AI Twin** | The `studio` extra installs `torch>=2.2` | Same installation on CPU or Apple Silicon, no cloud account required |
| **Optional** | `matplotlib` (figures), `pytest` (tests), `nvcc` (compiles custom native CUDA C++ `.cu` hot-path kernels: `TileSmem2DEngine`, super-particle, ECsim-MG, DSMC) | `pytest>=8` |

---

## 2. Quick Install & Verification

### Option 1 · Core simulator CLI from PyPI

The core package includes SHA-256-pinned cross sections and CUDA C++ kernel sources. For the five-model AI Twin, use the [Studio install](#ai-twin-and-pic-validation).

```bash
python -m pip install --upgrade graphic-pic

# Verify GPU visibility, bundled cross sections, and CLI presets
graphic info

# Run a short CPU check. Use --device cuda for an NVIDIA GPU.
graphic run git-optics --quick --device cpu
```

### Option 2 · Source checkout for benchmarks, tests and visualization

**Linux / macOS (`bash`):**
```bash
git clone https://github.com/terrorproforma/GraPHIC.git
cd GraPHIC
pip install -e ".[viz,test]"
```

**Windows (`PowerShell`):**
```powershell
git clone https://github.com/terrorproforma/GraPHIC.git
cd GraPHIC
pip install -e ".[viz,test]"
```

### AI Twin and PIC validation

Follow this tutorial to change one thruster setting, get a prediction from the five-model AI Twin and compare it with a particle-in-cell (PIC) simulation of **your edited design**. The first run works on a laptop without a GPU, cloud account or repository checkout. It tests the workflow. Scoring steady-state accuracy takes a longer run.

#### Install and start Studio

Use Python 3.10 or newer. If you need a fresh environment, run `python -m venv .venv` in your working directory. Activate it with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell.

```bash
python -m pip install --upgrade "graphic-pic[studio]"
graphic models download
graphic studio --open
```

The first command installs [GraPHIC with PyTorch](https://pypi.org/project/graphic-pic/). The second verifies and installs the [159 MiB model bundle](https://github.com/terrorproforma/GraPHIC/releases/tag/ai-twin-v3). Keep the terminal open while using [Studio](http://127.0.0.1:8765/). Next time, activate the same environment and run only `graphic studio --open`.

For development, replace the install command with `python -m pip install -e ".[studio]"` at the repository root. To reproduce version 1.2.2, use `python -m pip install "graphic-pic[studio]==1.2.2"`. The [GitHub release](https://github.com/terrorproforma/GraPHIC/releases/tag/v1.2.2) includes the wheel, source archive and SHA-256 checksums.

#### First Studio run

Choose **Tutorial** in the top toolbar or press `?` outside a text field. The seven lessons stay beside the controls. Use the topic menu to jump to a step, **Full guide** to return here or **Esc** to close the tutorial. If you have unsaved work, use **Export Design JSON** before switching presets.

1. **Pick a baseline.** In **Design**, select `cv2_v3p_05` and choose **AI Twin v3**. Wait for **Ready** in the status bar. On a wide screen the device indicator should show **5/5 v3**. The first prediction loads the models and can take longer. If the Twin is unavailable, see [troubleshooting](#troubleshooting-the-twin).
2. **Change one input.** In the left **Inspector → Operating**, enter `409` in the voltage field **Vₐ** and press Enter. Leave the other inputs alone. Wait for **Ready** again. The Twin recalculates automatically. Read the predicted thrust below the viewport and inspect **Pre-PIC Guard** for warnings. The guard flags potential problems before you spend time on PIC. A green verdict cannot guarantee convergence. This Twin covers CFT/HEMPT designs only.
3. **Inspect the prediction.** In the dual view, the upper half shows electric potential (φ) and the lower half shows electron density on a log scale. Switch to **1:1 CAD** to inspect the geometry, then return to **Dual**. Use **Reset** only if you want to discard your edits.

   ![At 409 V the Dual view shows potential above the centreline and electron density below it, with predicted thrust under the plots.](docs/studio/prediction.png)

   At 409 V the five models predicted **6.74 ± 0.38 mN** in this example. Press `1` through `4` to change views. Drag to pan, scroll to zoom and press `F` to fit. To undo one edit later, double-click its parameter label.

4. **Check the plan.** In tutorial step 4, **Prepare CPU settings** fills in the values below without starting the solver. To set them manually, open the drop-down immediately to the right of **Stop**.

| PIC run setting | First run |
| --- | --- |
| Solver | Active 27D CFT/HEMPT |
| Compute target | Local CPU |
| Quick case | Checked |
| Timestep Δt (ps) | `8` |
| Duration (µs) | `0.00048` |
| Steps per frame | Leave blank for Auto |

5. **Confirm 60 total steps**, then click **Run PIC**. Studio saves all 27 inputs, the prediction and its uncertainty before starting the solver. **Live PIC** shows the simulation as it runs. A quick run may finish before you see a live frame.
6. **Check the result.** The comparison opens automatically. In **Saved inputs**, verify that the **Run** column shows `409` V and that only one value differs from the preset. Look for **Pre-run Twin**, **60 steps** and **Transient**. A zero current or an empty plume this early can be normal.

![The comparison for the same 409 V design shows a transient result, the saved Twin prediction, the last PIC readings and three field maps.](docs/studio/comparison.png)

In this run, **Last PIC** showed **0.20 mN** after just 60 steps. The Twin predicts steady operation. Comparing that prediction to startup thrust would give a misleading error, so Studio leaves the score blank.

#### Read the comparison

Open **Compare** beside **Live PIC**, or select **Validation** in the right panel. Choose a result under **Run history**. The report uses the saved design even if you have since changed the editor.

| What Studio shows | How to interpret it |
| --- | --- |
| **Transient** or **No steady-state score** | **Last PIC** shows available final readings or interval diagnostics. These may still reflect startup. A dash means unavailable. A large gap here cannot establish how accurate the steady-state prediction is. Studio withholds percentage scores and training episodes. |
| **Pre-run Twin** | The prediction was captured before this simulation began. |
| **Recomputed Twin** | Studio ran the model later on the archived inputs. Treat this as a retrospective check. |
| **PIC only** | Measurements are available without a matching prediction. |
| **Δ %** and **Within σ** | The run has paired performance values. A positive error means the Twin predicted too high, a negative error too low. For example, 6 mN predicted versus 8 mN in PIC gives −25%. |

For a scored run, inspect thrust, specific impulse, anode efficiency, divergence, wall erosion and current. Studio computes Δ % as `100 × (Twin − PIC) / |PIC|`, leaving it undefined at zero PIC. **Within σ** means the difference is at most one standard deviation across the five models. Their spread can underestimate error and does not establish a calibrated confidence interval.

In **Plasma fields**, switch between potential and log₁₀ electron density. Hover over a map to read both values at a shared location. The two source maps share a color scale. The **Twin − PIC** map shows where the prediction is higher (orange) or lower (blue). The 97 × 129 Twin grid is sampled at matching PIC coordinates, usually 49 × 65 on CUDA and 25 × 33 in CPU quick mode. Coarse PIC resolution can contribute to discrepancies. Use transient maps for visual inspection only.

#### Save and reopen a design

- **Before a run**, wait for **Ready** and use **Export Design JSON** in the editor to save your inputs and latest prediction. On narrow screens the button reads **Export**.
- **After a run**, Studio keeps the report locally. Bookmark its comparison URL to reopen it with the same server and data directory. A localhost link points to your own machine. Use **Export report** to share a JSON copy.
- **To make another version**, select the saved result and click **Load design**. Edit the restored inputs and launch another run. The original report stays in history.

#### Plan a GPU run

1. From a transient report, choose **Set up 15 µs run…**. This opens settings for a fresh simulation from step zero. You can inspect the plan and close it without starting a job.
2. Choose **Local CUDA** or a configured [remote GPU](#studio-pic-runs-from-a-local-desktop). Local CPU runs are limited to 10,000 steps. Check that **Quick case** is off. Clear **Steps per frame** for automatic sampling, especially after a short test.
3. At `8` ps and `15` µs, expect **1,875,000 steps**. Review the runtime estimate, guard warnings and compute target. For Vertex, use **Check access**, confirm the project and GPU, and review the cap in minutes. A low cap can end the run early. Increasing the cap allows more billable time.
4. Start only when ready. **Vertex AI Spot launches are billable.** Choose **Review Spot GPU run…** and confirm only if you accept the displayed settings and the cost of running the job. Closing the browser leaves a running job active. **Stop** requests cancellation.

**Read convergence.** A full run needs at least 10 µs for scoring. Studio compares mean thrust and current over the last two adjacent 2 µs windows and requires drift of at most 20% in each signal. It also checks outflow, plume sampling, erosion, field diagnostics and physical bounds. A 15 µs run can still fail these checks. Inspect the reason above the comparison table and the traces under **Convergence**. Passing the screen alone cannot establish physical convergence.

For qualifying runs, Studio uses the post-ignition integrator with a plume transit delay for current. It samples exit momentum and net anode charge every 0.5 µs and at completion. Potential, densities and electron temperature are averaged over the final 1 µs. Ion velocities use the final state.

#### Recover a Vertex result

If the tab closed, first reopen Studio. The browser can reconnect while the local server is still running. If the server restarted, check **Compare → Run history** before launching another job.

1. From localhost, select **Find Vertex runs** in the comparison panel. Studio reads the configured Cloud Storage bucket using local `gcloud` credentials.
2. Pick the timestamp and job ID, then click **Open saved result**. Recovery checks the saved request and completed CFT frame. It never launches a GPU.
3. Check the prediction label. Studio preserves a matching saved prediction when available. Otherwise it needs the Twin installed to recompute from the saved inputs. Legacy runs missing any of the 27 inputs cannot be matched safely. Recovered snapshots without convergence data remain unscored.

#### Model files and local data

The downloader checks the archive against a pinned SHA-256. Running it again verifies the installed files. The release contains two fine-tuned models, three trained from scratch, normalization statistics and a separate stability classifier. Training data and user runs stay separate. Restart Studio after installing weights.

For programmatic use, see the [Python example](surrogate-models/DATASET_CARD.md#quickstart-python-usage), [model inventory](surrogate-models/README.md#ai-twin-v3) and [campaign import guide](MDO/README.md#compare-a-cft-campaign-in-studio).

| Data | Wheel default | Editable checkout default |
| --- | --- | --- |
| Model bundle | `~/.graphic/ai-twin-v3` | `out/ai-twin-v3` |
| Reports and summaries | `~/.graphic/studio/runs` and `index` | `out/studio/runs` and `index` |
| Training episodes | `~/.graphic/studio/episodes` | `out/studio/episodes` |
| Candidates | `~/.graphic/studio/candidates` | `out/studio/candidates` |

Here `~` means your user home directory. Set `GRAPHIC_HOME` to replace `~/.graphic` or the checkout’s `out/` directory. Set `GRAPHIC_STUDIO_DATA` to override only the `studio/` directory. Use consistent settings for download, launch, campaign import and training. Studio uses `--model-dir` when supplied. Otherwise it looks for `ai-twin-v3` under the data root and uses local training outputs directly under that root only when the bundle directory is absent.

#### Run history and retraining

Validation uses the latest qualified run per design and model bundle. [Imported campaigns](MDO/README.md#compare-a-cft-campaign-in-studio) have separate retrospective scores and never enter the training pool.

Qualified new runs automatically save native-grid episodes in the Studio `episodes/` directory. Vertex recovery does not add training episodes. Once there are at least three distinct designs, train and review a separate candidate.

```bash
graphic models retrain --epochs 1 --device cpu
graphic studio --model-dir "CANDIDATE_PATH" --port 8766 --open
```

Replace `CANDIDATE_PATH` with the candidate path printed by the training command. Use `--device cuda` on an available CUDA machine. Fine-tuning starts from v3, groups repeated designs for a deterministic holdout, and trains each member against measured targets only. Coarse-grid episodes use canonical geometry inputs with model outputs sampled on the native nodes. The classifier and normalization remain fixed. Check each member’s before/after holdout loss in `report.json`, then evaluate on independent PIC designs before adopting a candidate. The minimum dataset size only supports a pipeline check. No candidate is promoted automatically.

#### Troubleshooting the Twin

| Symptom | What to check |
| --- | --- |
| `graphic models` is missing | Activate the environment where you installed Studio. Check `python -m graphic --version` and `python -m graphic models --help`. If needed, repeat the Studio install above. |
| Studio shows “AI Twin unavailable” | Run `graphic models download` in the same Python environment, then restart the server. Check `torch_available` and `surrogate.checkpoints_present` at [local health](http://127.0.0.1:8765/api/health). |
| Download or verification fails | Check access to the [release assets](https://github.com/terrorproforma/GraPHIC/releases/tag/ai-twin-v3). If installed files fail verification, move the reported `ai-twin-v3` directory aside and rerun the downloader. Keep any locally trained models separate. |
| Validation shows no scores | Check the run status and the convergence reason. Short or interrupted runs cannot supply steady-state scores. Check for a matching Twin prediction and review the [comparison labels](#read-the-comparison). |
| The campaign viewer is already using port 8765 | Run `graphic studio --port 8766 --open`. |

### Studio PIC runs from a local desktop

Start `graphic studio` and open [Studio](http://127.0.0.1:8765/). Open the settings button next to **Stop**. Choose the solver and compute target, then enter **Δt in picoseconds** and **duration in microseconds**. Studio computes `steps = ceil(duration in µs × 1,000,000 / Δt in ps)` and shows the resulting duration. Leave **Steps per frame** empty for automatic sampling.

- **Local CPU** supports short checks up to 10,000 steps. Start with the default 60-step quick case. **Local CUDA** requires a CUDA device visible to NVIDIA Warp. Apple MPS accelerates the AI Twin only.
- **GCP · Vertex AI Spot** runs a new, billable single-GPU job on the project's existing Vertex infrastructure. Sign in with `gcloud auth login` and select **Check access** to check read access to Vertex and GCS. This check allocates no GPU and does not verify launch quota. Choose A100 or H100 and a runtime cap in minutes. Confirm the launch after reviewing the project and settings. Studio uses the project, bucket and pinned image from [the campaign launcher](MDO/gcp/campaign_launcher.py) in `us-central1`. Each job uploads the solver and design and writes the latest available field snapshot under `gs://<bucket>/studio/<job_id>/`. Existing campaigns are independent. Spot capacity can be interrupted. Studio does not automatically resubmit jobs.
- **GPU VM · SSH tunnel** connects to an existing CUDA machine running the same Studio version. Run `graphic studio --host 127.0.0.1 --port 8765` on the VM. On your desktop, use the commands below in separate terminals. Replace `INSTANCE` and `ZONE` with the Compute Engine VM name and zone. Keep the tunnel open. The desktop records the prediction before sending the design to the VM. The VM can run PIC without model weights.

```bash
gcloud compute ssh INSTANCE --zone ZONE -- -N -L 127.0.0.1:18765:127.0.0.1:8765
graphic studio --gpu-port 18765
```

For CFT on a Vertex A100, the wall estimate includes a rough allowance from one cold run of about 150 seconds for provisioning, 160 seconds for initial compilation and another 66 seconds at the first resampling step (2,000). Spot waits vary. Other targets show solver time only. The first estimate uses short local CPU measurements or a rough GPU reference of 135 steps/s from the warm portion of a short Studio CFT run on an A100. Machine, grid, particle population and sampling interval can change performance considerably. Later estimates use the latest completed run on that target with the same solver and quick setting. While running, Studio reports the worker's measured steps per second over up to eight frame intervals and divides remaining steps by that rate. Vertex startup, queue time and first-time CUDA compilation can take several minutes. Vertex samples the latest GCS frame every few seconds, so intermediate frames may be skipped.

For a missing result, [recover it in Studio](#recover-a-vertex-result). To check a remote job independently, look up its ID in the Vertex console or run `gcloud ai custom-jobs list --region us-central1` and look for `graphic-studio-<job_id>`. **Export Design JSON** includes the run plan, remote ID and last received frame.

#### Studio API

| Request | Result |
| --- | --- |
| `GET /api/health` | Check runtime, GPU availability and model installation |
| `GET /api/presets` | Available designs with their full parameter sets and reference PIC metrics |
| `POST /api/predict` | Submit `{"preset_id":"cv2_v3p_05"}` or `{"params":{...}}` for local inference. Send the full edited parameter set to reproduce a design. |
| `POST /api/diagnose` | Analyze an existing simulation result by supplying a file path or a run object |
| `POST /api/sim/plan` | Preview steps, simulated duration and estimated wall time without submitting a job |
| `POST /api/sim/check` | Check remote access with `{"device":"vertex"}` or `{"device":"tunnel"}` without launching a GPU |
| `POST /api/sim/start` | Start the requested simulation and return the job ID and stream URL |
| `GET /api/sim/active` | List active jobs on this Studio server |
| `GET /api/sim/stream?job_id=<id>` | Stream phases, frames and completion events |
| `POST /api/sim/stop` | Request cancellation with `{"job_id":"<id>"}` |
| `GET /api/validation` | List saved summaries |
| `GET /api/validation?job_id=<id>` | Read the saved prediction and, after completion, the comparison report |
| `POST /api/validation/vertex` | List Studio jobs with a saved request and snapshot in the configured bucket |
| `POST /api/validation/recover` | Open or recover a completed Studio Vertex result with `{"job_id":"<id>"}` |

Use `preset` for simulation requests and `preset_id` for predictions. Plan and start accept the same JSON. For a fixed step count, supply `steps`. For a physical duration, supply `duration_us` and exactly one of `dt_ps` or `dt_s`. Remote start, check, stop and Vertex recovery requests require local access with the `X-Studio-Cloud: 1` header. The following example previews 2,000 steps with `POST /api/sim/plan`. Sending it to `/api/sim/start` would incur cloud charges.

```json
{"preset":"cv2_v3p_05","device":"vertex","gpu":"a100","timeout_min":10,"dt_ps":8,"duration_us":0.016}
```

### Verify Your Installation & GPU

```bash
# 1. Confirm CLI, package import, CUDA device visibility, and Xenon SHA-256 integrity
graphic info
graphic list

# 2. Run the smoke tests from a checkout with the test extra installed
pytest modern/tests/pic2d/test_pic2d_git_optics.py modern/tests/pic2d/test_pic2d_electrospray_p3m.py -q
```

If you don't want to editable-install the package yet, you can run directly from the repo root by setting `PYTHONPATH`:
- **Linux/macOS:** `export PYTHONPATH=modern/src:modern`
- **Windows PowerShell:** `$env:PYTHONPATH = "modern\src;modern"`

> **First-run Warp JIT note:** The very first time you execute a solver on a fresh machine, NVIDIA Warp compiles its CUDA/LLVM kernels to a local cache (`~/.cache/warp` or `%LOCALAPPDATA%\NVIDIA\warp`). That one-time compile takes ~10–30 s; every subsequent run reuses the cached PTX/LLVM binaries immediately.

---

## 3. Running Built-In Thruster Benchmarks (CLI)

Every electric-propulsion regime in GraPHIC ships with a turnkey CLI script under `modern/scripts/bench_paper_*.py`.

**Rule of thumb:**
- Pass **`--quick`** for a fast 5–30 s smoke run to verify setup, inspect JSON schema, or iterate on code.
- Omit `--quick` for the **full publication-fidelity run** (measured on NVIDIA H100 / RTX 5090).
- Pass **`--device cuda`** (default on GPU machines) or **`--device cpu`** (multi-core LLVM Warp fallback).
- Pass **`--output-json path/to/out.json`** (and optionally **`--output-md path/to/out.md`** and **`--output-snapshot path/to/snap.npz`**) to save structured diagnostics and 2D/3D field snapshots for post-processing or plotting.

| Thruster Family / Benchmark | Script (`modern/scripts/...`) | Quick Smoke (`--quick`) | Full Run (`1× H100` wall-clock) |
| :--- | :--- | :--- | :--- |
| **Powis (2025) 500 µs He-4 Penning (1×–8× GPU)** | `bench_paper_powis2025.py` | `python modern/scripts/bench_paper_powis2025.py --quick --device cuda` | **1.17 h** (1× H100, `19.9 ps/p-st`) / **30.16 min** (8× H100 Mega, `8.38 ps/p-st`) / **1.96 h** (1× A100, `5.09×` vs. PICASO-G) |
| **Hall Thruster 2D Axial-Azimuthal ECDI (Charoy 2019)** | `bench_paper_charoy2019.py` | `python modern/scripts/bench_paper_charoy2019.py --quick --device cuda` | **1.10 h** (`20 µs`, `39×` vs. WarpX H100; **`49.0 ps/p-step`** at `131.3M` p via `TileSmem2DEngine`) |
| **Annular Hall Thruster 2D-rz (SPT-100 vs. LIF)** | `bench_paper_spt100.py` | `python modern/scripts/bench_paper_spt100.py --quick --device cuda` | **28.3 min** (`10 µs`, `120×100`, Exact ECsim-MG) |
| **Cusped-Field / HEMPT 10-Rung GPU Ablation** | `bench_paper_ablation_ladder.py` | `python modern/scripts/bench_paper_ablation_ladder.py --quick --device cuda` | ~3 min (all 10 ablation rungs, `0.954 ns/p-step` at `L8`) |
| **Gridded Ion Thruster — NSTAR Single-Aperture Optics + CEX** | `bench_paper_git_optics.py` | `python modern/scripts/bench_paper_git_optics.py --quick --device cuda` | **38.3 s** (`4 µs`, `48×322`, `0.0%` imp.) |
| **Gridded Ion Thruster — Unscaled 30 cm Ring-Cusp Chamber** | `bench_paper_git_discharge.py` | `python modern/scripts/bench_paper_git_discharge.py --quick --device cuda` | **97.1 s** (`10 µs`, Xe/Xe⁺/Xe²⁺) |
| **Penning Crossed-Field Spoke (LANDMARK 2D)** | `bench_paper_penning_spoke.py` | `python modern/scripts/bench_paper_penning_spoke.py --quick --device cuda` | **23.5 min** (`40 µs`, `16.1M` p, **`43.7 ps/p-step`** via `TileSmem2DEngine`; `8.59 min` / `10 µs` baseline) |
| **Magnetic Nozzle / Helicon Plume & Detachment** | `bench_paper_magnetic_nozzle.py` | `python modern/scripts/bench_paper_magnetic_nozzle.py --quick --device cuda` | **1.81 min** (`14 µs`, `175k` st, **`4.33×` faster** via multi-SM axial PCR, Ar⁺, `M_pk = 3.23`) |
| **Electrospray / ILIS Hybrid 3D GPU P3M + 0.50 m ToF** | `bench_paper_electrospray.py` | `python modern/scripts/bench_paper_electrospray.py --quick --device cuda` | **67.0 s** (`100 ns`, P3M) / **17.8 s** (PM-only) |
| **3D3V Spectral-Azimuthal Spokes (Zero Tunable $\alpha$)** | `bench_paper_3d3v_spokes.py` | `python modern/scripts/bench_paper_3d3v_spokes.py --quick --device cuda` | **10.6 min** (`1×` or `2× H100` NCCL) |
| **100k-Step Energy Conservation (ECsim vs. Explicit)** | `bench_paper_energy_conservation.py` | `python modern/scripts/bench_paper_energy_conservation.py --quick --device cuda` | ~90 s (`100,000` steps) |
| **Turner et al. (2013) 1D3V Helium RF-CCP** | `bench_paper_turner2013.py` | `python modern/scripts/bench_paper_turner2013.py --quick --device cuda` | ~2 min (Cases 1–4) |

### Example: Full NSTAR Ion Optics Run with JSON + 2D Snapshot Export

```bash
python modern/scripts/bench_paper_git_optics.py \
  --device cuda \
  --duration-us 4.0 \
  --v-screen 1100 \
  --v-accel -180 \
  --output-json out/nstar_optics.json \
  --output-md out/nstar_optics.md \
  --output-snapshot out/nstar_optics_snap.npz
```

To discover all available CLI options on any script, run:

```bash
python modern/scripts/bench_paper_<name>.py --help
```

---

## 4. Choosing the Right Solver Engine

| Physics / Geometry Problem | Recommended Python Entrypoint | Key Capabilities |
| :--- | :--- | :--- |
| **General axisymmetric 2D-rz thruster** (Hall, CFT/HEMPT, custom channel + ceramic walls + magnetic topology) | `graphic.pic2d.simulation.PIC2DSimulation` (or `annular_hall.build_spt100_pic_config`) | Exact ECsim-MG, stretched meshes, cut-cell boundaries, Vaughan SEE, sputtering, spatial neutrals, MCC, Coulomb collisions, CUDA-graph capture |
| **2D axial-azimuthal ($x$–$y$) Hall ECDI** (periodic in $y$) | `graphic.pic2d.landmark_hall_2d.LandmarkHall2DSolver` | Shared-memory FFT + multi-SM PCR (`TileSmem2DEngine`), explicit or Exact ECsim, CUDA-graph super-step, **`49.0 ps/p-step`** at `131.3M` p on H100 |
| **2D crossed-field Penning spoke** ($x$–$y$ grounded box) | `graphic.pic2d.landmark_penning_2d.LandmarkPenning2DSolver` / `graphic.pic2d.powis2025_tile.Powis2025TileSolver` | 2D SMEM DST-I + PCR (`TileSmem2DEngine`), `43.7 ps/p-step` general exact-`int64`; `8.38–33.3 ps/p-step` (`5.09×–19.9×` vs. PICASO-G) on 1× A100 / 1×–8× H100 Mega |
| **Reusable 2D GPU PIC/Poisson primitives** | `graphic.pic2d.cuda_tile_engine.TileSmem2DEngine` | Arbitrary-grid `32×32` Tile-SMEM exact `int64` CIC, SMEM FFT/DST-I + $O(\log_2 N)$ multi-SM PCR, variable-coeff axial PCR + warp-shuffle PCG, adaptive dual-path native CUDA push+deposit |
| **Ion optics / electrostatic accelerator grids** | `graphic.pic2d.git_ion_optics.NSTAROpticsSolver` | Cylindrical MG + Boltzmann electrons, Clausing neutral gas, CEX erosion, `~1e-15` FP64 Poisson residual |
| **Ring-cusp gridded-ion discharge chamber** | `graphic.pic2d.git_discharge.GITDischargeSolver` | Biot-Savart exact $\nabla\cdot\mathbf{B}=0$ ring cusps, Xe/Xe⁺/Xe²⁺, primary + thermal electrons, Exact ECsim-MG |
| **Magnetic nozzle / helicon expanding plume** | `graphic.pic2d.magnetic_nozzle.MagneticNozzleSolver` | Biot-Savart solenoid, ambipolar potential drop, diamagnetic $J_\theta$, ion detachment angle |
| **Electrospray / ILIS colloid & ionic-liquid plumes** | `graphic.pic2d.electrospray_p3m.ElectrosprayP3MSimulation` | Hybrid 3D GPU P3M (exact short-range Coulomb + axisymmetric PM), EMI-BF₄ dimer/trimer fragmentation, 0.50 m ToF |
| **First-principles 3D3V azimuthal spokes** | `graphic.pic2d.warp_azimuthal_3d.WarpAzimuthal3DEngine` | Spectral-azimuthal modes $m=0\dots M$ coupled to $(r,z)$ particles, zero tunable Bohm $\alpha$, multi-GPU NCCL support |

---

## 5. Writing Custom Simulations in Python (Verified Examples)

All snippets below use the exact `graphic.pic2d` API and run directly on CUDA (`device="cuda"`) or CPU (`device="cpu"`). Note: `graphic.pic2d` is a clean public alias of `cft_revival.pic2d` — both import paths work identically.

### Example A: Parametric Voltage Sweep on NSTAR Ion Optics (GPU)

```python
from graphic.pic2d.git_ion_optics import NSTAROpticsConfig, NSTAROpticsSolver

for v_accel in (-150.0, -180.0, -250.0):
    cfg = NSTAROpticsConfig(
        nr=32,
        nz=160,
        v_screen_v=1100.0,
        v_accel_v=v_accel,
        enable_cex=True,
        use_cuda_graph=True,
        device="cuda",  # use "cpu" if no NVIDIA GPU is available
        seed=42,
    )
    solver = NSTAROpticsSolver(cfg)
    result = solver.run(total_steps=400, diag_interval=100)
    print(
        f"V_accel={v_accel:6.1f} V | "
        f"throughput={result.steps_per_sec:7.1f} st/s | "
        f"ns/p-step={result.ns_per_particle_step:.3f} | "
        f"summary keys={list(result.summary.keys())[:6]}"
    )
```

### Example B: Custom Magnetic Nozzle Plume Simulation (Argon or Xenon)

```python
from graphic.pic2d.magnetic_nozzle import MagneticNozzleConfig, MagneticNozzleSolver

cfg = MagneticNozzleConfig(
    nr=32,
    nz=64,
    b0_t=0.05,          # 50 mT throat magnetic field
    te0_ev=10.0,        # 10 eV throat electrons
    n0_m3=5e16,         # throat plasma density
    propellant="Ar",    # "Ar" or "Xe"
    ppc_throat=16,
    use_cuda_graph=True,
    device="cuda",
    seed=7,
)
solver = MagneticNozzleSolver(cfg)
res = solver.run(total_steps=400, diag_interval=100)
print("Elapsed (s):", round(res.elapsed_s, 2))
print("div(B) check:", res.magnetic_divergence)
print("Summary:", res.summary)
```

### Example C: Electrospray ILIS Hybrid 3D P3M vs. PM-Only Ablation

```python
from graphic.pic2d.electrospray_p3m import (
    ElectrosprayConfig,
    ElectrosprayP3MSimulation,
    P3MConfig,
)

for enable_pp in (True, False):
    cfg = ElectrosprayConfig(
        p3m=P3MConfig(nr=100, nz=240, enable_pp=enable_pp, enable_pm_space_charge=True),
        current_na=250.0,
        dt_ps=0.25,
        duration_ns=20.0,    # use 100.0 ns for full steady-state ToF & plume statistics
        steady_start_ns=10.0,
        macro_weight=4.0,
        device="cuda",
        seed=1,
    )
    out = ElectrosprayP3MSimulation(cfg).run(verbose=False)
    mode = "Hybrid P3M" if enable_pp else "PM-only   "
    perf = out["performance"]
    prop = out["propulsion"]
    print(
        f"{mode} | wall={perf['wall_s']:.2f} s | "
        f"steps/s={perf['steps_per_sec']:.0f} | "
        f"theta_95={prop['theta_95_deg']:.2f} deg | "
        f"Isp={prop['isp_s']:.0f} s"
    )
```

### Example D: General Axisymmetric 2D-rz Hall Thruster (`PIC2DSimulation`)

```python
from graphic.pic2d.annular_hall import (
    SPT100Spec,
    build_spt100_pic_config,
    load_spt100_cross_sections,
)
from graphic.pic2d.simulation import PIC2DSimulation

# Customize thruster geometry, voltage, mass flow, or magnetic field
spec = SPT100Spec(
    discharge_voltage_v=300.0,
    anode_mass_flow_kg_s=5.0e-6,
    peak_br_t=0.020,
)
cfg, field_map, _ = build_spt100_pic_config(
    spec,
    grid_scale=1.0,        # integer cell alignment with inner/outer bore radii (60x50)
    dt_s=1.0e-11,
    target_pairs=12_000,
    use_exact_ecsim=True,  # unconditionally energy-conserving semi-implicit
    enable_see=True,
    enable_local_ecdi=True,
    seed=100,
)

sim = PIC2DSimulation(
    cfg,
    field_map,
    cross_sections=load_spt100_cross_sections(),  # required when MCC is enabled
    backend="warp-cuda",   # "warp-cuda", "warp-cpu", or "cpu"
    device="cuda:0",
    step_graph=True,       # CUDA-graph capture for zero launch overhead
)
state = sim.run(steps=200)
print(
    f"grid={cfg.grid.radial_cells}x{cfg.grid.axial_cells} | "
    f"t={state.time_s*1e9:.2f} ns | "
    f"Ne={len(state.electrons.r_m)} | "
    f"Ni={len(state.ions.r_m)} | "
    f"phi_max={float(state.phi_v.max()):.1f} V"
)
```

---

## 6. Inspecting Outputs & Visualizing Results

### JSON & NPZ Outputs
- Every `bench_paper_*.py` script writes a **self-describing JSON report** (`--output-json`) containing:
  - `config`: exact grid, timestep, potentials, magnetic field, and seed
  - `performance`: `elapsed_s`, `steps_per_sec`, `ns_per_particle_step`, `mean_total_particles`, `graph_captures`
  - `summary`: thruster-specific physical observables (thrust, $I_{\mathrm{sp}}$, beam current, peak velocity, sheath potential, erosion rate, spoke frequency, detachment angle, energy drift)
  - `history`: time-series diagnostics sampled every `--diag-interval` steps
- When `--output-snapshot out.npz` is passed, 2D arrays (`phi_v`, `n_e_m3`, `n_i_m3`, `t_e_ev`, `b_r_t`, `b_z_t`, coordinates) are saved in standard NumPy `.npz` format.

### Interactive 60 FPS WebGL2 3D Showcase
Open [`modern/visualization/graphic_3d_showcase.html`](modern/visualization/graphic_3d_showcase.html) directly in any modern browser (Chrome, Edge, Firefox, Safari) — no web server or internet connection required. It displays all 9 NVIDIA H100 thruster simulations with orbit/zoom controls, cutaway views, and particle/field toggles.

### Regenerating Paper Figures & 4K GPU Renders
```bash
# Publication white-background cross-sections & quantitative figures
python modern/scripts/generate_paper_figures.py
python modern/scripts/generate_universal_ep_figures.py

# 4K GPU-ray-marched 3D volumetric renders (requires CUDA GPU)
python modern/scripts/render_3d_thruster_showcase.py
python modern/scripts/render_3d_universal_ep.py
```

---

## 7. Multi-GPU & Cloud GPU Fanout (GCP H100 / L4 / A100)

### Multi-GPU 3D3V Spokes (NCCL)
```bash
python modern/scripts/bench_paper_3d3v_spokes.py \
  --ranks 2 --comm-backend nccl --device cuda \
  --output-json out/spokes_2gpu.json
```

### Parallel Cloud GPU Campaigns (`gcp_fanout.py`)
To launch multiple independent thruster simulations in parallel across Spot/On-Demand GCP GPU VMs, write a JSON job list (each entry specifies `name`, `script`, and `args: list[str]`) and run:

```bash
# Always preview cost and commands first with --dry-run
python modern/scripts/gcp_fanout.py batch \
  --gpu h100 --region us-central1 \
  --jobs-json my_jobs.json --dry-run
```

---

## 8. Running the Verification Test Suite

Run the verification suite from the repository root with the `test` extra installed.

```bash
# Collect CPU and CUDA tests without executing them
pytest modern/tests/pic2d --collect-only -q

# Fast targeted verification across thruster families (~1 min on GPU)
pytest modern/tests/pic2d/test_pic2d_git_optics.py \
       modern/tests/pic2d/test_pic2d_electrospray_p3m.py \
       modern/tests/pic2d/test_pic2d_magnetic_nozzle.py \
       modern/tests/pic2d/test_pic2d_spt100_annular.py -q

# Full verification suite
pytest modern/tests/pic2d -q
```

---

## 9. Common Pitfalls & Troubleshooting

1. **`--device cuda` vs. `backend="warp-cuda"`:**
   - The 6 specialized thruster configs (`NSTAROpticsConfig`, `GITDischargeConfig`, `LandmarkHall2DConfig`, `LandmarkPenning2DConfig`, `MagneticNozzleConfig`, `ElectrosprayConfig`) take `device="cuda"` or `device="cpu"`.
   - The general `PIC2DSimulation` constructor takes `backend="warp-cuda"` (with `device="cuda:0"`), `"warp-cpu"`, or `"cpu"`.
2. **CUDA Graph Capture (`use_cuda_graph=True` / `step_graph=True`):**
   - Enabled by default on CUDA for maximum throughput (sub-nanosecond/particle-step).
   - If you are debugging a custom kernel or hit a driver/WSL capture quirk, disable capture via `--no-cuda-graph` (or `use_cuda_graph=False` / `step_graph=False`) to get exact per-kernel tracebacks.
3. **Particle Buffer Capacity (`capacity_factor`):**
   - CUDA-graph-captured runs pre-allocate fixed-size device particle buffers. If your custom high-density/high-ionization simulation grows dramatically in particle count, increase `capacity_factor` (e.g., `2.5` or `3.0`) or shorten `compact_interval`.
4. **CPU Mode Timing Expectations:**
   - `--device cpu` compiles the same Warp kernels to multi-core LLVM CPU code. Use `--quick` (or reduced grid/particle counts) when iterating on CPU; reserve full multi-microsecond campaigns for a CUDA GPU (H100 runs `5×–418×` faster than a 24-core workstation CPU).
5. **Reproducibility & Provenance:**
   - Always pass an explicit `seed=<int>`. Atomic cross-section tables in `modern/spec/pic2d/` are SHA-256 hash-verified at load time — do not edit those JSON files without updating their build scripts and hashes.
