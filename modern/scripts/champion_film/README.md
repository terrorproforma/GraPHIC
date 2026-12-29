# GraPHIC · First Light

This cut follows three xenon cusped-field thrusters from the Stage 4A prospective trial. Design 11 produced the most thrust of the completed trials. Designs 11 and 06 fell below the study's 1,000-hour projected wall-life requirement. Design 05 had the highest simulated anode efficiency.

## Read the pictures

- The opening and closing product shots show illustrative tracers. A midpoint integrator follows the final PIC grid's mean radial and axial ion velocities, with uniformly distributed azimuths. These streaks show flow direction. They do not track individual simulated particles.
- The cutaways use the three ceramic bore profiles and magnet frustums resolved by the campaign code. The metal finish, edge highlights, lighting and exploded view are artistic treatments. The outer case is hidden.
- From 22 to 34 seconds all three designs share a simulation clock. Design 05 plays again on its own from 40 to 48 seconds. The 30-second portrait cut shows the three startups at 6–18 seconds. These shots require actual time series of ion density from the reruns. The renderer revolves the 2D axisymmetric PIC fields about the axis and integrates false colour along camera rays. The luminance depends on both density and path length. It has no optical calibration.
- The three exit-thrust traces are interval averages from the corresponding reruns. The performance comparison at 34 seconds returns to the original prospective trial and its final-window fields. Its anode efficiencies and thrusts are integrated results. Wall life is an extrapolation from simulated erosion. No hardware duration test was performed.
- Amber ticks mark samples where the raw grid minimum or maximum exceeded the campaign's potential limits. The recorder samples more often than the solver checks those limits. A completed job can therefore contain flagged samples. Reaching the end of the study window does not establish convergence.
- The stereo score is synthesized locally. In the simultaneous startup sequence, the three recorded beam-current histories modulate filtered noise from left to right in display order. The separate 18-second science clips are silent.
- Each individual clip has an electric potential section on the left. The colour scale clips at 0 and 800 V. The right view is a fixed-transfer-function volume of ion density. Playback covers one microsecond per second, followed by a three-second hold on the last field. The nominal 15 µs end is 14.992 µs for 05 and 06 due to timestep alignment.
- The diagnostic reel has three 18-second chapters in order 11, 06, 05. Each recorded sample occupies one video frame. The final frame holds to the next chapter boundary. The three sections show the mirrored plasma domain with nearest-neighbour display and fixed colour scales. The traces below use the full grid, including values beyond the potential colour scale. The CSV gives zero-based video frame numbers, positions of the extrema in millimetres and the exact thresholds. Inspect the NPZ arrays for quantitative work.

## Render existing captures

Run from the repository root on a Metal-capable Mac with clang, the system SF and Menlo fonts, Python 3.12, NumPy, Pillow, SciPy and FFmpeg with libx264. Set up a local environment with the project's Python dependencies first.

The original plan, matching results and episodes belong under `out/cft_hempt_cleanv2_v3_prospective_32/`. Use the original 32-design plan. The subsequent eight-design lifetime batch used the same cloud campaign directory. The training montage reads the 1,926 episodes under `out/cft_hempt_cleanv2_s4a_clean_labels/episodes/`. These large inputs are outside Git.

```sh
python modern/scripts/champion_film/render.py --help
python modern/scripts/champion_film/render.py --captures out/champions/captures
```

The renderer writes the master, a two-pass GitHub copy below 10 MB, a vertical cut, a synchronized comparison, three uncut replays, a field review with a CSV, and two stills under `out/champions/release/`. The `--only` flag selects an individual output. The renderer never submits cloud jobs.

## Record a new run

The movie observer runs inside the campaign evaluator. It samples on existing diagnostic boundaries without changing the physics, seeding, accumulation or stability checks. The initial frame comes directly from the seeded state. Subsequent frames are instantaneous charge-independent particle-number densities with macro weights and shape volumes, plus the solver potential. The default stride is 4,000 steps and the last frame is always included. Each NPZ stores the coordinate grid, mask, design parameters, campaign, seed, timestamps and fields. The companion JSON holds the rerun metrics.

```sh
plan=out/cft_hempt_cleanv2_v3_prospective_32/plan.json
python MDO/scripts/capture_champion.py --help
python MDO/scripts/capture_champion.py --plan "$plan" --design-id cv2_v3p_05 --output out/champions/smoke --device cpu --quick
```

On a CUDA machine, repeat the quick check with `--device cuda` before removing `--quick` for a full capture. The other design IDs are `cv2_v3p_06` and `cv2_v3p_11`. Rendering checks the seed, design parameters, grid, monotone step sequence, end time, result status and potential extrema at every timestamp that the movie and the result JSON share.

The volume renderer smooths ion density for display over 0.68 samples in time and less than one node in space, keeping the two temporal endpoints separate. It normalizes spatial weights over nodes inside the bore and open plume. This prevents a tiny cut cell centred inside ceramic from spreading an artificial bright ring into the plasma. Intermediate frames interpolate between neighbouring samples. The raw arrays remain untouched.

## From particles to propulsion

The long film follows Design 05 from a question about wall wear to a proposed hardware experiment. Its eight chapters cover kinetic simulation, GPU execution, benchmarks, the design campaigns, AI Twin v3, the three recorded startups, GraPHIC Studio and the command line. The source for the spoken lines is `story.txt`. Rendered files live in `out/champions/documentary/release/`.

The development checkout includes large study inputs outside version control. Besides the captures and archives listed above, this edit uses the five Powis 500 µs records in `out/powis2025_all_gpus/`, the matched designs in `out/cft_hempt_cleanv2_champ_ab_twins_4/` and `out/cft_hempt_cleanv2_26d_w1_192/`, and the prospective campaign's `signoff_3d3v/results/`. The benchmark replay and the application illustrations come from `modern/paper/figures/`. The field atlas uses the clean-label dataset. The eight-chapter film uses a new locally synthesized score and an English synthetic voice.

The narration environment needs kokoro-onnx, soundfile and SciPy. Put `kokoro-v1.0.onnx` and `voices-v1.0.bin` from the [Kokoro ONNX model release](https://github.com/thewh1teagle/kokoro-onnx/releases/tag/model-files-v1.0) in `out/champions/documentary/tts/`. The render environment uses the same dependencies as First Light. Use these commands from the repository root, with the appropriate Python environment for each command.

```sh
film=modern/scripts/champion_film
python "$film/narrate.py" --help
python "$film/narrate.py"
python "$film/documentary.py" --help
python "$film/documentary.py" time
python "$film/documentary.py" sample opening title energytest hardware race maps close
python "$film/documentary.py" render
python "$film/documentary_sound.py" --help
python "$film/documentary_sound.py"
python "$film/documentary.py" mux
```

The speech cache is keyed by voice, speed and spoken text. Rebuild the timeline and audio after a text edit. Pass scene names to `render` to replace individual shots. The muxer checks shot lengths and the audio duration. The resulting MP4 includes chapter markers and selectable English captions. Standalone SRT and Markdown files accompany the film.

Studio images are real application states saved in `out/champions/documentary/stills/`. To replace them, use a separate copy of the Studio index and runs with the archived Design 05 comparison and the five local v3 models. Point `GRAPHIC_STUDIO_DATA` at this copy and run `graphic studio --port 18272`. With Playwright and Chrome installed, run `python modern/scripts/champion_film/record_studio.py --help` and then `python modern/scripts/champion_film/record_studio.py --capture`. This changes the voltage in the open demo, resets it and submits one local 60-step CPU check. It leaves the archived comparison in the history. The demo requires no cloud dispatch.

The 60-step fields illustrate a transient. The separate archived comparison uses the original 14.992 µs result and a retrospective prediction. Its residual map uses a different scale from the two potential maps. Neither the rerun nor the original projection establishes hardware endurance.
