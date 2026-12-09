# TRACE: Tracking & Rendering for Automated Citrus Evaluation

TRACE is a small-scale, simulation-first pipeline for citrus grading on a conveyor:

1. **Simulate** how fruit move on the line.
2. **Render** the result photorealistically.
3. **Grade** the fruit with a model trained only on synthetic images.

Two parts work today:

- **Phase 1, mechanics and simulation:** a discrete element model (DEM) of oranges dropping onto a moving belt, written in Python and Numba, checked against hand calculations and rendered in Blender.
- **Phase 3, grading:** a mould detector trained only on Blender renders, scoring AUC 0.82 on real lemon photos it never saw (see [`trace-v0/`](trace-v0/README.md)).

![Simulated oranges on a conveyor belt](simulation/preview.gif)

*Full video: [`simulation/simulation.mp4`](simulation/simulation.mp4) (11 s, 1280 × 720, 30 fps). The motion comes from the physics model; Blender only draws it.*

## Phase 1: fruit on a conveyor belt

### What is simulated

Twenty oranges, 32–40 mm in radius, fall 150 mm from a feeder onto a rubber belt moving at 0.3 m/s. The feeder releases them at uneven intervals. Each orange is a sphere moving in the vertical plane along the belt, and every contact (fruit on belt, fruit on fruit) uses the Hertz–Mindlin model, the same family as EDEM's default:

- **Normal force:** a Hertz spring, F = (4/3) E\* √R\* δ^(3/2), plus a damper set from the coefficient of restitution e. Here δ is the overlap between the two bodies, E\* their effective Young's modulus and R\* their effective radius.
- **Tangential force:** a Mindlin spring plus damper, capped by Coulomb friction μF_n, where μ is the sliding friction coefficient and F_n the normal force.
- **Rolling resistance:** a constant torque μ_r F_n R that opposes rotation, where μ_r is the rolling resistance coefficient and R the fruit radius.
- **Integration:** velocity Verlet with a time step of about 0.1 ms (about 1/100 of an impact), compiled with Numba. The 11 s run takes under a second.

### Checks against hand calculations

`dem/run_belt.py` runs these checks before the feeder run. The hand calculations are in [`mechanics/calcs.ipynb`](mechanics/calcs.ipynb).

| Check | Expected | Simulation |
| --- | --- | --- |
| Single fruit placed on the belt, no rolling resistance: final speed | 2V/7 = 0.0857 m/s, for a solid sphere (V = belt speed) | 0.0857 m/s |
| Same, with rolling resistance μ_r = 0.23: time to reach belt speed | V/(μ_r g) = 0.132 s | 0.131 s |
| 150 mm drop onto the belt: contact time and peak force | Hertz contact lengthened by damping | 13.9 ms, 68.9 N |
| Feeder run: peak contact force per fruit | | 55–84 N |

### What the simulation shows

- **Fruit don't move with the belt straight away.** After a 150 mm drop, a fruit bounces and rolls for a median 0.23 s (at most 0.40 s) and travels a median 63 mm (at most 147 mm) before it reaches belt speed. A camera or pick zone placed closer to the feeder sees fruit that are still moving relative to the belt.
- **Heavier fruit hit harder.** Peak contact forces range from 55 N to 84 N across the 124–234 g fruit, which sets the bruising risk at the transfer point.

### Inputs

| Parameter | Value | Source |
| --- | --- | --- |
| Fruit Young's modulus, Poisson's ratio | 0.584 MPa, 0.24 | Namdari Gharaghani 2018 |
| Fruit radius, density | 36 ± 2 mm, 900 kg/m³ | Typical orange; density **assumed** |
| Fruit–belt friction μ, rolling resistance μ_r | tan 15° = 0.27, tan 13° = 0.23 | Published friction and rolling angles for oranges |
| Belt Young's modulus, Poisson's ratio | 5 MPa, 0.49 | **Assumed** (rubber) |
| Restitution e | 0.5 | **Assumed** |
| Fruit–fruit friction, rolling resistance | 0.3, 0.05 | **Assumed** |
| Belt speed, drop height | 0.3 m/s, 150 mm | **Assumed** scenario |

The assumed values are the ones to measure on a real rig: e from a drop test, μ from a tilting plane and μ_r from the rolling angle.

### Run it

```bash
pip install numpy numba
cd dem
python run_belt.py        # runs the checks, then the feeder run; writes belt_run.npz
```

To render, open a Blender scene saved next to `belt_run.npz`, containing an object named `Orange` (radius 36 mm), and run `dem/import_run.py` in the Scripting tab. It keyframes one orange per fruit from the simulation.

### Limitations

- **2D:** fruit move only in the vertical plane along the belt and can't drift sideways. Fruit are spheres.
- **Uncalibrated:** four parameters are assumed until measured.
- **No cross-check against EDEM yet.**

## Phase 3: grading from synthetic data (v0)

A mould detector trained **only on synthetic Blender renders** is tested, unchanged, on real photos from an industrial lemon quality-control dataset. On 2,270 real images it reaches **AUC 0.82** (95% CI 0.76–0.87). No real image is used for training, model selection or threshold tuning.

### How it works

1. **Procedural generator** (`trace-v0/gen/citrus.py`, Blender as a Python module, Cycles on CPU, about 2 s per image).
    - Lemons, oranges and mandarins with random size, shape, lumpiness, colour, peel pores and stem scars.
    - Defects are drawn from parameters, so every label is exact: mould (grey-green or white, fuzzy), soft rot (brown, water-soaked), and minor marks on *both* grades, so that "any mark" can't be used as a shortcut.
    - Random lighting (1–3 area lights at 3500–7000 K), camera height, tilt and lens, end-on and side views, and backgrounds.
2. **Grader** (`trace-v0/train/grade.py`): an ImageNet-pretrained MobileNetV3-Large (timm), fine-tuned on 1,200 renders (half accept, half reject) at 160 px for 6 epochs. AdamW (learning rate 3e-4, weight decay 0.05) with a one-cycle schedule and binary cross-entropy, plus strong colour, blur and geometry augmentation. Three seeds are trained, and the final prediction averages their probabilities.
3. **Zero-shot test** (`trace-v0/eval/`): 2,270 real lemon images of 35 fruits, 264 of them mouldy. Labels come from the dataset's own region annotations. Confidence intervals resample whole fruits, not images, because each fruit is photographed many times.

### Results

| Measure | Value |
| --- | --- |
| ROC AUC, 3-seed ensemble | **0.82** (95% CI 0.76–0.87) |
| ROC AUC, single seeds | 0.85, 0.81, 0.77 |
| At p = 0.5 | catches 89% of mouldy images, keeps 55% of clean ones (balanced accuracy 0.72) |
| Cost of catching 90% of mould | 46% of clean lemons wrongly rejected |
| Balanced accuracy on held-out *synthetic* images | about 0.97 |

The drop from 0.97 on synthetic images to 0.72 on real ones is the **sim-to-real gap** this project exists to close.

**What moved the number** (changes to the generator only; no real labels used):

| Version | Change | Real AUC |
| --- | --- | --- |
| v1 | 300 renders, smooth idealised peel | 0.70 |
| v2 | 1,200 renders, stem scars, peel pores, end-on views, lumpier shapes | 0.80 ± 0.06 per seed |
| v3 | Defect always faces the camera (fixes label noise in "reject" renders) | **0.82** (ensemble) |

Re-estimating BatchNorm statistics on unlabelled real images (AdaBN) was tried and dropped: it lowered AUC to 0.66.

### Where it goes wrong: Grad-CAM error analysis

`trace-v0/eval/error_analysis.py` takes the 30 most confident **false positives** (clean lemons scored p ≥ 0.995) and the 30 most confident **true positives**. It averages Grad-CAM heatmaps over the three seeds and compares where the attention falls with the dataset's region annotations. Each pair below is a photo and its heatmap; red is where the model looked.

**Most confident true positives:** attention lands on the mould.

![Grad-CAM, most confident true positives](trace-v0/docs/error_analysis/tp_top12_gradcam.jpg)

**Most confident false positives:** attention lands on small dark spots on clean fruit.

![Grad-CAM, most confident false positives](trace-v0/docs/error_analysis/fp_top12_gradcam.jpg)

Full sheets of 30: [true positives](trace-v0/docs/error_analysis/tp_top30_gradcam_final_5x5.jpg), [false positives](trace-v0/docs/error_analysis/fp_top30_gradcam_final_5x5.jpg).

What the heatmaps show:

- **True positives are right for the right reason.** The attention peak falls inside the annotated mould in 97% of cases. But these are easy cases, with heavy mould from only 6 fruits.
- **False positives fire on small dark point features:** the stylar-end pit, dried tips and brown specks. Regions annotated "dark style remains" get 7.8× more attention than their area would predict, and appear in 33% of the false positives against 20% of all clean images.
- **The errors are concentrated:** 12 of the 30 false positives come from just 2 of the 35 fruits. One of them has dull, wrinkled, whitish skin that resembles early mould.
- **Dark spots are not the main cause of the overall false-reject rate.** Removing dark-style-remains images from the clean set only moves AUC from 0.824 to 0.832. The bigger problem is calibration: clean images average p = 0.47, so many sit just under the 0.5 threshold.

**What to change next:**
- Add hard negatives to the generator: dark stylar pits, dried tips and dull skin on *clean* fruit.
- Correct for the class-prior mismatch (50% reject in training against about 12% in the real set).
- Confirm with the grader's end user whether dark style remains count as a reject under the retailer specification. The dataset notes that rot often starts there.

### Limitations

- Only 35 physical fruits, so the confidence intervals are wide.
- Seed variance is real (AUC 0.77–0.85), and there is no real validation set to choose between seeds.
- The false-reject rate is far too high for a packhouse.
- One fruit per image on a black background: no detection, tracking or conveyor yet.

Reproduce with `bash trace-v0/run_all.sh` (CPU only). More detail is in [`trace-v0/README.md`](trace-v0/README.md).

## Repository layout

```
mechanics/calcs.ipynb    hand calculations (impact, belt pick-up, rolling, vibration)
dem/physics.py           contact model and time loop (Numba)
dem/run_belt.py          inputs, checks, feeder run -> belt_run.npz
dem/import_run.py        Blender script: keyframes the simulated fruit
simulation/              rendered video, preview GIF and still frame
trace-v0/                synthetic-data grader (phase 3, v0) and Grad-CAM error analysis
```
## Sources
* Orange elastic properties: Namdari Gharaghani and Maghsoudi (2018), Free-fall analysis of orange fruit
* Orange friction and rolling angles: Physical properties of navel orange and a grading machine; Frictional properties of Washington Navel orange
* Contact model: Hertz–Mindlin (no slip) model
* Rolling resistance: Ai, Chen, Rotter and Ooi (2011), Assessment of rolling resistance models in DEM
* DEM: Cundall and Strack (1979), Géotechnique 29(1), doi:10.1680/geot.1979.29.1.47
* Real test data: Adamiak, SoftwareMill with Amplus (2020), Lemons quality control dataset, doi:10.5281/zenodo.3965568
* Tools: Blender, Numba, timm

MIT licence. Puneet Mishra, 2026.
