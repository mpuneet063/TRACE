# TRACE: Tracking & Rendering for Automated Citrus Evaluation

Simulate citrus on a conveyor, render it in Blender, and grade it with a model trained only on synthetic images.

![Simulated oranges on a conveyor belt](simulation/preview.gif)

## Simulation

Twenty oranges drop 150 mm from a feeder onto a rubber belt moving at 0.3 m/s. Every contact uses a Hertz–Mindlin model (Hertz spring, Coulomb friction, rolling resistance), written in Python and Numba. Blender renders the result: the motion comes from the physics, not from Blender. Full video: [`simulation/simulation.mp4`](simulation/simulation.mp4).

| Check against hand calculation | Expected | Simulation |
| --- | --- | --- |
| Fruit placed on belt: final speed (V = belt speed) | 2V/7 = 0.0857 m/s | 0.0857 m/s |
| With rolling resistance: time to reach belt speed | 0.132 s | 0.131 s |
| 150 mm drop: peak contact force | | 55–84 N |

**Finding:** dropped fruit bounce and roll for up to 0.4 s and 150 mm before they move with the belt, so the camera and pick zone belong downstream of that.

Belt stiffness, restitution, fruit density and fruit–fruit friction are assumed until measured on a real rig.

## Grading (v0)

A MobileNetV3 trained only on 1,200 Blender renders detects mould on 2,270 real lemon photos with **AUC 0.82** (95% CI 0.76–0.87). Details in [`trace-v0/`](trace-v0/README.md).

## Run it

```bash
pip install numpy numba
cd dem && python run_belt.py     # checks + feeder run -> belt_run.npz
```

Then run `dem/import_run.py` inside Blender to animate the oranges.

## Repository

```
mechanics/calcs.ipynb   hand calculations
dem/                    physics (Numba), run script, Blender import script
simulation/             video, GIF, still frame
trace-v0/               synthetic-data grader
```

## Sources

- Orange elastic properties: Namdari Gharaghani and Maghsoudi (2018), [Free-fall analysis of orange fruit](https://doaj.org/article/baa26dbb75f944b98afdf92f14618153)
- Orange friction and rolling angles: [Physical properties of navel orange and a grading machine](https://journals.ekb.eg/article_96087_fa138ec06bdb835f4c846db9c95ce172.pdf); [Frictional properties of Washington Navel orange](https://dergipark.org.tr/en/download/article-file/118992)
- Contact model: Altair EDEM, [Hertz–Mindlin (no slip) model](https://help.altair.com/edem/topics/creator_tree_physics/the_hertz_mindlin_no_slip_model_r.htm)
- Rolling resistance: Ai, Chen, Rotter and Ooi (2011), [Assessment of rolling resistance models in DEM](https://pure.qub.ac.uk/en/publications/assessment-of-rolling-resistance-models-in-discrete-element-simul/)
- DEM: Cundall and Strack (1979), *Géotechnique* 29(1), [doi:10.1680/geot.1979.29.1.47](https://doi.org/10.1680/geot.1979.29.1.47)
- Real test data: Adamiak, SoftwareMill with Amplus (2020), Lemons quality control dataset, [doi:10.5281/zenodo.3965568](https://doi.org/10.5281/zenodo.3965568)
- Tools: [Blender](https://www.blender.org/), [Numba](https://numba.pydata.org/), [timm](https://github.com/huggingface/pytorch-image-models)

MIT licence. Puneet Mishra, 2026.
