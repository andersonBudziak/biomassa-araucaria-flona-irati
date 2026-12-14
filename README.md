# Araucaria biomass at FLONA de Irati — LiDAR, Sentinel-2 and self-supervised deep learning

Research code for estimating above-ground biomass of *Araucaria angustifolia* and of the whole
mixed ombrophilous forest in the permanent plots of the Irati National Forest (Paraná, Brazil).
The repository also hosts the Streamlit site that presents the project (`app.py`).

## Study design

| Item | Value |
|---|---|
| Plots | 25 permanent 1-ha plots (blocks), each split into four 50 × 50 m subplots (100 subplots) |
| Field data | 2017 inventory: 18,190 stems, 138 species, 1,052 live Araucaria; DBH only |
| Biomass | local polynomial allometry in DBH, now in code (`flona.allometry`) instead of Excel formulas |
| LiDAR | UAV flight of 5 May 2025, ~102 M points with RGB, SIRGAS 2000 / UTM 22S; covers 14 blocks / 53 subplots |
| Modelling set | 50 subplots in 13 blocks with both field and LiDAR data |

## Workflow

```
Phase 0  envs/environment.yml, configs/local.yaml (paths), data kept out of git
Phase 1  flona.phase1        inventory cleaning → biomass per subplot → leave-block-out splits → baselines
Phase 2  flona.lidar.rasters  LAS → DTM / CHM / intensity / RGB / density GeoTIFFs (0.25 m)
         flona.lidar.patches  64 × 64 patches from the 14 blocks
         flona.train_ssl      masked-image self-supervised pre-training of a compact ResNet (PyTorch)
         flona.embed_plots    256-d embeddings per subplot (mean + std of patch embeddings)
Phase 3  flona.s2.stac        Sentinel-2 L2A 2017–2025 per subplot (Planetary Computer STAC)
         flona.s2.disturbance harmonic baseline + standardized residuals → disturbance events, trends
         flona.s2.embeddings  foundation-model embeddings (SSL4EO-S12 MoCo ResNet-50; Prithvi optional)
Phase 4  flona.compare        every feature set evaluated on the same spatial splits → comparison table
```

All models are evaluated with **nested, spatial cross-validation**: the outer loop leaves one whole
block out; feature selection and hyper-parameters are tuned inside the training blocks only.
Every feature set (LiDAR metrics, CNN embeddings, Sentinel-2, fusion) uses the same saved folds.

## Phase 1 results (leave-one-block-out, n = 50 subplots, 13 blocks)

| Target | Model | RMSE (Mg/ha) | Pooled R² |
|---|---|---:|---:|
| Total biomass | predict the mean | 22.9 | −0.08 |
| Total biomass | best LiDAR model (ridge) | 24.7 | −0.26 |
| Araucaria biomass | predict the mean | 27.8 | −0.10 |
| Araucaria biomass | best LiDAR model (ridge) | 30.0 | −0.28 |

With spatial validation and no feature-selection leakage, plot-level LiDAR metrics do **not**
predict the 2017 field biomass better than the mean. The earlier R² of 0.07–0.15 came from random
folds and variable selection done on the full data. The main reasons are in the data, not the
algorithm: an 8-year gap between the field inventory (2017) and the LiDAR flight (2025), 50 plots,
and DBH-only allometry. Phases 2–4 test whether self-supervised and foundation-model features,
and the 2017–2025 Sentinel-2 record of change, can close part of that gap; the planned 2026
remeasurement removes the temporal mismatch.

## Running

```bash
conda env create -f envs/environment.yml && conda activate flona
pip install -e .[lidar,dl,s2,fm,dev]
cp configs/default.yaml configs/local.yaml   # edit data_root / results_root
pytest                                       # 16 tests on synthetic data, no private data needed
python -m flona.phase1
```

The step-by-step commands for each phase are in [`docs/PROMPTS_CLAUDE_LOCAL.md`](docs/PROMPTS_CLAUDE_LOCAL.md).

## Data policy

The field inventory belongs to UNICENTRO/ICMBio and is **not** in this repository; LAS files
(2.6 GB), rasters, patches and model weights are also excluded (`.gitignore`). Point
`configs/local.yaml` to your local copies.

## Presentation site (Streamlit)

```bash
pip install -r requirements.txt
streamlit run app.py
```

Chapters: opening, context, study area (interactive map), field data, methodology, hypotheses,
timeline and expected results. `data/Parcelas.gpkg` holds the plot outlines used by the map.
