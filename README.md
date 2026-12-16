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

## Results (leave-one-block-out, n = 50 subplots, 13 blocks)

Ridge regression, tuned inside the training blocks. RMSE in Mg/ha, pooled R² in brackets.

| Features | Total biomass | Araucaria biomass |
|---|---:|---:|
| Predicting the mean | 22.85 (−0.08) | 27.75 (−0.10) |
| LiDAR plot metrics (53) | 24.67 (−0.26) | 29.96 (−0.28) |
| Self-supervised CNN, pre-trained on all 14 blocks | 21.29 (0.06) | 28.49 (−0.16) |
| **Self-supervised CNN, test block left out of pre-training (strict)** | **25.09 (−0.30)** | **29.89 (−0.27)** |

Block-bootstrap 95 % intervals for the RMSE gain of the strict CNN (positive = strict CNN errs less):

| Compared with | Total biomass | Araucaria biomass |
|---|---|---|
| Predicting the mean | −2.24 (−6.03 to 0.72) | −2.13 (−7.86 to 2.10) |
| LiDAR plot metrics | −0.42 (−3.26 to 2.05) | 0.08 (−5.19 to 4.42) |
| CNN pre-trained on all blocks | −3.81 (−6.60 to −1.42) | −1.39 (−5.53 to 2.07) |

The CNN was pre-trained without labels on 705 LiDAR + RGB patches (64 × 64 px at 0.25 m),
100 epochs per run on an RTX 4050 Laptop GPU (14.7 min for one run; 13 strict runs in 4 h 44 min).

**Reading the results.** No feature set predicts the 2017 field biomass better than the mean.
The apparent advantage of the CNN (21.29 Mg/ha) does not hold when the test block is also left out of
pre-training: the strict CNN is tied with the hand-crafted LiDAR metrics, and for total biomass it is
clearly worse than the transductive version (interval excludes zero). The strict run also changes the
normalization statistics and the number of patches, and used one seed per fold, so it does not isolate
why the transductive score was lower. The 21.29 Mg/ha figure should not be read as the expected error
on a new block. The earlier R² of 0.07–0.15 of the R pipeline came from random folds and variable
selection on the full data.

**Limitations.**
- The field inventory is from 2017 and the LiDAR flight from 2025; this gap is a plausible
  explanation for the weak signal but has not been tested. The planned 2026 remeasurement removes it.
- Only 50 labelled subplots, and biomass comes from DBH-only allometry.
- **The CNN results above were computed before commit `99abab0`.** Blocks and subplots are rotated
  about 45° in the UTM grid, and the earlier rasterization filled the empty corners of their bounding
  boxes with nearest-neighbour heights, about half of each subplot raster. Those cells are now nodata;
  phases 2, 4 and the strict test need to be rerun. The LiDAR-metric baseline is not affected.

## Running

```bash
conda env create -f envs/environment.yml && conda activate flona
pip install -e .[lidar,dl,s2,fm,dev]
cp configs/default.yaml configs/local.yaml   # edit data_root / results_root
pytest                                       # 19 tests on synthetic data, no private data needed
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
