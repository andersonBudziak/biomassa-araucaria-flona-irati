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

Best model for every feature set was ridge regression, tuned inside the training blocks.

| Features | Target | RMSE (Mg/ha) | Pooled R² | RMSE of predicting the mean | Gain over the mean |
|---|---|---:|---:|---:|---:|
| LiDAR plot metrics (53) | Total biomass | 24.67 | −0.26 | 22.85 | −8.0 % |
| Self-supervised CNN embeddings | Total biomass | 21.29 | 0.06 | 22.85 | +6.9 % |
| Fusion (metrics + embeddings) | Total biomass | 21.28 | 0.06 | 22.85 | +6.9 % |
| LiDAR plot metrics (53) | Araucaria biomass | 29.96 | −0.28 | 27.75 | −8.0 % |
| Self-supervised CNN embeddings | Araucaria biomass | 28.49 | −0.16 | 27.75 | −2.7 % |
| Fusion (metrics + embeddings) | Araucaria biomass | 28.41 | −0.15 | 27.75 | −2.4 % |

The CNN was pre-trained without labels on 705 LiDAR + RGB patches (64 × 64 px at 0.25 m) from the
14 blocks, 100 epochs in 14.7 min on an RTX 4050 Laptop GPU.

**Reading the results.** No feature set beats predicting the mean in a demonstrable way. For total
biomass the CNN embeddings reduce the error by 1.57 Mg/ha relative to the mean, but the 95 %
interval of that difference (−1.27 to 3.85 Mg/ha) includes zero. They do outperform the hand-crafted
LiDAR metrics, which are worse than the mean once feature selection is kept inside the folds (the
earlier R² of 0.07–0.15 came from random folds and selection on the full data).

**Limitations.**
- The field inventory is from 2017 and the LiDAR flight from 2025; this gap is a plausible
  explanation for the weak signal but has not been tested. The planned 2026 remeasurement removes it.
- Only 50 labelled subplots, and biomass comes from DBH-only allometry.
- The CNN saw the test blocks during pre-training (without labels). The strict test,
  `python -m flona.train_ssl --exclude-blocks …` per outer fold, has not been run yet.
- Cells without points at block corners get extrapolated heights, which may affect edge patches.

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
