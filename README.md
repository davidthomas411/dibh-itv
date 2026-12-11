# dibh-itv

External-to-internal motion correspondence for breath-hold lung SBRT: how far a lung tumor can move while an external breathing surrogate (marker block or surface region) stays within its window. Three public datasets of paired inspiration/expiration breath-hold CT are analyzed separately. A fourth dataset of repeat breath-hold scans with tumor contours (RIDER Lung CT) is being added.

## Layout

Run everything from the repository root. Image data are not in the repository; scripts expect these folders beside `surface-internal-motion/`:

| Folder | Content |
|---|---|
| `data/l2r_ds`, `data/l2r/selectedCases_nii/lungMasks` | Learn2Reg lung CT (Zenodo 4279348), resampled to 1.5 x 1.5 x 2 mm, and its lung masks |
| `data/tcia/vent_series.json`, `data/vent_ds`, `data/vent_lm` | TCIA CT-vs-PET-Ventilation-Imaging series list, resampled breath-hold pairs, lung masks |
| `data/dirlab_copd/copdN/copdN/`, `data/copd_ds`, `data/copd_lm` | DIR-Lab COPDgene packs as unzipped (requires their usage agreement), resampled pairs, lung masks |
| `seg`, `seg_vent`, `seg_copd` | TotalSegmentator output per scan |

## Getting the data

- Learn2Reg: `batch.py` downloads each pair from Zenodo.
- TCIA: copy `surface-internal-motion/tcia_vent_series.json` to `data/tcia/vent_series.json`; `batch_vent.py` downloads each pair from the TCIA API.
- DIR-Lab COPDgene: download the ten packs with your own access and unzip each to `data/dirlab_copd/copdN/`.

## Pipeline

| Step | Script |
|---|---|
| Download, resample, segment (TotalSegmentator on the GPU), register, 10 mm grid points | `surface-internal-motion/batch.py` (Learn2Reg), `batch_vent.py` (TCIA), `batch_copd.py` (DIR-Lab COPD, also landmark error) |
| Registration, called by the batch scripts: lung-shape stage on signed distance maps of the lung masks (`scripts/coarse_gpu.py`), then three ConvexAdam passes (`scripts/refine_convexadam.py`), then grid points and summary (`scripts/lung_positions.py ... dvf_ca3`) | `scripts/register_gpu.py scans lungmasks seg out case` |
| Landmark error on DIR-Lab COPD | `scripts/copd_tre.py dvf_ca3` |
| Rigid lung and bone alignment | `scripts/rigid_ref.py` |
| Surrogate displacement (sternum-based marker-block patch and surface region) | `scripts/abs_points.py`, then `scripts/surrogate_table.py scans results seg` |
| Combined tables | `scripts/final_points.py` -> `results/all_cases.csv`, `results/all_locations.csv.gz` |
| Figures and numbers | `scripts/fig_final.py surface-internal-motion/results/final` -> `fig1.png`, `fig4.png`, `numbers.json` |
| Case-by-case registration report | `scripts/reg_report.py report` |

## Setup (Linux or WSL)

```
python3 -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
```

Install the CUDA build of PyTorch that matches the GPU driver before `requirements.txt` if the default wheel does not see the GPU. TotalSegmentator downloads its model weights on first use.

## GPU and parallel runs

- Segmentation and registration run on a CUDA GPU. One pair takes about 1 minute of GPU time and about 3 minutes in total on an 8 GB card.
- Each batch script can be started several times with `S2I_PART=k/n` (copy k of n takes every n-th case). GPU steps wait on the lock file `/tmp/rider_gpu.lock`, so only one runs at a time.
- The earlier first stage (elastix B-spline on CPU, about 20 minutes per pair) is still in `scripts/lung_positions.py` and runs when no field name is given. It is no longer used by the batch scripts. `batch_all.py` belongs to that earlier pipeline.
- `scripts/reg_eval.py` compares fields without landmarks (vessel distance, lobe overlap, folding).

## RIDER Lung CT (repeat breath-hold, real tumors)

TCIA RIDER Lung CT: 32 lung cancer patients, two breath-hold chest CT scans within 15 minutes, with the patient leaving the table between them, and tumor contours for both scans. It tests the small-deviation case: surrogate difference between two breath-holds against tumor displacement.

- Copy `surface-internal-motion/rider_series.json` to `data/rider/selected.json`.
- `surface-internal-motion/batch_rider.py [budget_seconds]` downloads each pair from the TCIA API, aligns the second scan to the first on bone (cross-correlation start, translation, then six degrees of freedom), crops, segments, registers and refines. It is idempotent; rerun until all pairs are done. 31 of 32 patients have both scans.
- Then: `scripts/rigid_ref.py data/rider_ds data/rider_lm $R/points $R/rigid_ref.csv`, `scripts/abs_points.py $R/points`, `scripts/surrogate_table.py data/rider_ds $R seg_rider`, `scripts/rider_tumor.py $R/tumor.csv`, `scripts/rider_analysis.py $R/rider_cases.csv`, with `R=surface-internal-motion/results/rider`.
- The first scan is stored as `exp` and the second as `insp` only to match the file names the pipeline expects.

## Status at the last commit

- All four datasets were rerun on December 11, 2026 with the GPU registration (lung-shape stage, then three ConvexAdam passes). Results from the earlier elastix-based pipeline are in the git history.
- Inspiration/expiration datasets: all 60 pairs registered (Learn2Reg 30, DIR-Lab COPDgene 10, TCIA 20). TCIA pairs 02 and 03 are excluded (the dataset notes very little motion between inhale and exhale), leaving 58.
- Landmark error on DIR-Lab COPDgene, 3,000 landmarks: median 1.5 mm, mean 2.2 mm (median landmark displacement 22 mm); 84% within 3 mm, 93% within 5 mm. With the earlier pipeline: median 1.8 mm, mean 4.0 mm, 72% and 82%. The registration settings were not tuned on the landmarks.
- `results/final/numbers.json` and the figures are rebuilt from the 58 pairs. Median ratio (lobe three-dimensional displacement / marker-block displacement, 45 patients): 1.40 upper lobes, 1.95 middle lobe, 2.56 lower lobes (earlier pipeline: 1.62, 2.09, 2.83).
- `abstract.txt` (300 words without the four section headings) holds the numbers from the GPU registration and one RIDER result: with a marker-block difference under 1 mm (19 of 28 patients with contours), tumor displacement exceeded 3 mm in 8 by contours and in 4 by both contours and registration. The Claude Doc may still hold the earlier text.
- `scripts/landmark_ratio.py` repeats the lobe displacement and ratio from the expert landmarks alone (median ratio 1.36 upper, 3.05 lower, against 1.36 and 2.79 from registration in the same nine patients).
- Learn2Reg case 009 shows cranial lower-lobe displacement with a lung volume ratio of 2.2 and needs review.
- RIDER: 31 pairs processed; results are in `results/rider/` (`rider_cases.csv` has one row per patient). Marker-block difference between the two breath-holds: median absolute value 0.4 mm, maximum 5.0 mm, 2 of 31 at 3 mm or more. Tumor displacement from the contours (28 patients; no contour match in rider_16, rider_28, rider_31): median 2.9 mm, 90th percentile 8.6 mm, maximum 14.9 mm. Tumor displacement from the deformation field differs from the contour value by a median of 2.0 mm, and by more than 5 mm in rider_08 and rider_13.
- RIDER spine shift after bone alignment is under 3 mm in 29 pairs. It is 3.1 mm in rider_05 and 7.1 mm (craniocaudal) in rider_15; in rider_15 the top of the lung is cut off and lobe overlap before registration is 0.97, so the value may come from the vertebra labels and not from the alignment. Both need review before their numbers are quoted.

## Not in the repository

CT images, deformation fields, segmentations, per-landmark files and figures that show DIR-Lab images.
