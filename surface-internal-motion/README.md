# Surface-to-internal motion across anatomy

## Question

For each thoracic organ, how well does skin surface motion predict internal
motion between exhale and inhale? The answer is a table of organ against
surface region, giving the correlation and the organ position error in mm
that remains after the surface is known. It indicates where surface-guided
radiotherapy can be trusted for different tumour sites.

## Method

1. Segment every organ on the inhale scan and the exhale scan of each person
   (TotalSegmentator).
2. Measure each organ's centroid shift between the two scans, relative to
   the spine. Organs cut off by the scan range are excluded.
3. Measure the change in front-to-back chest thickness in surface regions:
   upper, mid and lower chest and abdomen, each at midline, right and left.
4. Across people, relate organ shift to surface change.

## Data

| Dataset | Pairs | Access | Role |
|---|---|---|---|
| Learn2Reg lung CT (Zenodo 4279348) | 30 | Open, CC BY 4.0 | Pilot |
| DIR-Lab COPDgene | 10 | Free after accepting the usage policy | Pilot |
| COPDGene | about 10,000 | Ancillary study proposal to the study; dbGaP phs000179 | Main study |

COPDGene scans are full inspiration and end of normal expiration.

## Run

```
pip install numpy scipy pandas nibabel SimpleITK TotalSegmentator
bash scripts/get_data.sh                 # Learn2Reg pairs into data/
bash scripts/segment.sh                  # masks into seg/<scan>/ (add --fast on CPU)
python scripts/run_pair.py ID inhale.nii.gz exhale.nii.gz seg/inhale seg/exhale results/pairs.csv
python scripts/trust_table.py results/pairs.csv results/trust_table.csv
```

Check one case by eye first: file naming for inhale and exhale, image
orientation, and whether the skin is inside the field of view.

## Status

Tested on a synthetic chest phantom with known motion (24 subjects, three
scan protocols). Measured minus built-in value:

| Measure | Largest error |
|---|---|
| Surface change, chest regions | 0.6 mm |
| Surface change, abdomen | 1.0 mm |
| Organ shift (spine-referenced, phantom masks) | 0.2 mm |
| Lung base descent (threshold method) | 6.7 mm |

The organ test uses the phantom's own masks, so it checks the geometry and
spine reference, not segmentation accuracy. Use organ masks for diaphragm
motion; the threshold lung base measure is coarse.


## Lung-position analysis on real scans

All 30 Learn2Reg pairs, 1.5 x 1.5 x 2 mm, scanner coordinates, no exclusions.

```
python batch.py                                   # download, segment, register, measure (in the parent folder)
python scripts/abs_points.py results/learn2reg/points
python scripts/position_table.py results/learn2reg/points results/learn2reg
python scripts/shift_per_mm.py results/learn2reg
python scripts/supplement.py data/l2r_ds <lung masks> seg results/learn2reg case_004 results/learn2reg/supplement.pdf
```

Result files in `results/learn2reg`: `gating_window_table.csv` (lung shift per mm of
surface shift), `site_table_lobe.csv`, `site_table_surface_region.csv`,
`registration_qc.csv`, `supplement.pdf`.

Registration is two-stage elastix (lung shape, then image detail). Vessel distance
between the two scans is 3.4 mm before and 1.3 mm after (largest 2.9 mm).

Learn2Reg exhale scans cover 160 to 184 mm, so the lung apex and base are often
outside them and the abdominal surface is not imaged.

## Checks to make on the first real pairs

- Percentage of front skin outside the field of view (`qc_*_front_skin_truncated_pct`).
- Whether any abdominal surface is in the scan (`cover_abdomen_*`). When each
  scan covers the lungs only, the phantom shows the abdomen region missing in
  every pair and the liver cut off in every pair.
- Number of complete vertebrae available as the spine reference (`n_vertebrae_ref`).
- Segmentation quality on the low-dose exhale scan.

## Limits

- Two breath-hold states per person. No time course, phase lag or hysteresis.
- Full inspiration is deeper than quiet breathing.
- COPDGene participants are smokers, many with emphysema.
- The phantom results say nothing about real anatomy.
