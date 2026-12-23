# Model Card — Casting Defect Inspection (ELE 261 context)

> Pattern adapted from Hugging Face model cards: intended use, limitations,
> training/evaluation data, and metrics stated with their exact scope.
> This card documents evaluation context; it does not add new claims.

## Model details
- Task: binary casting-defect image classification / inspection decision support
- Dashboard: this repository visualises threshold trade-offs, calibration,
  and machine/shift breakdowns for inspection predictions.
- Related ELE 261 casting work: 7,348 images; Custom CNN 76.36%;
  MobileNetV2 715/715 on that test split. The 715/715 figure describes
  that specific test split only — it is not a claim of perfect accuracy
  on unseen production data.

## Intended use
- Exploring how a flagging threshold trades missed defects against
  wasted sound parts (precision / recall / F1, confusion matrix).
- Checking probability calibration before using scores for scrap or
  re-inspection decisions.
- Comparing defect rates by machine and shift to guide process checks.

## Out-of-scope use
- Autonomous scrap / pass decisions on a real production line without
  validation on that line's own labelled data.
- Treating the bundled synthetic demo data (600 parts, seed 42, as
  documented in the README) as measurements of any real factory.

## Evaluation notes
- Report metrics with dataset, split, and threshold — never as a bare
  accuracy number.
- Prefer precision/recall/F1 and calibration over accuracy alone when
  defect prevalence is low.
- Re-evaluate on held-out data from the target line before deployment;
  distribution shift (lighting, camera, alloy, surface finish) can
  degrade performance.

## Limitations and risks
- Small / single-source test splits can overstate generalisation.
- Threshold choice is a cost decision: set it from the relative cost of
  a missed defect vs. a wasted sound part, not from accuracy alone.
- Synthetic demo numbers in this repo illustrate the dashboard only.

## Reproducibility checklist
- [ ] Dataset name, size, and split recorded with every metric
- [ ] Threshold recorded alongside precision/recall/F1
- [ ] Calibration checked before operational use
- [ ] Failure examples inspected, not only aggregate scores
