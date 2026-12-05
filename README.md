# RadioSurv

RadioSurv fits a distribution of first-order soil carbon turnover rates by predicting two measured quantities, bulk-soil and incubation CO₂ radiocarbon. The code implements the atmospheric forward operator, input and stock weights for seven parameterizations, joint boosting, spatial-block validation, and synthetic recovery experiments.

## Reproduce the structural comparison

Use Python 3.12 and install the versions in `requirements.txt`. Download the single archive from the [ISRaD v2.9.8 release](https://doi.org/10.5281/zenodo.17860507). The compiled tables inside are labelled 2.9.9.2025-08-14. In the repository root run:

```text
python -m pip install -r requirements.txt
python prepare_release.py /path/to/ISRaD-v2.9.8.zip
python scripts/01_prepare_data.py
python reproduce_comparison.py
```

The last command fits seven structures under bulk-only and joint training in each of five 2° spatial folds. For a short numerical check run `python reproduce_comparison.py --smoke` after preprocessing. The smoke check reads the two observation tables, compares stock and input weights, and checks the held-out partition and the atmospheric operator. It does not perform all 70 fits.

The full run writes pooled prediction scores, per-layer disagreement summaries and out-of-fold predictions under `results/`. Run `python scripts/10_synthetic_recovery.py --help` for the known-truth experiments. The synthetic recovery program takes an outer fold number and a merge flag. See its command-line help and run each of folds 0 through 4 before merging. Figure production, private working documents and copies of ISRaD are outside this code release.

## Interpretation

The structure comparison also writes `results/structure_sensitivity.json`. It reports within-layer 100-year retention ranges on the same model sets before and after joint fitting, and it scores each radiocarbon endpoint with equal total weight per site. To recalculate these summaries from existing out-of-fold predictions, run `python scripts/structure_sensitivity.py` after the five folds have been merged.

The annual pathway in the two-pool-plus-labile structure has negligible standing stock by assumption. Its proportion is weakly identified. Site-level bootstrap intervals quantify variation of predictive comparisons, while differences among structures reflect uncertainty in the latent retention function. See the manuscript and its Supporting Information for parameter definitions, selection tolerances and sensitivity results.

ISRaD observations, environmental products and atmospheric forcings remain subject to the original release's attribution and reuse terms. Cite the release and the originating database paper when using the data.
