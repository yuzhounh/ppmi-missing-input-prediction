# PPMI missing-input prediction

This repository reproduces the comparison of native missing-value handling and
training-fold imputation for two-year cognitive-state prediction in Parkinson's disease.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Paper and citation

> Jing Wang, Yunjie Jin, Kunpeng Xia, and Yanfang Chen.
> Native missing-value handling versus imputation for two-year cognitive-state
> prediction in Parkinson's disease: a PPMI analysis.

Citation metadata is available in [CITATION.cff](CITATION.cff).

## Overview

Using Parkinson's Progression Markers Initiative (PPMI) data, the analysis
evaluates two missing-input strategies with the same histogram gradient boosting
settings and participant folds. The nine-predictor comparison estimates held-out
prediction coverage and probability error. Training-only calibration, an expanded
29-predictor comparison, and held-out permutation importance use the same outcome
definition and participant partitions.

## Data access and setup

Obtain authorized access through the
[PPMI data download portal](https://www.ppmi-info.org/access-data-specimens/download-data)
(RRID:SCR_006431). The analysis combines the curated cut dated 10 August 2026
and the registered clinical batch obtained on 29 September 2026. July 2026 is the
administrative cutoff. Place the registered files in one directory and point
PPMI_DATA_DIR to it, or use the default data/raw/ directory. See
[data access and required files](data/README.md).

## Environment and usage

Use Python 3.13 with the pinned dependencies.

```sh
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python synthetic_example.py
```

The synthetic checks and example run on fabricated inputs. With the registered
files accessible locally, run the analyses in order:

```sh
python run_all.py --prepare --analyse
python export_exact_counts.py
python render_outputs.py
python run_validation.py --pilot 3
python run_validation.py --run
python render_validation.py
python run_wide_extension.py --prepare --point
python run_wide_extension.py --bootstrap
python render_wide_results.py
```

The calibration and expanded-input bootstrap commands refit models and may take
longer than the point analyses. Local participant-level derivatives are written
to data/derived/. Aggregate outputs and statistical figures are written to outputs/.

## Repository structure

- ppmi_sources.py and build_task.py reconstruct the cohort and predictor values.
- run_all.py, fit_comparisons.py, evaluate.py, and sensitivity.py implement the core comparison.
- run_validation.py and run_wide_extension.py implement the refitting and expanded analyses.
- render_outputs.py, render_validation.py, and render_wide_results.py produce statistical figures.
- input_manifest.csv registers the required input filenames and content fingerprints.
- tests/ contains synthetic checks for cohort rules, fold isolation, and missing inputs.

## License and contact

The code is licensed under [MIT](LICENSE). PPMI data access and use are governed
by the PPMI Data Use Agreement.

Correspondence: Jing Wang (wangjing@xynu.edu.cn).
