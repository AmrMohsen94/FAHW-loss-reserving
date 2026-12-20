# FAHW-loss-reserving

Code and results for the paper:

> Ibrahim, A.M.M., Sabry, M.A. and AbdelAty, M.E. *Dynamic, interpretable ensemble weighting for loss reserving: evidence from NAIC Schedule P.* Submitted to the Annals of Actuarial Science.

FAHW+ combines the chain-ladder method with three machine learning models (ridge GLM, LSTM, mixture density network). Each weight is set from accuracy, bias and diversity scores that can be reported and reviewed. The study compares FAHW+ with thirteen other methods on the 50 largest private passenger auto insurers in the CAS loss reserving database. The other methods include the chain-ladder method, Mack, the ODP bootstrap and stacking.

## Data

The CAS Loss Reserving Database (NAIC Schedule P, accident years 1998–2007) is public and is not redistributed here. Download the file below from the
[CAS website](https://www.casact.org/publications-research/research/research-resources/loss-reserving-data-pulled-naic-schedule-p):

`ppauto_pos.csv` (private passenger auto).

## Requirements

- R ≥ 4.3 with: data.table, glmnet, keras, tensorflow, reticulate, ggplot2, reshape2, gridExtra, ChainLadder
- Python 3.11 with TensorFlow 2.15, in a virtualenv named `r-tf215`:
  ```r
  library(reticulate)
  py <- install_python(version = "3.11")
  virtualenv_create("r-tf215", python = py, packages = c("tensorflow==2.15.*"))
  ```

## How to reproduce

1. Open `FAHW_RealData_v4.R` and edit the settings block (section 0):
   - `CSV_PATH`: path to `ppauto_pos.csv`.
   - `BASE_OUTPUT_DIR`: folder for the results.
   - Keep `RUN_CSR <- FALSE` (the Bayesian CSR benchmark is not part of the paper).
2. Run the whole script. Base-model forecasts are saved to a checkpoint after every seed. If the run stops, run the script again and it resumes from the checkpoint.

All models, tuning choices and weights use the upper triangle only. The lower triangle is used once, for scoring.

## Repository contents

| File | Content |
|---|---|
| `FAHW_RealData_v4.R` | Full analysis script |
| `PP_Auto_*_base_predictions_checkpoint.rds` | Stored base-model forecasts. The script reuses them, so the tables can be regenerated without retraining. |
| `PP_Auto_*_00` to `_17*.csv` | All result tables (numbered as in the script) |
| `PP_Auto_*_F1` to `_F6*.png` | Figures |
| `PP_Auto_*_session_info.txt` | R, package, Python and TensorFlow versions used |

## Citation

Please cite the paper above. The archived version of this repository is at [Zenodo DOI].

## Licence

Code: MIT licence.
