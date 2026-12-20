# FAHW-loss-reserving
# FAHW-loss-reserving

Code and results for the paper:

> Ibrahim, A.M.M., Sabry, M.A. and AbdelAty, M.E. *Dynamic, interpretable ensemble weighting for loss reserving: evidence from NAIC Schedule P.* Submitted to the Annals of Actuarial Science.

FAHW+ combines the chain-ladder method with three machine learning models (ridge GLM, LSTM, mixture density network). Each weight is set from accuracy, bias and diversity scores that can be reported and reviewed. The study compares FAHW+ with fourteen other methods on the 50 largest insurers in each of four lines of business of the CAS loss reserving database. The other methods include Mack, the ODP bootstrap, the Bayesian CSR model and stacking.

## Data

The CAS Loss Reserving Database (NAIC Schedule P, accident years 1998–2007) is public and is not redistributed here. Download the files below from the
[CAS website](https://www.casact.org/publications-research/research/research-resources/loss-reserving-data-pulled-naic-schedule-p):

| Line of business | File |
|---|---|
| Private passenger auto | `ppauto_pos.csv` |
| Commercial auto | `comauto_pos.csv` |
| Workers' compensation | `wkcomp_pos.csv` |
| Other liability | `othliab_pos.csv` |

## Requirements

- R ≥ 4.3 with: data.table, glmnet, keras, tensorflow, reticulate, ggplot2, reshape2, gridExtra, ChainLadder, rstan
- Python 3.11 with TensorFlow 2.15, in a virtualenv named `r-tf215`:
  ```r
  library(reticulate)
  py <- install_python(version = "3.11")
  virtualenv_create("r-tf215", python = py, packages = c("tensorflow==2.15.*"))
  ```
- On Windows, Rtools is also needed so that rstan can compile the CSR model.

## How to reproduce

1. Open `FAHW_RealData_v4.R` and edit the settings block (section 0):
   - `CSV_PATH`: path to the line's CSV file.
   - `LOB_LABEL`: `"PP_Auto"`, `"Comm_Auto"`, `"Workers_Comp"` or `"Other_Liability"`.
   - `BASE_OUTPUT_DIR`: folder for the results.
2. Run the whole script. Base-model forecasts are saved to a checkpoint after every seed. If the run stops, run the script again and it resumes from the checkpoint.
3. Repeat for each line of business.

All models, tuning choices and weights use the upper triangle only. The lower triangle is used once, for scoring.

## Repository contents

| Path | Content |
|---|---|
| `FAHW_RealData_v4.R` | Full analysis script |
| `results/<LOB>/*_base_predictions_checkpoint.rds` | Stored base-model forecasts. The script reuses them, so the tables can be regenerated without retraining. |
| `results/<LOB>/*_csr_cache.rds` | Stored CSR posterior summaries |
| `results/<LOB>/*.csv` | All result tables (numbered as in the script) |
| `results/<LOB>/*.png` | Figures |
| `results/<LOB>/*_session_info.txt` | R, package, Python and TensorFlow versions used |

## Citation

Please cite the paper above. The archived version of this repository is at [Zenodo DOI].

## Licence

Code: MIT licence.
