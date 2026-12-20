###############################################################################
# FAHW / FAHW+ — REAL-DATA STUDY v4 (CAS / NAIC Schedule P)
#
# Data: CAS Loss Reserving Database (NAIC Schedule P), accident years
#   1998–2007, 10 development lags, upper AND lower triangles.
#   https://www.casact.org/publications-research/research/research-resources/loss-reserving-data-pulled-naic-schedule-p
#   Files: ppauto_pos.csv, comauto_pos.csv, wkcomp_pos.csv, othliab_pos.csv
#   Run this script once per line of business (edit CSV_PATH and LOB_LABEL).
#
# What v4 adds to v3 (all on the SAME base-model predictions):
#   A. 10 seeds (was 3), deterministic TensorFlow ops, and a checkpoint that is
#      saved after every seed: if R stops, run the script again and it resumes.
#   B. Ablation of FAHW+: each of its components removed one at a time.
#   C. Sensitivity of FAHW+ to its fixed constants (lambda and rho bounds,
#      lag-segment cut-offs, kNN neighbours).
#   D. Seed robustness: every method on every seed, and FAHW+ as a function of
#      the number of seeds averaged.
#   E. Holm-adjusted p-values and company-bootstrap 95% CIs for the MSE
#      differences.
#   F. Reserve diagnostics: company-level reserve errors in USD, the share of
#      the aggregate error coming from each company, premium-weighted MSE, and
#      a size-weighted FAHW+ variant (diagnostic only).
#   G. Stacking benchmark (validation-optimal convex weights of the 4 models).
#   H. Bayesian benchmark: Meyers (2015) Changing Settlement Rate (CSR) model,
#      fitted with Stan on each company's upper triangle.
#   I. Reserve intervals for FAHW+ and the chain-ladder by split-conformal
#      calibration on rolling origins inside the upper triangle; coverage and
#      interval score compared with Mack, ODP and CSR.
#
# LEAK-FREE PROTOCOL (nothing observed after 2007 is used before scoring)
#   Train      : pooled upper triangles; sample = one development step,
#                target = log(LR[g,i,d+1] / LR[g,i,d]).
#   Validation : inside the upper triangle only.
#   Test       : every company's lower triangle, projected recursively from
#                its 2007 diagonal. Used only for scoring.
#   Scaling, tuning, tau, weights, conformal calibration and company screening
#   use upper-triangle data only.
###############################################################################

###############################################################################
# 0. SETTINGS — edit this block only
###############################################################################
CSV_PATH       <- "C:/Users/AMR_MOHSEN/Downloads/ppauto_pos98-07 (1).csv"
LOB_LABEL      <- "PP_Auto"      # "PP_Auto", "Comm_Auto", "Workers_Comp", "Other_Liability"
SELECTION      <- "top_premium"  # "top_premium", "most_volatile" (N_COMPANIES each) or "all"
N_COMPANIES    <- 50
MAX_UPPER_LR   <- 3              # screen out companies whose known (upper) LR exceeds this
LOCAL_MODE     <- "knn"          # "knn" (nearest validation cells, same company) or "none"
KNN_K          <- 3
RESIDUAL_CORRECTION <- TRUE      # train-only residual-correction networks (as in the thesis)
SEEDS          <- 1:10           # neural base models are averaged over these seeds
N_EPOCHS       <- 100
TUNE_EPOCHS    <- 50
# FAHW+ settings (pre-specified; the sensitivity analysis varies them)
TAU_GRID       <- c(1, 0.5, 0.25, 0.1, 0.05)
RHO_BOUNDS_PLUS <- c(0.50, 1.00)
LAMBDA_BOUNDS  <- c(0.30, 0.70)
LAG_SEGMENTS   <- c(early = 4, mid = 7)   # lags <= 4 early, <= 7 mid, else tail
MIN_SEG_ROWS   <- 30                      # segment falls back to global scores below this
# Mack / ODP bootstrap benchmarks
ODP_SIMS       <- 1000           # bootstrap simulations per company
ODP_SEED       <- 2026           # company g uses seed ODP_SEED + g
ODP_SCALE      <- 1000           # CAS amounts are in USD thousands; ODP is bootstrapped in USD
# Bayesian CSR benchmark (Meyers, 2015) — needs rstan (and Rtools on Windows)
RUN_CSR        <- TRUE
CSR_CHAINS     <- 4
CSR_ITER       <- 2000           # per chain, half warm-up
CSR_SEED       <- 2026
# Conformal reserve intervals
CONF_ORIGINS   <- c(6, 7)        # calibration valuation diagonals inside the upper triangle
CONF_SEEDS     <- 1:3            # seeds used for the calibration fits
CONF_ALPHA     <- 0.05           # 95% intervals
# Inference
N_BOOT         <- 10000          # company bootstrap replicates
BOOT_SEED      <- 2026
REUSE_CHECKPOINT <- TRUE         # resume from saved base-model predictions if they match
BASE_OUTPUT_DIR <- "C:/Users/AMR_MOHSEN/Desktop/FAHW_RealData_v4_Results"
EPS            <- 1e-6           # thesis Step 0
MASK_VAL       <- -99            # padding value for LSTM sequences

OUTPUT_DIR <- file.path(BASE_OUTPUT_DIR, LOB_LABEL)
TAG        <- paste0(LOB_LABEL, "_", SELECTION, "_", N_COMPANIES, "co_", LOCAL_MODE, "_v4")

###############################################################################
# 1. LIBRARIES
###############################################################################
# Python/TensorFlow: persistent virtualenv "r-tf215" (Python 3.11 + TF 2.15,
# which works with the R keras package used below). Create it ONCE with:
#   library(reticulate)
#   py <- install_python(version = "3.11")
#   virtualenv_create("r-tf215", python = py, packages = c("tensorflow==2.15.*"))
# then restart R and run this script from the top.
Sys.unsetenv("RETICULATE_PYTHON")
Sys.setenv(TF_DETERMINISTIC_OPS = "1", TF_CUDNN_DETERMINISTIC = "1", PYTHONHASHSEED = "0")
library(reticulate)
use_virtualenv("r-tf215", required = TRUE)
library(tensorflow)
print(tf$constant("TensorFlow ok"))
tryCatch(tf$config$experimental$enable_op_determinism(),
         error = function(e) cat("Note: enable_op_determinism not available:", conditionMessage(e), "\n"))

pkgs <- c("data.table", "glmnet", "keras", "ggplot2", "reshape2", "gridExtra", "ChainLadder")
if (RUN_CSR) pkgs <- c(pkgs, "rstan")
for (pkg in pkgs) {
  if (!require(pkg, character.only = TRUE)) {
    install.packages(pkg, dependencies = TRUE)
    library(pkg, character.only = TRUE)
  }
}

dir.create(OUTPUT_DIR, showWarnings = FALSE, recursive = TRUE)
cat("Saving all outputs to:", OUTPUT_DIR, "\n")
sink(file.path(OUTPUT_DIR, paste0(TAG, "_session_info.txt")))
print(sessionInfo())
cat("\nTensorFlow:", as.character(tf$version$VERSION), "\n")
cat("Python:", py_config()$python, "\n")
sink()

set_all_seeds <- function(s) {
  set.seed(s)
  tryCatch(tensorflow::set_random_seed(s),
           error = function(e) tryCatch(tf$random$set_seed(as.integer(s)),
                                        error = function(e2) NULL))
  invisible(NULL)
}
set_all_seeds(1)

clamp_val <- function(x, low, high) pmin(pmax(x, low), high)
minmax    <- function(x) (x - min(x)) / (max(x) - min(x) + EPS)
mse       <- function(a, p) mean((a - p)^2)

###############################################################################
# 2. LOAD DATA, SCREEN AND SELECT COMPANIES
###############################################################################
cas <- as.data.frame(fread(file = CSV_PATH))
paid_col <- grep("^CumPaidLoss",   names(cas), value = TRUE)[1]
prem_col <- grep("^EarnedPremNet", names(cas), value = TRUE)[1]
if (is.na(paid_col) || is.na(prem_col)) stop("CumPaidLoss / EarnedPremNet columns not found.")
cas$Paid <- as.numeric(cas[[paid_col]])
cas$Prem <- as.numeric(cas[[prem_col]])

first_ay <- min(cas$AccidentYear)
n_dev    <- max(cas$DevelopmentLag)                    # 10
cas$i    <- cas$AccidentYear - first_ay + 1            # AY index 1..10
cas$up   <- cas$i + cas$DevelopmentLag - 1 <= n_dev

# Volatility (upper triangle only): mean over lags of the SD, across accident
# years, of log age-to-age factors. Uses only cells known at year-end 2007.
upper_volatility <- function(d) {
  C <- matrix(NA_real_, n_dev, n_dev)
  C[cbind(d$i, d$DevelopmentLag)] <- d$Paid
  C[!outer(1:n_dev, 1:n_dev, function(i, l) i + l - 1 <= n_dev)] <- NA
  sds <- sapply(1:(n_dev - 1), function(l) {
    f <- log(C[, l + 1] / C[, l]); f <- f[is.finite(f)]
    if (length(f) >= 3) sd(f) else NA
  })
  mean(sds, na.rm = TRUE)
}

# Screening (upper triangle = information available at year-end 2007):
#   complete 10x10 record, positive premium in every AY, strictly positive
#   cumulative paid in the upper triangle, known LR not above MAX_UPPER_LR.
screen <- do.call(rbind, lapply(split(cas, cas$GRCODE), function(d) {
  ok <- nrow(d) == n_dev * n_dev
  if (ok) {
    prem_ay <- tapply(d$Prem, d$i, function(x) x[1])
    lr_up <- d$Paid[d$up] / prem_ay[d$i[d$up]]
    ok <- all(prem_ay > 0) && all(d$Paid[d$up] > 0) && max(lr_up) <= MAX_UPPER_LR
  }
  data.frame(GRCODE = d$GRCODE[1], GRNAME = as.character(d$GRNAME[1]), eligible = ok,
             premium_total = sum(d$Prem[d$DevelopmentLag == 1]),
             volatility_upper = if (ok) upper_volatility(d) else NA)
}))
elig <- screen[screen$eligible, ]
elig <- elig[order(-elig$premium_total), ]
cat("Eligible companies in", LOB_LABEL, ":", nrow(elig), "of", nrow(screen), "\n")

sel <- switch(SELECTION,
              all           = elig,
              top_premium   = head(elig, N_COMPANIES),
              most_volatile = head(elig[order(-elig$volatility_upper), ], N_COMPANIES),
              stop("Unknown SELECTION"))
G <- nrow(sel)
# Volatility groups (terciles of the upper-triangle volatility of the selected companies)
q <- quantile(sel$volatility_upper, c(1/3, 2/3))
sel$Vol_Group <- ifelse(sel$volatility_upper <= q[1], "1_Low", ifelse(sel$volatility_upper <= q[2], "2_Medium", "3_High"))
cat("Selected companies:", G, "\n")
fwrite(sel, file.path(OUTPUT_DIR, paste0(TAG, "_00_selected_companies.csv")))

###############################################################################
# 3. TRIANGLES — arrays [company, AY, lag]
###############################################################################
Ca   <- array(NA_real_, dim = c(G, n_dev, n_dev))
prem <- matrix(NA_real_, G, n_dev)
for (g in 1:G) {
  d <- cas[cas$GRCODE == sel$GRCODE[g], ]
  for (r in seq_len(nrow(d))) Ca[g, d$i[r], d$DevelopmentLag[r]] <- d$Paid[r]
  prem[g, ] <- as.numeric(tapply(d$Prem, d$i, function(x) x[1]))
}
LRa <- Ca
for (g in 1:G) LRa[g, , ] <- sweep(Ca[g, , ], 1, prem[g, ], "/")
is_upper <- outer(1:n_dev, 1:n_dev, function(i, d) i + d - 1 <= n_dev)

###############################################################################
# 4. SAMPLES AND FEATURES
#   Flat features: AY index, lag, log LR at lag d, last log development ratio,
#   log premium of the AY (company size), lag dummies.
#   Sequence features (LSTM): history log LR[1..d], AY index, log premium.
###############################################################################
pairs <- expand.grid(g = 1:G, i = 1:n_dev, d = 1:(n_dev - 1))
pairs <- pairs[pairs$i + pairs$d <= n_dev, ]
pairs$tdiag <- pairs$i + pairs$d
pairs$y <- log(LRa[cbind(pairs$g, pairs$i, pairs$d + 1)] / LRa[cbind(pairs$g, pairs$i, pairs$d)])
pairs <- pairs[order(pairs$tdiag, pairs$g, pairs$i), ]
rownames(pairs) <- NULL
cat("Pooled training development steps:", nrow(pairs), "\n")

flat_one <- function(g, i, d, path) {
  path <- as.numeric(path)
  last_ldf <- if (d >= 2) log(path[d] / path[d - 1]) else 0
  c(aq = (i - 1) / (n_dev - 1),
    lag = d / (n_dev - 1),
    log_lr = log(path[d]),
    last_ldf = last_ldf,
    log_prem = log(prem[g, i]),
    setNames(as.numeric(1:(n_dev - 1) == d), paste0("lag", 1:(n_dev - 1))))
}

# cases: list of list(g, i, d, path) where path = cumulative LR at lags 1..d
build_inputs <- function(cases, sc = NULL) {
  Xf <- do.call(rbind, lapply(cases, function(cs) flat_one(cs$g, cs$i, cs$d, cs$path)))
  if (is.null(sc)) {
    mu <- colMeans(Xf); s <- apply(Xf, 2, sd)
    s[!is.finite(s) | s < 1e-12] <- 1
    sc <- list(mu = mu, s = s)
  }
  Xs <- sweep(sweep(Xf, 2, sc$mu, "-"), 2, sc$s, "/")
  Xq <- array(MASK_VAL, dim = c(length(cases), n_dev - 1, 3))
  for (k in seq_along(cases)) {
    cs <- cases[[k]]
    pos <- (n_dev - 1 - cs$d + 1):(n_dev - 1)
    Xq[k, pos, 1] <- (log(as.numeric(cs$path[1:cs$d])) - sc$mu["log_lr"]) / sc$s["log_lr"]
    Xq[k, pos, 2] <- (cs$i - 1) / (n_dev - 1)
    Xq[k, pos, 3] <- (log(prem[cs$g, cs$i]) - sc$mu["log_prem"]) / sc$s["log_prem"]
  }
  list(Xs = Xs, Xq = Xq, sc = sc)
}

cases_from_pairs <- function(pp) {
  lapply(seq_len(nrow(pp)), function(r)
    list(g = pp$g[r], i = pp$i[r], d = pp$d[r], path = LRa[pp$g[r], pp$i[r], 1:pp$d[r]]))
}

###############################################################################
# 5. BASE MODELS (GLM, MDN, LSTM) + TRAIN-ONLY RESIDUAL CORRECTION
###############################################################################
mdn_nll_loss <- function(n_components) {
  function(y_true, y_pred) {
    out_pi    <- tf$nn$softmax(y_pred[, 1:n_components])
    out_mu    <- y_pred[, (n_components + 1):(2 * n_components)]
    out_sigma <- tf$nn$softplus(y_pred[, (2 * n_components + 1):(3 * n_components)]) + 1e-4
    y_true_exp <- tf$reshape(y_true, list(-1L, 1L))
    log_norm <- -0.5 * tf$math$log(2.0 * pi) - tf$math$log(out_sigma) -
      0.5 * tf$square((y_true_exp - out_mu) / out_sigma)
    log_weighted <- tf$math$log(out_pi + 1e-8) + log_norm
    nll <- -tf$reduce_logsumexp(log_weighted, axis = -1L)
    tf$reduce_mean(nll)
  }
}

build_mdn_model <- function(input_dim, hidden_units = 64, n_components = 3, learning_rate = 0.0005) {
  model <- keras_model_sequential() %>%
    layer_dense(units = hidden_units, activation = "relu", input_shape = list(input_dim)) %>%
    layer_dense(units = hidden_units, activation = "relu") %>%
    layer_dense(units = 3 * n_components, activation = "linear")
  model %>% compile(loss = mdn_nll_loss(n_components),
                    optimizer = optimizer_adam(learning_rate = learning_rate))
  model
}

predict_mdn_expected <- function(mdn_model, X_input, n_components = 3) {
  raw_mat <- as.matrix(mdn_model %>% predict(X_input, verbose = 0))
  logits  <- raw_mat[, 1:n_components, drop = FALSE]
  logits  <- logits - apply(logits, 1, max)
  pi_mat  <- exp(logits) / rowSums(exp(logits))
  mu_mat  <- raw_mat[, (n_components + 1):(2 * n_components), drop = FALSE]
  as.numeric(rowSums(pi_mat * mu_mat))
}

build_lstm_model <- function(lstm_units, dense_units, learning_rate) {
  model <- keras_model_sequential() %>%
    layer_masking(mask_value = MASK_VAL, input_shape = list(n_dev - 1L, 3L)) %>%
    layer_lstm(units = lstm_units, return_sequences = FALSE) %>%
    layer_dense(units = dense_units, activation = "relu") %>%
    layer_dense(units = 1, activation = "linear")
  model %>% compile(loss = "mean_squared_error",
                    optimizer = optimizer_adam(learning_rate = learning_rate))
  model
}

fit_residual_net <- function(Xs, res, units, lr, bs) {
  net <- keras_model_sequential() %>%
    layer_dense(units = units, activation = "relu", input_shape = list(ncol(Xs))) %>%
    layer_dense(units = units, activation = "relu") %>%
    layer_dense(units = 1, activation = "linear")
  net %>% compile(loss = "mean_squared_error", optimizer = optimizer_adam(learning_rate = lr))
  net %>% fit(Xs, res, epochs = N_EPOCHS, batch_size = bs, verbose = 0)
  net
}

res_pred <- function(net, Xs) {
  if (is.null(net)) return(rep(0, nrow(Xs)))
  as.numeric(net %>% predict(Xs, verbose = 0))
}

# ---- Hyper-parameter grids (same grids as the thesis code) ------------------
tune_mdn_manual <- function(Xtr, ytr, Xva, yva) {
  grid <- expand.grid(hidden_units = c(32, 64), n_components = c(2, 3),
                      learning_rate = c(0.0005, 0.001), batch_size = c(16, 32))
  best <- list(val_mse = Inf)
  for (gg in seq_len(nrow(grid))) {
    m <- build_mdn_model(ncol(Xtr), grid$hidden_units[gg], grid$n_components[gg], grid$learning_rate[gg])
    m %>% fit(Xtr, ytr, epochs = TUNE_EPOCHS, batch_size = grid$batch_size[gg], verbose = 0)
    v <- mse(yva, predict_mdn_expected(m, Xva, grid$n_components[gg]))
    cat(sprintf("  MDN grid %2d/%d  val MSE = %.6f\n", gg, nrow(grid), v))
    if (is.finite(v) && v < best$val_mse)
      best <- list(hidden_units = grid$hidden_units[gg], n_components = grid$n_components[gg],
                   learning_rate = grid$learning_rate[gg], batch_size = grid$batch_size[gg], val_mse = v)
  }
  best
}

tune_lstm_manual <- function(Qtr, ytr, Qva, yva) {
  grid <- expand.grid(lstm_units = c(32, 64), dense_units = c(16, 32),
                      learning_rate = c(0.001, 0.01), batch_size = c(16, 32))
  best <- list(val_mse = Inf)
  for (gg in seq_len(nrow(grid))) {
    m <- build_lstm_model(grid$lstm_units[gg], grid$dense_units[gg], grid$learning_rate[gg])
    m %>% fit(Qtr, ytr, epochs = TUNE_EPOCHS, batch_size = grid$batch_size[gg], verbose = 0)
    v <- mse(yva, as.numeric(m %>% predict(Qva, verbose = 0)))
    cat(sprintf("  LSTM grid %2d/%d val MSE = %.6f\n", gg, nrow(grid), v))
    if (is.finite(v) && v < best$val_mse)
      best <- list(lstm_units = grid$lstm_units[gg], dense_units = grid$dense_units[gg],
                   learning_rate = grid$learning_rate[gg], batch_size = grid$batch_size[gg], val_mse = v)
  }
  best
}

fit_models <- function(tr_pairs, hp, seed) {
  set_all_seeds(seed)
  inp <- build_inputs(cases_from_pairs(tr_pairs))      # scaler fitted on training rows only
  Xs <- inp$Xs; Xq <- inp$Xq
  ysc <- c(mean(tr_pairs$y), max(sd(tr_pairs$y), 1e-8))
  ys  <- (tr_pairs$y - ysc[1]) / ysc[2]
  
  glm_fit <- cv.glmnet(Xs, ys, family = "gaussian", alpha = 0, nfolds = 10)
  glm_tr  <- as.numeric(predict(glm_fit, newx = Xs, s = "lambda.min"))
  glm_res <- if (RESIDUAL_CORRECTION) fit_residual_net(Xs, ys - glm_tr, 64, 0.001, 32) else NULL
  
  mdn <- build_mdn_model(ncol(Xs), hp$mdn$hidden_units, hp$mdn$n_components, hp$mdn$learning_rate)
  mdn %>% fit(Xs, ys, epochs = N_EPOCHS, batch_size = hp$mdn$batch_size, verbose = 0)
  mdn_tr  <- predict_mdn_expected(mdn, Xs, hp$mdn$n_components)
  mdn_res <- if (RESIDUAL_CORRECTION)
    fit_residual_net(Xs, ys - mdn_tr, hp$mdn$hidden_units, hp$mdn$learning_rate, hp$mdn$batch_size) else NULL
  
  lstm <- build_lstm_model(hp$lstm$lstm_units, hp$lstm$dense_units, hp$lstm$learning_rate)
  lstm %>% fit(Xq, ys, epochs = N_EPOCHS, batch_size = hp$lstm$batch_size, verbose = 0)
  lstm_tr  <- as.numeric(lstm %>% predict(Xq, verbose = 0))
  lstm_res <- if (RESIDUAL_CORRECTION)
    fit_residual_net(Xs, ys - lstm_tr, hp$lstm$dense_units, hp$lstm$learning_rate, hp$lstm$batch_size) else NULL
  
  list(sc = inp$sc, ysc = ysc, hp = hp,
       glm = glm_fit, glm_res = glm_res, mdn = mdn, mdn_res = mdn_res,
       lstm = lstm, lstm_res = lstm_res)
}

predict_models <- function(fm, cases) {
  inp <- build_inputs(cases, fm$sc)
  Xs <- inp$Xs; Xq <- inp$Xq
  gp <- as.numeric(predict(fm$glm, newx = Xs, s = "lambda.min")) + res_pred(fm$glm_res, Xs)
  mp <- predict_mdn_expected(fm$mdn, Xs, fm$hp$mdn$n_components) + res_pred(fm$mdn_res, Xs)
  lp <- as.numeric(fm$lstm %>% predict(Xq, verbose = 0)) + res_pred(fm$lstm_res, Xs)
  cbind(GLM = gp, MDN = mp, LSTM = lp) * fm$ysc[2] + fm$ysc[1]
}

# Recursive projection from a valuation diagonal `origin` (origin = n_dev for
# the test). Cells with i + d - 1 <= origin are known; every later cell of an
# accident year i <= origin is projected step by step. Returns G x n x n x 3.
project_from <- function(fm, origin) {
  known <- outer(1:n_dev, 1:n_dev, function(i, d) i + d - 1 <= origin)
  out <- array(NA_real_, dim = c(G, n_dev, n_dev, 3))
  for (k in 1:3) for (g in 1:G) { m <- LRa[g, , ]; m[!known] <- NA; out[g, , , k] <- m }
  for (d in 1:(n_dev - 1)) {
    ii <- which((origin - (1:n_dev) + 1) <= d & (1:n_dev) <= origin)
    if (length(ii) == 0) next
    rows <- expand.grid(g = 1:G, i = ii)
    for (k in 1:3) {
      cs <- lapply(seq_len(nrow(rows)), function(r)
        list(g = rows$g[r], i = rows$i[r], d = d, path = out[rows$g[r], rows$i[r], 1:d, k]))
      yhat <- predict_models(fm, cs)[, k]
      out[cbind(rows$g, rows$i, d + 1, k)] <- out[cbind(rows$g, rows$i, d, k)] * exp(yhat)
    }
  }
  out
}

###############################################################################
# 6. CHAIN-LADDER (volume-weighted, per company, from a valuation diagonal)
#   Lags with no observed development at the valuation date get factor 1.
###############################################################################
cl_project <- function(origin) {
  known <- outer(1:n_dev, 1:n_dev, function(i, d) i + d - 1 <= origin)
  out <- array(NA_real_, dim = c(G, n_dev, n_dev))
  for (g in 1:G) {
    Cp <- Ca[g, , ]; Cp[!known] <- NA
    f <- sapply(1:(n_dev - 1), function(d) {
      rows <- which(!is.na(Cp[, d + 1]))
      if (length(rows) == 0) 1 else sum(Cp[rows, d + 1]) / sum(Cp[rows, d])
    })
    for (i in 1:min(origin, n_dev)) {
      last <- origin - i + 1
      if (last < n_dev) for (d in (last + 1):n_dev) Cp[i, d] <- Cp[i, d - 1] * f[d - 1]
    }
    out[g, , ] <- sweep(Cp, 1, prem[g, ], "/")
  }
  out
}
cl_test <- cl_project(n_dev)

###############################################################################
# 7. FAHW (ORIGINAL) — thesis Section 3.8, unchanged
###############################################################################
row_softmax <- function(X) {
  X <- X - apply(X, 1, max)
  E <- exp(X)
  E / rowSums(E)
}

fahw_fit <- function(P, y, gc, ay, lag) {
  M <- ncol(P)
  mse_m <- colMeans((y - P)^2); mae_m <- colMeans(abs(y - P))                 # Step 1
  mse_t <- mse_m / max(mse_m);  mae_t <- mae_m / max(mae_m)
  S_perf <- 2 / (1 / (mse_t + EPS) + 1 / (mae_t + EPS))
  P_t <- min(S_perf) / S_perf
  bias_m <- colMeans(y - P)                                                      # Step 2
  b_m <- abs(bias_m) / (max(abs(bias_m)) + EPS)
  B_m <- 1 / (b_m + EPS); B_t <- B_m / max(B_m)
  D_m <- sapply(1:M, function(m) mean(sapply(setdiff(1:M, m), function(k)       # Step 3
    1 - sum(P[, m] * P[, k]) / (sqrt(sum(P[, m]^2)) * sqrt(sum(P[, k]^2)) + EPS))))
  D_t <- D_m / (max(D_m) + EPS)
  S_P <- sd(P_t); S_B <- sd(B_t); S_D <- sd(D_t)                                 # Step 4A
  S_tot <- S_P + S_B + S_D + EPS
  alpha <- S_P / S_tot; beta <- S_B / S_tot; gamma <- S_D / S_tot
  R_m <- alpha * P_t + beta * B_t + gamma * D_t                                  # Step 5
  aqn <- minmax(ay)                                                              # Step 8 (validation)
  LP  <- 1 / ((y - P)^2 * (1 + aqn) + EPS)
  list(R_m = setNames(R_m, colnames(P)), alpha = alpha, beta = beta, gamma = gamma,
       W_local_val = LP / rowSums(LP), g_val = gc, ay_val = ay, lag_val = lag)
}

knn_local <- function(fit, gc, ay, lag, k = KNN_K) {
  t(sapply(seq_along(gc), function(r) {
    cand <- which(fit$g_val == gc[r])
    if (length(cand) == 0) return(rep(1 / ncol(fit$W_local_val), ncol(fit$W_local_val)))
    dist <- sqrt(((ay[r] - fit$ay_val[cand]) / (n_dev - 1))^2 +
                   ((lag[r] - fit$lag_val[cand]) / (n_dev - 1))^2)
    nn <- cand[order(dist)[1:min(k, length(cand))]]
    colMeans(fit$W_local_val[nn, , drop = FALSE])
  }))
}

fahw_apply <- function(fit, P, gc, ay, lag) {
  M <- ncol(P)
  aqn <- minmax(ay); T_i <- exp(0.5 * aqn); T_t <- T_i / mean(T_i)               # Step 4
  W_global <- row_softmax(outer(T_t, fit$R_m))                                   # Steps 6–7
  if (LOCAL_MODE == "knn") {                                                     # Steps 8–9
    W_local <- knn_local(fit, gc, ay, lag)
    d_i <- rowMeans((P - rowMeans(P))^2)
    lambda_local <- clamp_val(d_i / (max(d_i) + EPS), 0.3, 0.7)
    W_blend <- (1 - lambda_local) * W_global + lambda_local * W_local
  } else W_blend <- W_global
  H_i <- -rowSums(W_blend * log(W_blend + EPS)) / log(M)                         # Steps 10–11
  rho <- clamp_val(mean(H_i), 0.70, 0.95)
  W <- rho * W_blend + (1 - rho) / M
  W <- W / rowSums(W); colnames(W) <- colnames(P)
  list(pred = rowSums(W * P), W = W)                                             # Step 12
}

###############################################################################
# 7B. FAHW+ — extension, written with switchable components so the same code
#     gives the full method, every ablation and every sensitivity setting.
#   opts$bias          "bounded" (B = 1 - b, FAHW+) or "inverse" (1/(b+eps), FAHW)
#   opts$tau_grid      temperature grid (c(1) = no temperature)
#   opts$segments      separate base scores for early / middle / tail lags
#   opts$seg_cuts      lag cut-offs of the segments
#   opts$local         kNN local weights blended with the global weights
#   opts$knn_k         neighbours for the local weights
#   opts$lambda_bounds clamp of the local blending weight
#   opts$rho_bounds    clamp of the entropy shrinkage (c(1, 1) = no shrinkage)
#   opts$coef          "sd" (alpha, beta, gamma from SD shares) or "equal" (1/3 each)
#   w (optional)       validation-cell weights (size-weighted diagnostic variant)
###############################################################################
PLUS_DEFAULT <- list(bias = "bounded", tau_grid = TAU_GRID, segments = TRUE,
                     seg_cuts = LAG_SEGMENTS, local = (LOCAL_MODE == "knn"), knn_k = KNN_K,
                     lambda_bounds = LAMBDA_BOUNDS, rho_bounds = RHO_BOUNDS_PLUS, coef = "sd")
plus_opts <- function(...) modifyList(PLUS_DEFAULT, list(...))

seg_of <- function(lag, cuts = LAG_SEGMENTS) ifelse(lag <= cuts[1], "early",
                                                    ifelse(lag <= cuts[2], "mid", "tail"))

fahw_scores_plus <- function(P, y, o = PLUS_DEFAULT, w = NULL) {
  M <- ncol(P)
  if (is.null(w)) w <- rep(1, length(y))
  w <- w / sum(w)
  E <- y - P
  mse_m <- colSums(w * E^2); mae_m <- colSums(w * abs(E))
  mse_t <- mse_m / max(mse_m);  mae_t <- mae_m / max(mae_m)
  S_perf <- 2 / (1 / (mse_t + EPS) + 1 / (mae_t + EPS))
  P_t <- min(S_perf) / S_perf
  b_m <- abs(colSums(w * E)); b_m <- b_m / (max(b_m) + EPS)
  if (o$bias == "bounded") B_t <- 1 - b_m else { B_m <- 1 / (b_m + EPS); B_t <- B_m / max(B_m) }
  D_m <- sapply(1:M, function(m) mean(sapply(setdiff(1:M, m), function(k)
    1 - sum(P[, m] * P[, k]) / (sqrt(sum(P[, m]^2)) * sqrt(sum(P[, k]^2)) + EPS))))
  D_t <- D_m / (max(D_m) + EPS)
  if (o$coef == "equal") { alpha <- beta <- gamma <- 1 / 3 } else {
    S_P <- sd(P_t); S_B <- sd(B_t); S_D <- sd(D_t)
    S_tot <- S_P + S_B + S_D + EPS
    alpha <- S_P / S_tot; beta <- S_B / S_tot; gamma <- S_D / S_tot
  }
  list(R = setNames(alpha * P_t + beta * B_t + gamma * D_t, colnames(P)),
       alpha = alpha, beta = beta, gamma = gamma)
}

plus_global_weights <- function(Rmat, ay, tau) {
  aqn <- minmax(ay); T_i <- exp(0.5 * aqn); T_t <- T_i / mean(T_i)
  row_softmax(sweep(Rmat, 1, T_t, "*") / tau)
}

plus_shrink <- function(W_blend, rho_bounds) {
  M <- ncol(W_blend)
  H_i <- -rowSums(W_blend * log(W_blend + EPS)) / log(M)
  rho <- clamp_val(mean(H_i), rho_bounds[1], rho_bounds[2])
  W <- rho * W_blend + (1 - rho) / M
  W / rowSums(W)
}

fahw_fit_plus <- function(P, y, gc, ay, lag, o = PLUS_DEFAULT, w = NULL) {
  if (is.null(w)) w <- rep(1, length(y))
  glob <- fahw_scores_plus(P, y, o, w)
  segs <- seg_of(lag, o$seg_cuts)
  R_seg <- t(sapply(c("early", "mid", "tail"), function(s) {
    idx <- segs == s
    if (o$segments && sum(idx) >= MIN_SEG_ROWS)
      fahw_scores_plus(P[idx, , drop = FALSE], y[idx], o, w[idx])$R else glob$R
  }))
  colnames(R_seg) <- colnames(P)
  Rmat <- R_seg[segs, , drop = FALSE]
  tau_mse <- sapply(o$tau_grid, function(tau) {
    W <- plus_shrink(plus_global_weights(Rmat, ay, tau), o$rho_bounds)
    sum(w * (y - rowSums(W * P))^2) / sum(w)
  })
  tau <- o$tau_grid[which.min(tau_mse)]
  aqn <- minmax(ay)
  LP  <- 1 / ((y - P)^2 * (1 + aqn) + EPS)
  list(R_seg = R_seg, tau = tau, tau_mse = setNames(tau_mse, o$tau_grid), opts = o,
       alpha = glob$alpha, beta = glob$beta, gamma = glob$gamma,
       W_local_val = LP / rowSums(LP), g_val = gc, ay_val = ay, lag_val = lag)
}

fahw_apply_plus <- function(fit, P, gc, ay, lag) {
  o <- fit$opts
  Rmat <- fit$R_seg[seg_of(lag, o$seg_cuts), colnames(P), drop = FALSE]
  W_global <- plus_global_weights(Rmat, ay, fit$tau)
  if (o$local) {
    W_local <- knn_local(fit, gc, ay, lag, o$knn_k)
    d_i <- rowMeans((P - rowMeans(P))^2)
    lambda_local <- clamp_val(d_i / (max(d_i) + EPS), o$lambda_bounds[1], o$lambda_bounds[2])
    W_blend <- (1 - lambda_local) * W_global + lambda_local * W_local
  } else W_blend <- W_global
  W <- plus_shrink(W_blend, o$rho_bounds); colnames(W) <- colnames(P)
  list(pred = rowSums(W * P), W = W)
}

# One call = fit on a validation set, apply to the test cells
run_plus <- function(Pv, yv, cv, Pt, ct, o = PLUS_DEFAULT, w = NULL) {
  f <- fahw_fit_plus(Pv, yv, cv[, "g"], cv[, "i"], cv[, "lag"], o, w)
  a <- fahw_apply_plus(f, Pt, ct[, "g"], ct[, "i"], ct[, "lag"])
  list(pred = a$pred, W = a$W, fit = f)
}

bias_error_fit <- function(P, y) {
  w <- 1 / (abs(colMeans(y - P)) + colMeans((y - P)^2) + 1e-6)
  w / sum(w)
}

# Stacking: convex weights minimising validation MSE (softmax parameterisation)
stack_fit <- function(P, y) {
  M <- ncol(P)
  f <- function(th) { w <- exp(c(0, th)); w <- w / sum(w); mean((y - P %*% w)^2) }
  th <- optim(rep(0, M - 1), f, method = "BFGS")$par
  w <- exp(c(0, th)); setNames(w / sum(w), colnames(P))
}

dm_test <- function(e1, e2) {
  d <- e1^2 - e2^2; Tn <- length(d)
  if (sd(d) < 1e-15) return(c(stat = NA, p = NA))
  stat <- mean(d) / sqrt(var(d) / Tn) * sqrt((Tn - 1) / Tn)
  c(stat = stat, p = 2 * pt(-abs(stat), df = Tn - 1))
}

###############################################################################
# 8. CELL SETS
###############################################################################
cells_where <- function(cond) {
  idx <- which(cond, arr.ind = TRUE)
  m <- do.call(rbind, lapply(1:G, function(g) cbind(g = g, i = idx[, 1], lag = idx[, 2])))
  m[order(m[, "g"], m[, "i"], m[, "lag"]), , drop = FALSE]
}
ORIGIN_VAL <- n_dev - 2
test_cells <- cells_where(!is_upper)
valM_cells <- cells_where(outer(1:n_dev, 1:n_dev, function(i, d)
  i <= ORIGIN_VAL & i + d - 1 > ORIGIN_VAL & i + d - 1 <= n_dev))
y_test <- LRa[test_cells]
y_valM <- LRa[valM_cells]
cat("Pooled test cells:", length(y_test), "| multi-step validation cells:", length(y_valM), "\n")

latest_paid <- sapply(1:G, function(g) sum(sapply(1:n_dev, function(i) Ca[g, i, n_dev - i + 1])))
actual_ult  <- sapply(1:G, function(g) sum(Ca[g, , n_dev]))
actual_res_company <- actual_ult - latest_paid
cl_valM <- cl_project(ORIGIN_VAL)[valM_cells]

###############################################################################
# 6B. MACK AND BOOTSTRAPPED ODP BENCHMARKS (per company, upper triangle only)
#   Mack (1993): MackChainLadder on the company's cumulative paid triangle.
#     Its point projection is the volume-weighted Chain-Ladder, so its test
#     MSE equals Chain_Ladder; it adds the standard error of the reserve.
#   ODP bootstrap (England & Verrall, 2002): BootChainLadder with an
#     over-dispersed Poisson process distribution, ODP_SIMS simulations.
#     Point projection = mean of the simulated future cumulative paid.
#   Both are fitted on the upper triangle (year-end 2007) only; the lower
#   triangle is used only for scoring, as for every other method.
###############################################################################
mack_test    <- array(NA_real_, dim = c(G, n_dev, n_dev))   # projected LR
odp_test     <- array(NA_real_, dim = c(G, n_dev, n_dev))
unc_rows     <- list()
for (g in 1:G) {
  tri <- Ca[g, , ]; tri[!is_upper] <- NA
  tri <- ChainLadder::as.triangle(tri)
  # ---- Mack ----
  mk <- ChainLadder::MackChainLadder(tri, est.sigma = "Mack")
  full_mk <- as.matrix(mk$FullTriangle)
  mack_test[g, , ] <- sweep(full_mk, 1, prem[g, ], "/")
  mk_res <- sum(full_mk[, n_dev]) - latest_paid[g]
  mk_se  <- as.numeric(mk$Total.Mack.S.E)
  # 95% interval for the total reserve: log-normal with Mack mean and S.E.
  s2 <- log(1 + (mk_se / mk_res)^2); m <- log(mk_res) - s2 / 2
  mk_lo <- qlnorm(0.025, m, sqrt(s2)); mk_hi <- qlnorm(0.975, m, sqrt(s2))
  # ---- Bootstrapped ODP ----
  # ODP is scale-dependent: with amounts in thousands phi can fall below 1,
  # rpois.od() then produces NA and BootChainLadder replaces them by 0.
  # Bootstrapping in USD (x ODP_SCALE) avoids this; results are divided back.
  n_warn <- 0
  bt <- withCallingHandlers(
    tryCatch(ChainLadder::BootChainLadder(tri * ODP_SCALE, R = ODP_SIMS, process.distr = "od.pois", seed = ODP_SEED + g),
             error = function(e) { cat("  ODP bootstrap failed for GRCODE", sel$GRCODE[g], ":", conditionMessage(e), "\n"); NULL }),
    warning = function(w) { n_warn <<- n_warn + 1; invokeRestart("muffleWarning") })
  # Any rpois.od warning means some simulated payments were invalid and were
  # silently set to 0 by BootChainLadder: treat the bootstrap as failed.
  if (!is.null(bt) && (n_warn > 0 || all(bt$IBNR.Totals == 0))) {
    cat("  ODP bootstrap invalid for GRCODE", sel$GRCODE[g], "(", n_warn, "warnings ) -> Chain-Ladder fallback\n")
    bt <- NULL
  }
  if (!is.null(bt)) {
    inc_mean <- apply(bt$IBNR.Triangles, c(1, 2), mean) / ODP_SCALE   # mean simulated future increments
    inc_obs  <- cbind(tri[, 1], t(apply(tri, 1, diff)))       # observed increments (NA in lower)
    inc_all  <- ifelse(is_upper, inc_obs, inc_mean)
    full_bt  <- t(apply(inc_all, 1, cumsum))
    odp_test[g, , ] <- sweep(full_bt, 1, prem[g, ], "/")
    bt_tot <- as.numeric(bt$IBNR.Totals) / ODP_SCALE
    bt_res <- mean(bt_tot); bt_lo <- unname(quantile(bt_tot, 0.025)); bt_hi <- unname(quantile(bt_tot, 0.975))
  } else {
    # bootstrap could not run: use the Chain-Ladder point projection so the
    # comparison tables stay complete; the company is flagged in the
    # uncertainty table (ODP_Failed = TRUE) and excluded from ODP coverage.
    odp_test[g, , ] <- cl_test[g, , ]
    bt_res <- bt_lo <- bt_hi <- NA
  }
  act <- actual_res_company[g]
  unc_rows[[g]] <- data.frame(
    GRCODE = sel$GRCODE[g], GRNAME = sel$GRNAME[g], Vol_Group = sel$Vol_Group[g],
    Actual_Reserve = act,
    Mack_Reserve = mk_res, Mack_SE = mk_se, Mack_CV = mk_se / mk_res,
    Mack_Lower95 = mk_lo, Mack_Upper95 = mk_hi,
    Mack_Actual_Inside95 = act >= mk_lo & act <= mk_hi,
    Mack_Actual_Percentile = plnorm(act, m, sqrt(s2)),
    ODP_Failed = is.null(bt), ODP_Warnings = n_warn, ODP_Reserve = bt_res, ODP_SD = if (!is.null(bt)) sd(bt_tot) else NA,
    ODP_Lower95 = unname(bt_lo), ODP_Upper95 = unname(bt_hi),
    ODP_Actual_Inside95 = act >= bt_lo & act <= bt_hi,
    ODP_Actual_Percentile = if (!is.null(bt)) mean(bt_tot <= act) else NA)
}
unc_company <- do.call(rbind, unc_rows)
unc_summary <- data.frame(
  Method = c("Mack", "ODP_Bootstrap"),
  Companies = c(sum(is.finite(unc_company$Mack_Reserve)), sum(is.finite(unc_company$ODP_Reserve))),
  Coverage_95_pct = 100 * c(mean(unc_company$Mack_Actual_Inside95, na.rm = TRUE),
                            mean(unc_company$ODP_Actual_Inside95, na.rm = TRUE)),
  Actual_Below_Interval = c(sum(unc_company$Actual_Reserve < unc_company$Mack_Lower95, na.rm = TRUE),
                            sum(unc_company$Actual_Reserve < unc_company$ODP_Lower95, na.rm = TRUE)),
  Actual_Above_Interval = c(sum(unc_company$Actual_Reserve > unc_company$Mack_Upper95, na.rm = TRUE),
                            sum(unc_company$Actual_Reserve > unc_company$ODP_Upper95, na.rm = TRUE)),
  Median_CV_pct = 100 * c(median(unc_company$Mack_CV, na.rm = TRUE),
                          median(unc_company$ODP_SD / unc_company$ODP_Reserve, na.rm = TRUE)))
cat("\nMack point projection vs Chain_Ladder (max abs difference, LR scale):",
    signif(max(abs(mack_test[test_cells] - cl_test[test_cells])), 3), "\n")
cat("Companies where the ODP bootstrap ran:", sum(is.finite(unc_company$ODP_Reserve)), "of", G,
    "| companies flagged ODP_Failed:", sum(unc_company$ODP_Failed), "\n")


# One-step validation cells (diagonals 9 and 10) in the order used by the
# neural one-step predictions, and the chain-ladder one-step forecasts for
# them (chain-ladder fitted on diagonals <= t - 1 for target diagonal t).
valO_pairs <- pairs[pairs$tdiag %in% c(n_dev - 1, n_dev), ]
valO_cells <- cbind(g = valO_pairs$g, i = valO_pairs$i, lag = valO_pairs$d + 1)
cl_valO <- unlist(lapply(c(n_dev - 1, n_dev), function(t) {
  va <- pairs[pairs$tdiag == t, ]
  cl_project(t - 1)[cbind(va$g, va$i, va$d + 1)]
}))

# Company size weights (total earned premium, known at year-end 2007)
size_w_company <- sel$premium_total / sum(sel$premium_total)
prem_total_company <- rowSums(prem)

# Company reserve (USD thousands) implied by projected loss ratios on the test cells
reserve_from_cells <- function(pred_lr) {
  ult_idx <- test_cells[, "lag"] == n_dev
  ult_cell <- pred_lr[ult_idx] * prem[cbind(test_cells[ult_idx, "g"], test_cells[ult_idx, "i"])]
  pred_ult <- as.numeric(tapply(ult_cell, test_cells[ult_idx, "g"], sum)) + sapply(1:G, function(g) Ca[g, 1, n_dev])
  pred_ult - latest_paid
}

###############################################################################
# 6C. BAYESIAN BENCHMARK — Meyers (2015) Changing Settlement Rate (CSR) model
#   Fitted with Stan on each company's cumulative paid upper triangle:
#     log C[w,d] ~ Normal(mu[w,d], sigma[d])
#     mu[w,d] = log Premium[w] + logelr + alpha[w] + beta[d] * (1 - gamma)^(w - 1)
#     alpha[1] = 0, beta[10] = 0, sigma[d]^2 = sum_{k >= d} a[k]
#   Priors as in Meyers (2015): alpha ~ N(0, sqrt(10)), beta ~ U(-5, 5),
#   logelr ~ U(-1, 0.5), a ~ U(0, 1), gamma ~ N(0, 0.025).
#   Point projection = posterior mean of C; reserve interval = 2.5% and 97.5%
#   posterior-predictive quantiles. Results are cached in the output folder.
###############################################################################
csr_test <- array(NA_real_, dim = c(G, n_dev, n_dev))
csr_rows <- list()
if (RUN_CSR) {
  csr_code <- "
data {
  int<lower=1> N; int<lower=2> K;
  array[N] int<lower=1, upper=K> w; array[N] int<lower=1, upper=K> d;
  vector[N] logprem; vector[N] logloss;
}
parameters {
  vector[K - 1] r_alpha;
  vector<lower=-5, upper=5>[K - 1] r_beta;
  real<lower=-1, upper=0.5> logelr;
  vector<lower=0, upper=1>[K] a;
  real gamma;
}
transformed parameters {
  vector[K] alpha; vector[K] beta; vector[K] sig; vector[N] mu;
  alpha[1] = 0; alpha[2:K] = r_alpha;
  beta[1:(K - 1)] = r_beta; beta[K] = 0;
  {
    vector[K] sig2;
    sig2[K] = a[K];
    for (k in 1:(K - 1)) sig2[K - k] = sig2[K - k + 1] + a[K - k];
    sig = sqrt(sig2);
  }
  for (n in 1:N) mu[n] = logprem[n] + logelr + alpha[w[n]] + beta[d[n]] * (1 - gamma)^(w[n] - 1);
}
model {
  r_alpha ~ normal(0, 3.162);
  gamma ~ normal(0, 0.025);
  logloss ~ normal(mu, sig[d]);
}
"
  csr_cache <- file.path(OUTPUT_DIR, paste0(TAG, "_csr_cache.rds"))
  csr_store <- if (file.exists(csr_cache)) readRDS(csr_cache) else list()
  if (length(csr_store) && !identical(csr_store$GRCODE, sel$GRCODE)) csr_store <- list()
  csr_store$GRCODE <- sel$GRCODE
  if (is.null(csr_store$fits)) csr_store$fits <- list()
  csr_model <- NULL
  for (g in 1:G) {
    key <- as.character(sel$GRCODE[g])
    if (is.null(csr_store$fits[[key]])) {
      if (is.null(csr_model)) {
        cat("\nCompiling the CSR Stan model (once) ...\n")
        rstan::rstan_options(auto_write = TRUE)
        csr_model <- rstan::stan_model(model_code = csr_code, model_name = "csr")
      }
      up <- which(is_upper, arr.ind = TRUE)
      dat <- list(N = nrow(up), K = n_dev, w = as.integer(up[, 1]), d = as.integer(up[, 2]),
                  logprem = log(prem[g, up[, 1]]), logloss = log(Ca[g, , ][up]))
      res <- tryCatch({
        fit <- rstan::sampling(csr_model, data = dat, chains = CSR_CHAINS, iter = CSR_ITER,
                               seed = CSR_SEED + g, refresh = 0,
                               cores = min(CSR_CHAINS, parallel::detectCores()),
                               control = list(adapt_delta = 0.95, max_treedepth = 12))
        pst <- rstan::extract(fit, pars = c("alpha", "beta", "logelr", "gamma", "sig"))
        smry <- rstan::summary(fit, pars = c("alpha", "beta", "logelr", "gamma", "sig"))$summary
        sp <- rstan::get_sampler_params(fit, inc_warmup = FALSE)
        S <- length(pst$logelr)
        set.seed(CSR_SEED + g)
        mean_C <- matrix(NA_real_, n_dev, n_dev)
        ult_draw <- matrix(NA_real_, S, n_dev)
        for (i in 1:n_dev) for (dd in 1:n_dev) {
          if (is_upper[i, dd]) next
          mu_s <- log(prem[g, i]) + pst$logelr + pst$alpha[, i] + pst$beta[, dd] * (1 - pst$gamma)^(i - 1)
          mean_C[i, dd] <- mean(exp(mu_s + pst$sig[, dd]^2 / 2))
          if (dd == n_dev) ult_draw[, i] <- rlnorm(S, mu_s, pst$sig[, dd])
        }
        ult_draw[, 1] <- Ca[g, 1, n_dev]
        res_draw <- rowSums(ult_draw) - latest_paid[g]
        list(mean_C = mean_C, res_mean = mean(res_draw),
             res_lo = unname(quantile(res_draw, CONF_ALPHA / 2)),
             res_hi = unname(quantile(res_draw, 1 - CONF_ALPHA / 2)),
             res_sd = sd(res_draw),
             max_rhat = max(smry[, "Rhat"], na.rm = TRUE),
             min_neff = min(smry[, "n_eff"], na.rm = TRUE),
             divergences = sum(sapply(sp, function(x) sum(x[, "divergent__"]))))
      }, error = function(e) { cat("  CSR failed for GRCODE", key, ":", conditionMessage(e), "\n"); NULL })
      if (is.null(res)) res <- list(failed = TRUE)
      csr_store$fits[[key]] <- res
      saveRDS(csr_store, csr_cache)
      cat(sprintf("  CSR %2d/%d GRCODE %s done\n", g, G, key))
    }
    r <- csr_store$fits[[key]]
    ok <- is.null(r$failed)
    if (ok) {
      Cfull <- Ca[g, , ]; Cfull[!is_upper] <- r$mean_C[!is_upper]
      csr_test[g, , ] <- sweep(Cfull, 1, prem[g, ], "/")
    } else csr_test[g, , ] <- cl_test[g, , ]
    act <- actual_res_company[g]
    csr_rows[[g]] <- data.frame(
      GRCODE = sel$GRCODE[g], CSR_Failed = !ok,
      CSR_Reserve = if (ok) r$res_mean else NA, CSR_SD = if (ok) r$res_sd else NA,
      CSR_Lower95 = if (ok) r$res_lo else NA, CSR_Upper95 = if (ok) r$res_hi else NA,
      CSR_Actual_Inside95 = if (ok) act >= r$res_lo & act <= r$res_hi else NA,
      CSR_Max_Rhat = if (ok) r$max_rhat else NA, CSR_Min_neff = if (ok) r$min_neff else NA,
      CSR_Divergences = if (ok) r$divergences else NA)
  }
  csr_company <- do.call(rbind, csr_rows)
  unc_company <- merge(unc_company, csr_company, by = "GRCODE", sort = FALSE)
  unc_company <- unc_company[match(sel$GRCODE, unc_company$GRCODE), ]
  cat("CSR fitted for", sum(!csr_company$CSR_Failed), "of", G, "companies | max Rhat:",
      round(max(csr_company$CSR_Max_Rhat, na.rm = TRUE), 3), "| companies with divergences:",
      sum(csr_company$CSR_Divergences > 0, na.rm = TRUE), "\n")
}

###############################################################################
# 9–10. TUNING AND BASE-MODEL PREDICTIONS FOR EVERY SEED (checkpointed)
#   The checkpoint is saved after tuning, after every seed and after every
#   conformal calibration fit. If R stops, run the whole script again: finished
#   steps are read from the checkpoint and only the missing ones are computed.
###############################################################################
ckpt_file <- file.path(OUTPUT_DIR, paste0(TAG, "_base_predictions_checkpoint.rds"))
ck <- if (REUSE_CHECKPOINT && file.exists(ckpt_file)) readRDS(ckpt_file) else NULL
if (!is.null(ck) && !identical(ck$GRCODE, sel$GRCODE))
  stop("The checkpoint was made for different companies. Delete ", ckpt_file, " or set REUSE_CHECKPOINT <- FALSE.")

if (is.null(ck)) {
  cat("\n=== Hyper-parameter tuning (upper triangles only) ===\n")
  set_all_seeds(SEEDS[1])
  tune_tr <- pairs[pairs$tdiag <= n_dev - 3, ]
  tune_va <- pairs[pairs$tdiag == n_dev - 2, ]
  tin  <- build_inputs(cases_from_pairs(tune_tr))
  tva  <- build_inputs(cases_from_pairs(tune_va), tin$sc)
  tysc <- c(mean(tune_tr$y), max(sd(tune_tr$y), 1e-8))
  hp <- list(
    mdn  = tune_mdn_manual(tin$Xs, (tune_tr$y - tysc[1]) / tysc[2], tva$Xs, (tune_va$y - tysc[1]) / tysc[2]),
    lstm = tune_lstm_manual(tin$Xq, (tune_tr$y - tysc[1]) / tysc[2], tva$Xq, (tune_va$y - tysc[1]) / tysc[2])
  )
  ck <- list(GRCODE = sel$GRCODE, hp = hp, seeds = list(), conf = list())
  saveRDS(ck, ckpt_file)
} else cat("\nResuming from checkpoint:", ckpt_file, "\n")
hp <- ck$hp
cat("Best MDN:\n");  print(unlist(hp$mdn))
cat("Best LSTM:\n"); print(unlist(hp$lstm))

for (seed in SEEDS) {
  key <- as.character(seed)
  if (!is.null(ck$seeds[[key]])) { cat("SEED", seed, ": read from checkpoint\n"); next }
  cat("\n=====================  SEED", seed, " =====================\n")
  t0 <- Sys.time()
  # one-step validation (original FAHW): diagonals 9 and 10
  vP <- NULL; meta <- NULL; fm_origin <- NULL
  for (t in c(n_dev - 1, n_dev)) {
    tr <- pairs[pairs$tdiag <= t - 1, ]
    va <- pairs[pairs$tdiag == t, ]
    fm <- fit_models(tr, hp, seed)
    if (t == n_dev - 1) fm_origin <- fm                     # fitted on diagonals <= 8
    yhat <- predict_models(fm, cases_from_pairs(va))
    vP   <- rbind(vP, LRa[cbind(va$g, va$i, va$d)] * exp(yhat))
    meta <- rbind(meta, data.frame(g = va$g, i = va$i, lag = va$d + 1, y = LRa[cbind(va$g, va$i, va$d + 1)]))
    cat("  one-step validation diagonal", t, ": trained on", nrow(tr), "steps\n")
  }
  colnames(vP) <- c("GLM", "MDN", "LSTM")
  # multi-step validation (FAHW+): project from diagonal 8 to diagonals 9 and 10
  pv <- project_from(fm_origin, ORIGIN_VAL)
  vM <- sapply(1:3, function(k) pv[cbind(valM_cells, k)]); colnames(vM) <- c("GLM", "MDN", "LSTM")
  # final fit on the full upper triangle and recursive test projection
  fm_final <- fit_models(pairs, hp, seed)
  pt_ <- project_from(fm_final, n_dev)
  tP <- sapply(1:3, function(k) pt_[cbind(test_cells, k)]); colnames(tP) <- c("GLM", "MDN", "LSTM")
  ck$seeds[[key]] <- list(vO = vP, meta = meta, vM = vM, tP = tP)
  saveRDS(ck, ckpt_file)
  cat("  seed done in", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), "min (saved)\n")
}

# Calibration fits for the conformal reserve intervals: models fitted on
# diagonals <= o, projected recursively to diagonal 10 (all inside the upper triangle)
conf_cells <- lapply(CONF_ORIGINS, function(o) cells_where(outer(1:n_dev, 1:n_dev, function(i, d)
  i <= o & i + d - 1 > o & i + d - 1 <= n_dev)))
names(conf_cells) <- CONF_ORIGINS
for (seed in CONF_SEEDS) for (o in CONF_ORIGINS) {
  key <- paste0("s", seed, "_o", o)
  if (!is.null(ck$conf[[key]])) next
  cat("Conformal calibration fit: seed", seed, "origin diagonal", o, "\n")
  fm <- fit_models(pairs[pairs$tdiag <= o, ], hp, seed)
  pv <- project_from(fm, o)
  cP <- sapply(1:3, function(k) pv[cbind(conf_cells[[as.character(o)]], k)]); colnames(cP) <- c("GLM", "MDN", "LSTM")
  ck$conf[[key]] <- cP
  saveRDS(ck, ckpt_file)
}

valO_list <- lapply(as.character(SEEDS), function(k) ck$seeds[[k]]$vO)
valM_list <- lapply(as.character(SEEDS), function(k) ck$seeds[[k]]$vM)
test_list <- lapply(as.character(SEEDS), function(k) ck$seeds[[k]]$tP)
valO_meta <- ck$seeds[[as.character(SEEDS[1])]]$meta
stopifnot(all(valO_meta$g == valO_cells[, "g"]), all(valO_meta$i == valO_cells[, "i"]),
          all(valO_meta$lag == valO_cells[, "lag"]))
avg_mat <- function(lst) Reduce(`+`, lst) / length(lst)
conf_base <- lapply(CONF_ORIGINS, function(o) avg_mat(lapply(CONF_SEEDS, function(s) ck$conf[[paste0("s", s, "_o", o)]])))
names(conf_base) <- CONF_ORIGINS

###############################################################################
# 11. ALL METHODS FROM A SET OF BASE-MODEL PREDICTIONS
###############################################################################
build_all_methods <- function(vO, vM, tP) {
  vM4 <- cbind(vM, Chain_Ladder = cl_valM)
  tP4 <- cbind(tP, Chain_Ladder = cl_test[test_cells])
  f_orig  <- fahw_fit(vO, valO_meta$y, valO_meta$g, valO_meta$i, valO_meta$lag)
  o_orig  <- fahw_apply(f_orig, tP, test_cells[, "g"], test_cells[, "i"], test_cells[, "lag"])
  p_plus  <- run_plus(vM4, y_valM, valM_cells, tP4, test_cells)
  p_plus3 <- run_plus(vM,  y_valM, valM_cells, tP,  test_cells)
  be3 <- bias_error_fit(vO, valO_meta$y)
  be4 <- bias_error_fit(vM4, y_valM)
  st4 <- stack_fit(vM4, y_valM)
  preds <- list(
    FAHW_plus      = p_plus$pred,
    FAHW_plus_noCL = p_plus3$pred,
    FAHW           = o_orig$pred,
    Stacking_4     = as.numeric(tP4 %*% st4),
    Averaging_4    = rowMeans(tP4),
    BiasError_4    = as.numeric(tP4 %*% be4),
    Averaging_3    = rowMeans(tP),
    BiasError_3    = as.numeric(tP %*% be3),
    GLM            = tP[, "GLM"],
    MDN            = tP[, "MDN"],
    LSTM           = tP[, "LSTM"],
    Chain_Ladder   = tP4[, "Chain_Ladder"],
    Mack           = mack_test[test_cells],
    ODP_Bootstrap  = odp_test[test_cells])
  if (RUN_CSR) preds$CSR <- csr_test[test_cells]
  list(preds = preds, W_plus = p_plus$W, fit_plus = p_plus$fit, f_orig = f_orig,
       be3 = be3, be4 = be4, st4 = st4)
}
methods <- c("FAHW_plus", "FAHW_plus_noCL", "FAHW", "Stacking_4", "Averaging_4", "BiasError_4",
             "Averaging_3", "BiasError_3", "GLM", "MDN", "LSTM", "Chain_Ladder",
             "Mack", "ODP_Bootstrap", if (RUN_CSR) "CSR")
company_mse <- function(pred) as.numeric(tapply((y_test - pred)^2, test_cells[, "g"], mean))

# Ablation variants of FAHW+ (each removes or changes one component)
ablation_specs <- list(
  "FAHW+ (full)"                                 = list(o = PLUS_DEFAULT),
  "Without the chain-ladder component"           = list(o = PLUS_DEFAULT, noCL = TRUE),
  "Unbounded bias reward 1/(b + eps)"            = list(o = plus_opts(bias = "inverse")),
  "No temperature (tau = 1)"                     = list(o = plus_opts(tau_grid = 1)),
  "No lag segments"                              = list(o = plus_opts(segments = FALSE)),
  "No local kNN weights"                         = list(o = plus_opts(local = FALSE)),
  "No entropy shrinkage"                         = list(o = plus_opts(rho_bounds = c(1, 1))),
  "Thesis shrinkage bounds [0.70, 0.95]"         = list(o = plus_opts(rho_bounds = c(0.70, 0.95))),
  "Equal criterion coefficients (1/3 each)"      = list(o = plus_opts(coef = "equal")),
  "One-step instead of multi-step validation"    = list(o = PLUS_DEFAULT, onestep = TRUE),
  "FAHW + chain-ladder only (no other changes)"  = list(o = plus_opts(bias = "inverse", tau_grid = 1, segments = FALSE,
                                                                      rho_bounds = c(0.70, 0.95)), onestep = TRUE),
  "Size-weighted validation scores (diagnostic)" = list(o = PLUS_DEFAULT, sizew = TRUE))

run_spec <- function(sp, vO, vM, tP) {
  if (isTRUE(sp$onestep)) {
    Pv <- cbind(vO, Chain_Ladder = cl_valO); yv <- valO_meta$y; cv <- valO_cells
  } else {
    Pv <- cbind(vM, Chain_Ladder = cl_valM); yv <- y_valM; cv <- valM_cells
  }
  Pt <- cbind(tP, Chain_Ladder = cl_test[test_cells])
  if (isTRUE(sp$noCL)) { Pv <- Pv[, 1:3]; Pt <- Pt[, 1:3] }
  w <- if (isTRUE(sp$sizew)) size_w_company[cv[, "g"]] else NULL
  run_plus(Pv, yv, cv, Pt, test_cells, sp$o, w)
}

# Robustness: every method and every ablation on each single seed
seed_rows <- list(); abl_seed_rows <- list()
for (s in seq_along(SEEDS)) {
  am <- build_all_methods(valO_list[[s]], valM_list[[s]], test_list[[s]])
  for (mth in methods) seed_rows[[length(seed_rows) + 1]] <- data.frame(
    Seed = SEEDS[s], Method = mth, MSE = mean((y_test - am$preds[[mth]])^2))
  for (nm in names(ablation_specs)) abl_seed_rows[[length(abl_seed_rows) + 1]] <- data.frame(
    Seed = SEEDS[s], Variant = nm,
    MSE = mean((y_test - run_spec(ablation_specs[[nm]], valO_list[[s]], valM_list[[s]], test_list[[s]])$pred)^2))
  cat("Seed", SEEDS[s], "evaluated\n")
}
seed_long <- do.call(rbind, seed_rows)
seed_tab  <- reshape2::dcast(seed_long, Seed ~ Method, value.var = "MSE")[, c("Seed", methods)]
seed_summary <- do.call(rbind, lapply(methods, function(mth) {
  v <- seed_tab[[mth]]
  data.frame(Method = mth, Mean_MSE = mean(v), SD_MSE = sd(v), Min_MSE = min(v), Max_MSE = max(v),
             Seeds_Better_than_CL = sum(signif(v, 10) < signif(seed_tab$Chain_Ladder, 10)), Seeds = length(v))
}))
abl_seed <- do.call(rbind, abl_seed_rows)

# FAHW+ as a function of the number of seeds averaged (seeds taken in order)
nseed_rows <- list()
for (k in seq_along(SEEDS)) {
  vO_k <- avg_mat(valO_list[1:k]); vM_k <- avg_mat(valM_list[1:k]); tP_k <- avg_mat(test_list[1:k])
  am_k <- build_all_methods(vO_k, vM_k, tP_k)
  nseed_rows[[k]] <- data.frame(Seeds_Averaged = k,
                                FAHW_plus = mse(y_test, am_k$preds$FAHW_plus),
                                FAHW = mse(y_test, am_k$preds$FAHW),
                                Stacking_4 = mse(y_test, am_k$preds$Stacking_4),
                                BiasError_4 = mse(y_test, am_k$preds$BiasError_4),
                                LSTM = mse(y_test, am_k$preds$LSTM),
                                Chain_Ladder = mse(y_test, am_k$preds$Chain_Ladder))
}
nseed_tab <- do.call(rbind, nseed_rows)

# Main evaluation: seed-averaged base models
vO_avg <- avg_mat(valO_list); vM_avg <- avg_mat(valM_list); tP_avg <- avg_mat(test_list)
AM <- build_all_methods(vO_avg, vM_avg, tP_avg)
preds <- AM$preds

###############################################################################
# 12. RESULTS TABLES
###############################################################################
ult_idx <- test_cells[, "lag"] == n_dev
metric_rows <- list(); comp_rows <- list(); res_rows <- list(); res_company_rows <- list()
largest_g <- which.max(sel$premium_total)
for (mth in methods) {
  e <- y_test - preds[[mth]]
  pred_res_g <- reserve_from_cells(preds[[mth]])
  err_usd <- pred_res_g - actual_res_company
  err_pct <- 100 * err_usd / actual_res_company
  cm <- company_mse(preds[[mth]])
  metric_rows[[mth]] <- data.frame(Method = mth, MSE = mean(e^2), RMSE = sqrt(mean(e^2)),
                                   MAE = mean(abs(e)), Bias = mean(e), MSE_Ultimate = mean(e[ult_idx]^2),
                                   Premium_Weighted_MSE = sum(size_w_company * cm))
  comp_rows[[mth]] <- data.frame(Method = mth, g = 1:G, GRCODE = sel$GRCODE, MSE = cm,
                                 Predicted_Reserve = pred_res_g, Actual_Reserve = actual_res_company,
                                 Reserve_Error_USD = err_usd, Reserve_Error_Pct = err_pct)
  res_rows[[mth]] <- data.frame(
    Method = mth, Predicted_Reserve_Total = sum(pred_res_g),
    Actual_Reserve_Total = sum(actual_res_company),
    Total_Reserve_Error_Pct = 100 * sum(err_usd) / sum(actual_res_company),
    Median_Abs_Company_Error_Pct = median(abs(err_pct)),
    Sum_Abs_Company_Error_Pct = 100 * sum(abs(err_usd)) / sum(actual_res_company),
    Largest_Company = sel$GRNAME[largest_g],
    Largest_Company_Share_of_Actual_Reserve_Pct = 100 * actual_res_company[largest_g] / sum(actual_res_company),
    Largest_Company_Error_Pct_of_Total_Reserve = 100 * err_usd[largest_g] / sum(actual_res_company),
    Total_Error_Excl_Largest_Pct = 100 * sum(err_usd[-largest_g]) / sum(actual_res_company[-largest_g]),
    Share_of_Abs_Error_Top5_Companies_Pct = 100 * sum(sort(abs(err_usd), decreasing = TRUE)[1:min(5, G)]) / sum(abs(err_usd)))
}
summary_tab <- do.call(rbind, metric_rows)
comp_all    <- do.call(rbind, comp_rows)
res_summary <- do.call(rbind, res_rows)

comp_wide <- reshape2::dcast(comp_all, g + GRCODE ~ Method, value.var = "MSE")
comp_wide <- merge(comp_wide, sel[, c("GRCODE", "GRNAME", "premium_total", "volatility_upper", "Vol_Group")], by = "GRCODE")
comp_wide <- comp_wide[order(comp_wide$g), ]
comp_rank <- t(apply(signif(as.matrix(comp_wide[, methods]), 10), 1, rank, ties.method = "min"))   # Mack equals Chain_Ladder up to rounding: tied, both count as first
summary_tab$Median_Company_MSE     <- apply(comp_wide[, methods], 2, median)[summary_tab$Method]
summary_tab$Mean_Company_Rank      <- colMeans(comp_rank)[summary_tab$Method]
summary_tab$Companies_Ranked_First <- colSums(comp_rank == 1)[summary_tab$Method]
summary_tab <- summary_tab[order(summary_tab$MSE), ]
summary_tab$Rank <- seq_len(nrow(summary_tab))
summary_tab$Ratio_to_Best <- summary_tab$MSE / min(summary_tab$MSE)

# Company bootstrap (companies resampled with replacement; pooled MSE = mean of company MSEs)
set.seed(BOOT_SEED)
B_idx <- matrix(sample.int(G, G * N_BOOT, replace = TRUE), N_BOOT)
boot_compare <- function(a, b) {
  bd <- rowMeans(matrix((a - b)[B_idx], N_BOOT))
  br <- rowMeans(matrix(a[B_idx], N_BOOT)) / rowMeans(matrix(b[B_idx], N_BOOT))
  c(Boot_Diff_Lower95 = unname(quantile(bd, 0.025)), Boot_Diff_Upper95 = unname(quantile(bd, 0.975)),
    MSE_Ratio = mean(a) / mean(b),
    Boot_Ratio_Lower95 = unname(quantile(br, 0.025)), Boot_Ratio_Upper95 = unname(quantile(br, 0.975)),
    Boot_Share_Not_Better = mean(bd >= 0))
}

sig_for <- function(target) {
  out <- do.call(rbind, lapply(setdiff(methods, target), function(mth) {
    diff <- comp_wide[[target]] - comp_wide[[mth]]
    wx <- tryCatch(suppressWarnings(wilcox.test(comp_wide[[target]], comp_wide[[mth]], paired = TRUE)$p.value),
                   error = function(err) NA)
    dm <- dm_test(y_test - preds[[target]], y_test - preds[[mth]])
    data.frame(Comparison = paste(target, "vs", mth),
               Companies_Better = sum(diff < 0), Companies_Total = G,
               Median_MSE_Difference = median(diff), Company_Wilcoxon_p = wx,
               t(boot_compare(comp_wide[[target]], comp_wide[[mth]])),
               Pooled_DM_stat = unname(dm["stat"]), Pooled_DM_p = unname(dm["p"]))
  }))
  out$Company_Wilcoxon_p_Holm <- p.adjust(out$Company_Wilcoxon_p, method = "holm")
  out
}
sig_plus <- sig_for("FAHW_plus")
sig_orig <- sig_for("FAHW")

group_rows <- list()
for (grp in sort(unique(comp_wide$Vol_Group))) {
  cw <- comp_wide[comp_wide$Vol_Group == grp, ]
  for (mth in c("FAHW_plus", "FAHW", "Stacking_4", "Averaging_4", "Averaging_3")) {
    wx <- tryCatch(suppressWarnings(wilcox.test(cw[[mth]], cw$Chain_Ladder, paired = TRUE)$p.value), error = function(e) NA)
    group_rows[[length(group_rows) + 1]] <- data.frame(
      Vol_Group = grp, Companies = nrow(cw), Method = mth,
      Median_MSE = median(cw[[mth]]), Median_MSE_Chain_Ladder = median(cw$Chain_Ladder),
      Companies_Better_than_CL = sum(cw[[mth]] < cw$Chain_Ladder), Wilcoxon_p_vs_CL = wx)
  }
}
group_tab <- do.call(rbind, group_rows)

w_plus <- data.frame(Lag = test_cells[, "lag"], AM$W_plus)
weights_plus_by_lag <- aggregate(. ~ Lag, data = w_plus, FUN = mean)
rseg <- data.frame(Segment = rownames(AM$fit_plus$R_seg), AM$fit_plus$R_seg)
fahw_plus_info <- data.frame(tau = AM$fit_plus$tau, alpha = AM$fit_plus$alpha,
                             beta = AM$fit_plus$beta, gamma = AM$fit_plus$gamma)
tau_curve <- data.frame(tau = TAU_GRID, validation_MSE = AM$fit_plus$tau_mse)
stack_weights <- data.frame(t(AM$st4))

# ---- Ablation table (seed-averaged predictions + per-seed spread) ----------
full_cm <- comp_wide$FAHW_plus
abl_rows <- list()
for (nm in names(ablation_specs)) {
  rp <- run_spec(ablation_specs[[nm]], vO_avg, vM_avg, tP_avg)
  cm <- company_mse(rp$pred)
  wx <- if (nm == "FAHW+ (full)" || isTRUE(all.equal(cm, full_cm))) NA else
    tryCatch(suppressWarnings(wilcox.test(cm, full_cm, paired = TRUE)$p.value), error = function(e) NA)
  ps <- abl_seed$MSE[abl_seed$Variant == nm]; pf <- abl_seed$MSE[abl_seed$Variant == "FAHW+ (full)"]
  abl_rows[[nm]] <- data.frame(
    Variant = nm, MSE = mean(cm), Change_vs_Full_Pct = 100 * (mean(cm) / mean(full_cm) - 1),
    Companies_Full_Better = sum(full_cm < cm), Wilcoxon_p_vs_Full = wx,
    Total_Reserve_Error_Pct = 100 * sum(reserve_from_cells(rp$pred) - actual_res_company) / sum(actual_res_company),
    Seed_Mean_MSE = mean(ps), Seed_SD_MSE = sd(ps), Seeds_Worse_than_Full = sum(ps > pf),
    tau_selected = rp$fit$tau)
}
abl_tab <- do.call(rbind, abl_rows)
abl_tab$Wilcoxon_p_Holm <- NA
idx <- !is.na(abl_tab$Wilcoxon_p_vs_Full)
abl_tab$Wilcoxon_p_Holm[idx] <- p.adjust(abl_tab$Wilcoxon_p_vs_Full[idx], method = "holm")

# ---- Sensitivity of the fixed constants (one at a time) --------------------
sens_specs <- list(
  list("lambda bounds", "[0.30, 0.70] (default)", PLUS_DEFAULT),
  list("lambda bounds", "[0, 1]",       plus_opts(lambda_bounds = c(0, 1))),
  list("lambda bounds", "[0.20, 0.80]", plus_opts(lambda_bounds = c(0.2, 0.8))),
  list("lambda bounds", "[0.40, 0.60]", plus_opts(lambda_bounds = c(0.4, 0.6))),
  list("lambda bounds", "[0.50, 0.50]", plus_opts(lambda_bounds = c(0.5, 0.5))),
  list("rho bounds", "[0.50, 1.00] (default)", PLUS_DEFAULT),
  list("rho bounds", "[0.30, 1.00]", plus_opts(rho_bounds = c(0.3, 1))),
  list("rho bounds", "[0.60, 1.00]", plus_opts(rho_bounds = c(0.6, 1))),
  list("rho bounds", "[0.70, 1.00]", plus_opts(rho_bounds = c(0.7, 1))),
  list("rho bounds", "[0.50, 0.90]", plus_opts(rho_bounds = c(0.5, 0.9))),
  list("lag segments", "early <= 4, mid <= 7 (default)", PLUS_DEFAULT),
  list("lag segments", "early <= 3, mid <= 6", plus_opts(seg_cuts = c(early = 3, mid = 6))),
  list("lag segments", "early <= 5, mid <= 8", plus_opts(seg_cuts = c(early = 5, mid = 8))),
  list("lag segments", "early <= 3, mid <= 7", plus_opts(seg_cuts = c(early = 3, mid = 7))),
  list("lag segments", "early <= 4, mid <= 6", plus_opts(seg_cuts = c(early = 4, mid = 6))),
  list("kNN neighbours", "3 (default)", PLUS_DEFAULT),
  list("kNN neighbours", "1",  plus_opts(knn_k = 1)),
  list("kNN neighbours", "5",  plus_opts(knn_k = 5)),
  list("kNN neighbours", "10", plus_opts(knn_k = 10)),
  list("tau grid", "{1, 0.5, 0.25, 0.1, 0.05} (default)", PLUS_DEFAULT),
  list("tau grid", "{2, 1, 0.5, 0.25, 0.1, 0.05, 0.02}", plus_opts(tau_grid = c(2, 1, 0.5, 0.25, 0.1, 0.05, 0.02))))
sens_tab <- do.call(rbind, lapply(sens_specs, function(sp) {
  rp <- run_spec(list(o = sp[[3]]), vO_avg, vM_avg, tP_avg)
  cm <- company_mse(rp$pred)
  data.frame(Parameter = sp[[1]], Setting = sp[[2]], Test_MSE = mean(cm),
             Change_vs_Default_Pct = 100 * (mean(cm) / mean(full_cm) - 1),
             Companies_Better_than_CL = sum(cm < comp_wide$Chain_Ladder),
             Wilcoxon_p_vs_CL = tryCatch(suppressWarnings(wilcox.test(cm, comp_wide$Chain_Ladder, paired = TRUE)$p.value),
                                         error = function(e) NA),
             tau_selected = rp$fit$tau)
}))

# ---- Reserve intervals: split-conformal for FAHW+ and the chain-ladder -----
# Calibration: models fitted on diagonals <= o (o in CONF_ORIGINS) project to
# diagonal 10 inside the upper triangle; score = log(actual / predicted paid
# development from diagonal o to diagonal 10), one score per company and origin.
# FAHW+ uses the weights fitted for the main test (validation diagonals 9-10),
# which overlap the calibration targets: the FAHW+ intervals are exploratory.
# A second, normalised version divides each score by the Mack coefficient of
# variation of the reserve at that valuation (Mack fitted on the o x o
# triangle known at diagonal o); test intervals then scale with the
# company's own Mack CV at year-end 2007.
mack_cv_at <- function(g, o) tryCatch({
  tri <- Ca[g, 1:o, 1:o]; tri[!outer(1:o, 1:o, function(i, d) i + d - 1 <= o)] <- NA
  mk <- suppressWarnings(ChainLadder::MackChainLadder(ChainLadder::as.triangle(tri), est.sigma = "Mack"))
  r <- sum(as.matrix(mk$FullTriangle)[, o]) - sum(sapply(1:o, function(i) tri[i, o - i + 1]))
  as.numeric(mk$Total.Mack.S.E) / r
}, error = function(e) NA)
conf_rows <- list()
for (o in CONF_ORIGINS) {
  cv_o <- sapply(1:G, function(g) mack_cv_at(g, o))
  cc <- conf_cells[[as.character(o)]]
  P4 <- cbind(conf_base[[as.character(o)]], Chain_Ladder = cl_project(o)[cc])
  fp <- fahw_apply_plus(AM$fit_plus, P4, cc[, "g"], cc[, "i"], cc[, "lag"])$pred
  last <- cc[, "i"] + cc[, "lag"] - 1 == n_dev
  for (mth in c("FAHW_plus", "Chain_Ladder")) {
    pl <- if (mth == "FAHW_plus") fp else P4[, "Chain_Ladder"]
    for (g in 1:G) {
      rows <- which(last & cc[, "g"] == g)
      ii <- cc[rows, "i"]
      known <- Ca[cbind(g, ii, o - ii + 1)]
      pred_inc <- sum(pl[rows] * prem[cbind(g, ii)] - known)
      act_inc  <- sum(Ca[cbind(g, ii, n_dev - ii + 1)] - known)
      conf_rows[[length(conf_rows) + 1]] <- data.frame(
        Origin = o, Method = mth, GRCODE = sel$GRCODE[g],
        Predicted_Development = pred_inc, Actual_Development = act_inc,
        Score = if (pred_inc > 0 && act_inc > 0) log(act_inc / pred_inc) else NA,
        Mack_CV_at_Origin = cv_o[g])
    }
  }
}
conf_scores <- do.call(rbind, conf_rows)
conf_scores$Score_Normalised <- conf_scores$Score / conf_scores$Mack_CV_at_Origin
conf_q <- function(s, alpha) {
  s <- sort(s[is.finite(s)]); n <- length(s)
  lo_k <- floor((n + 1) * alpha / 2); hi_k <- ceiling((n + 1) * (1 - alpha / 2))
  c(lo = if (lo_k >= 1) s[lo_k] else -Inf, hi = if (hi_k <= n) s[hi_k] else Inf, n = n)
}
q_fp <- conf_q(conf_scores$Score[conf_scores$Method == "FAHW_plus"], CONF_ALPHA)
q_cl <- conf_q(conf_scores$Score[conf_scores$Method == "Chain_Ladder"], CONF_ALPHA)
qn_fp <- conf_q(conf_scores$Score_Normalised[conf_scores$Method == "FAHW_plus"], CONF_ALPHA)
qn_cl <- conf_q(conf_scores$Score_Normalised[conf_scores$Method == "Chain_Ladder"], CONF_ALPHA)
cv_test <- unc_company$Mack_CV
res_fp <- reserve_from_cells(preds$FAHW_plus)
res_cl <- reserve_from_cells(preds$Chain_Ladder)

interval_score <- function(l, u, x, alpha) (u - l) + (2 / alpha) * (l - x) * (x < l) + (2 / alpha) * (x - u) * (x > u)
int_list <- list(
  Mack = cbind(unc_company$Mack_Lower95, unc_company$Mack_Upper95),
  ODP_Bootstrap = cbind(unc_company$ODP_Lower95, unc_company$ODP_Upper95),
  Conformal_Chain_Ladder = cbind(res_cl * exp(q_cl["lo"]), res_cl * exp(q_cl["hi"])),
  Conformal_FAHW_plus = cbind(res_fp * exp(q_fp["lo"]), res_fp * exp(q_fp["hi"])),
  Conformal_Chain_Ladder_MackScaled = cbind(res_cl * exp(qn_cl["lo"] * cv_test), res_cl * exp(qn_cl["hi"] * cv_test)),
  Conformal_FAHW_plus_MackScaled = cbind(res_fp * exp(qn_fp["lo"] * cv_test), res_fp * exp(qn_fp["hi"] * cv_test)))
if (RUN_CSR) int_list$CSR <- cbind(unc_company$CSR_Lower95, unc_company$CSR_Upper95)
act <- actual_res_company
int_company <- data.frame(GRCODE = sel$GRCODE, GRNAME = sel$GRNAME, Vol_Group = sel$Vol_Group, Actual_Reserve = act)
for (nm in names(int_list)) {
  l <- int_list[[nm]][, 1]; u <- int_list[[nm]][, 2]
  int_company[[paste0(nm, "_Lower95")]] <- l
  int_company[[paste0(nm, "_Upper95")]] <- u
  int_company[[paste0(nm, "_Inside")]]  <- act >= l & act <= u
  int_company[[paste0(nm, "_IS_pct_premium")]] <- 100 * interval_score(l, u, act, CONF_ALPHA) / prem_total_company
}
common <- Reduce(`&`, lapply(int_list, function(m) is.finite(m[, 1]) & is.finite(m[, 2])))
int_summary <- do.call(rbind, lapply(names(int_list), function(nm) {
  l <- int_list[[nm]][, 1]; u <- int_list[[nm]][, 2]; ok <- is.finite(l) & is.finite(u)
  is_pct <- int_company[[paste0(nm, "_IS_pct_premium")]]
  data.frame(Method = nm, Companies = sum(ok),
             Coverage_pct = 100 * mean(act[ok] >= l[ok] & act[ok] <= u[ok]),
             Actual_Below = sum(act[ok] < l[ok]), Actual_Above = sum(act[ok] > u[ok]),
             Median_Width_pct_Actual = median(100 * (u[ok] - l[ok]) / act[ok]),
             Mean_Interval_Score_pct_Premium = mean(is_pct[ok]),
             Common_Set_Companies = sum(common),
             Common_Set_Coverage_pct = 100 * mean(act[common] >= l[common] & act[common] <= u[common]),
             Common_Set_Mean_IS_pct_Premium = mean(is_pct[common]),
             Wilcoxon_p_IS_vs_Conformal_FAHW_plus = if (nm == "Conformal_FAHW_plus") NA else
               tryCatch(suppressWarnings(wilcox.test(is_pct[common],
                 int_company$Conformal_FAHW_plus_IS_pct_premium[common], paired = TRUE)$p.value), error = function(e) NA))
}))
conf_info <- data.frame(Method = c("Conformal_FAHW_plus", "Conformal_Chain_Ladder",
                                   "Conformal_FAHW_plus_MackScaled", "Conformal_Chain_Ladder_MackScaled"),
                        Calibration_Scores = c(q_fp["n"], q_cl["n"], qn_fp["n"], qn_cl["n"]),
                        Quantile_Lower = c(q_fp["lo"], q_cl["lo"], qn_fp["lo"], qn_cl["lo"]),
                        Quantile_Upper = c(q_fp["hi"], q_cl["hi"], qn_fp["hi"], qn_cl["hi"]))

###############################################################################
# 12B. PRINT AND SAVE
###############################################################################
cat("\n================ SUMMARY —", LOB_LABEL, "|", SELECTION, "|", G, "companies ================\n")
cat("Seed-averaged base models over", length(SEEDS), "seeds | local mode:", LOCAL_MODE,
    "| test cells:", length(y_test), "\n\n")
cat("Comparison table (lower triangles, loss-ratio scale):\n"); print(format(summary_tab, digits = 4), row.names = FALSE)
cat("\nFAHW+ significance (company-level Wilcoxon with Holm = main test; bootstrap CIs over companies):\n")
print(format(sig_plus, digits = 4), row.names = FALSE)
cat("\nOriginal FAHW significance:\n"); print(format(sig_orig, digits = 4), row.names = FALSE)
cat("\nStable vs volatile companies:\n"); print(format(group_tab, digits = 4), row.names = FALSE)
cat("\nReserves (paid basis):\n"); print(format(res_summary, big.mark = ",", digits = 6), row.names = FALSE)
cat("\nFAHW+ settings chosen on validation:\n"); print(fahw_plus_info)
cat("\nFAHW+ base scores R by development segment:\n"); print(format(rseg, digits = 3), row.names = FALSE)
cat("\nMean FAHW+ weights on the test cells by development lag:\n"); print(format(weights_plus_by_lag, digits = 3), row.names = FALSE)
cat("\nStacking weights (validation):\n"); print(round(stack_weights, 3))
cat("\nAblation of FAHW+:\n"); print(format(abl_tab, digits = 4), row.names = FALSE)
cat("\nSensitivity of FAHW+ to its fixed constants:\n"); print(format(sens_tab, digits = 4), row.names = FALSE)
cat("\nSeed robustness (every method on every single seed):\n"); print(format(seed_summary, digits = 4), row.names = FALSE)
cat("\nTest MSE by number of seeds averaged:\n"); print(format(nseed_tab, digits = 4), row.names = FALSE)
cat("\nReserve intervals (", 100 * (1 - CONF_ALPHA), "%):\n", sep = ""); print(format(int_summary, digits = 4), row.names = FALSE)
print(conf_info, row.names = FALSE)

out <- function(x, nm) fwrite(x, file.path(OUTPUT_DIR, paste0(TAG, "_", nm, ".csv")))
out(summary_tab, "01_comparison_table")
out(sig_plus, "02_significance_FAHW_plus")
out(sig_orig, "03_significance_FAHW_original")
out(res_summary, "04_reserve_comparison")
out(group_tab, "05_stable_vs_volatile")
out(comp_wide, "06_company_level_MSE")
out(weights_plus_by_lag, "07_fahw_plus_weights_by_lag")
out(rseg, "08_fahw_plus_segment_scores")
out(cbind(fahw_plus_info, n_tau = length(TAU_GRID)), "09_fahw_plus_settings")
out(tau_curve, "10_tau_validation_curve")
out(seed_tab, "11_robustness_by_seed")
out(seed_summary, "11b_seed_summary")
out(nseed_tab, "11c_mse_by_number_of_seeds")
out(unc_company, "12_reserve_uncertainty_by_company")
out(int_company, "12b_reserve_intervals_by_company")
out(int_summary, "13_reserve_interval_summary")
out(conf_info, "13b_conformal_quantiles")
out(conf_scores, "13c_conformal_calibration_scores")
out(abl_tab, "14_ablation")
out(abl_seed, "14b_ablation_by_seed")
out(sens_tab, "15_sensitivity")
out(comp_all, "16_company_reserves_all_methods")
out(stack_weights, "17_stacking_weights")

###############################################################################
# 13. FIGURES
###############################################################################
save_gg <- function(p, filename, width = 10, height = 6) {
  ggsave(file.path(OUTPUT_DIR, paste0(TAG, "_", filename)), plot = p, width = width, height = height, dpi = 300, bg = "white")
  print(p)
}
p_mse <- ggplot(summary_tab, aes(x = reorder(Method, MSE), y = MSE, fill = grepl("FAHW", Method))) +
  geom_col() + coord_flip() + scale_fill_manual(values = c("grey60", "steelblue"), guide = "none") +
  labs(title = paste("Pooled test MSE —", LOB_LABEL, "|", G, "insurers"), x = NULL, y = "MSE (loss-ratio scale)") +
  theme_minimal()
save_gg(p_mse, "F1_test_MSE.png")

cm_long <- reshape2::melt(comp_wide[, c("GRCODE", methods)], id.vars = "GRCODE", variable.name = "Method", value.name = "MSE")
p_box <- ggplot(cm_long, aes(x = Method, y = MSE)) + geom_boxplot(outlier.size = 0.8) + scale_y_log10() +
  labs(title = "Per-insurer test MSE (log scale)", x = NULL, y = "MSE per insurer") +
  theme_minimal() + theme(axis.text.x = element_text(angle = 30, hjust = 1))
save_gg(p_box, "F2_company_MSE_boxplot.png", width = 12)

w_long <- reshape2::melt(weights_plus_by_lag, id.vars = "Lag", variable.name = "Model", value.name = "Weight")
p_w <- ggplot(w_long, aes(x = factor(Lag), y = Weight, fill = Model)) + geom_col(position = "stack") +
  labs(title = "Mean FAHW+ weights on the test cells by development lag", x = "Development lag", y = "Weight") +
  theme_minimal()
save_gg(p_w, "F3_fahw_plus_weights_by_lag.png")

p_abl <- ggplot(abl_tab[abl_tab$Variant != "FAHW+ (full)", ],
                aes(x = reorder(Variant, Change_vs_Full_Pct), y = Change_vs_Full_Pct)) +
  geom_col(fill = "steelblue") + coord_flip() + geom_hline(yintercept = 0) +
  labs(title = "Ablation: change in test MSE when one component is removed", x = NULL,
       y = "Change in pooled MSE vs full FAHW+ (%)") + theme_minimal()
save_gg(p_abl, "F4_ablation.png")

ns_long <- reshape2::melt(nseed_tab, id.vars = "Seeds_Averaged", variable.name = "Method", value.name = "MSE")
p_ns <- ggplot(ns_long, aes(x = Seeds_Averaged, y = MSE, colour = Method)) + geom_line() + geom_point() +
  scale_x_continuous(breaks = seq_along(SEEDS)) +
  labs(title = "Test MSE by number of seeds averaged", x = "Seeds averaged", y = "Pooled MSE") + theme_minimal()
save_gg(p_ns, "F5_mse_by_seeds.png")

p_int <- ggplot(int_summary, aes(x = reorder(Method, Coverage_pct), y = Coverage_pct)) +
  geom_col(fill = "grey60") + geom_hline(yintercept = 100 * (1 - CONF_ALPHA), linetype = "dashed") + coord_flip() +
  labs(title = "Coverage of 95% reserve intervals by the actual reserve", x = NULL, y = "Coverage (%)") +
  theme_minimal()
save_gg(p_int, "F6_interval_coverage.png")

cat("\n=== All outputs saved to:", OUTPUT_DIR, "===\n")
cat("=== Script complete. ===\n")
