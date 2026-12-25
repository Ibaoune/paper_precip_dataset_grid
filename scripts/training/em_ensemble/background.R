#!/usr/bin/env Rscript
# ==============================================================================
# EM-ENS-V1 — Monthly Full 2D Thin-Plate Spline Background (R fields::Tps)
# ==============================================================================
# Fits a single full 2D thin-plate spline (Cornes et al., 2018; no elevation)
# directly to complete monthly precipitation totals (mm/month) using
# fields::Tps with automatic GCV smoothing selection (cost = 1.1, m = 2,
# scale.type = "unscaled", lon.lat = FALSE, coordinates ordered as
# [Longitude, Latitude] in degrees), then predicts with the exact same fitted
# model at all available station locations and on the native 0.1-degree grid.
# ==============================================================================

suppressPackageStartupMessages({
  library(fields)
  library(jsonlite)
})

options(digits = 17, scipen = 0)

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) {
  stop("Usage: Rscript background.R <work_dir>", call. = FALSE)
}
work_dir <- normalizePath(args[[1L]], mustWork = TRUE)

params_path <- file.path(work_dir, "params.json")
fit_path <- file.path(work_dir, "fit_stations.csv")
eval_path <- file.path(work_dir, "eval_stations.csv")
grid_path <- file.path(work_dir, "grid_coords.csv")

for (p in c(params_path, fit_path, eval_path, grid_path)) {
  if (!file.exists(p)) {
    stop(sprintf("Required input file not found: %s", p), call. = FALSE)
  }
}

params <- jsonlite::fromJSON(params_path, simplifyVector = TRUE)

# Strict methodological invariants for EM-ENS-V1 monthly TPS (no elevation)
if (!isFALSE(params$use_elevation)) {
  stop("EM-ENS-V1 background.R requires use_elevation = FALSE.", call. = FALSE)
}
if (!identical(as.character(params$engine), "fields::Tps")) {
  stop(sprintf("Unsupported TPS engine '%s'; expected 'fields::Tps'.", as.character(params$engine)), call. = FALSE)
}
if (!identical(as.character(params$transform), "none")) {
  stop(sprintf("Unsupported transform '%s'; expected 'none'.", as.character(params$transform)), call. = FALSE)
}
if (!identical(as.character(params$coordinate_order), c("Longitude", "Latitude"))) {
  stop("coordinate_order must be ['Longitude', 'Latitude'].", call. = FALSE)
}
if (!identical(as.character(params$coordinate_units), "degrees")) {
  stop("coordinate_units must be 'degrees'.", call. = FALSE)
}
if (!is.null(params$lambda)) {
  stop("lambda must be null in EM-ENS-V1 so fields::Tps estimates lambda automatically via GCV.", call. = FALSE)
}

fit_df <- read.csv(
  fit_path,
  stringsAsFactors = FALSE,
  check.names = FALSE,
  colClasses = c(Station = "character"),
  na.strings = ""
)
eval_df <- read.csv(
  eval_path,
  stringsAsFactors = FALSE,
  check.names = FALSE,
  colClasses = c(Station = "character"),
  na.strings = ""
)
grid_df <- read.csv(grid_path, stringsAsFactors = FALSE, check.names = FALSE)

required_fit_cols <- c("Station", "Longitude", "Latitude", "monthly_total_mm")
required_eval_cols <- c("Station", "Longitude", "Latitude", "selected_for_tps")
required_grid_cols <- c("grid_index", "Longitude", "Latitude")

if (!all(required_fit_cols %in% names(fit_df))) {
  stop("fit_stations.csv is missing required columns.", call. = FALSE)
}
if (!all(required_eval_cols %in% names(eval_df))) {
  stop("eval_stations.csv is missing required columns.", call. = FALSE)
}
if (!all(required_grid_cols %in% names(grid_df))) {
  stop("grid_coords.csv is missing required columns.", call. = FALSE)
}
if (nrow(fit_df) < 4L) {
  stop(sprintf("At least 4 fitting stations are required for 2D m=2 TPS, got %d.", nrow(fit_df)), call. = FALSE)
}

x_fit <- cbind(
  Longitude = as.numeric(fit_df$Longitude),
  Latitude = as.numeric(fit_df$Latitude)
)
y_fit <- as.numeric(fit_df$monthly_total_mm)

x_eval <- cbind(
  Longitude = as.numeric(eval_df$Longitude),
  Latitude = as.numeric(eval_df$Latitude)
)

x_grid <- cbind(
  Longitude = as.numeric(grid_df$Longitude),
  Latitude = as.numeric(grid_df$Latitude)
)

if (!all(is.finite(x_fit)) || !all(is.finite(y_fit))) {
  stop("Non-finite values found in fitting stations.", call. = FALSE)
}
if (!all(is.finite(x_eval))) {
  stop("Non-finite coordinates found in evaluation stations.", call. = FALSE)
}
if (!all(is.finite(x_grid))) {
  stop("Non-finite coordinates found in grid coordinates.", call. = FALSE)
}

r_warnings <- character(0)
t_total_start <- proc.time()[["elapsed"]]

# ------------------------------------------------------------------------------
# 1. Fit full 2D Thin-Plate Spline via fields::Tps
# ------------------------------------------------------------------------------
t_fit_start <- proc.time()[["elapsed"]]
fit <- withCallingHandlers(
  fields::Tps(
    x = x_fit,
    Y = y_fit,
    m = as.integer(params$m),
    method = as.character(params$method),
    GCV = isTRUE(params$GCV),
    cost = as.numeric(params$cost),
    scale.type = as.character(params$scale_type),
    lon.lat = isTRUE(params$lon_lat)
  ),
  warning = function(w) {
    r_warnings <<- c(r_warnings, paste0("[Tps] ", trimws(conditionMessage(w))))
    invokeRestart("muffleWarning")
  }
)
fit_elapsed_sec <- proc.time()[["elapsed"]] - t_fit_start

# ------------------------------------------------------------------------------
# 2. Predict with the exact same fitted model at all available station sites
# ------------------------------------------------------------------------------
t_sta_start <- proc.time()[["elapsed"]]
pred_eval_raw <- withCallingHandlers(
  as.numeric(predict(fit, x = x_eval)),
  warning = function(w) {
    r_warnings <<- c(r_warnings, paste0("[predict_stations] ", trimws(conditionMessage(w))))
    invokeRestart("muffleWarning")
  }
)
pred_fit_check <- as.numeric(predict(fit, x = x_fit))
max_abs_fit_vs_predict_diff <- max(abs(pred_fit_check - as.numeric(fit$fitted.values)))
predict_stations_elapsed_sec <- proc.time()[["elapsed"]] - t_sta_start

# ------------------------------------------------------------------------------
# 3. Predict with the exact same fitted model on the native grid
# ------------------------------------------------------------------------------
t_grid_start <- proc.time()[["elapsed"]]
pred_grid_raw <- withCallingHandlers(
  as.numeric(predict(fit, x = x_grid)),
  warning = function(w) {
    r_warnings <<- c(r_warnings, paste0("[predict_grid] ", trimws(conditionMessage(w))))
    invokeRestart("muffleWarning")
  }
)
predict_grid_elapsed_sec <- proc.time()[["elapsed"]] - t_grid_start
total_r_elapsed_sec <- proc.time()[["elapsed"]] - t_total_start

if (length(pred_eval_raw) != nrow(eval_df) || !all(is.finite(pred_eval_raw))) {
  stop("Non-finite or mismatched station predictions returned by fields::Tps.", call. = FALSE)
}
if (length(pred_grid_raw) != nrow(grid_df) || !all(is.finite(pred_grid_raw))) {
  stop("Non-finite or mismatched grid predictions returned by fields::Tps.", call. = FALSE)
}

pred_eval_nonneg <- pmax(pred_eval_raw, 0.0)
pred_grid_nonneg <- pmax(pred_grid_raw, 0.0)

# ------------------------------------------------------------------------------
# 4. Extract GCV optimization and boundary diagnostics
# ------------------------------------------------------------------------------
safe_scalar_num <- function(val) {
  if (is.null(val) || length(val) == 0L || is.na(val[[1L]])) {
    return(NULL)
  }
  as.numeric(val[[1L]])
}

safe_scalar_int <- function(val) {
  if (is.null(val) || length(val) == 0L || is.na(val[[1L]])) {
    return(NULL)
  }
  as.integer(val[[1L]])
}

safe_scalar_bool <- function(val) {
  if (is.null(val) || length(val) == 0L || is.na(val[[1L]])) {
    return(FALSE)
  }
  isTRUE(as.logical(val[[1L]]))
}

gcv_score <- NULL
gcv_converge <- NULL
if (!is.null(fit$lambda.est) && "GCV" %in% rownames(fit$lambda.est)) {
  if ("GCV" %in% colnames(fit$lambda.est)) {
    gcv_score <- safe_scalar_num(fit$lambda.est["GCV", "GCV"])
  }
  if ("converge" %in% colnames(fit$lambda.est)) {
    gcv_converge <- safe_scalar_num(fit$lambda.est["GCV", "converge"])
  }
}

wt_warning <- FALSE
wt_refine <- FALSE
wt_index_min <- NULL
wt_left_endpoint <- FALSE
wt_right_endpoint <- FALSE
wt_lambda <- NULL
wt_effdf <- NULL

if (!is.null(fit$warningTable) && "GCV" %in% rownames(fit$warningTable)) {
  wt_row <- fit$warningTable["GCV", , drop = FALSE]
  wt_warning <- safe_scalar_bool(wt_row[, "Warning"])
  wt_refine <- safe_scalar_bool(wt_row[, "Refine"])
  wt_index_min <- safe_scalar_int(wt_row[, "indexMIN"])
  wt_left_endpoint <- safe_scalar_bool(wt_row[, "leftEndpoint"])
  wt_right_endpoint <- safe_scalar_bool(wt_row[, "rightEndpoint"])
  wt_lambda <- safe_scalar_num(wt_row[, "lambda"])
  wt_effdf <- safe_scalar_num(wt_row[, "effdf"])
}

boundary_optimum <- wt_warning || wt_left_endpoint || wt_right_endpoint
boundary_side <- "interior"
if (wt_left_endpoint && !wt_right_endpoint) {
  boundary_side <- "low_eff_df_high_lambda_endpoint"
} else if (wt_right_endpoint && !wt_left_endpoint) {
  boundary_side <- "high_eff_df_low_lambda_endpoint"
} else if (wt_left_endpoint && wt_right_endpoint) {
  boundary_side <- "both_endpoints_flagged"
}

gcv_grid_n <- if (!is.null(fit$gcv.grid)) nrow(fit$gcv.grid) else NULL
gcv_grid_lambda_min <- if (!is.null(fit$gcv.grid) && "lambda" %in% colnames(fit$gcv.grid)) {
  safe_scalar_num(min(fit$gcv.grid[, "lambda"], na.rm = TRUE))
} else {
  NULL
}
gcv_grid_lambda_max <- if (!is.null(fit$gcv.grid) && "lambda" %in% colnames(fit$gcv.grid)) {
  safe_scalar_num(max(fit$gcv.grid[, "lambda"], na.rm = TRUE))
} else {
  NULL
}
gcv_grid_eff_df_min <- if (!is.null(fit$gcv.grid) && "trA" %in% colnames(fit$gcv.grid)) {
  safe_scalar_num(min(fit$gcv.grid[, "trA"], na.rm = TRUE))
} else {
  NULL
}
gcv_grid_eff_df_max <- if (!is.null(fit$gcv.grid) && "trA" %in% colnames(fit$gcv.grid)) {
  safe_scalar_num(max(fit$gcv.grid[, "trA"], na.rm = TRUE))
} else {
  NULL
}

diagnostics <- list(
  r_version = R.version.string,
  fields_version = as.character(packageVersion("fields")),
  engine = "fields::Tps",
  use_elevation = FALSE,
  transform = "none",
  coordinate_order = c("Longitude", "Latitude"),
  coordinate_units = "degrees",
  n_fit_stations = as.integer(nrow(fit_df)),
  n_unique_fit_locations = as.integer(fit$np),
  n_eval_stations = as.integer(nrow(eval_df)),
  n_grid_cells = as.integer(nrow(grid_df)),
  nt_null_space = as.integer(fit$nt),
  m = as.integer(fit$m),
  method = as.character(fit$method),
  GCV = isTRUE(fit$GCV),
  cost = as.numeric(fit$cost),
  scale_type = as.character(fit$scale.type),
  lon_lat = isTRUE(params$lon_lat),
  x_center = as.numeric(fit$x.center),
  x_scale = as.numeric(fit$x.scale),
  knot_model = isTRUE(fit$knot.model),
  lambda = safe_scalar_num(fit$lambda),
  eff_df = safe_scalar_num(fit$eff.df),
  gcv_score = gcv_score,
  tau_hat_gcv = safe_scalar_num(fit$tauHat.GCV),
  rho_hat = safe_scalar_num(fit$rhohat),
  sigma_hat = safe_scalar_num(fit$sigmahat),
  gcv_converge = gcv_converge,
  gcv_grid = list(
    n_steps = gcv_grid_n,
    lambda_min = gcv_grid_lambda_min,
    lambda_max = gcv_grid_lambda_max,
    eff_df_min = gcv_grid_eff_df_min,
    eff_df_max = gcv_grid_eff_df_max
  ),
  warning_table_gcv = list(
    warning = wt_warning,
    refine = wt_refine,
    index_min = wt_index_min,
    left_endpoint = wt_left_endpoint,
    right_endpoint = wt_right_endpoint,
    lambda = wt_lambda,
    eff_df = wt_effdf,
    boundary_optimum = boundary_optimum,
    boundary_side = boundary_side
  ),
  r_warnings = as.list(r_warnings),
  max_abs_fit_vs_predict_diff = as.numeric(max_abs_fit_vs_predict_diff),
  timing_sec = list(
    fit_tps = as.numeric(fit_elapsed_sec),
    predict_stations = as.numeric(predict_stations_elapsed_sec),
    predict_grid = as.numeric(predict_grid_elapsed_sec),
    total_r = as.numeric(total_r_elapsed_sec)
  )
)

jsonlite::write_json(
  diagnostics,
  path = file.path(work_dir, "model_diagnostics.json"),
  auto_unbox = TRUE,
  pretty = TRUE,
  digits = NA,
  na = "null",
  null = "null"
)

# ------------------------------------------------------------------------------
# 5. Write full IEEE-754 float64 precision CSV outputs for Python verification
# ------------------------------------------------------------------------------
fmt_double <- function(v) sprintf("%.17g", as.numeric(v))

station_out <- data.frame(
  Station = as.character(eval_df$Station),
  Longitude = fmt_double(eval_df$Longitude),
  Latitude = fmt_double(eval_df$Latitude),
  pred_raw_mm = fmt_double(pred_eval_raw),
  pred_nonneg_mm = fmt_double(pred_eval_nonneg),
  stringsAsFactors = FALSE,
  check.names = FALSE
)
write.csv(
  station_out,
  file = file.path(work_dir, "station_predictions.csv"),
  row.names = FALSE
)

grid_out <- data.frame(
  grid_index = as.integer(grid_df$grid_index),
  Longitude = fmt_double(grid_df$Longitude),
  Latitude = fmt_double(grid_df$Latitude),
  pred_raw_mm = fmt_double(pred_grid_raw),
  pred_nonneg_mm = fmt_double(pred_grid_nonneg),
  stringsAsFactors = FALSE,
  check.names = FALSE
)
write.table(
  grid_out,
  file = file.path(work_dir, "grid_predictions.csv"),
  sep = ",",
  row.names = FALSE,
  col.names = TRUE,
  quote = FALSE
)
