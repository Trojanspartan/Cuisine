Sys.setenv(R_FUTURE_GLOBALS_MAXSIZE = "Inf")
options(future.globals.maxSize = +Inf)

library(rpart)
library(tidymodels)
library(dplyr)
library(tidyr)
library(embed)
library(bonsai)
library(lightgbm)
library(themis)
library(doFuture)
library(future)
library(finetune)
library(vroom)
library(readr)
library(progressr)
library(lightgbm)

set.seed(123)

Sys.setenv(
  OMP_NUM_THREADS = "1",
  MKL_NUM_THREADS = "1",
  OPENBLAS_NUM_THREADS = "1",
  NUMEXPR_NUM_THREADS = "1"
)

Sys.setenv(R_FUTURE_GLOBALS_MAXSIZE = "Inf")

plan(multisession, workers = 4)
registerDoFuture()
options(
  future.scheduling      = 2
)

#------------------------
# Model spec
#------------------------
boost_model <- boost_tree(
  tree_depth = tune(),
  trees      = tune(),
  learn_rate = tune()
) %>%
  set_engine("lightgbm") %>%
  set_mode("classification")

nb_rec <- recipe(cuisine ~ ., data = train_full) %>%
  step_rm(id) %>%
  step_zv(all_predictors())

boost_wf <- workflow() %>%
  add_recipe(nb_rec) %>%
  add_model(boost_model)

mygrid <- grid_regular(
  trees(),
  tree_depth(),
  learn_rate(),
  levels = 5 
)

folds <- vfold_cv(train_full, v = 5, strata = cuisine)

#handlers(global = TRUE)
#handlers("txtprogressbar")

#with_progress({
CV_results <- tune_race_anova(
  boost_wf,
  resamples = folds,
  grid      = mygrid,
  metrics   = metric_set(mn_log_loss),
  control   = control_race(parallel_over = "resamples", verbose = TRUE)
)
#})

bestTune <- CV_results %>%
  select_best()

final_wf <- boost_wf %>%
  finalize_workflow(bestTune) %>%
  fit(data = train_full)

probs <- predict(final_wf, new_data = test_full, type = "prob")

# =========================
# Predictions + submission
# =========================
#probs <- predict(final_wf, new_data = test_full, type = "prob")

# 1. Find probability columns
prob_cols <- grep("^\\.pred_", names(probs), value = TRUE)

# 2. Matrix of probabilities
prob_mat <- as.matrix(probs[prob_cols])

# 3. Class names from column names
class_names <- sub("^\\.pred_", "", prob_cols)

# 4. Submission: class with max prob
submission_out <- tibble(
  id      = test_full$id,
  cuisine = class_names[max.col(prob_mat)]
)

readr::write_csv(submission_out, "lightgbm_cooking.csv")

# Reset future plan
plan(sequential)
