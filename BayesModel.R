library(discrim)
library(tidymodels)
library(doFuture)
library(future)
library(finetune)

Sys.setenv(
  OMP_NUM_THREADS = "1",
  MKL_NUM_THREADS = "1",
  OPENBLAS_NUM_THREADS = "1",
  NUMEXPR_NUM_THREADS = "1"
)

plan(multisession, workers = max(1, parallel::detectCores() - 1))
registerDoFuture()
options(
  future.scheduling      = 2
)

nb_rec <- recipe(cuisine ~ ., data = train_full) %>%
  step_rm(id) %>%
  step_zv(all_predictors()) %>%
  step_normalize(all_numeric_predictors())  # helps Gaussian NB on numeric cols

nb_spec <- naive_Bayes(
  Laplace    = tune(),   # Laplace smoothing for categorical
  smoothness = tune()    # bandwidth/variance smoothing for nume  ric
) %>%
  set_mode("classification") %>%
  set_engine("naivebayes")  # optionally try usekernel = TRUE (see notes below)

nb_wf <- workflow() %>% 
  add_recipe(nb_rec) %>% 
  add_model(nb_spec)

folds <- vfold_cv(train_full, v = 5, strata = cuisine)

grid <- grid_regular(
  Laplace(), 
  smoothness(), 
  levels = 5)

ctrl <- control_race(verbose = TRUE, parallel_over = "resamples")

nb_tuned <- tune_race_anova(
  nb_wf,
  resamples = folds,
  grid = grid,
  metrics = metric_set(accuracy, mn_log_loss),  # multiclass-friendly
  control = ctrl
)

best <- nb_tuned %>% 
  select_best(metric = "mn_log_loss")  # or "accuracy"

final_wf <- finalize_workflow(nb_wf, best) %>% 
  fit(train_full)

probs <- predict(final_wf, new_data = test_full, type = "prob")
# 
# submission_out <- tibble(
#   id = test_features$id,
#   cuisine = c("Ghost","Ghoul","Goblin")[max.col(probs[, c(".pred_Ghost",".pred_Ghoul",".pred_Goblin")])]
# )
# 
# readr::write_csv(submission_out, "my_submission_ggg_NB.csv")

# prob_cols <- grep("^\\.pred_", names(probs), value = TRUE)
# 
# # 2. Make a matrix of just the probabilities
# prob_mat <- as.matrix(probs[prob_cols])
# 
# # 3. Get class names from the column names (remove ".pred_")
# class_names <- sub("^\\.pred_", "", prob_cols)
# 
# # 4. Build submission using max over all prob columns
# submission_out <- tibble(
#   id = test_full$id,
#   cuisine = class_names[max.col(prob_mat)]
# )
# 
# readr::write_csv(submission_out, "nbcooking.csv")

prob_mat <- probs %>%
  as_tibble() %>%
  select(starts_with(".pred_")) %>%
  as.matrix()

# For each row, take the column (cuisine) with the highest probability
pred_colnames <- colnames(prob_mat)[max.col(prob_mat, ties.method = "first")]

# Strip the ".pred_" prefix to get the cuisine labels
pred_cuisine <- str_remove(pred_colnames, "^\\.pred_")

# Pair predictions with the corresponding test_full ids
test_pred <- tibble(
  id      = test_full$id,
  cuisine = pred_cuisine
)

########################################
# REORDER TO MATCH test_raw ID ORDER   #
########################################

# Use test_raw as the "anchor" for ordering
submission_out <- test_raw %>%
  select(id) %>%                 # keeps ids in original order
  left_join(test_pred, by = "id") %>%
  select(id, cuisine)            # match Kaggle sample format

# (Optional sanity check vs sample_submission ordering)
# all.equal(submission_out$id, sample$id)

#############################
# WRITE KAGGLE SUBMISSION   #
#############################

write_csv(submission_out, "submission_nb.csv")

plan(sequential)