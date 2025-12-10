library(jsonlite)
library(dplyr)
library(tidyverse)
library(tidytext)
library(stringr)
library(textrecipes)
library(recipes)

## Read once and keep a "raw" version with one row per recipe
train_raw <- read_file("./train_std.json") %>% fromJSON()
test_raw  <- read_file("./test_std.json")  %>% fromJSON()

sample = read_csv("./sample_submission.csv")

#############################
# TF-IDF RECIPE             #
#############################

rec <- recipe(cuisine ~ ingredients + id, data = train_raw) %>%
  # keep id but don't transform it
  update_role(id, new_role = "id variable") %>%
  step_mutate(ingredients = tokenlist(ingredients)) %>%
  step_tokenfilter(ingredients, max_tokens = 500) %>%
  step_tfidf(ingredients)

rec_prep <- prep(rec)

# One row per recipe: id + cuisine + tf-idf columns
train_tfidf <- bake(rec_prep, new_data = train_raw)
test_tfidf  <- bake(rec_prep, new_data = test_raw)

#############################
# YOUR ENGINEERED FEATURES  #
#############################

# Unnest for feature engineering
trainSet <- train_raw %>% unnest(ingredients)
testSet  <- test_raw  %>% unnest(ingredients)

spice_pattern <- "cumin|turmeric|curry powder|chili powder|chilli powder|paprika|garam masala"

train_features <- trainSet %>%
  group_by(id, cuisine) %>%
  summarise(
    num_ingredients      = n(),
    avg_ingredient_length = mean(str_length(ingredients)),
    num_spices           = sum(str_detect(ingredients, regex(spice_pattern, ignore_case = TRUE))),
    spice_ratio          = num_spices / num_ingredients,
    has_soy_sauce        = as.integer(any(str_detect(ingredients, regex("soy sauce", ignore_case = TRUE)))),
    has_coconut_milk     = as.integer(any(str_detect(ingredients, regex("coconut milk", ignore_case = TRUE)))),
    has_tortilla_or_taco_shell = as.integer(any(str_detect(ingredients, regex("tortilla|taco shell", ignore_case = TRUE)))),
    .groups = "drop"
  )

test_features <- testSet %>%
  group_by(id) %>%
  summarise(
    num_ingredients      = n(),
    avg_ingredient_length = mean(str_length(ingredients)),
    num_spices           = sum(str_detect(ingredients, regex(spice_pattern, ignore_case = TRUE))),
    spice_ratio          = num_spices / num_ingredients,
    has_soy_sauce        = as.integer(any(str_detect(ingredients, regex("soy sauce", ignore_case = TRUE)))),
    has_coconut_milk     = as.integer(any(str_detect(ingredients, regex("coconut milk", ignore_case = TRUE)))),
    has_tortilla_or_taco_shell = as.integer(any(str_detect(ingredients, regex("tortilla|taco shell", ignore_case = TRUE)))),
    .groups = "drop"
  )

#############################
# JOIN TF-IDF + FEATURES    #
#############################

# For train (one row per recipe)
train_full <- train_features %>%
  left_join(train_tfidf, by = c("id", "cuisine"))

# For test
test_full <- test_features %>%
  left_join(test_tfidf, by = "id")
