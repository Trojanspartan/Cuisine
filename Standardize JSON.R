#############################
# Standardize ingredients   #
#############################

library(jsonlite)
library(readr)
library(dplyr)
library(purrr)
library(stringr)
library(stringi)
library(tibble)

## 1. Read raw data ----
# Assumes train.json and test.json are in the working directory
train_raw <- read_file("train.json") %>% fromJSON()
test_raw  <- read_file("test.json")  %>% fromJSON()

## 2. Vectorized ingredient standardization ----
standardize_ingredient <- function(x) {
  # preserve missingness before coercion
  missing <- is.na(x)
  x <- as.character(x)
  x[missing] <- NA_character_
  
  # Set empty strings to NA first
  x[x == ""] <- NA_character_
  
  # Everything below is vectorized
  x <- str_to_lower(x)
  
  # remove accents (e.g. jalapeño -> jalapeno)
  x <- stri_trans_general(x, "Latin-ASCII")
  
  # normalize common symbols
  x <- str_replace_all(x, "&", " and ")
  
  # keep only letters/digits and spaces
  x <- str_replace_all(x, "[^a-z0-9]+", " ")
  
  # remove generic descriptors that don’t change the ingredient identity
  desc_terms <- c(
    "fresh", "large", "small", "medium",
    "extra", "extra virgin", "virgin",
    "free range", "boneless", "skinless", "lean",
    "low sodium", "reduced sodium", "reduced fat", "low fat",
    "unsalted", "salted",
    "cooked", "uncooked", "raw",
    "ground", "chopped", "minced", "sliced", "diced",
    "shredded", "grated", "crushed",
    "whole", "halves", "pieces",
    "rinsed", "drained", "packed"
  )
  
  desc_pattern <- paste0(
    "\\b(",
    paste(desc_terms, collapse = "|"),
    ")\\b"
  )
  
  x <- str_replace_all(x, desc_pattern, " ")
  
  # collapse multiple spaces and trim
  x <- str_squish(x)
  
  # empty strings back to NA
  x[x == ""] <- NA_character_
  
  x
}

## 3. Synonym map (still vectorized) ----
synonym_map <- c(
  "green onions"     = "green onion",
  "spring onions"    = "green onion",
  "scallions"        = "green onion",
  "coriander leaves" = "coriander leaf",
  "cilantro leaves"  = "coriander leaf",
  "cilantro"         = "coriander leaf",
  "chiles"           = "chili",
  "chilies"          = "chili",
  "chilli"           = "chili",
  "bell peppers"     = "bell pepper"
)

apply_synonyms <- function(x) {
  out <- x
  for (i in seq_along(synonym_map)) {
    from <- names(synonym_map)[i]
    to   <- synonym_map[i]
    out[out == from] <- to
  }
  out
}

## 4. Clean a whole ingredient vector for one recipe ----
clean_ingredient_vector <- function(vec) {
  if (length(vec) == 0) return(vec)
  
  v <- standardize_ingredient(vec)
  v <- apply_synonyms(v)
  
  # drop NAs/empties, dedupe within recipe
  v <- v[!is.na(v) & v != ""]
  unique(v)
}

## 5. Build a lookup table for inspection ----
all_ingredients <- c(unlist(train_raw$ingredients),
                     unlist(test_raw$ingredients))

ingredient_lookup <- tibble(
  raw_ingredient = sort(unique(all_ingredients))
) %>%
  mutate(
    standardized = standardize_ingredient(raw_ingredient),
    standardized = apply_synonyms(standardized)
  )

## 6. Apply cleaning to train and test ----
train_std <- train_raw %>%
  mutate(
    ingredients = map(ingredients, clean_ingredient_vector)
  )

test_std <- test_raw %>%
  mutate(
    ingredients = map(ingredients, clean_ingredient_vector)
  )

## 7. Save cleaned data and lookup ----
write_json(
  train_std,
  path       = "train_std.json",
  pretty     = TRUE,
  auto_unbox = TRUE,
  dataframe  = "rows"
)

write_json(
  test_std,
  path       = "test_std.json",
  pretty     = TRUE,
  auto_unbox = TRUE,
  dataframe  = "rows"
)

write_csv(ingredient_lookup, "ingredient_lookup.csv")
