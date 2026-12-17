# Install before first use
# install.packages("tidyverse")

library(tidyverse)

# 1. Read both tables
performance <- read_csv(
  "openeval_ifeval_only_binary_matrix.csv"
)

metadata <- read_csv(
  "openeval_item_instruction_metadata_long.csv"
)

# 2. Reshape the first table from wide to long format
# Each row records one model's result for one prompt
performance_long <- performance %>%
  pivot_longer(
    cols = -model_name,
    names_to = "item_id",
    values_to = "success"
  )

# 3. Count instructions per prompt in the second table and retain the prompt text
item_info <- metadata %>%
  group_by(item_id) %>%
  summarise(
    constraint_count = n(),
    prompt = first(prompt),
    .groups = "drop"
  )

# 4. Convert instruction categories in the second table to binary features
# A prompt can belong to multiple categories
item_categories <- metadata %>%
  distinct(item_id, instruction_family) %>%
  mutate(present = 1L) %>%
  pivot_wider(
    names_from = instruction_family,
    values_from = present,
    values_fill = 0L,
    names_prefix = "family_"
  )

# 5. Merge prompt metadata by ID
item_features <- item_info %>%
  left_join(
    item_categories,
    by = "item_id",
    relationship = "one-to-one"
  )

# Check that both sources contain exactly the same prompts
stopifnot(
  setequal(performance_long$item_id, item_features$item_id)
)

# 6. Attach prompt metadata to each model result
analysis_data <- performance_long %>%
  left_join(
    item_features,
    by = "item_id",
    relationship = "many-to-one"
  )

# 7. Verify that the join added no rows and matched every prompt
stopifnot(
  nrow(analysis_data) == nrow(performance_long),
  !anyNA(analysis_data$constraint_count),
  anyDuplicated(analysis_data[c("model_name", "item_id")]) == 0L
)

# Inspect the results
dim(analysis_data)
glimpse(analysis_data)

# 8. Save the merged data
write_csv(analysis_data, "ifeval_merged_analysis.csv")
