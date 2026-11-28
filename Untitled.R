# 第一次使用时安装
# install.packages("tidyverse")

library(tidyverse)

# 1. 读取两个表
performance <- read_csv(
  "openeval_ifeval_only_binary_matrix.csv"
)

metadata <- read_csv(
  "openeval_item_instruction_metadata_long.csv"
)

# 2. 表一：宽表转成长表
# 每行 = 一个模型在一道题上的结果
performance_long <- performance %>%
  pivot_longer(
    cols = -model_name,
    names_to = "item_id",
    values_to = "success"
  )

# 3. 表二：统计每道题的指令数量，并保留题目文本
item_info <- metadata %>%
  group_by(item_id) %>%
  summarise(
    constraint_count = n(),
    prompt = first(prompt),
    .groups = "drop"
  )

# 4. 表二：把指令大类转换为 0/1 特征
# 同一道题可以同时属于多个类别
item_categories <- metadata %>%
  distinct(item_id, instruction_family) %>%
  mutate(present = 1L) %>%
  pivot_wider(
    names_from = instruction_family,
    values_from = present,
    values_fill = 0L,
    names_prefix = "family_"
  )

# 5. 按题目编号合并题目信息
item_features <- item_info %>%
  left_join(
    item_categories,
    by = "item_id",
    relationship = "one-to-one"
  )

# 检查两个来源的题目是否完全对应
stopifnot(
  setequal(performance_long$item_id, item_features$item_id)
)

# 6. 将题目信息匹配到每个模型的结果上
analysis_data <- performance_long %>%
  left_join(
    item_features,
    by = "item_id",
    relationship = "many-to-one"
  )

# 7. 检查：合并没有增加行数，题目信息没有匹配失败
stopifnot(
  nrow(analysis_data) == nrow(performance_long),
  !anyNA(analysis_data$constraint_count),
  anyDuplicated(analysis_data[c("model_name", "item_id")]) == 0L
)

# 查看结果
dim(analysis_data)
glimpse(analysis_data)

# 8. 保存合并后的数据
write_csv(analysis_data, "ifeval_merged_analysis.csv")
