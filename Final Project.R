## Final Project of Joe Feldman

## Part 1. Data Load

library(ggplot2)
library(boot)
ifeval_meta <- read.csv("Data/openeval_item_instruction_metadata_long.csv")
ifeval_binary <- read.csv("Data/openeval_ifeval_only_binary_matrix.csv")

## Part 2. Question1-overall successful rate

## Count the overall successful rate

ifeval_binary$overall_succ_pct <- 100 * rowMeans(ifeval_binary[, 2:535])
check_rate <- function(data){
  result <- data.frame(
    "Mean Value" = mean(data),
    "Std" = sqrt(var(data)),
    "Min" = min(data),
    "Max" = max(data)
  )
  
  return(result)
}

## check overall successful rate

check_rate(ifeval_binary$overall_succ_pct)

## sort data and select first 15 models

ifeval_sorted <- ifeval_binary[
  order(ifeval_binary$overall_succ_pct, decreasing = TRUE),
]
head_15_models <- head(ifeval_sorted[, c("model_name", "overall_succ_pct")], 15)

## use bootstrap to test the stability of success

### 1. select original data

scores <- as.matrix(ifeval_binary[, 2:535])
stopifnot(
  is.numeric(scores),
  !anyNA(scores),
  all(scores %in% c(0, 1))
)

model_names <- as.character(ifeval_binary$model_name)

### 2. transpose
item_data <- t(scores)

### 3. define function:return all of the successful rate

accuracy_stat <- function(data, indices) {
  colMeans(data[indices, , drop = FALSE])
}

### 4. Bootstrap
set.seed(123)

boot_result <- boot(
  data = item_data,
  statistic = accuracy_stat,
  R = 5000,
  sim = "ordinary",
  stype = "i"
)
### 5. calculate the 95% CI for each model

ci <- t(vapply(seq_len(ncol(item_data)), function(j) {
  
  interval <- boot.ci(
    boot.out = boot_result,
    index = j,
    conf = 0.95,
    type = "perc"
  )
  
  as.numeric(interval$percent[1, 4:5])
  
}, numeric(2)))

### 6.Summary the result

stability <- data.frame(
  model_name = model_names,
  
  #### 1. original successful rate,unit:%
  accuracy_pct = 100 * as.numeric(boot_result$t0),
  
  #### 2. Bootstrape standard error, unit: percentage point
  bootstrap_se_pp = 100 * apply(boot_result$t, 2, sd),
  
  #### 3. 95% CI, unit:%
  ci_lower_pct = 100 * ci[, 1],
  ci_upper_pct = 100 * ci[, 2]
)

stability$ci_width_pp <-
  stability$ci_upper_pct - stability$ci_lower_pct

### 7. Check the first 15 models

### 7. 计算排名稳定性，选取原始准确率前 15 的模型

# boot_result$t 的列顺序应与创建 Bootstrap 时的模型顺序一致。
# 以下假设 Bootstrap 使用的是原始 ifeval_binary 的行顺序。
bootstrap_model_names <- as.character(ifeval_binary$model_name)

# 检查模型数量与名称，防止匹配错误
stopifnot(
  ncol(boot_result$t) == length(bootstrap_model_names),
  !anyNA(bootstrap_model_names),
  !anyDuplicated(bootstrap_model_names),
  !anyDuplicated(as.character(stability$model_name)),
  !anyNA(boot_result$t)
)

# 每次 Bootstrap 中，对所有模型按准确率降序排名
# 行：Bootstrap 次数；列：模型
bootstrap_ranks <- t(apply(
  boot_result$t,
  1,
  function(x) rank(-x, ties.method = "average")
))

# 根据名称匹配 stability 中的模型与 Bootstrap 结果
model_index <- match(
  as.character(stability$model_name),
  bootstrap_model_names
)

stopifnot(!anyNA(model_index))

# 添加平均排名及进入前 15 名的频率
# 即使 stability 之前排序过，也能按模型名称正确赋值
stability$mean_rank <-
  colMeans(bootstrap_ranks)[model_index]

stability$top15_frequency_pct <-
  100 * colMeans(bootstrap_ranks <= 15)[model_index]

# 完成所有指标计算后，再排序并提取前 15
stability_sorted <- stability[
  order(stability$accuracy_pct, decreasing = TRUE),
]

rownames(stability_sorted) <- NULL

stability_first_15 <- head(stability_sorted, 15)

print(
  stability_first_15,
  digits = 4,
  row.names = FALSE
)

### 8. Create plot
# 将准确率最高的模型放在图表顶部
stability_first_15$model_name <- factor(
  as.character(stability_first_15$model_name),
  levels = rev(as.character(stability_first_15$model_name))
)

# 三张图共用的主题
plot_theme <- theme_minimal(base_size = 12) +
  theme(
    panel.grid.major.y = element_blank(),
    plot.title = element_text(hjust = 0.5),
    plot.subtitle = element_text(hjust = 0.5)
  )


#### Plot 1：准确率及 Bootstrap 95% 置信区间

p1 <- ggplot(stability_first_15, aes(y = model_name)) +
  geom_segment(
    aes(
      x = ci_lower_pct,
      xend = ci_upper_pct,
      yend = model_name
    ),
    color = "#2C7FB8",
    linewidth = 0.8
  ) +
  geom_point(
    aes(x = accuracy_pct),
    color = "#D95F02",
    size = 2.8
  ) +
  labs(
    title = "Accuracy and Bootstrap 95% Confidence Intervals",
    subtitle = "Top 15 models by observed accuracy",
    x = "Accuracy (%)",
    y = NULL
  ) +
  plot_theme

print(p1)


#### Plot 2：Bootstrap 标准误，单位为百分点

p2 <- ggplot(
  stability_first_15,
  aes(x = bootstrap_se_pp, y = model_name)
) +
  geom_col(
    fill = "#2C7FB8",
    width = 0.7
  ) +
  geom_text(
    aes(label = sprintf("%.2f", bootstrap_se_pp)),
    hjust = -0.15,
    size = 3.5
  ) +
  scale_x_continuous(
    expand = expansion(mult = c(0, 0.18))
  ) +
  labs(
    title = "Bootstrap Standard Error",
    subtitle = "Smaller values indicate less sampling variability",
    x = "Standard error (percentage points)",
    y = NULL
  ) +
  plot_theme

print(p2)


#### Plot 3：Bootstrap 中进入前 15 名的频率

p3 <- ggplot(
  stability_first_15,
  aes(x = top15_frequency_pct, y = model_name)
) +
  geom_col(
    fill = "#31A354",
    width = 0.7
  ) +
  geom_text(
    aes(label = sprintf("%.1f%%", top15_frequency_pct)),
    hjust = -0.15,
    size = 3.5
  ) +
  scale_x_continuous(
    limits = c(0, 110),
    breaks = seq(0, 100, 20),
    expand = expansion(mult = c(0, 0))
  ) +
  labs(
    title = "Bootstrap Frequency of Ranking in the Top 15",
    subtitle = "Ties are evaluated using average ranks",
    x = "Frequency (%)",
    y = NULL
  ) +
  plot_theme

print(p3)

#### Plot 4：相邻名次差异（粗线 = 95% 区间，细线 = Bonferroni 区间）
adjacent$pair <- factor(paste(adjacent$model_a, "vs", adjacent$model_b),
                        levels = rev(paste(adjacent$model_a, "vs", adjacent$model_b)))

p4 <- ggplot(adjacent, aes(y = pair)) +
  geom_vline(xintercept = 0, linetype = "dashed") +
  geom_segment(aes(x = bonf_lower, xend = bonf_upper, yend = pair), color = "grey65") +
  geom_segment(aes(x = ci_lower, xend = ci_upper, yend = pair),
               color = "#2C7FB8", linewidth = 2) +
  geom_point(aes(x = diff_pp), color = "#D95F02", size = 2.8) +
  labs(title = "Accuracy Differences Between Adjacent Ranks",
       x = "Difference (percentage points)", y = NULL) +
  plot_theme

print(p4)

#########################################
scores <- as.matrix(ifeval_binary[, 2:535])

binary_long <- data.frame(
  model_name = rep(ifeval_binary$model_name, times = ncol(scores)),
  item_id    = rep(colnames(scores), each = nrow(scores)),
  success    = as.vector(scores)
)


length(unique(binary_long$item_id))                               # 应为 534
length(unique(ifeval_meta$item_id))                               # 应为 534
length(intersect(binary_long$item_id, ifeval_meta$item_id))       # 应为 534

joined <- merge(
  binary_long,
  ifeval_meta[, c("item_id", "instruction_id", "instruction_family")],
  by = "item_id"
)
nrow(joined)    # 应为 122 × 816 = 99,552

joined_family <- unique(joined[, c("model_name", "item_id", "instruction_family", "success")])
family_rate <- aggregate(success ~ model_name + instruction_family,
                         data = joined_family, FUN = mean)

joined_family 

family_rate 56465
123