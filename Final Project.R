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



#################################################################################################Stage 2
ifeval_meta_total <- read.csv()
ifeval_meta_total 
### 1. 每个提示的大类指示变量，按 scores 的列顺序排列
fam_cols  <- grep("^family_", names(ifeval_meta_total), value = TRUE)
fam_names <- sub("^family_", "", fam_cols)

prompt_fam <- unique(ifeval_meta_total[, c("item_id", fam_cols)])
prompt_fam <- prompt_fam[match(colnames(scores), prompt_fam$item_id), ]
stopifnot(!anyNA(prompt_fam$item_id))

F_mat <- as.matrix(prompt_fam[, fam_cols])           # 534 个提示 x 9 个大类
colnames(F_mat) <- fam_names

### 2. 每个大类的提示数（一个提示可属于多个大类，所以总和 > 534）
n_prompts <- colSums(F_mat)
print(sort(n_prompts, decreasing = TRUE))

### 3. 模型 x 大类成功率 = 在"包含该类要求的提示"上成功的比例
# scores %*% F_mat：每个模型在每个大类中成功的提示数；再除以该类的提示数
rate_all <- sweep(scores %*% F_mat, 2, n_prompts, "/")   # 122 x 9，全部模型
rownames(rate_all) <- model_names

rate <- rate_all[top15_names, ]                          # 前 15 个模型
print(round(100 * rate, 1))

### 4. 热力图：行按整体准确率排序，列按难度排序（最难在左）
fam_order <- names(sort(colMeans(rate)))
heat <- data.frame(
  model  = rep(top15_names, times = length(fam_names)),
  family = rep(fam_names, each = length(top15_names)),
  rate   = 100 * as.vector(rate)
)
heat$model  <- factor(heat$model, levels = rev(top15_names))
heat$family <- factor(heat$family, levels = fam_order,
                      labels = paste0(fam_order, "\n(n=", n_prompts[fam_order], ")"))

p_heat <- ggplot(heat, aes(x = family, y = model, fill = rate)) +
  geom_tile(color = "white") +
  geom_text(aes(label = sprintf("%.0f", rate)), size = 3) +
  scale_fill_distiller(palette = "YlGnBu", direction = 1, name = "Success (%)") +
  labs(title = "Prompt-level Success Rate by Instruction Family",
       subtitle = "Top 15 models; a prompt can belong to several families",
       x = NULL, y = NULL) +
  theme_minimal(base_size = 11) +
  theme(axis.text.x = element_text(angle = 45, hjust = 1),
        panel.grid = element_blank(),
        plot.title = element_text(hjust = 0.5),
        plot.subtitle = element_text(hjust = 0.5))
print(p_heat)

### 5. 各大类的领先者是否可靠：复用阶段一的 Bootstrap 重抽样
# 每行一个提示：前 9 列是大类指示变量，后 15 列是各模型的 0/1 结果
S <- t(scores[match(top15_names, model_names), ])      # 534 个提示 x 15 个模型
boot_data <- cbind(F_mat, S)

fam_stat <- function(dat, i) {
  Fi <- dat[i, 1:9]
  Si <- dat[i, -(1:9)]
  as.vector(t(Fi) %*% Si / colSums(Fi))   # 9 个大类 x 15 个模型的成功率
}

# 不重新抽样：取出阶段一 boot_result 每次用过的提示行号，在同一批重抽样上计算
idx <- boot.array(boot_result, indices = TRUE)   # 每行 = 阶段一一次重抽样的 534 个行号
B   <- nrow(idx)
arr <- array(NA_real_, dim = c(B, 9, 15))        # 次数 x 大类 x 模型
for (b in seq_len(B)) arr[b, , ] <- fam_stat(boot_data, idx[b, ])

# 每次重抽样中，各大类成功率最高的是哪个模型
lead_freq <- sapply(1:9, function(r)
  tabulate(apply(arr[, r, ], 1, which.max), nbins = 15) / B)
dimnames(lead_freq) <- list(top15_names, fam_names)

# 汇总表：每个大类的观测领先者、它排第一的频率，以及整体第一名排第一的频率
leader_idx <- apply(rate, 2, which.max)                # 每个大类观测到的第一名
leader_table <- data.frame(
  family                = fam_names,
  n_prompts             = n_prompts,
  observed_leader       = top15_names[leader_idx],
  leader_rate_pct       = 100 * apply(rate, 2, max),
  leader_freq_pct       = 100 * lead_freq[cbind(leader_idx, 1:9)],
  overall_top1_freq_pct = 100 * lead_freq[top15_names[1], ]
)
leader_table <- leader_table[order(leader_table$leader_freq_pct), ]
print(leader_table, digits = 3, row.names = FALSE)


### 6. 层次聚类：模型的错误特征（9 个大类的失败率）
err <- 1 - rate

# 7a. 直接用失败率：同时反映整体水平和强弱形状
hc_raw <- hclust(dist(err), method = "ward.D2")

# 7b. 减去每个模型自己的平均失败率：只看相对强弱的"形状"
err_c <- err - rowMeans(err)
hc_shape <- hclust(dist(err_c), method = "ward.D2")

par(mfrow = c(1, 2), mar = c(2, 2, 3, 1))
plot(hc_raw,   hang = -1, cex = 0.6, main = "Error profile (raw)",      xlab = "", sub = "")
plot(hc_shape, hang = -1, cex = 0.6, main = "Error profile (centered)", xlab = "", sub = "")
par(mfrow = c(1, 1))

# 看树状图后决定组数，这里先取 3 组
print(cutree(hc_raw, k = 3))
print(cutree(hc_shape, k = 3))

# 每组在各大类上的平均失败率（%），用于解释每组的特点
cluster_profile <- aggregate(100 * err, by = list(cluster = cutree(hc_shape, k = 3)), FUN = mean)
print(cluster_profile, digits = 3)
                    
