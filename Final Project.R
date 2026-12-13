## Final Project of Joe Feldman

# Run from the repository root. Part 2 is the Python notebook.
# Rscript "Final Project.R" 1  |  Rscript "Final Project.R" 3  |  Rscript "Final Project.R" 4
# With no argument, run all R parts using an existing Part 2 export.
requested_part <- if (sys.nframe() == 0L) commandArgs(trailingOnly = TRUE) else character()
if (length(requested_part) > 1L || any(!requested_part %in% c("1", "3", "4"))) {
  stop('Usage: Rscript "Final Project.R" [1|3|4]. Run Part 2 in the Python notebook.')
}
run_parts <- if (length(requested_part)) requested_part else c("1", "3", "4")
if (length(requested_part)) {
  # Each standalone part keeps its own figures when the next part runs.
  options(device = function(...) grDevices::pdf(paste0("part", requested_part, "_plots.pdf"), ...))
}

read_part2_odds <- function(families) {
  path <- "part2_odds_ratios.csv"
  if (!file.exists(path)) {
    stop("Run Part 2 of the project from the repository root to create ", path, ".")
  }
  odds <- read.csv(path, stringsAsFactors = FALSE)
  expected <- c(paste0("family_", families), "prompt_words")
  if (!all(c("feature", "odds_ratio") %in% names(odds)) ||
      anyNA(odds$feature) || anyDuplicated(odds$feature) ||
      !setequal(odds$feature, expected) || !is.numeric(odds$odds_ratio) ||
      any(!is.finite(odds$odds_ratio) | odds$odds_ratio <= 0)) {
    stop("Invalid ", path, ": expected one finite, positive odds_ratio for each family feature and prompt_words.")
  }
  setNames(odds$odds_ratio, odds$feature)
}

## Part 1. Overall success rates and paired prompt bootstrap
if ("1" %in% run_parts) {

library(ggplot2)
library(boot)
ifeval_meta <- read.csv("Data/openeval_item_instruction_metadata_long.csv")
ifeval_binary <- read.csv("Data/openeval_ifeval_only_binary_matrix.csv")

## Question 1. Overall success rates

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

print(check_rate(ifeval_binary$overall_succ_pct))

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
ranked_models <- as.character(stability_first_15$model_name)
model_a <- head(ranked_models, -1)
model_b <- tail(ranked_models, -1)
a_idx <- match(model_a, bootstrap_model_names)
b_idx <- match(model_b, bootstrap_model_names)
# 同一轮中相减，保留在同一批 prompt 上比较模型的配对关系。
adjacent_boot_pp <- 100 * (boot_result$t[, a_idx] - boot_result$t[, b_idx])
tail_prob <- 0.05 / (2 * length(model_a))
adjacent_ci <- apply(adjacent_boot_pp, 2, quantile,
                     probs = c(0.025, 0.975, tail_prob, 1 - tail_prob))
adjacent <- data.frame(
  model_a = model_a, model_b = model_b,
  diff_pp = 100 * (boot_result$t0[a_idx] - boot_result$t0[b_idx]),
  ci_lower = adjacent_ci[1, ], ci_upper = adjacent_ci[2, ],
  bonf_lower = adjacent_ci[3, ], bonf_upper = adjacent_ci[4, ]
)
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
} # Part 1



# Part 2. Run Logistic Regression, CART And XGBoost.ipynb from the repository root.
# Its final section exports the training-fit family odds ratios used below.

# Part 3. Subgroup Heterogeneity and Error-Profile Clustering
if ("3" %in% run_parts) {
# 先执行 Part 2 获取 family OR；若同一 R 会话已跑 Part 1，则沿用其 Bootstrap 重抽样。

# ============================================================
# Setup（从 Part 2 继续）
# ============================================================

library(ggplot2)
library(boot)
ifeval_meta   <- read.csv("Data/openeval_item_instruction_metadata_long.csv")
ifeval_binary <- read.csv("Data/openeval_ifeval_only_binary_matrix.csv")

# 依 Part 1 的观察准确率排序，在单独运行 Part 3 时也使用同一模型名单。
stability_sorted <- data.frame(
  model_name   = as.character(ifeval_binary$model_name),
  accuracy_pct = 100 * rowMeans(ifeval_binary[, 2:535])
)
stability_sorted <- stability_sorted[order(stability_sorted$accuracy_pct, decreasing = TRUE), ]


# ============================================================
# Part 3. 分组异质性与错误型态分群
# ============================================================
#
# 研究问题：顶尖模型是否在每一类指令上都领先，还是各有擅长与不擅长的类别？
#
# 分析逻辑：
#
# 1. **问题（3.1）**：结果只记录整题是否全部通过。多指令 prompt 失败时，不知道是哪一条指令没过；若直接算进每一类，一类的失败会「传染」给同题的其他类。
# 2. **验证假设（3.2）**：检验同一题的各条指令是否近似独立。
# 3. **方法（3.3–3.4）**：在独立假设下，用 EM 把多指令题的失败按概率分摊给各条指令，用全部 534 题估计「模型 × 类别」的指令层级成功率；不确定性用 paired clustered bootstrap。
# 4. **分析（3.4–3.7）**：由 Part 2 的最低和最高 family OR 选择比较对象，用配对 Bootstrap 比较其 EM 成功率，再按 Part 2 的 OR 排列全类别 EM heatmap，并做错误型态分群、「是否全面领先」的检定。
# 5. **验证（3.8–3.9）**：与单一指令版（不需假设）、重叠版（有失败传染）比较；并检查资料异常值对结论的影响。
# 6. **附录 A**：以 k-means 检查分群结果是否受演算法影响。
#

# ----------------------------------------
# 3.0 数据准备、抽样设定与工具函数
# ----------------------------------------

# Part 3 使用的模型组合：默认与 Part 1 相同（观察准确率前 15 名）
# 若团队改用其他组合，只要修改这一行
panel_models <- as.character(stability_sorted$model_name[1:15])

# 0/1 矩阵：行 = 模型，列 = prompt
Y <- as.matrix(ifeval_binary[, 2:535])
rownames(Y) <- as.character(ifeval_binary$model_name)
item_ids <- colnames(Y)
stopifnot(all(panel_models %in% rownames(Y)))

# 每个 prompt 的指令数
n_instr <- as.integer(table(ifeval_meta$item_id)[item_ids])
names(n_instr) <- item_ids
is_single <- n_instr == 1

families <- sort(unique(ifeval_meta$instruction_family))
part2_odds <- read_part2_odds(families)
family_odds <- data.frame(
  family = families, odds_ratio = unname(part2_odds[paste0("family_", families)])
)
family_odds <- family_odds[order(family_odds$odds_ratio, family_odds$family), ]
# 同 OR 时用类别名排序。即使并列，两端也各选一个不同的类别。
low_or_family  <- family_odds$family[1]
high_or_family <- tail(family_odds$family, 1)

# prompt × 类别 的归属矩阵（TRUE/FALSE；同一 prompt 有两条同类指令只算一次）
item_family <- unique(ifeval_meta[, c("item_id", "instruction_family")])
Z <- unclass(table(
  factor(item_family$item_id, levels = item_ids),
  factor(item_family$instruction_family, levels = families)
)) > 0
stopifnot(identical(rownames(Z), item_ids))

# prompt × 类别 的指令条数（不去重：两条 keywords 记 2）
C_count <- unclass(table(
  factor(ifeval_meta$item_id, levels = item_ids),
  factor(ifeval_meta$instruction_family, levels = families)
))

# 每一类对应的 prompt（列索引）
items_single  <- lapply(families, function(f) which(Z[, f] & is_single))
items_overlap <- lapply(families, function(f) which(Z[, f]))
names(items_single)  <- families
names(items_overlap) <- families

n_single   <- sapply(items_single, length)    # 单一指令 prompt 数
n_overlap  <- sapply(items_overlap, length)   # 含该类指令的 prompt 数
n_inst_fam <- colSums(C_count)                # 该类的指令总条数（EM 使用）

n_table <- data.frame(
  family         = families,
  n_single       = as.vector(n_single),
  n_overlap      = as.vector(n_overlap),
  n_instructions = as.vector(n_inst_fam)
)
print(n_table[order(-n_table$n_instructions), ])


# 「模型 × 类别」成功率；w = 每个 prompt 的权重（Bootstrap 中被抽到的次数）
family_rates <- function(Y, items_list, w = rep(1, ncol(Y))) {
  out <- sapply(items_list, function(idx) {
    as.vector(Y[, idx, drop = FALSE] %*% w[idx]) / sum(w[idx])
  })
  rownames(out) <- rownames(Y)
  out
}

# 宽表 → 长表
to_long <- function(mat) {
  data.frame(
    model_name = rep(rownames(mat), times = ncol(mat)),
    family     = rep(colnames(mat), each = nrow(mat)),
    value      = as.vector(mat),
    stringsAsFactors = FALSE
  )
}

# 相对强弱：经验 logit 扣掉模型平均（整体能力）与类别平均（整体难度）后的残差
# 正值 = 该模型在这类指令上比预期好；负值 = 比预期差
relative_strength <- function(rate, n_vec) {
  n_mat <- matrix(n_vec[colnames(rate)], nrow(rate), ncol(rate), byrow = TRUE)
  succ  <- rate * n_mat
  L <- log((succ + 0.5) / (n_mat - succ + 0.5))   # +0.5 平滑，避免 0% 或 100% 变成无限大
  L <- sweep(L, 1, rowMeans(L))                   # 扣掉模型平均
  L <- sweep(L, 2, colMeans(L))                   # 扣掉类别平均
  L
}

# Adjusted Rand Index：比较两种分群的一致程度（1 = 完全相同，0 = 与随机一样）
adj_rand <- function(a, b) {
  tab   <- table(a, b)
  comb2 <- function(x) x * (x - 1) / 2
  s  <- sum(comb2(tab))
  sa <- sum(comb2(rowSums(tab)))
  sb <- sum(comb2(colSums(tab)))
  e  <- sa * sb / comb2(length(a))
  (s - e) / ((sa + sb) / 2 - e)
}

heat_theme <- theme_minimal(base_size = 11) +
  theme(
    panel.grid    = element_blank(),
    axis.text.x   = element_text(angle = 35, hjust = 1),
    plot.title    = element_text(hjust = 0.5),
    plot.subtitle = element_text(hjust = 0.5)
  )


# Bootstrap 抽样设定：以 prompt 为单位重抽，所有模型、所有类别共用同一组（paired）
# W 的每一行 = 一次 Bootstrap 中每个 prompt 被抽到的次数
# 若已执行 Part 1，直接沿用 Part 1 的重抽样，两个阶段使用同一组 Bootstrap 样本
B_boot <- 1000

if (exists("boot_result")) {
  W <- boot::boot.array(boot_result)
  W <- W[seq_len(min(B_boot, nrow(W))), , drop = FALSE]
  cat("沿用 Part 1 的 Bootstrap 重抽样\n")
} else {
  set.seed(2026)
  W <- t(rmultinom(B_boot, size = ncol(Y), prob = rep(1 / ncol(Y), ncol(Y))))
  cat("Part 1 未执行，另行重抽样（seed = 2026）\n")
}
B_boot <- nrow(W)
stopifnot(ncol(W) == ncol(Y))

# 单一指令版的 Bootstrap（计算很快，供 3.2 与 3.8 使用）
boot_single <- array(NA_real_, dim = c(B_boot, nrow(Y), length(families)),
                     dimnames = list(NULL, rownames(Y), families))
boot_n_single <- matrix(NA_real_, B_boot, length(families),
                        dimnames = list(NULL, families))
for (f in families) {
  idx <- items_single[[f]]
  num <- W[, idx, drop = FALSE] %*% t(Y[, idx, drop = FALSE])   # B × 模型数
  den <- rowSums(W[, idx, drop = FALSE])
  boot_single[, , f]  <- num / den
  boot_n_single[, f]  <- den
}
stopifnot(!anyNA(boot_single))


# ----------------------------------------
# 3.1 问题：失败传染
# ----------------------------------------
#
# 单一指令版只用只有一条指令的 prompt（失败可明确归因，但只用到 305 题）；重叠版用所有含该类指令的 prompt（用到全部题目，但同题其他指令的失败也被算进来）。

rate_single  <- family_rates(Y, items_single)
rate_overlap <- family_rates(Y, items_overlap)

# 每一类：全部 122 个模型的平均成功率
contagion <- data.frame(
  family            = families,
  multi_share       = sapply(items_overlap, function(idx) mean(n_instr[idx] > 1)),
  single            = colMeans(rate_single),
  overlap           = colMeans(rate_overlap),
  diff_pp           = 100 * colMeans(rate_overlap - rate_single),
  row.names = NULL
)
print(contagion[order(contagion$diff_pp), ], digits = 3, row.names = FALSE)

# 例子：deepseek-v3 的 keywords，按「同题是否也有 change_case」拆开
ex <- "deepseek-v3"
if (ex %in% rownames(Y)) {
  kw      <- which(Z[, "keywords"])
  kw_cc   <- kw[Z[kw, "change_case"]]
  kw_nocc <- kw[!Z[kw, "change_case"]]
  print(data.frame(
    subset       = c("只有 keywords（单一指令）", "keywords，无 change_case",
                     "keywords + change_case", "全部含 keywords（重叠版）"),
    n_prompts    = c(length(items_single$keywords), length(kw_nocc), length(kw_cc), length(kw)),
    success_rate = round(c(mean(Y[ex, items_single$keywords]), mean(Y[ex, kw_nocc]),
                           mean(Y[ex, kw_cc]), mean(Y[ex, kw])), 3)
  ))
}


# ----------------------------------------
# 3.2 检验独立假设
# ----------------------------------------
#
# 若同一题的各条指令互不影响，多指令 prompt 的通过率 = 各条指令成功率相乘。用单一指令版估计各类成功率，预测多指令 prompt 的通过率，与实际值比较。实际 − 预测接近 0，代表独立假设大致成立，这也是 3.3 EM 方法的前提。

# 独立假设下的预测通过率：各条指令成功率相乘 = exp( log(p) %*% 条数 )
predict_indep <- function(rate, n_vec) {
  stopifnot(identical(colnames(rate), colnames(C_count)))
  n_mat <- matrix(n_vec[colnames(rate)], nrow(rate), ncol(rate), byrow = TRUE)
  p <- (rate * n_mat + 0.5) / (n_mat + 1)    # 平滑，避免 log(0)
  exp(log(p) %*% t(C_count))                 # 模型 × prompt
}

overall_acc <- rowMeans(Y)
tier <- cut(overall_acc, breaks = c(-Inf, 0.5, 0.8, Inf), right = FALSE,
            labels = c("weak (<0.5)", "mid (0.5-0.8)", "strong (>=0.8)"))

pred_mat <- predict_indep(rate_single, n_single)

independence <- do.call(rbind, lapply(2:3, function(kk) {
  idx <- which(n_instr == kk)
  do.call(rbind, lapply(c("all", levels(tier)), function(tr) {
    rows <- if (tr == "all") rep(TRUE, nrow(Y)) else tier == tr
    data.frame(
      n_instructions  = kk,
      tier            = tr,
      n_models        = sum(rows),
      n_prompts       = length(idx),
      observed        = mean(Y[rows, idx]),
      predicted_indep = mean(pred_mat[rows, idx])
    )
  }))
}))
independence$gap_pp <- 100 * (independence$observed - independence$predicted_indep)
print(independence, digits = 3, row.names = FALSE)

# Bootstrap CI：实际 − 预测（全部模型平均）
gap_boot <- t(sapply(seq_len(B_boot), function(b) {
  w      <- W[b, ]
  pred_b <- predict_indep(boot_single[b, , ], boot_n_single[b, ])
  sapply(2:3, function(kk) {
    idx <- which(n_instr == kk)
    wk  <- w[idx]
    sum((colMeans(Y[, idx, drop = FALSE]) - colMeans(pred_b[, idx, drop = FALSE])) * wk) / sum(wk)
  })
}))

print(data.frame(
  n_instructions = 2:3,
  gap_pp   = round(independence$gap_pp[independence$tier == "all"], 2),
  ci_lower = round(100 * apply(gap_boot, 2, quantile, 0.025), 2),
  ci_upper = round(100 * apply(gap_boot, 2, quantile, 0.975), 2)
))


# ----------------------------------------
# 3.3 EM：用全部 534 题估计指令层级成功率
# ----------------------------------------
#
# 要估的参数：p[m, f] = 模型 m 做对一条 f 类指令的概率。
#
# - 观察到的：整题结果 Y（全部通过 = 1）。
# - 缺失的：每一条指令各自是否通过。
# - 假设：同一题的各条指令互相独立（3.2 支持），整题通过概率 = 各条指令 p 相乘。
#
# EM 反复执行两步直到收敛：
#
# - **E 步**：整题通过 → 每条指令都通过；整题失败 → 第 j 条仍通过的概率 = p_j × (1 − 其他指令 p 相乘) / (1 − 全部 p 相乘)，即把失败按概率分摊给各条指令。
# - **M 步**：p[m, f] = 该类所有指令「预期通过数」÷ 该类指令数。
#
# 单一指令题没有歧义，会把 p 锚定住；多指令题通过分摊补充信息。为加快收敛，使用 SQUAREM 外插加速（每轮执行两次 EM 步，沿收敛方向外插后再执行一次 EM 步），收敛结果与一般 EM 相同。

# w = 每个 prompt 的权重（Bootstrap 中被抽到的次数）；p_init = 起始值
em_family_rates <- function(Y, meta, families, w = rep(1, ncol(Y)),
                            p_init = NULL, tol = 1e-7, max_iter = 3000) {
  inst_item <- match(meta$item_id, colnames(Y))               # 每条指令属于哪一题
  inst_fam  <- match(meta$instruction_family, families)       # 每条指令属于哪一类
  stopifnot(!anyNA(inst_item), !anyNA(inst_fam))

  item_pos <- match(inst_item, sort(unique(inst_item)))       # rowsum 结果的列对应
  w_inst   <- w[inst_item]                                    # 每条指令的权重 = 所属题目的权重
  n_fam    <- as.vector(tapply(w_inst, factor(inst_fam, levels = seq_along(families)), sum))
  fail     <- Y[, inst_item, drop = FALSE] == 0               # 模型 × 指令：所属题目失败

  # 一次 EM 步
  em_step <- function(p) {
    P_inst   <- p[, inst_fam, drop = FALSE]                   # 模型 × 指令
    log_prod <- rowsum(t(log(P_inst)), inst_item)             # 题 × 模型：log(全部通过概率)
    prod_all <- exp(t(log_prod))[, item_pos, drop = FALSE]    # 模型 × 指令：所属题全部通过的概率
    prod_oth <- prod_all / P_inst                             # 同题其他指令都通过的概率

    # E 步：每条指令实际通过的期望值
    EZ <- P_inst * (1 - prod_oth) / (1 - prod_all)
    EZ[!fail] <- 1

    # M 步：每个模型 × 类别的（加权）平均
    num   <- t(rowsum(t(sweep(EZ, 2, w_inst, "*")), inst_fam))
    p_new <- sweep(num, 2, n_fam, "/")
    pmin(pmax(unname(p_new), 1e-6), 1 - 1e-6)                 # 避免刚好 0 或 1
  }

  p <- if (is.null(p_init)) {
    matrix(0.8, nrow(Y), length(families))
  } else {
    unname(p_init)
  }

  # SQUAREM 加速
  n_eval <- 0
  converged <- FALSE
  for (it in seq_len(max_iter)) {
    p1 <- em_step(p)
    p2 <- em_step(p1)
    n_eval <- n_eval + 2
    if (max(abs(p2 - p1)) < tol) {
      p <- p2
      converged <- TRUE
      break
    }
    r <- p1 - p
    v <- p2 - 2 * p1 + p
    alpha <- if (sum(v^2) < 1e-20) -1 else min(-sqrt(sum(r^2)) / sqrt(sum(v^2)), -1)
    p_ext <- pmin(pmax(p - 2 * alpha * r + alpha^2 * v, 1e-6), 1 - 1e-6)
    p <- em_step(p_ext)
    n_eval <- n_eval + 1
  }

  dimnames(p) <- list(rownames(Y), families)
  list(p = p, n_eval = n_eval, converged = converged,
       n_fam = setNames(n_fam, families))
}


em_fit  <- em_family_rates(Y, ifeval_meta, families)
rate_em <- em_fit$p
cat("EM 步数：", em_fit$n_eval, "  是否收敛：", em_fit$converged, "\n")

# 配适检查：EM 预测的整题通过率 vs 实际通过率（依指令数）
pred_prompt <- exp(log(rate_em) %*% t(C_count))   # 模型 × 题
print(data.frame(
  n_instructions = 1:3,
  n_prompts = sapply(1:3, function(kk) sum(n_instr == kk)),
  observed  = sapply(1:3, function(kk) mean(Y[, n_instr == kk])),
  predicted = sapply(1:3, function(kk) mean(pred_prompt[, n_instr == kk]))
))

# 例子：deepseek-v3 的 keywords
if (ex %in% rownames(Y)) {
  print(round(c(single  = rate_single[ex, "keywords"],
          overlap = rate_overlap[ex, "keywords"],
          em      = rate_em[ex, "keywords"]), 3))
}

# 组合内模型的 EM 成功率
print(round(rate_em[panel_models, ], 2))


# ----------------------------------------
# 3.4 Bootstrap：EM 估计值的 95% CI
# ----------------------------------------
#
# 每一轮用 3.0 的同一组权重 W 重跑一次 EM（以原始估计值为起始值）。共 B_boot 轮。

t_start <- Sys.time()

boot_em <- array(NA_real_, dim = c(B_boot, nrow(Y), length(families)),
                 dimnames = list(NULL, rownames(Y), families))
boot_n_em <- matrix(NA_real_, B_boot, length(families),
                    dimnames = list(NULL, families))
em_converged <- logical(B_boot)

for (b in seq_len(B_boot)) {
  fit_b <- em_family_rates(Y, ifeval_meta, families, w = W[b, ], p_init = rate_em)
  boot_em[b, , ]  <- fit_b$p
  boot_n_em[b, ]  <- fit_b$n_fam
  em_converged[b] <- fit_b$converged
}

cat("Bootstrap 轮数：", B_boot, "  全部收敛：", all(em_converged),
    "  耗时：", round(as.numeric(difftime(Sys.time(), t_start, units = "mins")), 1), "分钟\n")


em_ci_lo <- apply(boot_em, c(2, 3), quantile, probs = 0.025)
em_ci_hi <- apply(boot_em, c(2, 3), quantile, probs = 0.975)

cell_em <- to_long(rate_em)
names(cell_em)[3] <- "rate"
cell_em$ci_lower <- as.vector(em_ci_lo)
cell_em$ci_upper <- as.vector(em_ci_hi)
cell_em$n_instructions <- as.vector(n_inst_fam[cell_em$family])

# 组合内模型：每一格的 EM 成功率与 95% CI
cell_em_panel <- subset(cell_em, model_name %in% panel_models)
cell_em_panel <- cell_em_panel[order(cell_em_panel$family, -cell_em_panel$rate), ]
print(cell_em_panel, digits = 3, row.names = FALSE)


# Part 2 的 family OR 衡量整题成功的调整后几率。以 OR 最低与最高的两类为对照，
# 用全部 prompt 的 EM 估计逐条指令的成功率。每轮内先相减，再取区间，保留配对关系。
# 这是对同一数据的描述性后续分析；95% 区间以所选的两类及模型面板为固定条件。
cat("\nPart 2 training-fit odds ratios for strict prompt success:\n")
print(family_odds[c(1L, nrow(family_odds)), ], row.names = FALSE)
gap_boot_pp <- 100 * (boot_em[, panel_models, low_or_family] -
                       boot_em[, panel_models, high_or_family])
gap_ci_pp <- apply(gap_boot_pp, 2, quantile, probs = c(0.025, 0.975))
family_contrast <- data.frame(
  model_name = panel_models,
  low_or_family = low_or_family,
  low_success_pct = 100 * rate_em[panel_models, low_or_family],
  low_ci_lower_pct = 100 * em_ci_lo[panel_models, low_or_family],
  low_ci_upper_pct = 100 * em_ci_hi[panel_models, low_or_family],
  high_or_family = high_or_family,
  high_success_pct = 100 * rate_em[panel_models, high_or_family],
  high_ci_lower_pct = 100 * em_ci_lo[panel_models, high_or_family],
  high_ci_upper_pct = 100 * em_ci_hi[panel_models, high_or_family],
  diff_pp = 100 * (rate_em[panel_models, low_or_family] - rate_em[panel_models, high_or_family]),
  diff_ci_lower_pp = gap_ci_pp[1, ],
  diff_ci_upper_pp = gap_ci_pp[2, ],
  row.names = NULL
)
cat("Part 3 EM instruction success (%), low-OR minus high-OR difference (pp),",
    "and paired 95% intervals conditional on selection:\n")
print(family_contrast, digits = 4, row.names = FALSE)

# ----------------------------------------
# 3.5 Heatmap：EM 成功率与相对强弱
# ----------------------------------------
#
# 原始版里强模型每一格都高，只会重现整体排名；相对强弱版扣掉「模型整体能力」与「类别整体难度」后，才看得出各模型的专长与弱点。

# 图表依 Part 2 的整题成功 OR 从低到高排列；EM 和 Ward 距离使用全部类别。
family_order  <- family_odds$family
family_labels <- setNames(
  paste0(family_order, " (n=", n_inst_fam[family_order], ")"),
  family_order
)

# 画 heatmap 用的长表：模型依整体准确率排序（最高在上）
heat_df <- function(mat) {
  d <- to_long(mat[panel_models, family_order, drop = FALSE])
  d$model_name <- factor(d$model_name, levels = rev(panel_models))
  d$family     <- factor(d$family, levels = family_order,
                         labels = family_labels[family_order])
  d
}


# ----------------------------------------
# Heatmap 1：EM 成功率
# ----------------------------------------

d_raw <- heat_df(rate_em)
thr   <- mean(range(d_raw$value))   # 深色格子用白字

p_heat_raw <- ggplot(d_raw, aes(x = family, y = model_name, fill = value)) +
  geom_tile(color = "white") +
  geom_text(aes(label = sprintf("%.2f", value), color = value > thr), size = 3) +
  scale_fill_gradient(low = "#F7FBFF", high = "#08306B",
                      limits = c(NA, 1), name = "Success") +
  scale_color_manual(values = c(`TRUE` = "white", `FALSE` = "black"),
                     guide = "none") +
  labs(
    title = "Instruction-level Success Rate by Family (EM, all prompts)",
    subtitle = "n = number of instructions; columns follow Part 2 prompt-success odds ratios (low to high)",
    x = NULL, y = NULL
  ) +
  heat_theme

print(p_heat_raw)


# ----------------------------------------
# Heatmap 2：相对强弱
# ----------------------------------------

rel_panel <- relative_strength(rate_em[panel_models, , drop = FALSE], n_inst_fam)
lim <- max(abs(rel_panel))

p_heat_rel <- ggplot(heat_df(rel_panel), aes(x = family, y = model_name, fill = value)) +
  geom_tile(color = "white") +
  geom_text(aes(label = sprintf("%+.1f", value)), size = 3) +
  scale_fill_gradient2(low = "#B2182B", mid = "white", high = "#2166AC",
                       midpoint = 0, limits = c(-lim, lim),
                       name = "Relative\n(logit)") +
  labs(
    title = "Relative Strength by Instruction Family (EM)",
    subtitle = "After removing overall model ability and family difficulty; blue = better than expected",
    x = NULL, y = NULL
  ) +
  heat_theme

print(p_heat_rel)


# ----------------------------------------
# 3.6 错误型态分群（Ward hierarchical clustering）
# ----------------------------------------
#
# 用每个模型在 9 类指令上的相对强弱向量（EM）分群。分群使用全部 122 个模型，较能看出整体结构。

rel_all <- relative_strength(rate_em, n_inst_fam)
d_all   <- dist(rel_all)
hc_all  <- hclust(d_all, method = "ward.D2")

# 用平均 silhouette 选群数 k（cluster 套件为 R 内建的 recommended package）
k_grid <- 2:8
sil_width <- sapply(k_grid, function(k) {
  mean(cluster::silhouette(cutree(hc_all, k), d_all)[, "sil_width"])
})
k_best <- k_grid[which.max(sil_width)]
print(data.frame(k = k_grid, avg_silhouette = round(sil_width, 3)))
cat("选择的群数 k =", k_best, "\n")

cl_all <- cutree(hc_all, k_best)


par(mar = c(14, 4, 3, 1))
plot(hc_all, hang = -1, cex = 0.5, xlab = "", sub = "",
     main = "Hierarchical Clustering of Relative Error Profiles (EM, all 122 models)")
rect.hclust(hc_all, k = k_best, border = seq_len(k_best) + 1)


# 每一群的平均相对强弱
cluster_profile <- aggregate(as.data.frame(rel_all),
                             by = list(cluster = cl_all), FUN = mean)
cluster_profile$n_models      <- as.vector(table(cl_all))
cluster_profile$mean_accuracy <- as.vector(tapply(overall_acc, cl_all, mean))
print(cluster_profile, digits = 2)

# 每一群有哪些模型
for (g in sort(unique(cl_all))) {
  cat("\nCluster", g, "(", sum(cl_all == g), "models ):\n")
  cat(strwrap(paste(names(cl_all)[cl_all == g], collapse = ", "), width = 100),
      sep = "\n")
}

# 群 × 类别 的 heatmap
prof_mat <- as.matrix(cluster_profile[, families])
rownames(prof_mat) <- paste0(
  "Cluster ", cluster_profile$cluster,
  " (n=", cluster_profile$n_models,
  ", acc=", sprintf("%.2f", cluster_profile$mean_accuracy), ")"
)
prof_df <- to_long(prof_mat)
prof_df$family <- factor(prof_df$family, levels = family_order)
lim_c <- max(abs(prof_df$value))

p_cluster <- ggplot(prof_df, aes(x = family, y = model_name, fill = value)) +
  geom_tile(color = "white") +
  geom_text(aes(label = sprintf("%+.1f", value)), size = 3.2) +
  scale_fill_gradient2(low = "#B2182B", mid = "white", high = "#2166AC",
                       midpoint = 0, limits = c(-lim_c, lim_c),
                       name = "Relative\n(logit)") +
  labs(title = "Average Relative Strength by Cluster (EM)", x = NULL, y = NULL) +
  heat_theme

print(p_cluster)


# 组合内模型的分群（相对强弱在组合内重新计算）
hc_panel <- hclust(dist(rel_panel), method = "ward.D2")
par(mar = c(12, 4, 3, 1))
plot(hc_panel, hang = -1, cex = 0.8, xlab = "", sub = "",
     main = "Clustering of Panel Models by Relative Error Profile (EM)")


# 分群稳定性：用 EM Bootstrap 的前 B_clust 轮重新分群，统计两两模型被分在同一群的频率
B_clust <- min(200, B_boot)
co_mat <- matrix(0, nrow(Y), nrow(Y), dimnames = list(rownames(Y), rownames(Y)))

for (b in seq_len(B_clust)) {
  rel_b  <- relative_strength(boot_em[b, , ], boot_n_em[b, ])
  cl_b   <- cutree(hclust(dist(rel_b), method = "ward.D2"), k_best)
  co_mat <- co_mat + outer(cl_b, cl_b, "==")
}
co_mat <- co_mat / B_clust

# 每一群内部的平均共同分群频率（越接近 1 越稳定）
cluster_stability <- sapply(sort(unique(cl_all)), function(g) {
  mem <- which(cl_all == g)
  if (length(mem) < 2) return(NA_real_)
  sub <- co_mat[mem, mem]
  mean(sub[upper.tri(sub)])
})

print(data.frame(
  cluster       = sort(unique(cl_all)),
  n_models      = as.vector(table(cl_all)),
  co_clustering = round(cluster_stability, 3)
))


# ----------------------------------------
# 3.7 检验「顶尖模型是否全面领先」（EM）
# ----------------------------------------
#

# ----------------------------------------
# (a) 各类指令下的名次与 Kendall's W
# ----------------------------------------
#
# W = 1 代表每一类指令的模型排名完全一致（全面领先）；越接近 0 代表各类排名越不一致。组合内模型多数接近满分，W 偏低有一部分来自抽样噪音。

# 各类指令下的组合内名次（1 = 最好）
rank_mat <- apply(-rate_em[panel_models, , drop = FALSE], 2, rank,
                  ties.method = "average")
rank_table <- data.frame(overall_rank = seq_along(panel_models),
                         rank_mat[, family_order], check.names = FALSE)
print(rank_table)

# Kendall's W（含 ties 校正）
kendall_w <- function(rate_mat) {
  R <- apply(-rate_mat, 2, rank, ties.method = "average")
  n <- nrow(R)
  m <- ncol(R)
  S <- sum((rowSums(R) - m * (n + 1) / 2)^2)
  ties <- sum(apply(R, 2, function(r) {
    tt <- table(r)
    sum(tt^3 - tt)
  }))
  12 * S / (m^2 * (n^3 - n) - m * ties)
}

kw_obs  <- kendall_w(rate_em[panel_models, , drop = FALSE])
kw_boot <- sapply(seq_len(B_boot), function(b) kendall_w(boot_em[b, panel_models, ]))

print(data.frame(
  set      = c("Panel models", "All 122 models"),
  W        = round(c(kw_obs, kendall_w(rate_em)), 3),
  ci_lower = c(round(quantile(kw_boot, 0.025), 3), NA),
  ci_upper = c(round(quantile(kw_boot, 0.975), 3), NA)
))


# ----------------------------------------
# (b) 排名反转：逐类比较组合内每一对模型
# ----------------------------------------
#
# 反转 = 整体名次较低的模型，在某一类指令上显著较强。共 105 对 × 9 类 = 945 个检验，用 BH（FDR）校正。

# Bootstrap 双尾 p 值
boot_p <- function(d) min(1, 2 * min(mean(d <= 0), mean(d >= 0)))

# 组合内每一对模型、每一类的 paired 差异检验
run_pair_tests <- function(rate_mat, boot_arr) {
  pair_idx <- t(combn(length(panel_models), 2))   # 第 1 列 = 整体名次较高的模型
  out <- vector("list", nrow(pair_idx) * length(families))
  k <- 0
  for (r in seq_len(nrow(pair_idx))) {
    a <- panel_models[pair_idx[r, 1]]
    b <- panel_models[pair_idx[r, 2]]
    for (f in families) {
      d <- boot_arr[, a, f] - boot_arr[, b, f]   # 同一轮内相减 = paired 差异
      k <- k + 1
      out[[k]] <- data.frame(
        higher_overall = a,
        lower_overall  = b,
        family         = f,
        diff           = rate_mat[a, f] - rate_mat[b, f],
        ci_lower       = unname(quantile(d, 0.025)),
        ci_upper       = unname(quantile(d, 0.975)),
        p_boot         = boot_p(d),
        stringsAsFactors = FALSE
      )
    }
  }
  res <- do.call(rbind, out)
  res$p_bh <- p.adjust(res$p_boot, method = "BH")
  res
}

summarize_pair_tests <- function(pt) {
  data.frame(
    result = c("检验数",
               "显著反转（未校正 p < 0.05）",
               "显著反转（BH 校正后）",
               "显著领先（BH 校正后）"),
    count  = c(nrow(pt),
               sum(pt$diff < 0 & pt$p_boot < 0.05),
               sum(pt$diff < 0 & pt$p_bh < 0.05),
               sum(pt$diff > 0 & pt$p_bh < 0.05))
  )
}

pair_tests <- run_pair_tests(rate_em, boot_em)
print(summarize_pair_tests(pair_tests))

# 未校正 p < 0.05 的反转（探索用）
rev_sig <- subset(pair_tests, diff < 0 & p_boot < 0.05)
print(rev_sig[order(rev_sig$p_boot), ], digits = 3, row.names = FALSE)


# ----------------------------------------
# (c) 第 1 名是否每一类都领先
# ----------------------------------------

top1   <- panel_models[1]
vs_top <- subset(pair_tests, higher_overall == top1)
vs_top$sig <- ifelse(vs_top$p_bh < 0.05, "**",
                     ifelse(vs_top$p_boot < 0.05, "*", ""))
vs_top$lower_overall <- factor(vs_top$lower_overall, levels = rev(panel_models[-1]))
vs_top$family <- factor(vs_top$family, levels = family_order,
                        labels = family_labels[family_order])

p_vs_top <- ggplot(vs_top, aes(x = family, y = lower_overall, fill = 100 * diff)) +
  geom_tile(color = "white") +
  geom_text(aes(label = paste0(sprintf("%.0f", 100 * diff), sig)), size = 3) +
  scale_fill_gradient2(low = "#B2182B", mid = "white", high = "#2166AC",
                       midpoint = 0, name = "Top-1 minus\nmodel (pp)") +
  labs(
    title = paste("Does", top1, "lead in every family? (EM)"),
    subtitle = "Positive = top-1 better;  * p < 0.05 (unadjusted);  ** BH-adjusted p < 0.05",
    x = NULL, y = NULL
  ) +
  heat_theme

print(p_vs_top)


# ----------------------------------------
# 3.8 验证：与单一指令版、重叠版比较
# ----------------------------------------
#
# - **单一指令版**：不需要独立假设，但只用 305 题。若与 EM 结论一致，代表 EM 的假设没有扭曲结果。
# - **重叠版**：用全部题目但有失败传染，用来展示若不处理归因问题会差多少。

# 每一类：三种版本的平均成功率，以及与 EM 的相关（跨 122 个模型）
compare_versions <- data.frame(
  family         = families,
  single         = colMeans(rate_single),
  overlap        = colMeans(rate_overlap),
  em             = colMeans(rate_em),
  cor_single_em  = sapply(families, function(f) cor(rate_single[, f], rate_em[, f])),
  cor_overlap_em = sapply(families, function(f) cor(rate_overlap[, f], rate_em[, f])),
  row.names = NULL
)
print(compare_versions, digits = 3, row.names = FALSE)

# 相对强弱的一致性（全部模型 × 类别）
rel_all_single  <- relative_strength(rate_single, n_single)
rel_all_overlap <- relative_strength(rate_overlap, n_overlap)
print(data.frame(
  comparison  = c("single vs EM", "overlap vs EM"),
  cor_relative_strength = round(c(cor(as.vector(rel_all_single), as.vector(rel_all)),
                                  cor(as.vector(rel_all_overlap), as.vector(rel_all))), 3)
))

# CI 宽度（组合内模型平均，百分点）
# 注意：单一指令版在 100% 的格子会出现宽度为 0 的退化 CI
ci_lo_single <- apply(boot_single, c(2, 3), quantile, probs = 0.025)
ci_hi_single <- apply(boot_single, c(2, 3), quantile, probs = 0.975)
print(data.frame(
  family         = families,
  ci_width_single_pp = round(100 * colMeans((ci_hi_single - ci_lo_single)[panel_models, , drop = FALSE]), 2),
  ci_width_em_pp     = round(100 * colMeans((em_ci_hi - em_ci_lo)[panel_models, , drop = FALSE]), 2),
  row.names = NULL
))


# 分群一致性：用单一指令版 / 重叠版重做分群，与 EM 版比较（同样的 k）
cl_single  <- cutree(hclust(dist(rel_all_single), method = "ward.D2"), k_best)
cl_overlap <- cutree(hclust(dist(rel_all_overlap), method = "ward.D2"), k_best)

cat("EM vs 单一指令版：\n")
print(table(EM = cl_all, Single = cl_single))
cat("\nEM vs 重叠版：\n")
print(table(EM = cl_all, Overlap = cl_overlap))

print(data.frame(
  comparison = c("EM vs single", "EM vs overlap"),
  ARI = round(c(adj_rand(cl_all, cl_single), adj_rand(cl_all, cl_overlap)), 3)
))


# 「是否全面领先」的结论：单一指令版重做一次排名反转检验
pair_tests_single <- run_pair_tests(rate_single, boot_single)
print(merge(
  setNames(summarize_pair_tests(pair_tests), c("result", "EM")),
  setNames(summarize_pair_tests(pair_tests_single), c("result", "Single")),
  by = "result", sort = FALSE
))


# ----------------------------------------
# 3.9 资料品质检查与敏感度分析
# ----------------------------------------
#
# 找出「整体准确率 ≥ 0.75，但某一种指令 ≤ 20%」的情况。很多强模型同时在同一种指令上几乎全错，比较可能是评测流程的问题。

# 单一指令 prompt，在 instruction_id 层级计算成功率
meta_single <- subset(ifeval_meta, item_id %in% item_ids[is_single])
iid_items   <- split(match(meta_single$item_id, item_ids), meta_single$instruction_id)
rate_iid    <- sapply(iid_items, function(idx) rowMeans(Y[, idx, drop = FALSE]))  # 模型 × instruction_id
n_iid       <- sapply(iid_items, length)

strong <- overall_acc >= 0.75

anomaly <- data.frame(
  instruction_id       = colnames(rate_iid),
  n_prompts            = n_iid,
  n_strong_models      = sum(strong),
  n_strong_models_le20 = colSums(rate_iid[strong, , drop = FALSE] <= 0.2),
  row.names = NULL
)
anomaly <- anomaly[anomaly$n_prompts >= 5 & anomaly$n_strong_models_le20 > 0, ]
anomaly <- anomaly[order(-anomaly$n_strong_models_le20), ]
print(anomaly, row.names = FALSE)

if (nrow(anomaly) > 0) {
  worst   <- anomaly$instruction_id[1]
  flagged <- rownames(rate_iid)[strong & rate_iid[, worst] <= 0.2]
  cat("\n最可疑的指令：", worst, "\n")
  print(data.frame(
    model       = flagged,
    overall_acc = round(overall_acc[flagged], 3),
    rate        = round(rate_iid[flagged, worst], 2),
    row.names   = NULL
  ))
  cat("\n示例 prompt：\n")
  cat(strwrap(meta_single$prompt[meta_single$instruction_id == worst][1], width = 100),
      sep = "\n")
}


# ----------------------------------------
# 敏感度分析：排除可疑指令后重做 EM 与分群
# ----------------------------------------
#
# 可疑指令所在 prompt 的整题结果仍受它影响，所以排除「含有该指令的整个 prompt」，再重跑 EM 与分群，看分群结构是否改变。

sus_id    <- "change_case:english_capital"
sus_items <- unique(ifeval_meta$item_id[ifeval_meta$instruction_id == sus_id])
keep      <- setdiff(item_ids, sus_items)
meta_keep <- subset(ifeval_meta, item_id %in% keep)
cat("排除", length(sus_items), "个 prompt，剩下", length(keep), "个\n")

em_keep  <- em_family_rates(Y[, keep], meta_keep, families)
n_keep   <- setNames(as.vector(table(factor(meta_keep$instruction_family, levels = families))),
                     families)
rel_keep <- relative_strength(em_keep$p, n_keep)
d_keep   <- dist(rel_keep)
hc_keep  <- hclust(d_keep, method = "ward.D2")

# 排除后的最佳群数
sil_keep <- sapply(k_grid, function(k) {
  mean(cluster::silhouette(cutree(hc_keep, k), d_keep)[, "sil_width"])
})
print(data.frame(k = k_grid, avg_silhouette = round(sil_keep, 3)))

# 用相同的 k 比较分群
cl_keep <- cutree(hc_keep, k_best)
print(table(Main = cl_all, Excluded = cl_keep))
cat("ARI（主分析 vs 排除可疑指令）：", round(adj_rand(cl_all, cl_keep), 3), "\n")

# 排除后每一群的平均相对强弱
profile_keep <- aggregate(as.data.frame(rel_keep), by = list(cluster = cl_keep), FUN = mean)
profile_keep$n_models <- as.vector(table(cl_keep))
print(profile_keep, digits = 2)


# ----------------------------------------
# 附录 A：k-means 与 Ward 分群比较
# ----------------------------------------
#
# Ward 与 k-means 的目标相同（群内平方和最小），差别在找解的方式：Ward 由下往上逐步合并、结果固定且有树状图；k-means 需先指定 k、结果与起始值有关（用多组起始值缓解）。这里用相同的 k 比较两者的分群结果。

set.seed(2026)
km <- kmeans(rel_all, centers = k_best, nstart = 50)

# 群内平方和
wss <- function(X, cl) sum(sapply(unique(cl), function(g) {
  Xg <- X[cl == g, , drop = FALSE]
  sum(sweep(Xg, 2, colMeans(Xg))^2)
}))

print(data.frame(
  method = c("Ward", "k-means"),
  within_SS = round(c(wss(rel_all, cl_all), km$tot.withinss), 1)
))

print(table(Ward = cl_all, KMeans = km$cluster))
cat("ARI（Ward vs k-means）：", round(adj_rand(cl_all, km$cluster), 3), "\n")

# 分到不同群的模型（每个 k-means 群对应到重叠最多的 Ward 群）
map <- apply(table(km$cluster, cl_all), 1, which.max)   # 名称 = k-means 群，值 = Ward 群
mapped <- map[as.character(km$cluster)]
diff_models <- names(cl_all)[mapped != cl_all]
print(data.frame(
  model   = diff_models,
  ward    = cl_all[diff_models],
  kmeans  = km$cluster[diff_models],
  row.names = NULL
))


} # Part 3

# Part 4. Bayesian hierarchical logistic model, odds ratios, and comparison with Part 2
if ("4" %in% run_parts) {
#
# 可以单独拟合；Part 2 的 CSV 提供类别 OR 对照，若在同一会话执行 Part 3，4.6 也对照 rel_panel。
# 需要的套件：brms（需要 Stan 工具链：rstan 或 cmdstanr）、ggplot2、bayesplot
#
# 模型（与 Final Project (Stage 4 OR corrected).R 相同）：
#   success ~ 1 + family_* + prompt_words_z
#             + (1 + family_* || model_name) + (1 | item_id)
#   前 15 名模型 × 534 题；constraint_count 不进入模型（与 family_* 高度共线，与 Part 2 notebook 一致）
#################################################################################################

library(brms)
library(ggplot2)
library(bayesplot)

# ----------------------------------------
# 4.0 资料与设定
# ----------------------------------------

ifeval_meta       <- read.csv("Data/openeval_item_instruction_metadata_long.csv")
ifeval_binary     <- read.csv("Data/openeval_ifeval_only_binary_matrix.csv")
ifeval_meta_total <- read.csv("ifeval_merged_analysis.csv")

families <- sort(unique(ifeval_meta$instruction_family))
fam_cols <- paste0("family_", families)
comparison_features <- c(fam_cols, "prompt_words")
or_part2 <- setNames(rep(NA_real_, length(comparison_features)), comparison_features)
if (file.exists("part2_odds_ratios.csv")) {
  or_part2 <- read_part2_odds(families)
} else {
  message("Run Part 2 to include the logistic family odds ratios in the Part 4 comparison.")
}
# panel_models：观察准确率前 15 名（与 Part 1 的 stability_sorted[1:15] 相同）
if (!exists("panel_models")) {
  acc <- rowMeans(as.matrix(ifeval_binary[, -1]))
  panel_models <- as.character(ifeval_binary$model_name[order(acc, decreasing = TRUE)][1:15])
}
print(panel_models)


# ----------------------------------------
# 4.1 整理数据：每行 = 一个模型在一道 prompt 上的结果
# ----------------------------------------

d4 <- subset(ifeval_meta_total, model_name %in% panel_models)
d4$n_instr <- d4$constraint_count            # 只在 4.6 的 PPC 中用来分组，不进入模型

# prompt_words：与 Part 2 notebook 相同（prompt.str.split().str.len()，以空白分隔的词数）
# 标准化与 StandardScaler 相同：减均值、除以总体标准差（分母 n）
d4$prompt_words   <- lengths(regmatches(d4$prompt, gregexpr("[^[:space:]]+", d4$prompt)))
pw_mean           <- mean(d4$prompt_words)
pw_sd             <- sqrt(mean((d4$prompt_words - pw_mean)^2))
d4$prompt_words_z <- (d4$prompt_words - pw_mean) / pw_sd

stopifnot(all(fam_cols %in% names(d4)), all(d4$success %in% c(0, 1)))
cat("观测数：", nrow(d4), "（", length(unique(d4$model_name)), "个模型 ×",
    length(unique(d4$item_id)), "题）\n")


# ----------------------------------------
# 4.2 拟合模型
# ----------------------------------------
# (1 + 类别 || model_name)：每个模型有自己的截距与各类斜率，随机效应彼此不相关（15 个模型估不稳相关矩阵）
# (1 | item_id)          ：prompt 随机效应
# file_refit = "on_change"：公式或数据改变时自动重新拟合，否则直接读取 .rds

fam_terms <- paste(fam_cols, collapse = " + ")
form4 <- bf(as.formula(paste0(
  "success ~ 1 + ", fam_terms, " + prompt_words_z",
  " + (1 + ", fam_terms, " || model_name) + (1 | item_id)"
)))

prior4 <- c(
  prior(normal(0, 2.5), class = "Intercept"),
  prior(normal(0, 2.5), class = "b"),
  prior(normal(0, 1),   class = "sd")      # 随机效应标准差：半正态先验
)

fit4 <- brm(
  form4, data = d4, family = bernoulli(), prior = prior4,
  chains = 4, iter = 2000, warmup = 1000, cores = 4, seed = 2026,
  control = list(adapt_delta = 0.95),
  file = "stage4_fit_merged_pw", file_refit = "on_change"
  # , backend = "cmdstanr"               # 若 rstan 在 Windows 上有问题，可改用 cmdstanr
)


# ----------------------------------------
# 4.3 收敛诊断
# ----------------------------------------
# 标准：所有参数 R-hat < 1.01；有效样本比例不要太低；没有 divergent transitions
# 用 posterior 套件计算诊断指标，避免 rhat() / neff_ratio() 被其他套件遮盖
draws4   <- posterior::as_draws_array(fit4)
diag4    <- posterior::summarise_draws(draws4, "rhat", "ess_bulk", "ess_tail")
n_draws  <- posterior::ndraws(draws4)

rhat_all <- diag4$rhat
neff_all <- diag4$ess_bulk / n_draws          # 有效样本比例
np4      <- brms::nuts_params(fit4)
n_div    <- sum(np4$Value[np4$Parameter == "divergent__"])

# 列出 R-hat 最大的几个参数，方便检查
print(head(diag4[order(-diag4$rhat), ], 10))


cat("最大 R-hat：", round(max(rhat_all, na.rm = TRUE), 3), "\n")
cat("最小有效样本比例：", round(min(neff_all, na.rm = TRUE), 3), "\n")
cat("divergent transitions：", n_div, "\n")

# MCMC 轨迹图与后验密度：4 条链应充分混合、彼此重叠，看不出趋势
# MCMC 轨迹图与后验密度：4 条链应充分混合、彼此重叠，看不出趋势
mcmc_vars <- c("b_family_change_case", "b_family_language",
               "sd_model_name__family_change_case", "sd_model_name__family_language")
bayesplot::color_scheme_set("brewer-Set1")
print(mcmc_plot(fit4, type = "trace",        variable = mcmc_vars, facet_args = list(ncol = 2)))
print(mcmc_plot(fit4, type = "dens_overlay", variable = mcmc_vars, facet_args = list(ncol = 2)))


# ---------------------------------------

# ----------------------------------------
# 4.4 Odds ratio：后验摘要与 Part 2 对照
# ----------------------------------------
#
# family_*：含有该类指令 vs 不含时，成功几率的倍数（其他类别与模型固定）
# prompt_words：prompt 词数每增加 1 个标准差，成功几率的倍数
#
# 计算方式（与原版的差别）：
# 1. 对每个 MCMC 抽样计算 OR，再取后验中位数与 2.5% / 97.5% 分位数
#    （原版用 exp(后验均值 β)，但 exp(E[β]) ≠ E[exp(β)]）
# 2. 本模型有 prompt 随机效应，β 是「同一道题内」的条件 OR；Part 2 没有，是对所有题平均的边际 OR。
#    为了与 Part 2 放在同一尺度，换算为近似边际 OR：β_marg = β / sqrt(1 + c² σ_u²)，c = 16√3 / (15π)
# 3. 按特征名匹配 Part 2 以训练集估计的类别 OR 和标准化 prompt 词数 OR。
or_terms  <- c(fam_cols, "prompt_words_z")
or_labels <- c(families, "prompt_words (per SD)")

beta_draws <- unclass(as_draws_matrix(fit4, variable = paste0("b_", or_terms)))
beta_draws <- beta_draws[, paste0("b_", or_terms), drop = FALSE]
sigma_u    <- as.vector(unclass(as_draws_matrix(fit4, variable = "sd_item_id__Intercept")))

c2       <- (16 * sqrt(3) / (15 * pi))^2                                  # ≈ 0.346
or_draws <- exp(sweep(beta_draws, 1, 1 / sqrt(1 + c2 * sigma_u^2), "*"))  # 每个抽样的边际 OR

or_bayes <- data.frame(
  family    = or_labels,
  OR        = apply(or_draws, 2, median),
  OR_lower  = apply(or_draws, 2, quantile, 0.025),
  OR_upper  = apply(or_draws, 2, quantile, 0.975),
  OR_part2  = unname(or_part2[comparison_features]),
  row.names = NULL
)
or_bayes <- or_bayes[order(or_bayes$OR), ]
print(or_bayes, digits = 3, row.names = FALSE)

p_or <- ggplot(or_bayes, aes(y = factor(family, levels = family))) +
  geom_vline(xintercept = 1, linetype = "dashed") +
  geom_segment(aes(x = OR_lower, xend = OR_upper, yend = factor(family, levels = family)),
               color = "#2C7FB8", linewidth = 1.2) +
  geom_point(aes(x = OR,        color = "Part 4 Bayesian (top 15)",     shape = "Part 4 Bayesian (top 15)"),     size = 2.8) +
  geom_point(aes(x = OR_part2, color = "Part 2 logistic (122 models)", shape = "Part 2 logistic (122 models)"), size = 2.8, na.rm = TRUE) +
  scale_color_manual(name = NULL, values = c("Part 4 Bayesian (top 15)"     = "#D95F02",
                                             "Part 2 logistic (122 models)" = "black")) +
  scale_shape_manual(name = NULL, values = c("Part 4 Bayesian (top 15)"     = 16,
                                             "Part 2 logistic (122 models)" = 18)) +
  scale_x_log10() +
  labs(title = "Posterior Odds Ratios by Instruction Family (Bayesian, top 15 models)",
       subtitle = "Point = posterior median (marginal scale); bar = 95% credible interval",
       x = "Odds ratio (log scale)", y = NULL) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "bottom")
print(p_or)


# ----------------------------------------
# 4.6 模型专长：σ_f 与 γ_mf
# ----------------------------------------
# σ_f：各模型在第 f 类上的差异有多大；γ_mf：模型 m 在第 f 类上的偏差（95% CrI 不含 0 才算有证据）

vc <- VarCorr(fit4)$model_name$sd
sigma_tab <- data.frame(term = rownames(vc), sd = vc[, "Estimate"],
                        sd_lower = vc[, "Q2.5"], sd_upper = vc[, "Q97.5"], row.names = NULL)
print(sigma_tab, digits = 3, row.names = FALSE)

re <- ranef(fit4)$model_name
gamma_tab <- do.call(rbind, lapply(fam_cols, function(fc) {
  data.frame(model = dimnames(re)[[1]], family = sub("^family_", "", fc),
             gamma = re[, "Estimate", fc], lower = re[, "Q2.5", fc], upper = re[, "Q97.5", fc],
             row.names = NULL)
}))
gamma_tab$credible <- gamma_tab$lower > 0 | gamma_tab$upper < 0
cat("\n可信区间不含 0 的「模型 × 类别」偏差：", sum(gamma_tab$credible), "/", nrow(gamma_tab), "\n")
print(subset(gamma_tab, credible), digits = 3, row.names = FALSE)

# 若已执行 Part 3，与相对强弱 rel_panel 对照
if (exists("rel_panel")) {
  gamma_mat <- tapply(gamma_tab$gamma, list(gamma_tab$model, gamma_tab$family), identity)
  gamma_mat <- gamma_mat[panel_models, families]
  cat("γ 与 Part 3 相对强弱的相关：",
      round(cor(as.vector(gamma_mat), as.vector(rel_panel[panel_models, families])), 3), "\n")
}

fam_lv <- if (exists("family_order")) family_order else families
gamma_tab$model  <- factor(gamma_tab$model, levels = rev(panel_models))
gamma_tab$family <- factor(gamma_tab$family, levels = fam_lv)
lim_g <- max(abs(gamma_tab$gamma))

p_gamma <- ggplot(gamma_tab, aes(x = family, y = model, fill = gamma)) +
  geom_tile(color = "white") +
  geom_text(aes(label = paste0(sprintf("%+.1f", gamma), ifelse(credible, "*", ""))), size = 3) +
  scale_fill_gradient2(low = "#B2182B", mid = "white", high = "#2166AC",
                       midpoint = 0, limits = c(-lim_g, lim_g), name = "γ (logit)") +
  labs(title = "Model-specific Deviations by Family (Bayesian partial pooling)",
       subtitle = "* = 95% credible interval excludes 0", x = NULL, y = NULL) +
  theme_minimal(base_size = 11) +
  theme(axis.text.x = element_text(angle = 35, hjust = 1), panel.grid = element_blank())
print(p_gamma)


# ----------------------------------------
# 4.7 后验预测检验（PPC）
# ----------------------------------------
# 500 份模拟资料；ppp = 模拟值 ≥ 实际值的比例，接近 0 或 1 表示模型无法重现该特征

set.seed(2026)
yrep <- posterior_predict(fit4, ndraws = 500)

ppc_stats <- function(y) {
  c(
    setNames(as.vector(tapply(y, d4$model_name, mean)[panel_models]),
             paste0("model: ", panel_models)),
    setNames(sapply(fam_cols, function(fc) mean(y[d4[[fc]] == 1])),
             paste0("family: ", families)),
    setNames(as.vector(tapply(y, d4$n_instr, mean)),
             paste0("n_instructions = ", sort(unique(d4$n_instr)))),
    "prompts failed by all 15 models" = sum(tapply(y, d4$item_id, max) == 0)
  )
}

T_obs <- ppc_stats(d4$success)
T_rep <- t(apply(yrep, 1, ppc_stats))

ppc_tab <- data.frame(
  statistic = names(T_obs),
  observed  = T_obs,
  rep_mean  = colMeans(T_rep),
  rep_lower = apply(T_rep, 2, quantile, 0.025),
  rep_upper = apply(T_rep, 2, quantile, 0.975),
  ppp       = colMeans(T_rep >= matrix(T_obs, nrow(T_rep), length(T_obs), byrow = TRUE)),
  row.names = NULL
)
print(ppc_tab, digits = 3, row.names = FALSE)
# 只显示最关键的 3 行：依指令数的通过率
print(subset(ppc_tab, grepl("^n_instructions", statistic)), digits = 3, row.names = FALSE)

# 其余统计量用一句话总结：ppp 落在 0.05–0.95 之间 = 没有明显失配
cat("其余统计量 ppp 都在 0.05–0.95 之间：",
    all(ppc_tab$ppp > 0.05 & ppc_tab$ppp < 0.95), "\n")
ppc_plot <- subset(ppc_tab, grepl("^family|^n_instructions", statistic))
ppc_plot$statistic <- factor(ppc_plot$statistic, levels = rev(ppc_plot$statistic))

p_ppc <- ggplot(ppc_plot, aes(y = statistic)) +
  geom_segment(aes(x = rep_lower, xend = rep_upper, yend = statistic), color = "grey60", linewidth = 2) +
  geom_point(aes(x = rep_mean), color = "grey30", size = 2) +
  geom_point(aes(x = observed), color = "#D95F02", size = 3, shape = 18) +
  labs(title = "Posterior Predictive Checks (500 replicated datasets)",
       subtitle = "Grey bar = 95% of replicated values; dark dot = replicated mean; orange diamond = observed",
       x = "Pass rate", y = NULL) +
  theme_minimal(base_size = 12)
print(p_ppc)
} # Part 4
