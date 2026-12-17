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

### 7. Assess rank stability for the top 15 models by observed accuracy

# The columns of boot_result$t must follow the model order used for bootstrapping.
# Assume the bootstrap used the original row order of ifeval_binary.
bootstrap_model_names <- as.character(ifeval_binary$model_name)

# Check model counts and names to prevent mismatches
stopifnot(
  ncol(boot_result$t) == length(bootstrap_model_names),
  !anyNA(bootstrap_model_names),
  !anyDuplicated(bootstrap_model_names),
  !anyDuplicated(as.character(stability$model_name)),
  !anyNA(boot_result$t)
)

# Rank all models by decreasing accuracy in each bootstrap replicate
# Rows are bootstrap replicates and columns are models
bootstrap_ranks <- t(apply(
  boot_result$t,
  1,
  function(x) rank(-x, ties.method = "average")
))

# Match models in stability to the bootstrap results by name
model_index <- match(
  as.character(stability$model_name),
  bootstrap_model_names
)

stopifnot(!anyNA(model_index))

# Add the mean rank and frequency of finishing in the top 15
# Match by name so the assignments remain correct even if stability was sorted
stability$mean_rank <-
  colMeans(bootstrap_ranks)[model_index]

stability$top15_frequency_pct <-
  100 * colMeans(bootstrap_ranks <= 15)[model_index]

# Sort and select the top 15 after computing all metrics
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
# Place the most accurate model at the top of the plot
stability_first_15$model_name <- factor(
  as.character(stability_first_15$model_name),
  levels = rev(as.character(stability_first_15$model_name))
)

# Common theme for all three plots
plot_theme <- theme_minimal(base_size = 12) +
  theme(
    panel.grid.major.y = element_blank(),
    plot.title = element_text(hjust = 0.5),
    plot.subtitle = element_text(hjust = 0.5)
  )


#### Plot 1 — Accuracy and 95% bootstrap confidence intervals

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


#### Plot 2 — Bootstrap standard errors in percentage points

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


#### Plot 3 — Frequency of ranking in the top 15 across bootstrap replicates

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

#### Plot 4 — Gaps between adjacent ranks (thick lines for 95% intervals, thin lines for Bonferroni intervals)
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

# Stage 2: Subgroup Heterogeneity and Error-Profile Clustering
# Run independently or reuse the Stage 1 bootstrap samples if boot_result exists

# ============================================================
# Setup for running Stage 2 independently
# ============================================================

library(ggplot2)
library(boot)
ifeval_meta   <- read.csv("Data/openeval_item_instruction_metadata_long.csv")
ifeval_binary <- read.csv("Data/openeval_ifeval_only_binary_matrix.csv")

# Stage 2 uses stability_sorted from Stage 1, which lists models by observed accuracy
stability_sorted <- data.frame(
  model_name   = as.character(ifeval_binary$model_name),
  accuracy_pct = 100 * rowMeans(ifeval_binary[, 2:535])
)
stability_sorted <- stability_sorted[order(stability_sorted$accuracy_pct, decreasing = TRUE), ]


# ============================================================
# Part 3. Stage 2 — Heterogeneity across categories and clustering of error patterns
# ============================================================
#
# Do the top models lead in every instruction category, or does each have distinct strengths and weaknesses?
#
# Analysis plan
#
# 1. **Problem (3.1)** — We observe only whether a prompt passes all instructions. When a prompt with multiple instructions fails, we cannot tell which instruction failed. Counting the failure in every category can penalize unrelated categories in the same prompt.
# 2. **Check the assumption (3.2)** — Test whether instructions within a prompt are approximately independent.
# 3. **Method (3.3–3.4)** — Assuming independence, use EM to assign failures probabilistically to individual instructions. Estimate instruction success rates by model and category from all 534 prompts and quantify uncertainty with a paired cluster bootstrap.
# 4. **Analysis (3.5–3.7)** — Use EM estimates to create heatmaps, cluster error patterns and test whether the leading models dominate every category.
# 5. **Validation (3.8–3.9)** — Compare with the single-instruction approach (no independence assumption) and the overlapping approach (failure spillover). Check how outliers affect the conclusions.
# 6. **Appendix A** — Use k-means to assess sensitivity to the clustering algorithm.
#

# ----------------------------------------
# 3.0 Data preparation, sampling settings and helper functions
# ----------------------------------------

# By default, Stage 2 uses the same panel as Stage 1 (top 15 by observed accuracy)
# Change only this line to select a different panel
panel_models <- as.character(stability_sorted$model_name[1:15])

# Binary matrix with one row per model and one column per prompt
Y <- as.matrix(ifeval_binary[, 2:535])
rownames(Y) <- as.character(ifeval_binary$model_name)
item_ids <- colnames(Y)
stopifnot(all(panel_models %in% rownames(Y)))

# Number of instructions per prompt
n_instr <- as.integer(table(ifeval_meta$item_id)[item_ids])
names(n_instr) <- item_ids
is_single <- n_instr == 1

families <- sort(unique(ifeval_meta$instruction_family))

# Logical prompt-by-category membership matrix (count each category only once per prompt)
item_family <- unique(ifeval_meta[, c("item_id", "instruction_family")])
Z <- unclass(table(
  factor(item_family$item_id, levels = item_ids),
  factor(item_family$instruction_family, levels = families)
)) > 0
stopifnot(identical(rownames(Z), item_ids))

# Instruction counts by prompt and category (two keywords instructions count as two)
C_count <- unclass(table(
  factor(ifeval_meta$item_id, levels = item_ids),
  factor(ifeval_meta$instruction_family, levels = families)
))

# Column indices of prompts in each category
items_single  <- lapply(families, function(f) which(Z[, f] & is_single))
items_overlap <- lapply(families, function(f) which(Z[, f]))
names(items_single)  <- families
names(items_overlap) <- families

n_single   <- sapply(items_single, length)    # Number of single-instruction prompts
n_overlap  <- sapply(items_overlap, length)   # Number of prompts containing this category
n_inst_fam <- colSums(C_count)                # Total instructions in this category for EM

n_table <- data.frame(
  family         = families,
  n_single       = as.vector(n_single),
  n_overlap      = as.vector(n_overlap),
  n_instructions = as.vector(n_inst_fam)
)
n_table[order(-n_table$n_instructions), ]


# Success rates by model and category. Each prompt weight w is its bootstrap multiplicity.
family_rates <- function(Y, items_list, w = rep(1, ncol(Y))) {
  out <- sapply(items_list, function(idx) {
    as.vector(Y[, idx, drop = FALSE] %*% w[idx]) / sum(w[idx])
  })
  rownames(out) <- rownames(Y)
  out
}

# Reshape from wide to long format
to_long <- function(mat) {
  data.frame(
    model_name = rep(rownames(mat), times = ncol(mat)),
    family     = rep(colnames(mat), each = nrow(mat)),
    value      = as.vector(mat),
    stringsAsFactors = FALSE
  )
}

# Relative strength is the empirical logit after removing model means (ability) and category means (difficulty)
# Positive values indicate better performance than expected in this category and negative values indicate worse performance
relative_strength <- function(rate, n_vec) {
  n_mat <- matrix(n_vec[colnames(rate)], nrow(rate), ncol(rate), byrow = TRUE)
  succ  <- rate * n_mat
  L <- log((succ + 0.5) / (n_mat - succ + 0.5))   # Add 0.5 to avoid infinite logits at 0% and 100%
  L <- sweep(L, 1, rowMeans(L))                   # Subtract model means
  L <- sweep(L, 2, colMeans(L))                   # Subtract category means
  L
}

# The adjusted Rand index measures agreement between clusterings (1 for perfect agreement, 0 for chance agreement)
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


# Paired bootstrap sampling uses the same resampled prompts for every model and category
# Each row of W gives the number of times each prompt was drawn in one bootstrap replicate
# Reuse the Stage 1 draws when available so both stages use the same bootstrap samples
B_boot <- 1000

if (exists("boot_result")) {
  W <- boot::boot.array(boot_result)
  W <- W[seq_len(min(B_boot, nrow(W))), , drop = FALSE]
  cat("沿用 Stage 1 的 Bootstrap 重抽样\n")
} else {
  set.seed(2026)
  W <- t(rmultinom(B_boot, size = ncol(Y), prob = rep(1 / ncol(Y), ncol(Y))))
  cat("Stage 1 未执行，另行重抽样（seed = 2026）\n")
}
B_boot <- nrow(W)
stopifnot(ncol(W) == ncol(Y))

# Fast single-instruction bootstrap for Sections 3.2 and 3.8
boot_single <- array(NA_real_, dim = c(B_boot, nrow(Y), length(families)),
                     dimnames = list(NULL, rownames(Y), families))
boot_n_single <- matrix(NA_real_, B_boot, length(families),
                        dimnames = list(NULL, families))
for (f in families) {
  idx <- items_single[[f]]
  num <- W[, idx, drop = FALSE] %*% t(Y[, idx, drop = FALSE])   # B rows by number of models
  den <- rowSums(W[, idx, drop = FALSE])
  boot_single[, , f]  <- num / den
  boot_n_single[, f]  <- den
}
stopifnot(!anyNA(boot_single))


# ----------------------------------------
# 3.1 The problem of failure spillover
# ----------------------------------------
#
# The single-instruction approach gives unambiguous attribution for only 305 prompts. The overlapping approach uses all prompts containing each category but also counts failures caused by other instructions in the same prompt.

rate_single  <- family_rates(Y, items_single)
rate_overlap <- family_rates(Y, items_overlap)

# Mean success rate across all 122 models for each category
contagion <- data.frame(
  family            = families,
  multi_share       = sapply(items_overlap, function(idx) mean(n_instr[idx] > 1)),
  single            = colMeans(rate_single),
  overlap           = colMeans(rate_overlap),
  diff_pp           = 100 * colMeans(rate_overlap - rate_single),
  row.names = NULL
)
print(contagion[order(contagion$diff_pp), ], digits = 3, row.names = FALSE)

# Example for deepseek-v3 on keywords, split by whether the prompt also includes change_case
ex <- "deepseek-v3"
if (ex %in% rownames(Y)) {
  kw      <- which(Z[, "keywords"])
  kw_cc   <- kw[Z[kw, "change_case"]]
  kw_nocc <- kw[!Z[kw, "change_case"]]
  data.frame(
    subset       = c("只有 keywords（单一指令）", "keywords，无 change_case",
                     "keywords + change_case", "全部含 keywords（重叠版）"),
    n_prompts    = c(length(items_single$keywords), length(kw_nocc), length(kw_cc), length(kw)),
    success_rate = round(c(mean(Y[ex, items_single$keywords]), mean(Y[ex, kw_nocc]),
                           mean(Y[ex, kw_cc]), mean(Y[ex, kw])), 3)
  )
}


# ----------------------------------------
# 3.2 Check the independence assumption
# ----------------------------------------
#
# Under independence, the prompt pass probability is the product of individual instruction success probabilities. Use single-instruction category rates to predict pass rates for multi-instruction prompts. An observed minus predicted difference near zero supports the independence assumption used by EM in Section 3.3.

# Under independence, multiply instruction probabilities using exp(log(p) %*% counts)
predict_indep <- function(rate, n_vec) {
  stopifnot(identical(colnames(rate), colnames(C_count)))
  n_mat <- matrix(n_vec[colnames(rate)], nrow(rate), ncol(rate), byrow = TRUE)
  p <- (rate * n_mat + 0.5) / (n_mat + 1)    # Smooth to avoid log(0)
  exp(log(p) %*% t(C_count))                 # Models by prompts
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

# Bootstrap CI for the observed minus predicted rate averaged across all models
gap_boot <- t(sapply(seq_len(B_boot), function(b) {
  w      <- W[b, ]
  pred_b <- predict_indep(boot_single[b, , ], boot_n_single[b, ])
  sapply(2:3, function(kk) {
    idx <- which(n_instr == kk)
    wk  <- w[idx]
    sum((colMeans(Y[, idx, drop = FALSE]) - colMeans(pred_b[, idx, drop = FALSE])) * wk) / sum(wk)
  })
}))

data.frame(
  n_instructions = 2:3,
  gap_pp   = round(independence$gap_pp[independence$tier == "all"], 2),
  ci_lower = round(100 * apply(gap_boot, 2, quantile, 0.025), 2),
  ci_upper = round(100 * apply(gap_boot, 2, quantile, 0.975), 2)
)


# ----------------------------------------
# 3.3 EM estimation of instruction success rates using all 534 prompts
# ----------------------------------------
#
# Estimate p[m, f], the probability that model m satisfies an instruction in category f.
#
# - Observed outcome Y equals 1 if the prompt passes all instructions.
# - Missing outcomes indicate whether each individual instruction passed.
# - Assume instructions within a prompt are independent (supported by Section 3.2), so the prompt pass probability is the product of their probabilities.
#
# Repeat two EM steps until convergence
#
# - **E-step** — If the prompt passes, every instruction passes. If it fails, instruction j still passes with probability p_j × (1 − product of the other probabilities) / (1 − product of all probabilities). This assigns failures probabilistically.
# - **M-step** — Divide the expected number of successes in each category by its instruction count to update p[m, f].
#
# Single-instruction prompts anchor p with unambiguous outcomes. Multi-instruction prompts contribute through probabilistic attribution. SQUAREM takes two EM steps, extrapolates along the convergence direction and takes another EM step to reach the same solution faster.

# w gives each prompt's bootstrap multiplicity and p_init supplies initial values
em_family_rates <- function(Y, meta, families, w = rep(1, ncol(Y)),
                            p_init = NULL, tol = 1e-7, max_iter = 3000) {
  inst_item <- match(meta$item_id, colnames(Y))               # Prompt containing each instruction
  inst_fam  <- match(meta$instruction_family, families)       # Category of each instruction
  stopifnot(!anyNA(inst_item), !anyNA(inst_fam))

  item_pos <- match(inst_item, sort(unique(inst_item)))       # Column mapping for the rowsum result
  w_inst   <- w[inst_item]                                    # Each instruction inherits its prompt's weight
  n_fam    <- as.vector(tapply(w_inst, factor(inst_fam, levels = seq_along(families)), sum))
  fail     <- Y[, inst_item, drop = FALSE] == 0               # Model-by-instruction indicator of prompt failure

  # One EM step
  em_step <- function(p) {
    P_inst   <- p[, inst_fam, drop = FALSE]                   # Models by instructions
    log_prod <- rowsum(t(log(P_inst)), inst_item)             # Log probability of passing all instructions by prompt and model
    prod_all <- exp(t(log_prod))[, item_pos, drop = FALSE]    # Probability of passing the entire prompt by model and instruction
    prod_oth <- prod_all / P_inst                             # Probability of passing all other instructions in the same prompt

    # E-step — Expected pass indicator for each instruction
    EZ <- P_inst * (1 - prod_oth) / (1 - prod_all)
    EZ[!fail] <- 1

    # M-step — Weighted mean for each model and category
    num   <- t(rowsum(t(sweep(EZ, 2, w_inst, "*")), inst_fam))
    p_new <- sweep(num, 2, n_fam, "/")
    pmin(pmax(unname(p_new), 1e-6), 1 - 1e-6)                 # Avoid exact zeros and ones
  }

  p <- if (is.null(p_init)) {
    matrix(0.8, nrow(Y), length(families))
  } else {
    unname(p_init)
  }

  # SQUAREM acceleration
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

# Check fit by comparing EM predictions with observed prompt pass rates by instruction count
pred_prompt <- exp(log(rate_em) %*% t(C_count))   # Models by prompts
data.frame(
  n_instructions = 1:3,
  n_prompts = sapply(1:3, function(kk) sum(n_instr == kk)),
  observed  = sapply(1:3, function(kk) mean(Y[, n_instr == kk])),
  predicted = sapply(1:3, function(kk) mean(pred_prompt[, n_instr == kk]))
)

# Example for deepseek-v3 on keywords
if (ex %in% rownames(Y)) {
  round(c(single  = rate_single[ex, "keywords"],
          overlap = rate_overlap[ex, "keywords"],
          em      = rate_em[ex, "keywords"]), 3)
}

# EM success rates for the panel models
round(rate_em[panel_models, ], 2)


# ----------------------------------------
# 3.4 Bootstrap 95% confidence intervals for EM estimates
# ----------------------------------------
#
# Refit EM from the original estimates using each row of W from Section 3.0. The B_boot replicates take several minutes. The chunk uses cache = TRUE to skip recomputation when knitting again.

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

# EM success rate and 95% CI for each panel model and category
cell_em_panel <- subset(cell_em, model_name %in% panel_models)
cell_em_panel <- cell_em_panel[order(cell_em_panel$family, -cell_em_panel$rate), ]
print(cell_em_panel, digits = 3, row.names = FALSE)


# ----------------------------------------
# 3.5 Heatmaps of EM success rates and relative strengths
# ----------------------------------------
#
# Raw rates largely reproduce the overall ranking because strong models score highly throughout. Removing model ability and category difficulty reveals individual strengths and weaknesses.

# Order categories from hardest to easiest by mean EM success rate across the panel
family_order  <- names(sort(colMeans(rate_em[panel_models, , drop = FALSE])))
family_labels <- setNames(
  paste0(family_order, " (n=", n_inst_fam[family_order], ")"),
  family_order
)

# Long-format heatmap data with models ordered by overall accuracy (highest first)
heat_df <- function(mat) {
  d <- to_long(mat[panel_models, family_order, drop = FALSE])
  d$model_name <- factor(d$model_name, levels = rev(panel_models))
  d$family     <- factor(d$family, levels = family_order,
                         labels = family_labels[family_order])
  d
}


# ----------------------------------------
# Heatmap 1 — EM success rates
# ----------------------------------------

d_raw <- heat_df(rate_em)
thr   <- mean(range(d_raw$value))   # Use white text on dark cells

p_heat_raw <- ggplot(d_raw, aes(x = family, y = model_name, fill = value)) +
  geom_tile(color = "white") +
  geom_text(aes(label = sprintf("%.2f", value), color = value > thr), size = 3) +
  scale_fill_gradient(low = "#F7FBFF", high = "#08306B",
                      limits = c(NA, 1), name = "Success") +
  scale_color_manual(values = c(`TRUE` = "white", `FALSE` = "black"),
                     guide = "none") +
  labs(
    title = "Instruction-level Success Rate by Family (EM, all prompts)",
    subtitle = "n = number of instructions; columns ordered from hardest to easiest",
    x = NULL, y = NULL
  ) +
  heat_theme

print(p_heat_raw)


# ----------------------------------------
# Heatmap 2 — Relative strengths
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
# 3.6 Cluster error patterns using Ward's hierarchical clustering
# ----------------------------------------
#
# Cluster all 122 models by their EM relative strengths across nine instruction categories to reveal the overall structure.

rel_all <- relative_strength(rate_em, n_inst_fam)
d_all   <- dist(rel_all)
hc_all  <- hclust(d_all, method = "ward.D2")

# Choose k by mean silhouette width using cluster, a recommended R package
k_grid <- 2:8
sil_width <- sapply(k_grid, function(k) {
  mean(cluster::silhouette(cutree(hc_all, k), d_all)[, "sil_width"])
})
k_best <- k_grid[which.max(sil_width)]
data.frame(k = k_grid, avg_silhouette = round(sil_width, 3))
cat("选择的群数 k =", k_best, "\n")

cl_all <- cutree(hc_all, k_best)


par(mar = c(14, 4, 3, 1))
plot(hc_all, hang = -1, cex = 0.5, xlab = "", sub = "",
     main = "Hierarchical Clustering of Relative Error Profiles (EM, all 122 models)")
rect.hclust(hc_all, k = k_best, border = seq_len(k_best) + 1)


# Mean relative strengths by cluster
cluster_profile <- aggregate(as.data.frame(rel_all),
                             by = list(cluster = cl_all), FUN = mean)
cluster_profile$n_models      <- as.vector(table(cl_all))
cluster_profile$mean_accuracy <- as.vector(tapply(overall_acc, cl_all, mean))
print(cluster_profile, digits = 2)

# Models in each cluster
for (g in sort(unique(cl_all))) {
  cat("\nCluster", g, "(", sum(cl_all == g), "models ):\n")
  cat(strwrap(paste(names(cl_all)[cl_all == g], collapse = ", "), width = 100),
      sep = "\n")
}

# Heatmap by cluster and category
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


# Cluster the panel models after recalculating relative strengths within the panel
hc_panel <- hclust(dist(rel_panel), method = "ward.D2")
par(mar = c(12, 4, 3, 1))
plot(hc_panel, hang = -1, cex = 0.8, xlab = "", sub = "",
     main = "Clustering of Panel Models by Relative Error Profile (EM)")


# Assess stability by reclustering the first B_clust EM bootstrap replicates and counting how often each model pair shares a cluster
B_clust <- min(200, B_boot)
co_mat <- matrix(0, nrow(Y), nrow(Y), dimnames = list(rownames(Y), rownames(Y)))

for (b in seq_len(B_clust)) {
  rel_b  <- relative_strength(boot_em[b, , ], boot_n_em[b, ])
  cl_b   <- cutree(hclust(dist(rel_b), method = "ward.D2"), k_best)
  co_mat <- co_mat + outer(cl_b, cl_b, "==")
}
co_mat <- co_mat / B_clust

# Mean pairwise co-clustering frequency within each cluster (closer to 1 indicates greater stability)
cluster_stability <- sapply(sort(unique(cl_all)), function(g) {
  mem <- which(cl_all == g)
  if (length(mem) < 2) return(NA_real_)
  sub <- co_mat[mem, mem]
  mean(sub[upper.tri(sub)])
})

data.frame(
  cluster       = sort(unique(cl_all)),
  n_models      = as.vector(table(cl_all)),
  co_clustering = round(cluster_stability, 3)
)


# ----------------------------------------
# 3.7 Test whether the top models lead across all categories using EM
# ----------------------------------------
#

# ----------------------------------------
# (a) Rankings by instruction category and Kendall's W
# ----------------------------------------
#
# W = 1 means identical rankings across categories. Values closer to 0 indicate less agreement. Sampling noise can lower W because most panel models score near the ceiling.

# Rank within the panel for each instruction category (1 is best)
rank_mat <- apply(-rate_em[panel_models, , drop = FALSE], 2, rank,
                  ties.method = "average")
rank_table <- data.frame(overall_rank = seq_along(panel_models),
                         rank_mat[, family_order], check.names = FALSE)
rank_table

# Kendall's W with tie correction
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

data.frame(
  set      = c("Panel models", "All 122 models"),
  W        = round(c(kw_obs, kendall_w(rate_em)), 3),
  ci_lower = c(round(quantile(kw_boot, 0.025), 3), NA),
  ci_upper = c(round(quantile(kw_boot, 0.975), 3), NA)
)


# ----------------------------------------
# (b) Rank reversals for each pair of panel models by category
# ----------------------------------------
#
# A reversal occurs when a lower-ranked model performs significantly better in a category. Apply the BH correction to control the FDR across 105 pairs × 9 categories = 945 tests.

# Two-sided bootstrap p-value
boot_p <- function(d) min(1, 2 * min(mean(d <= 0), mean(d >= 0)))

# Test paired differences for each model pair and category in the panel
run_pair_tests <- function(rate_mat, boot_arr) {
  pair_idx <- t(combn(length(panel_models), 2))   # The first column identifies the higher-ranked model overall
  out <- vector("list", nrow(pair_idx) * length(families))
  k <- 0
  for (r in seq_len(nrow(pair_idx))) {
    a <- panel_models[pair_idx[r, 1]]
    b <- panel_models[pair_idx[r, 2]]
    for (f in families) {
      d <- boot_arr[, a, f] - boot_arr[, b, f]   # Subtract within each replicate to obtain paired differences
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
summarize_pair_tests(pair_tests)

# Exploratory reversals with unadjusted p < 0.05
rev_sig <- subset(pair_tests, diff < 0 & p_boot < 0.05)
print(rev_sig[order(rev_sig$p_boot), ], digits = 3, row.names = FALSE)


# ----------------------------------------
# (c) Does the top-ranked model lead in every category?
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
# 3.8 Validate against the single-instruction and overlapping approaches
# ----------------------------------------
#
# - **Single-instruction approach** — Uses only 305 prompts and requires no independence assumption. Agreement with EM suggests that its assumptions have little effect on the conclusions.
# - **Overlapping approach** — Uses all prompts and illustrates how much failure spillover can affect results when attribution is unresolved.

# For each category, compare mean success rates across the three approaches and correlations with EM across 122 models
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

# Agreement in relative strengths across all models and categories
rel_all_single  <- relative_strength(rate_single, n_single)
rel_all_overlap <- relative_strength(rate_overlap, n_overlap)
data.frame(
  comparison  = c("single vs EM", "overlap vs EM"),
  cor_relative_strength = round(c(cor(as.vector(rel_all_single), as.vector(rel_all)),
                                  cor(as.vector(rel_all_overlap), as.vector(rel_all))), 3)
)

# Mean CI width across panel models in percentage points
# Single-instruction cells with 100% success yield degenerate intervals of zero width
ci_lo_single <- apply(boot_single, c(2, 3), quantile, probs = 0.025)
ci_hi_single <- apply(boot_single, c(2, 3), quantile, probs = 0.975)
data.frame(
  family         = families,
  ci_width_single_pp = round(100 * colMeans((ci_hi_single - ci_lo_single)[panel_models, , drop = FALSE]), 2),
  ci_width_em_pp     = round(100 * colMeans((em_ci_hi - em_ci_lo)[panel_models, , drop = FALSE]), 2),
  row.names = NULL
)


# Compare single-instruction and overlapping clusterings with EM using the same k
cl_single  <- cutree(hclust(dist(rel_all_single), method = "ward.D2"), k_best)
cl_overlap <- cutree(hclust(dist(rel_all_overlap), method = "ward.D2"), k_best)

cat("EM vs 单一指令版：\n")
print(table(EM = cl_all, Single = cl_single))
cat("\nEM vs 重叠版：\n")
print(table(EM = cl_all, Overlap = cl_overlap))

data.frame(
  comparison = c("EM vs single", "EM vs overlap"),
  ARI = round(c(adj_rand(cl_all, cl_single), adj_rand(cl_all, cl_overlap)), 3)
)


# Repeat the rank reversal test on single-instruction prompts to check whether the leaders dominate every category
pair_tests_single <- run_pair_tests(rate_single, boot_single)
merge(
  setNames(summarize_pair_tests(pair_tests), c("result", "EM")),
  setNames(summarize_pair_tests(pair_tests_single), c("result", "Single")),
  by = "result", sort = FALSE
)


# ----------------------------------------
# 3.9 Data quality checks and sensitivity analysis
# ----------------------------------------
#
# Flag models with overall accuracy ≥ 0.75 and success ≤ 20% on an instruction type. If many strong models fail nearly every instance of the same type, the evaluation process may be at fault.

# Compute success rates by instruction_id for single-instruction prompts
meta_single <- subset(ifeval_meta, item_id %in% item_ids[is_single])
iid_items   <- split(match(meta_single$item_id, item_ids), meta_single$instruction_id)
rate_iid    <- sapply(iid_items, function(idx) rowMeans(Y[, idx, drop = FALSE]))  # Models by instruction_id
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
# Sensitivity analysis — Repeat EM and clustering after excluding suspect instructions
# ----------------------------------------
#
# A suspect instruction affects the entire prompt outcome. Remove every prompt containing it, then rerun EM and clustering to check for changes in cluster structure.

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

# Optimal number of clusters after exclusion
sil_keep <- sapply(k_grid, function(k) {
  mean(cluster::silhouette(cutree(hc_keep, k), d_keep)[, "sil_width"])
})
data.frame(k = k_grid, avg_silhouette = round(sil_keep, 3))

# Compare clusterings at the same k
cl_keep <- cutree(hc_keep, k_best)
print(table(Main = cl_all, Excluded = cl_keep))
cat("ARI（主分析 vs 排除可疑指令）：", round(adj_rand(cl_all, cl_keep), 3), "\n")

# Mean relative strengths by cluster after exclusion
profile_keep <- aggregate(as.data.frame(rel_keep), by = list(cluster = cl_keep), FUN = mean)
profile_keep$n_models <- as.vector(table(cl_keep))
print(profile_keep, digits = 2)


# ----------------------------------------
# Appendix A. Compare k-means and Ward clustering
# ----------------------------------------
#
# Both methods aim to minimize the within-cluster sum of squares. Ward's method merges clusters from the bottom up and produces a deterministic dendrogram. K-means requires a preset k and depends on initialization, so use multiple starts. Compare both methods at the same k.

set.seed(2026)
km <- kmeans(rel_all, centers = k_best, nstart = 50)

# Within-cluster sum of squares
wss <- function(X, cl) sum(sapply(unique(cl), function(g) {
  Xg <- X[cl == g, , drop = FALSE]
  sum(sweep(Xg, 2, colMeans(Xg))^2)
}))

data.frame(
  method = c("Ward", "k-means"),
  within_SS = round(c(wss(rel_all, cl_all), km$tot.withinss), 1)
)

print(table(Ward = cl_all, KMeans = km$cluster))
cat("ARI（Ward vs k-means）：", round(adj_rand(cl_all, km$cluster), 3), "\n")

# Models assigned to different clusters after matching each k-means cluster to the Ward cluster with the largest overlap
map <- apply(table(km$cluster, cl_all), 1, which.max)   # Names identify k-means clusters and values identify Ward clusters
mapped <- map[as.character(km$cluster)]
diff_models <- names(cl_all)[mapped != cl_all]
data.frame(
  model   = diff_models,
  ward    = cl_all[diff_models],
  kmeans  = km$cluster[diff_models],
  row.names = NULL
)


# Stage 4: Bayesian hierarchical logistic model, odds ratios, and comparison with Stage 3
#
# Run independently of Stages 1–3. If Stages 1–2 have run, reuse panel_models and compare with rel_panel in Section 4.6.
# Required packages include brms (with a Stan toolchain via rstan or cmdstanr), ggplot2 and bayesplot
#
# Model specification from Final Project (Stage 4 OR corrected).R
#   success ~ 1 + family_* + prompt_words_z
#             + (1 + family_* || model_name) + (1 | item_id)
#   Top 15 models × 534 prompts. Omit constraint_count because it is highly collinear with family_*, as in the Stage 3 notebook.
#################################################################################################

library(brms)
library(ggplot2)
library(bayesplot)

# ----------------------------------------
# 4.0 Data and settings
# ----------------------------------------

ifeval_meta       <- read.csv("Data/openeval_item_instruction_metadata_long.csv")
ifeval_binary     <- read.csv("Data/openeval_ifeval_only_binary_matrix.csv")
ifeval_meta_total <- read.csv("ifeval_merged_analysis.csv")

families <- sort(unique(ifeval_meta$instruction_family))
fam_cols <- paste0("family_", families)
# panel_models contains the top 15 models by observed accuracy, matching stability_sorted[1:15] in Stage 1
if (!exists("panel_models")) {
  acc <- rowMeans(as.matrix(ifeval_binary[, -1]))
  panel_models <- as.character(ifeval_binary$model_name[order(acc, decreasing = TRUE)][1:15])
}
print(panel_models)


# ----------------------------------------
# 4.1 Prepare one row per model and prompt outcome
# ----------------------------------------

d4 <- subset(ifeval_meta_total, model_name %in% panel_models)
d4$n_instr <- d4$constraint_count            # Use only for grouping in the PPC in Section 4.6 and exclude from the model

# prompt_words counts whitespace-delimited words as in the Stage 3 notebook (prompt.str.split().str.len())
# Match StandardScaler by subtracting the mean and dividing by the population standard deviation (denominator n)
d4$prompt_words   <- lengths(regmatches(d4$prompt, gregexpr("[^[:space:]]+", d4$prompt)))
pw_mean           <- mean(d4$prompt_words)
pw_sd             <- sqrt(mean((d4$prompt_words - pw_mean)^2))
d4$prompt_words_z <- (d4$prompt_words - pw_mean) / pw_sd

stopifnot(all(fam_cols %in% names(d4)), all(d4$success %in% c(0, 1)))
cat("观测数：", nrow(d4), "（", length(unique(d4$model_name)), "个模型 ×",
    length(unique(d4$item_id)), "题）\n")


# ----------------------------------------
# 4.2 Fit the model
# ----------------------------------------
# (1 + category || model_name) gives each model its own intercept and category slopes. Assume uncorrelated random effects because 15 models provide too little information to estimate the correlation matrix reliably.
# (1 | item_id) adds a random intercept for each prompt
# file_refit = "on_change" refits when the formula or data change and otherwise loads the .rds file

fam_terms <- paste(fam_cols, collapse = " + ")
form4 <- bf(as.formula(paste0(
  "success ~ 1 + ", fam_terms, " + prompt_words_z",
  " + (1 + ", fam_terms, " || model_name) + (1 | item_id)"
)))

prior4 <- c(
  prior(normal(0, 2.5), class = "Intercept"),
  prior(normal(0, 2.5), class = "b"),
  prior(normal(0, 1),   class = "sd")      # Half-normal priors for random effect standard deviations
)

fit4 <- brm(
  form4, data = d4, family = bernoulli(), prior = prior4,
  chains = 4, iter = 2000, warmup = 1000, cores = 4, seed = 2026,
  control = list(adapt_delta = 0.95),
  file = "stage4_fit_merged_pw", file_refit = "on_change"
  # , backend = "cmdstanr"               # Try cmdstanr if rstan has problems on Windows
)


# ----------------------------------------
# 4.3 Convergence diagnostics
# ----------------------------------------
# Check that all R-hat values are below 1.01, effective sample size ratios are sufficiently high and there are no divergent transitions
# Use posterior for diagnostics to avoid conflicts with rhat() or neff_ratio() from other packages
draws4   <- posterior::as_draws_array(fit4)
diag4    <- posterior::summarise_draws(draws4, "rhat", "ess_bulk", "ess_tail")
n_draws  <- posterior::ndraws(draws4)

rhat_all <- diag4$rhat
neff_all <- diag4$ess_bulk / n_draws          # Effective sample size ratio
np4      <- brms::nuts_params(fit4)
n_div    <- sum(np4$Value[np4$Parameter == "divergent__"])

# List the parameters with the largest R-hat values for inspection
print(head(diag4[order(-diag4$rhat), ], 10))


cat("最大 R-hat：", round(max(rhat_all, na.rm = TRUE), 3), "\n")
cat("最小有效样本比例：", round(min(neff_all, na.rm = TRUE), 3), "\n")
cat("divergent transitions：", n_div, "\n")

# MCMC traces and posterior densities should show four well-mixed, overlapping chains with no trends
# MCMC traces and posterior densities should show four well-mixed, overlapping chains with no trends
mcmc_vars <- c("b_family_change_case", "b_family_language",
               "sd_model_name__family_change_case", "sd_model_name__family_language")
bayesplot::color_scheme_set("brewer-Set1")
print(mcmc_plot(fit4, type = "trace",        variable = mcmc_vars, facet_args = list(ncol = 2)))
print(mcmc_plot(fit4, type = "dens_overlay", variable = mcmc_vars, facet_args = list(ncol = 2)))


# ---------------------------------------

# ----------------------------------------
# 4.4 Posterior odds ratio summaries and comparison with Stage 3
# ----------------------------------------
#
# family_* gives the odds ratio for success with versus without that instruction category, holding other categories and the model fixed
# prompt_words gives the odds ratio for success per standard deviation increase in prompt word count
#
# Changes to the original calculation
# 1. Compute the OR for each MCMC draw, then report the posterior median and the 2.5th and 97.5th percentiles
#    The original calculation used exp(posterior mean of β), but exp(E[β]) ≠ E[exp(β)]
# 2. With prompt random effects, exp(β) is a conditional OR within a prompt. Stage 3 omits these effects and reports a marginal OR across prompts.
#    For comparison with Stage 3, approximate the marginal OR using β_marg = β / sqrt(1 + c² σ_u²), where c = 16√3 / (15π)
# 3. Compare two Stage 3 estimates
#    OR_stage3       = notebook results (122 models, C = 1000)
#    OR_stage3_top15 = Stage 3 refit on the top 15 models for a direct comparison using the same data
or_terms  <- c(fam_cols, "prompt_words_z")
or_labels <- c(families, "prompt_words (per SD)")

beta_draws <- unclass(as_draws_matrix(fit4, variable = paste0("b_", or_terms)))
beta_draws <- beta_draws[, paste0("b_", or_terms), drop = FALSE]
sigma_u    <- as.vector(unclass(as_draws_matrix(fit4, variable = "sd_item_id__Intercept")))

c2       <- (16 * sqrt(3) / (15 * pi))^2                                  # ≈ 0.346
or_draws <- exp(sweep(beta_draws, 1, 1 / sqrt(1 + c2 * sigma_u^2), "*"))  # Marginal OR for each draw

# Stage 3 notebook results (Logistic Regression, CART And XGBoost.ipynb §4.4)
or_stage3 <- c(
  change_case = 0.0861, language = 0.1687, combination = 0.3545,
  length_constraints = 0.3764, keywords = 0.5319, startend = 0.5839,
  punctuation = 0.6406, detectable_format = 0.7880, detectable_content = 0.9484,
  "prompt_words (per SD)" = 0.9619
)
or_bayes <- data.frame(
  family    = or_labels,
  OR        = apply(or_draws, 2, median),
  OR_lower  = apply(or_draws, 2, quantile, 0.025),
  OR_upper  = apply(or_draws, 2, quantile, 0.975),
  OR_stage3 = unname(or_stage3[or_labels]),
  row.names = NULL
)
or_bayes <- or_bayes[order(or_bayes$OR), ]
print(or_bayes, digits = 3, row.names = FALSE)

p_or <- ggplot(or_bayes, aes(y = factor(family, levels = family))) +
  geom_vline(xintercept = 1, linetype = "dashed") +
  geom_segment(aes(x = OR_lower, xend = OR_upper, yend = factor(family, levels = family)),
               color = "#2C7FB8", linewidth = 1.2) +
  geom_point(aes(x = OR,        color = "Stage 4 Bayesian (top 15)",     shape = "Stage 4 Bayesian (top 15)"),     size = 2.8) +
  geom_point(aes(x = OR_stage3, color = "Stage 3 logistic (122 models)", shape = "Stage 3 logistic (122 models)"), size = 2.8) +
  scale_color_manual(name = NULL, values = c("Stage 4 Bayesian (top 15)"     = "#D95F02",
                                             "Stage 3 logistic (122 models)" = "black")) +
  scale_shape_manual(name = NULL, values = c("Stage 4 Bayesian (top 15)"     = 16,
                                             "Stage 3 logistic (122 models)" = 18)) +
  scale_x_log10() +
  labs(title = "Posterior Odds Ratios by Instruction Family (Bayesian, top 15 models)",
       subtitle = "Point = posterior median (marginal scale); bar = 95% credible interval",
       x = "Odds ratio (log scale)", y = NULL) +
  theme_minimal(base_size = 12) +
  theme(legend.position = "bottom")
print(p_or)


# ----------------------------------------
# 4.6 Model specialization by σ_f and γ_mf
# ----------------------------------------
# σ_f measures variation across models in category f. γ_mf is the deviation for model m in category f. Treat a deviation as supported only if its 95% CrI excludes zero.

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

# Compare with relative strengths in rel_panel if Stage 2 has run
if (exists("rel_panel")) {
  gamma_mat <- tapply(gamma_tab$gamma, list(gamma_tab$model, gamma_tab$family), identity)
  gamma_mat <- gamma_mat[panel_models, families]
  cat("γ 与 Stage 2 相对强弱的相关：",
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
# 4.7 Posterior predictive checks (PPC)
# ----------------------------------------
# Use 500 simulated datasets. ppp is the fraction of simulated values at least as large as the observed value. Values near 0 or 1 suggest the model cannot reproduce that feature.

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
# Show only the three key rows for pass rates by instruction count
print(subset(ppc_tab, grepl("^n_instructions", statistic)), digits = 3, row.names = FALSE)

# Summarize the remaining statistics in one sentence. Values of ppp between 0.05 and 0.95 indicate no obvious lack of fit.
cat("其余统计量 ppp 都在 0.05–0.95 之间：",
    all(ppc_tab$ppp > 0.05 & ppc_tab$ppp < 0.95), "\n")
ppc_plot <- subset(ppc_tab, grepl("^family|^n_instructions", statistic))
ppc_plot$statistic <- factor(ppc_plot$statistic, levels = rev(ppc_plot$statistic))

p_ppc <- ggplot(ppc_plot, aes(y = statistic)) +
  geom_segment(aes(x = rep_lower, xend = rep_upper, yend = statistic), color = "grey60", linewidth = 2) +
  geom_point(aes(x = rep_mean), color = "grey30", size = 2) +
  geom_point(aes(x = observed), color = "#D95F02", size = 3, shape = 18) +
  labs(title = "Posterior Predictive Checks (500 replicated datasets)",
       subtitle = "Grey bar = 95% of replicated values; dark dot = replicated mean; orange diamond = observed",,
       x = "Pass rate", y = NULL) +
  theme_minimal(base_size = 12)
print(p_ppc)
