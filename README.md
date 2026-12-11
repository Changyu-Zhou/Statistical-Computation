# Statistical Evaluation of LLM Instruction-Following Reliability and Task Difficulty on IFEval

Group project for **SDS-5130 Statistical Computation** (instructor: Joe Feldman).

**Group members:** Chenhao Ye, Tengyao Chen, Zhikang Zhang, Changyu Zhou

---

## 1. Research question

We take **Option B: What Can Language Models Do? An IFEval Analysis.**

> How do leading Large Language Models (LLMs) differ in instruction-following reliability across varied constraint types, and what structural prompt characteristics significantly drive task failure?

Objectives:

1. Quantify estimation uncertainty in overall pairwise performance differences among LLMs.
2. Uncover capability heterogeneity across instruction dimensions (formatting, length, keywords, capitalization, …).
3. Build an interpretable statistical model of how multi-constraint composition changes the odds of prompt failure.

## 2. Data

| File | Description |
|---|---|
| `Data/openeval_ifeval_only_binary_matrix.csv` | OpenEval IFEval binary performance matrix (one row per LLM, one column per prompt). |
| `Data/openeval_item_instruction_metadata_long.csv` | Google IFEval instruction metadata (one row per instruction in a prompt: `instruction_id`, `instruction_family`, prompt text). |
| `ifeval_merged_analysis.csv` | Long-format merge of the two files above on `item_id`: one row per (model, prompt), with constraint count and instruction-family indicators. 65,148 rows, 122 models × 534 prompts. |

**Outcome:** strict prompt-level success, `Y_ij ∈ {0, 1}` for model *i* on prompt *j*, where 1 means every checked requirement in prompt *j* is satisfied.

The analysis uses a curated panel of open-weight and proprietary LLMs evaluated on a shared set of non-missing prompts, so models can be compared on the same prompts.

## 3. Methodology

**Part 1 — Overall reliability from a paired prompt bootstrap.**
Models answer the same prompts, so outcomes are correlated within a prompt. We resample prompt IDs with replacement, keep all model outcomes for each sampled prompt, and build 95% bootstrap confidence intervals for overall pass rates and pairwise accuracy differences.

**Part 2 — Which prompt features predict success?**
The notebook compares logistic regression, CART and XGBoost on the same held-out prompts. The logistic model includes model identity, standardized prompt length and nine instruction-family indicators. It omits constraint count because it is strongly correlated with the family indicators. For each family, the fitted odds ratio (OR) compares the odds of strict prompt success when that family is present versus absent, holding the other predictors fixed. The notebook writes the unrounded ORs to `part2_odds_ratios.csv`.

**Part 3 — How do individual models perform on the families identified in Part 2?**
The R script reads the OR table and selects the families with the smallest and largest ORs. It uses all 534 prompts and the original expectation-maximization (EM) algorithm to estimate instruction-level success for each model and family, assuming conditional independence of instructions within a prompt. For each of the 15 models with the highest overall accuracy, it takes the difference in EM success between the selected families, using the same resampled prompts on both sides to obtain a 95% bootstrap interval. These are descriptive intervals conditional on the selected families. The heatmaps display all nine families in Part 2 OR order. Ward clustering uses the full nine-family profiles for all 122 models.

**Part 4 — Bayesian validation.**
A hierarchical logistic model for the top 15 LLMs estimates model-specific family effects and prompt random intercepts. The script compares posterior odds ratios with the Part 2 estimates and checks how well replicated outcomes reproduce observed success rates by model, instruction family and number of instructions.

## 4. Expected outputs and evaluation

**Outputs**
- Pairwise-difference forest plots with 95% bootstrap CIs
- Instruction-type performance heatmaps and model-clustering dendrograms
- Multivariable odds-ratio tables and MCMC posterior predictive diagnostic plots
- Failure case studies with practical model-selection guidelines

**Evaluation:** prompt-level holdout cross-validation (whole prompts held out across all models), scored by AUC-ROC, log loss and posterior predictive p-values.

## 5. Team responsibilities

| Member | Responsibilities |
|---|---|
| Chenhao Ye | Data pipeline, logistic GLM modeling, MCMC posterior predictive simulation and validation |
| Tengyao Chen | Paired clustered bootstrap, confidence interval estimation, pairwise inference |
| Zhikang Zhang | Subgroup decomposition, hierarchical clustering on error profiles, heatmap visualizations |
| Changyu Zhou | Prompt-level cross-validation, CART / XGBoost baselines, failure case studies, report synthesis |

## 6. Repository contents

| Path | Contents |
|---|---|
| `Final Project.R` | Part 1 overall reliability, Part 3 EM and clustering, and Part 4 Bayesian validation. |
| `Logistic Regression, CART And XGBoost.ipynb` | Part 2 prediction, evaluation on held-out prompts and export of fitted logistic odds ratios. |
| `part2_odds_ratios.csv` | Part 2 output used by the R script. Rerunning the notebook refreshes the nine family ORs and the prompt-length OR. |
| `Project Proposal Version 1.docx` | First proposal draft. |
| `Project_Proposal_Revised_v2.docx` | Revised proposal (basis of this README; includes a Chinese version and MCMC implementation notes). |

### Part 2 results on held-out prompts

All three models trained on 427 prompts. The test set contains the remaining 107 prompts (13,054 model–prompt observations). Preprocessing and tuning use prompt-grouped training folds.

| Model | Accuracy | AUC | Log loss |
|---|---|---|---|
| Logistic regression | 0.799 | 0.847 | 0.459 |
| CART | 0.710 | 0.718 | 0.581 |
| XGBoost | 0.802 | 0.860 | 0.441 |

### From Part 2 to Part 3

XGBoost leads the held-out prediction comparison. The logistic fit identifies `change_case` as the family with the smallest adjusted OR (0.0861) and `detectable_content` as the largest (0.9484). Part 3 estimates lower instruction-level success for `change_case` in all 15 top-ranked models. The mean of their model-specific differences is −14.14 percentage points (`change_case` minus `detectable_content`).

## 7. How to run

From the repository root, use R with `ggplot2`, `boot` and `cluster`, and a Python 3.10 notebook kernel with `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn` (1.2 or later), and `xgboost`.

1. **Overall reliability.** Run `Rscript "Final Project.R" 1`.
2. **Prompt difficulty.** Open `Logistic Regression, CART And XGBoost.ipynb` and run all cells from the top. Section 4.4 writes `part2_odds_ratios.csv` beside the notebook.
3. **Subgroup follow-up.** Run `Rscript "Final Project.R" 3`. The script prints the selected families and the EM success-rate contrasts with paired bootstrap intervals.
4. **Bayesian validation.** Run `Rscript "Final Project.R" 4` with `brms`, `bayesplot`, `posterior` and a working Stan toolchain.

Each numbered R command saves its plots in the repository root as `part1_plots.pdf`, `part3_plots.pdf` or `part4_plots.pdf`, respectively.
