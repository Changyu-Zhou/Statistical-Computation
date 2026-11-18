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

**Stage 1: Paired clustered bootstrap (overall reliability).**
Models answer the same prompts, so outcomes are correlated within a prompt. We resample prompt IDs with replacement, keep all model outcomes for each sampled prompt, and build 95% bootstrap confidence intervals for overall pass rates and pairwise accuracy differences.

**Stage 2: Subgroup heterogeneity and error-profile clustering (strengths and weaknesses).**
We stratify prompt success by instruction category, accounting for prompts that carry several requirements. Cross-task heatmaps and hierarchical clustering of model error profiles test whether top-ranked models lead on every dimension or have specialized strengths.

**Stage 3: Multivariable logistic regression and classification (prompt difficulty).**

```
logit(P(Y_ij = 1)) = α_i + X_j'β + γ · ConstraintCount_j + Interactions
```

Odds ratios quantify the marginal penalty of each instruction type and of multi-constraint complexity. Predictive performance is benchmarked against CART and XGBoost baselines.

**Stage 4: MCMC simulation and posterior predictive validation (robustness check).**
A Bayesian hierarchical logistic model with model effects `α_i` and prompt random effects `u_j ~ N(0, σ_u²)`:

1. Set weakly informative priors on all parameters.
2. Run 4 MCMC chains (e.g. 4,000 iterations each, 2,000 burn-in), keep S = 8,000 posterior draws, and check trace mixing and R-hat < 1.05.
3. For each draw, simulate a replicated 0/1 matrix `Y^rep` with the same shape as the observed data.
4. Posterior predictive checks: the probability that the top model stays first; whether 95% posterior predictive intervals for each instruction category cover the observed heatmap values; and posterior predictive p-values for the difficulty odds ratios (values near 0.5 support the model).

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
| `Final Project.R` | R analysis: data loading, overall success rates, top-15 models, bootstrap stability of success rates (Stage 1). |
| `Logistic Regression, CART And XGBoost.ipynb` | Python notebook for Stage 3: logistic regression, CART and XGBoost with prompt-grouped train/test split and grouped cross-validation. |
| `Project Proposal Version 1.docx` | First proposal draft. |
| `Project_Proposal_Revised_v2.docx` | Revised proposal (basis of this README; includes a Chinese version and MCMC implementation notes). |

### Current Stage 3 results (held-out prompts)

All models use the same split: 80% of prompts for training (427 prompts) and 20% held out (13,054 rows). Preprocessing and tuning are done inside prompt-grouped CV folds.

| Model | Accuracy | AUC | Log loss |
|---|---|---|---|
| Logistic regression | 0.800 | 0.855 | 0.449 |
| CART | 0.710 | 0.718 | 0.581 |
| XGBoost | 0.802 | 0.860 | 0.441 |

## 7. How to run

**R script:** open `Final Project.R` from the repository root (packages: `ggplot2`, `boot`).

**Python notebook:** uses the conda environment `Statistical_Computation` (Python 3.10). Required packages:

```
pip install numpy pandas matplotlib seaborn scikit-learn xgboost notebook
```

Open the notebook from the repository root (it reads `ifeval_merged_analysis.csv`) and run all cells. The XGBoost grid search and the optional GPU logistic model take a few minutes.
