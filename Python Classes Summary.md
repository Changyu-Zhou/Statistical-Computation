# Python 部分类实现总结

本文档总结 `Logistic Regression, CART And XGBoost.ipynb` 中 Python 侧的类设计、对象创建方式与实现要点。

- 执行环境：conda 环境 `Statistical_Computation`（Python 3.10，xgboost 3.2.0，scikit-learn 1.7.2）
- 数据：`ifeval_merged_analysis.csv`，每行是一个（模型, prompt）组合，目标变量 `success ∈ {0, 1}`
- 核心原则：所有填补、标准化与 one-hot 编码都在**每个训练折内部**拟合；训练/测试与交叉验证都按 `item_id` **分组**，避免同一 prompt 跨折造成信息泄漏

---

## 1. 公共预处理函数

### `make_classifier_pipeline(classifier)`

把任意 sklearn 兼容分类器包装成统一 Pipeline：

| 步骤 | 处理 |
|---|---|
| `preprocess.numeric` | 数值列 → `SimpleImputer(strategy="median", keep_empty_features=True)` |
| `preprocess.categorical` | 类别列 → 众数填补 → `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` |
| `classifier` | 传入的分类器 |

输入特征由 `make_column_selector` 按 dtype 自动划分，输出 `Pipeline([("preprocess", ...), ("classifier", ...)])`。CART 与 XGBoost 均复用它；逻辑回归因为需要标准化，单独构建 Pipeline。

---

## 2. `CARTClassification`

### 功能

封装 CART 决策树的完整流程：数据校验、描述统计、按 prompt 分组划分训练/测试集、网格搜索调参、树结构可视化、ROC/AUC 评估。

### 构造参数

```python
CARTClassification(
    data,                      # pandas DataFrame
    random_state=42,
    target_column=None,        # 目标列名，如 "success"
    group_column=None,         # 分组列名，如 "item_id"
    drop_columns=None,         # 不参与建模的列，如 "prompt"
    encode_columns=None,       # 保留为类别、折内 one-hot 的列，如 "model_name"
    train_size=0.8,
    criterion="gini",          # gini / entropy
    max_depth=None,
    min_samples_split=2,
    min_samples_leaf=1,
)
```

### 主要属性

| 属性 | 含义 |
|---|---|
| `data` | 数据副本 |
| `groups_` / `groups_train_` / `groups_test_` | 全量 / 训练 / 测试分组标签 |
| `_preprocessed` | 是否已通过 schema 校验 |
| `feature_names_` | 训练后 Pipeline 输出的特征名 |

### 方法与实现

| 方法 | 作用 | 实现要点 |
|---|---|---|
| `preprocess_data()` | 校验目标列、二值标签、分组列与待删除列 | 只做 schema 校验与删除标识列，**不**做统计型预处理 |
| `descriptive_statistics()` | 输出数值列描述统计 | 返回 DataFrame，排除目标列与哑变量列 |
| `data_preparation(target_column=None)` | 划分训练/测试集 | 有 `group_column` 时用 `GroupShuffleSplit`（保证 prompt 不跨集合），否则分层 `train_test_split`；断言训练/测试分组不相交 |
| `CART_Tree(x_train, y_train, x_test, y_test, parameters=None, cv=5, scoring="roc_auc")` | 拟合 CART，可选网格搜索 | 有分组时用 `GroupKFold`；返回 `(best_model, scores)`，`scores` 含 `accuracy`、`auc`、`log_loss` |
| `CART_Tree_Visualization(model, max_depth=None)` | 绘制树结构 | 从 Pipeline 取出 `classifier`，用 `plot_tree` 指定特征名与类别名 |
| `AUC_Plot(y_test, y_pred_proba, pos_label=1, classes=None)` | 绘制 ROC 曲线 | 支持 1D 概率或 2D `predict_proba` 输出，校验长度、类别与正类标签，返回 AUC |

### notebook 中的对象

```python
cart = CARTClassification(data, target_column="success", group_column="item_id",
                          drop_columns=["prompt"], encode_columns=["model_name"],
                          train_size=0.8)
cart.preprocess_data()
cart.descriptive_statistics()
x_train, y_train, x_test, y_test = cart.data_preparation()
cart_model, cart_scores = cart.CART_Tree(x_train, y_train, x_test, y_test,
                                         parameters=parameters, cv=5)
```

后续 CART 与两个 XGBoost 模型共用这份 `x_train / x_test` 与 `cart.groups_train_`，确保在同一批留出 prompt 上比较。

---

## 3. `XGBoost_Classification`

### 功能

封装 XGBoost 树分类器：网格/随机搜索调参、按 prompt 分组的交叉验证、可选 CUDA 加速、测试集指标与 ROC 曲线。**GPU 逻辑只存在于该类中。**

### 构造参数

```python
XGBoost_Classification(
    max_depth=3,
    min_child_weight=1,
    learning_rate=0.1,
    n_estimators=100,
    subsample=1.0,
    colsample_bytree=1.0,
    random_state=42,
    use_gpu=False,             # True：使用 CUDA；不可用时抛出 ValueError
)
```

### 主要属性

| 属性 | 含义 |
|---|---|
| `use_gpu` | 是否启用 GPU |
| `device_` | 实际使用的设备（`"cuda"`），未启用 GPU 时为 `None` |
| `best_parameters_` | 搜索得到的最优超参数 |
| `feature_names_` | 输入特征列名 |
| `X_test` / `y_test` | 保存的测试集，供 `model_summary()` 直接使用 |
| `model_` | 训练后的 Pipeline |

### 方法与实现

#### `_resolve_device()`（静态方法，CUDA 防御性检测）

XGBoost 在找不到 GPU 时只会打印 warning 并**静默回退 CPU**，因此不能以“fit 是否报错”判断设备可用性。实现步骤：

1. 构造 32×3 的随机数据，用 `device="cuda"`、`tree_method="hist"` 拟合 2 棵深度为 1 的小树；
2. 捕获任何异常（未编译 CUDA 的构建会在此失败）；
3. 解析 `booster.save_config()["learner"]["generic_param"]["device"]`，只有实际设备为 `"cuda"` 才返回 `"cuda"`（识别静默回退）；
4. CUDA 不可用时抛出：

```python
ValueError("The gpu boosting is not available now, because no device is detected!")
```

探测结果缓存在 `device_`，只执行一次；`use_gpu=False` 时完全不触发探测。

#### `_base_model()`

构造 `XGBClassifier` 并交给 `make_classifier_pipeline`。GPU 模式下额外注入 `device="cuda"` 与 `tree_method="hist"`。

#### `train_model(...)`

```python
train_model(x_train, y_train, x_test=None, y_test=None,
            parameters=None, hyperparameter_method="Grid", cv=5,
            scoring="roc_auc", n_iter=20, groups=None)
```

- `parameters=None`：直接用初始化参数拟合；否则按 `classifier__<param>` 前缀做 `GridSearchCV` 或 `RandomizedSearchCV`；
- 传入 `groups` 时使用 `GroupKFold`，折数自动限制在组数以内；
- GPU 模式下搜索使用 `n_jobs=1`，避免多进程争抢同一块 GPU；CPU 模式使用 `n_jobs=-1`；
- 返回 `(best_model, best_parameters)`。

#### `model_summary(...)`

在测试集上输出准确率、AUC、log loss、分类报告，可选绘制 ROC 曲线；返回指标字典。

### notebook 中的对象

```python
# CPU：显式声明 use_gpu=False
xgb_clf = XGBoost_Classification(learning_rate=0.05, random_state=42, use_gpu=False)
xgb_model, xgb_best_parameters = xgb_clf.train_model(
    x_train, y_train, x_test, y_test,
    parameters=xgb_parameters, hyperparameter_method="Grid",
    cv=5, groups=cart.groups_train_)
xgb_scores = xgb_clf.model_summary()

# GPU：CUDA 不可用时抛出 ValueError，notebook 捕获后跳过
xgb_gpu = XGBoost_Classification(learning_rate=0.05, random_state=42, use_gpu=True)
try:
    xgb_gpu_model, xgb_gpu_best_parameters = xgb_gpu.train_model(...)
    xgb_gpu_scores = xgb_gpu.model_summary()
except ValueError as error:
    print(f"GPU XGBoost skipped: {error}")   # xgb_gpu_scores 保持 None
```

### GPU 行为说明

| 场景 | 行为 |
|---|---|
| `use_gpu=False` | 纯 CPU，与未加 GPU 支持时完全一致 |
| CUDA 构建且设备可用 | `device_ == "cuda"`，GPU 训练 |
| 无 CUDA 构建 / 无 NVIDIA GPU | 试拟合回退 CPU 或抛异常 → `ValueError` |
| macOS（含 Apple Silicon） | 官方构建的 CUDA 与 Metal 均不可用，走 `ValueError` 分支；XGBoost 本身不支持 Apple GPU |

---

## 4. `Logistic_regression`

### 功能

封装 sklearn 逻辑回归：按 prompt 分组的交叉验证、标准化 + one-hot 预处理、系数与 odds ratio 的独立计算、ROC 曲线。该类为纯 CPU 实现，不依赖 xgboost。

### 构造参数

```python
Logistic_regression(random_state=42, solver="lbfgs", penalty="l2",
                    C=1.0, max_iter=1000)
```

### 主要属性

`random_state`、`solver`、`penalty`、`C`、`max_iter`、`model_`、`best_parameters_`、`feature_names_`、`X_test`、`y_test`。

### 方法与实现

| 方法 | 作用 | 实现要点 |
|---|---|---|
| `_base_model()` | 构建 Pipeline | 数值列：中位数填补 + `StandardScaler`；类别列：众数填补 + one-hot；分类器为 sklearn `LogisticRegression` |
| `main_part(x_train, y_train, x_test, y_test, parameters=None, if_cv=True, groups=None, cv=5, scoring="roc_auc")` | 训练与调参 | `parameters` 为字典时做 `GridSearchCV`（`C` 等参数自动加 `classifier__` 前缀）；有 `groups` 用 `GroupKFold`；返回 `(model, best_parameters, scores)` |
| `coefficients(model=None)` | 输出系数表 | 仅返回 `feature` 与 `coef`（log-odds β），按 `|coef|` 降序 |
| `odds_ratio(model=None)` | 独立计算 odds ratio | 显式三步：取 β → `np.exp(β)` → 组装 `feature / log_odds / odds_ratio` |
| `roc_auc_plot(model=None, x_test=None, y_test=None, pos_label=1)` | 绘制 ROC | 校验 `pos_label` 属于模型类别，返回 AUC |

### Odds ratio 计算过程（独立呈现）

```python
def odds_ratio(self, model=None):
    coefficients = self.coefficients(model)

    # Step 1: log-odds coefficients beta from the fitted classifier.
    log_odds = coefficients["coef"].to_numpy()

    # Step 2: exponentiate to obtain the odds ratio.
    odds_ratio = np.exp(log_odds)

    # Step 3: assemble the result table.
    return pd.DataFrame({
        "feature": coefficients["feature"],
        "log_odds": log_odds,
        "odds_ratio": odds_ratio,
    })
```

数值特征经过标准化，因此 `odds_ratio` 表示该特征每增加一个标准差时成功几率（odds）的倍数；`OR > 1` 提高成功几率，`OR < 1` 降低。

### notebook 中的对象

```python
logit = Logistic_regression(random_state=42, solver="newton-cholesky", penalty="l2")
logit_model, logit_best_parameters, logit_scores = logit.main_part(
    x_train, y_train, x_test, y_test,
    parameters={"C": [0.001, 0.01, 0.1, 1, 10, 100, 1000]},
    if_cv=True, groups=cart.groups_train_, cv=5)

logit_auc = logit.roc_auc_plot()
logit_coef = logit.coefficients()
logit_odds = logit.odds_ratio()
```

---

## 5. 对象与数据流总览

| 对象 | 类型 | 作用 |
|---|---|---|
| `cart` | `CARTClassification` | 数据校验、分组划分、CART 建模 |
| `x_train / y_train / x_test / y_test` | DataFrame / Series | 三个模型共用的训练与测试数据 |
| `cart.groups_train_` | Series | 分组交叉验证标签 |
| `cart_model` / `cart_scores` | Pipeline / dict | CART 模型与测试集指标 |
| `xgb_clf` / `xgb_model` / `xgb_scores` | `XGBoost_Classification` / Pipeline / dict | CPU XGBoost |
| `xgb_gpu` / `xgb_gpu_model` / `xgb_gpu_scores` | `XGBoost_Classification` / Pipeline / dict | GPU XGBoost（CUDA 不可用时为 `None`） |
| `logit` / `logit_model` / `logit_scores` | `Logistic_regression` / Pipeline / dict | 逻辑回归 |
| `logit_coef` / `logit_odds` | DataFrame | 系数（log-odds）与 odds ratio |
| `comparison` / `comparison_all` | DataFrame | CART、XGBoost、Logistic 的指标对比 |

数据流：

```text
CSV → CARTClassification.preprocess_data / data_preparation
    → x_train, y_train, x_test, y_test, groups_train_
    ├─→ CARTClassification.CART_Tree        → cart_scores
    ├─→ XGBoost_Classification.train_model  → xgb_scores
    ├─→ XGBoost_Classification(use_gpu).train_model → xgb_gpu_scores / ValueError
    └─→ Logistic_regression.main_part       → logit_scores
                                            → coefficients() → odds_ratio()
```

---

## 6. 设计要点小结

1. **防泄漏**：训练/测试按 `item_id` 分组划分；所有预处理在 CV 折内拟合。
2. **职责单一**：GPU 设备解析与训练只属于 `XGBoost_Classification`；`Logistic_regression` 不依赖 xgboost。
3. **跨平台防御**：CUDA 不可用时显式抛出 `ValueError`，不会静默使用 CPU 得到误导性结果。
4. **可解释性**：`coefficients()` 与 `odds_ratio()` 分离，OR 的计算步骤以明确代码逐行呈现。
5. **可比性**：三个模型共用同一份划分、同一评分口径（accuracy / AUC / log loss）。
