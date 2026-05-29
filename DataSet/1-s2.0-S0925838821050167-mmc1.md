# 论文方法与复现总结

## 论文信息

- **标题**: Key feature space for predicting the glass-forming ability of amorphous alloys revealed by gradient boosted decision trees model
- **作者**: X.W. Liu, Z.L. Long, W. Zhang, L.M. Yang (湘潭大学)
- **期刊**: Journal of Alloys and Compounds, Vol. 901, 163606 (2022)
- **DOI**: 10.1016/j.jallcom.2021.163606

---

## 1. 研究目标

利用梯度提升决策树 (GBDT) 模型预测非晶合金的玻璃形成能力 (Glass Forming Ability, GFA)，用临界铸造直径 Dmax 作为 GFA 的量化指标。

---

## 2. 数据集

- **数据量**: 820 条实验数据
- **来源**: 从已发表文献中收集
- **覆盖体系**: 20 种非晶合金体系 (Fe-, Zr-, Cu-, Mg-, La-, Ca-, Ti-, Ni-, Pd-, Ag-, Ce-, Co-, Hf-, Y-, Au-, Zn-, Gd-, Pr-, Er-, Lu-based)
- **Dmax 分布**: 不均衡 —— 73% 的数据 Dmax ≤ 5mm, 19% 在 5-10mm 范围, 仅 8% > 10mm

---

## 3. 特征 (7 个)

| 类别 | 特征 | 符号 | 含义 |
|------|------|------|------|
| 特征温度 | Glass transition temperature | Tg | 玻璃转变温度 |
| 特征温度 | Onset crystallization temperature | Tx | 起始晶化温度 |
| 特征温度 | Liquidus temperature | Tl | 液相线温度 |
| 组分性质 | Total electronegativity | TEN | 总电负性 |
| 拓扑结构 | Atomic size difference | δ | 原子尺寸差 |
| 拓扑结构 | Average atomic volume | VA | 平均原子体积 |
| 热力学 | Mixing entropy | Sm | 混合熵 |

### 特征计算公式

- **TEN** = Σ xk · ENk (xk: 原子分数, ENk: Pauling 电负性)
- **δ** = √[Σ xk(1 - rk/r̄)²] (r̄ = Σ xk·rk)
- **VA** = Σ xk · (4/3)πrk³
- **Sm** = -R Σ(xk ln xk) 或精确式 Sm = -R Σ γk ln γk (γk = xkVk/ΣxkVk)

---

## 4. 数据预处理

**Min-Max 归一化**: 将所有特征缩放到 [0, 1]

```
x' = (x - x_min) / (x_max - x_min)
```

---

## 5. 模型: GBDT 回归

### 算法流程
1. 初始化只有一个根节点的回归树 f₀(x)
2. 对每次迭代 m: 计算残差的负梯度 → 拟合第 m 棵 CART 回归树
3. 最终模型: F_M(x) = Σ f_m(x)

### 超参数调优

使用 **网格搜索 (Grid Search) + 10 折交叉验证**，优化以下 4 个超参数:

| 超参数 | 搜索范围 | 最优值 |
|--------|----------|--------|
| n_estimators | 1-500 | **148** |
| max_depth | 1-50 | **5** |
| max_leaf_nodes | 1-50 | **15** |
| min_samples_split | 2-50 | **5** |

### 评估指标
- **R²** (决定系数): 越大越好, 1 表示完美拟合
- **RMSE** (均方根误差): 越小越好

### 验证方法: 10 折交叉验证

---

## 6. 论文结果

### 预测性能
- **R² = 0.652**
- **RMSE = 2.85**

与 27 种先前报道的经验准则和其他 ML 模型相比，GBDT 模型具有最高的预测精度。

### 特征重要性 (Gini Importance)

| 排名 | 特征 | 重要性 |
|------|------|--------|
| 1 | Tl (液相线温度) | 最高 |
| 2 | Sm (混合熵) | |
| 3 | Tx (起始晶化温度) | |
| 4 | TEN (总电负性) | |
| 5 | VA (平均原子体积) | |
| 6 | Tg (玻璃转变温度) | |
| 7 | δ (原子尺寸差) | 最低 |

所有 7 个特征的重要性得分都远大于 0.05，新加入的 4 个特征 (TEN, δ, VA, Sm) 对模型不可忽略。

### 特征相关性
- Tg, Tl, Tx 之间有极强的正相关
- VA 与 TEN 呈强负相关
- δ 与 VA 呈强正相关
- δ 与 TEN 呈中度负相关

### RFECV 验证
使用递归特征消除 + 交叉验证 (RFECV) 确认：全部 7 个特征都对模型有益，组合使用效果最佳。

---

## 7. 已有复现工作 (项目当前状态)

### 7.1 项目结构
```
├── data/
│   ├── processed/           # 处理后的数据 (去重、异常值处理等)
│   └── README.md
├── paper/                   # 原始论文 PDF
├── reports/
│   └── baselines/           # 基准测试报告
├── runs/                    # 实验运行结果
│   ├── gbdt/                # GBDT 实验结果
│   ├── rf/                  # 随机森林实验结果
│   ├── rf_final_dataset/    # 最终数据集 RF 实验结果
│   └── xgboost/             # XGBoost 实验结果
├── scripts/
│   └── prepare_samples.py   # 样本准备脚本
├── GBDT.ipynb               # GBDT Jupyter Notebook
├── RF.ipynb                 # 随机森林 Jupyter Notebook
├── XGBoost.ipynb            # XGBoost Jupyter Notebook
├── output.csv               # 820 条原始数据
├── Final Dataset.csv        # 最终数据集
├── pyproject.toml           # Python 项目配置
└── uv.lock                  # 依赖锁定文件
```

### 7.2 依赖
- Python ≥ 3.11
- scikit-learn, xgboost, pandas, numpy, matplotlib, joblib, openpyxl

### 7.3 已有实验

#### GBDT 实验 (20260525_214308)
- 数据: `main_grouped_median.csv`
- 搜索: RandomizedSearchCV (350 次迭代)
- 交叉验证: GroupKFold (n_splits=10)
- 最优超参数: n_estimators=700, learning_rate=0.01, max_depth=7, max_leaf_nodes=16, min_samples_split=11
- **测试集 R² = 0.639** (5 个种子平均 R² = 0.538)
- 与论文 R²=0.652 接近，但使用了不同的超参数

#### 随机森林 & XGBoost 实验
- 已完成多组对照实验
- 包含不同数据分割策略 (ms70, ms80, final_dataset)

---

## 8. 复现要点与注意事项

### 8.1 与论文的差异
1. **数据集可能不同**: 论文原始数据可能存在重复/冲突，当前已做了去重和分组处理
2. **超参数搜索**: 论文使用 GridSearchCV (穷举)，当前使用 RandomizedSearchCV
3. **交叉验证**: 论文使用标准 10-fold，当前使用 GroupKFold

### 8.2 关键挑战
- 数据分布极不均衡 (小 Dmax 样本占主导)
- Dmax > 15mm 的样本预测效果差（样本量太少）
- 特征之间相关性复杂

### 8.3 建议改进方向
- 针对 Dmax > 15mm 的尾部数据进行过采样或加权
- 尝试其他特征 (如特征温度的组合参数)
- 对比不同特征工程方法
- 将论文的 GridSearch 超参数 (n=148, depth=5, leaf=15, split=5) 与当前的 RandomizedSearch 结果进行对比

---

## 9. 快速复现步骤

```bash
# 1. 进入项目目录
cd "C:\Users\user\Desktop\ScienceDirect_files_09May2025_11-45-23.007"

# 2. 安装依赖
uv sync

# 3. 运行 GBDT notebook
uv run jupyter notebook GBDT.ipynb

# 4. 或直接使用现有运行结果
# 查看 runs/gbdt/ 目录下的配置和指标
```