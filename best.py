import pandas as pd
import numpy as np
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier
from sklearn.metrics import f1_score
from collections import Counter
from sklearn.preprocessing import StandardScaler
import itertools  # 用于生成参数组合，替代 GridSearch 的内部逻辑

# ----------------------------------------------------
# 1. 数据加载与准备
# ----------------------------------------------------
try:
    # 尝试加载用户提供的 train.csv 和 test.csv 文件
    train_df = pd.read_csv("train.csv")
    test_df = pd.read_csv("test.csv")
    print("数据加载成功：train.csv 和 test.csv")
except FileNotFoundError as e:
    # 如果文件不存在，则抛出错误并终止执行
    print(f"错误：未找到文件 {e}。请确保 train.csv 和 test.csv 已正确上传。")
    raise

# 定义特征列和目标列
features = ['magnitude', 'depth', 'cdi', 'mmi', 'sig']
target = 'label'

# 提取训练集数据
X_train_full = train_df[features].values
y_train_full = train_df[target].values
num_classes = len(np.unique(y_train_full))

# 提取测试集数据和ID
X_test = test_df[features].values
test_ids = test_df['id']

# 标准化特征
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_full)
X_test_scaled = scaler.transform(X_test)

# ----------------------------------------------------
# 2. 训练逻辑过程：计算样本权重 (Cost-Sensitive GBDT)
# ----------------------------------------------------
print("\n--- 步骤 1: 计算类别平衡权重 (逆频率) ---")

# 1. 计算每个类别的样本数量
class_counts = Counter(y_train_full)
total_samples = len(y_train_full)

# 2. 计算并存储每个类别的权重（逆频率逻辑）
class_weights = {}
for label, count in class_counts.items():
    # 权重 = 总样本数 / (类别数 * 该类别样本数)
    weight = total_samples / (num_classes * count)
    class_weights[label] = weight

print(f"训练集类别分布: {class_counts}")
print(f"计算出的类别权重: {class_weights}")

# 3. 生成完整的样本权重数组 (用于整个 Grid Search 过程)
sample_weights_full = np.array([class_weights[label] for label in y_train_full])

# ----------------------------------------------------
# 3. 详细的 Grid Search (参数搜索) + K-Fold (交叉验证) 循环原理
# ----------------------------------------------------
print("\n--- 步骤 2: 手动 Grid Search + 加权 K-Fold 交叉验证 ---")

# 1. 定义要搜索的参数网格
param_grid = {
    'n_estimators': [100, 200, 300],
    'learning_rate': [0.05, 0.1, 0.2],
    'max_depth': [3, 5],
}

# 2. 初始化跟踪变量和CV设置
best_score_overall = -1.0
best_params_overall = {}
N_SPLITS = 5
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

# 3. 生成所有参数组合 (取代 GridSearchCV 的内部迭代器)
keys, values = zip(*param_grid.items())
# itertools.product 生成所有参数值的笛卡尔积
param_combinations = [dict(zip(keys, v)) for v in itertools.product(*values)]

# 4. 外部循环：遍历所有参数组合
for params in param_combinations:
    # 设置当前参数，并添加固定的泛化参数
    current_params = params.copy()
    current_params.update({
        'subsample': 0.7,
        'colsample_bytree': 0.7,
        'min_child_weight': 1  # 简化为固定值
    })
    cv_scores = []

    print(f"\n- 正在测试参数组合: {current_params}")

    # 5. 内部循环：执行 K-Fold 交叉验证
    for fold, (train_index, val_index) in enumerate(skf.split(X_train_scaled, y_train_full)):
        # 数据和权重分割：获取该折叠的训练集、验证集和对应的权重
        X_train_fold, X_val_fold = X_train_scaled[train_index], X_train_scaled[val_index]
        y_train_fold, y_val_fold = y_train_full[train_index], y_train_full[val_index]
        # 核心：获取该折叠训练集对应的样本权重
        sample_weights_fold = sample_weights_full[train_index]

        # 6. 模型初始化和加权训练
        model = XGBClassifier(
            objective='multi:softmax',
            num_class=num_classes,
            random_state=42,
            use_label_encoder=False,
            eval_metric='merror',
            **current_params  # 导入当前测试的参数
        )

        # 使用样本权重进行训练
        model.fit(
            X_train_fold,
            y_train_fold,
            sample_weight=sample_weights_fold  # <--- 核心：加权训练
        )

        # 7. 评估 Macro F1 Score
        y_pred_val = model.predict(X_val_fold)
        fold_f1 = f1_score(y_val_fold, y_pred_val, average='macro')
        cv_scores.append(fold_f1)

    # 8. 比较并更新最优参数
    average_cv_f1 = np.mean(cv_scores)
    print(f"  --> 平均 Macro F1 Score: {average_cv_f1:.4f}")

    if average_cv_f1 > best_score_overall:
        best_score_overall = average_cv_f1
        best_params_overall = current_params.copy()

# 打印最终搜索结果
print(f"\n手动 Grid Search 结束。")
print(f"最优 Macro-F1 (CV): {best_score_overall:.4f}")
print(f"最优参数: {best_params_overall}")

# ----------------------------------------------------
# 4. 最终模型训练、预测与导出
# ----------------------------------------------------

# 使用找到的最优参数训练最终模型
final_xgb_model = XGBClassifier(
    objective='multi:softmax',
    num_class=num_classes,
    random_state=42,
    use_label_encoder=False,
    eval_metric='merror',
    **best_params_overall  # 导入手动搜索到的最优参数
)

print("\n--- 步骤 3: 使用最优参数和全部训练数据进行最终训练 ---")
# 在整个训练集上使用最优参数和**完整的样本权重**进行最终训练
final_xgb_model.fit(X_train_scaled, y_train_full, sample_weight=sample_weights_full)
print("最终模型训练完成。")

# 对测试集进行最终预测
final_predictions = final_xgb_model.predict(X_test_scaled)

# 将预测结果转换为提交所需的 DataFrame (id, label)
submission_df = pd.DataFrame({
    'id': test_ids,
    'label': final_predictions
})

# 打印最终提交文件的预览
print("\n--- 提交文件预览 ---")
print(submission_df.head())

# 导出提交文件
output_filename = 'task1_manual_weighted_grid_search_submission.csv'
submission_df.to_csv(output_filename, index=False)
print(f"\n最终预测文件已成功导出为：'{output_filename}'")
