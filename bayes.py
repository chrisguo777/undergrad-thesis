# 定义目标函数，用于评估不同阈值组合的性能
def evaluate_thresholds(threshold_1, threshold_2, y_true, y_pred_proba):
    """
    根据给定的阈值组合计算模型的 F1 分数。
    :param threshold_1: 类别 1 的阈值
    :param threshold_2: 类别 2 的阈值
    :param y_true: 真实标签
    :param y_pred_proba: 模型预测的概率分布
    :return: F1 分数
    """
    # 根据阈值调整预测
    y_pred = np.zeros_like(y_true)
    y_pred[y_pred_proba[:, 2] >= threshold_2] = 2
    y_pred[(y_pred_proba[:, 1] >= threshold_1) & (y_pred != 2)] = 1

    # 计算 F1 分数
    f1 = f1_score(y_true, y_pred, average='macro')
    return f1

# 网格搜索不同的阈值组合
best_f1 = -1
best_thresholds = (0.4, 0.4)  # 初始阈值
for t1 in np.linspace(0.1, 0.9, 9):  # 类别 1 的阈值范围
    for t2 in np.linspace(0.1, 0.9, 9):  # 类别 2 的阈值范围
        f1 = evaluate_thresholds(t1, t2, y_train_resampled, y_pred_train_proba)
        if f1 > best_f1:
            best_f1 = f1
            best_thresholds = (t1, t2)

print(f"最佳阈值组合: 类别 1 阈值 = {best_thresholds[0]}, 类别 2 阈值 = {best_thresholds[1]}")
# 定义目标函数
def optimize_thresholds(t1, t2):
    """
    贝叶斯优化目标函数，根据阈值组合计算 F1 分数。
    :param t1: 类别 1 的阈值
    :param t2: 类别 2 的阈值
    :return: F1 分数
    """
    f1 = evaluate_thresholds(t1, t2, y_test, y_pred_proba)
    return f1

# 定义搜索空间
pbounds = {
    't1': (0.1, 0.9),  # 类别 1 的阈值范围
    't2': (0.1, 0.9)   # 类别 2 的阈值范围
}

# 初始化贝叶斯优化器
optimizer = BayesianOptimization(
    f=optimize_thresholds,
    pbounds=pbounds,
    random_state=42
)

# 开始优化
optimizer.maximize(init_points=5, n_iter=30)

# 输出最佳阈值
best_thresholds = optimizer.max['params']
print(f"最佳阈值组合: 类别 1 阈值 = {best_thresholds['t1']}, 类别 2 阈值 = {best_thresholds['t2']}")