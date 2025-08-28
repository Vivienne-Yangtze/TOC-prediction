import pandas as pd
import numpy as np
import csv
import openpyxl
from sklearn.metrics import mean_squared_error, r2_score
from sklearn import svm
from sklearn.model_selection import GridSearchCV, cross_val_predict, KFold
from sklearn.preprocessing import StandardScaler
import joblib
import matplotlib.pyplot as plt
from matplotlib import rcParams
import os

def max_min_normalization(data, max_value, min_value):
    data_shape = data.shape
    data_rows = data_shape[0]
    data_cols = data_shape[1]
    for i in range(0, data_rows, 1):
        for j in range(0, data_cols, 1):
            data[i][j] = (data[i][j]-min_value[j])/(max_value[j]-min_value[j])

# 路径设置
path = 'D:\\project\\pythonProject\\11\\'
os.makedirs(os.path.join(path, '模型'), exist_ok=True)

# 加载数据
train = pd.read_excel(path+'TOC.xlsx', sheet_name='训练集(备)')
test = pd.read_excel(path+'TOC.xlsx', sheet_name='测试集')

# 准备数据
features = ['RD', 'AC', 'CNL', 'DEN']
target = 'TOC'

train_data = train[features].values
train_target = train[[target]].values.ravel()
test_data = test[features].values
test_target = test[[target]].values.ravel()

# 数据标准化
scaler = StandardScaler().fit(train_data)
train_data_scaled = scaler.transform(train_data)
test_data_scaled = scaler.transform(test_data)

# 设置交叉验证
cv = KFold(n_splits=5, shuffle=True, random_state=42)

# 定义模型和参数网格
svr = svm.SVR(kernel='rbf')
param_dict = {'C': np.arange(1.0, 10.1, 0.1),
              'gamma': np.arange(1, 10.1, 0.1)}

# 使用交叉验证进行网格搜索
grid_search = GridSearchCV(estimator=svr,
                          param_grid=param_dict,
                          cv=cv,
                          scoring='neg_mean_squared_error',
                          n_jobs=-1,
                          verbose=1)
grid_search.fit(train_data_scaled, train_target)

# 获取最佳模型
best_svr = grid_search.best_estimator_

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # Windows系统常用黑体
plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题

# 交叉验证预测
cv_predictions = cross_val_predict(best_svr, train_data_scaled, train_target, cv=cv)

# 计算交叉验证指标
cv_mre = np.mean(np.abs((cv_predictions - train_target) / (train_target + 1e-10)))
cv_mse = mean_squared_error(train_target, cv_predictions)
cv_r2 = r2_score(train_target, cv_predictions)

print("\n交叉验证结果:")
print(f"平均相对误差(MRE): {cv_mre:.4f}")
print(f"均方误差(MSE): {cv_mse:.4f}")
print(f"拟合优度(R²): {cv_r2:.4f}")

# 使用最佳模型在整个训练集上训练
best_svr.fit(train_data_scaled, train_target)

# 训练集预测
train_predict = best_svr.predict(train_data_scaled)
train_mre = np.mean(np.abs((train_predict - train_target) / (train_target + 1e-10)))
train_mse = mean_squared_error(train_target, train_predict)
train_r2 = r2_score(train_target, train_predict)

print("\n训练集结果:")
print(f"平均相对误差(MRE): {train_mre:.4f}")
print(f"均方误差(MSE): {train_mse:.4f}")
print(f"拟合优度(R²): {train_r2:.4f}")

# 测试集预测
test_predict = best_svr.predict(test_data_scaled)
test_mre = np.mean(np.abs((test_predict - test_target) / (test_target + 1e-10)))
test_mse = mean_squared_error(test_target, test_predict)
test_r2 = r2_score(test_target, test_predict)

print("\n测试集结果:")
print(f"平均相对误差(MRE): {test_mre:.4f}")
print(f"均方误差(MSE): {test_mse:.4f}")
print(f"拟合优度(R²): {test_r2:.4f}")

# 输出最佳参数
print('\n最佳参数:', grid_search.best_params_)
print('最佳交叉验证分数(Neg MSE):', grid_search.best_score_)

# 保存交叉验证结果
cv_results = grid_search.cv_results_
with open(path + 'svr交叉验证结果.csv', 'w', newline='', encoding='gbk') as csv_file:
    writer = csv.writer(csv_file)
    writer.writerow(['惩罚因子', 'gamma', '交叉验证平均MSE'])
    for i in range(len(cv_results['params'])):
        writer.writerow([
            cv_results['params'][i]['C'],
            cv_results['params'][i]['gamma'],
            -cv_results['mean_test_score'][i]  # 转换为正数
        ])

# 可视化交叉验证结果
plt.figure(figsize=(12, 6))
plt.scatter(train_target, cv_predictions, alpha=0.5, label='CV预测值')
plt.plot([min(train_target), max(train_target)],
         [min(train_target), max(train_target)],
         'r--', label='理想线')
plt.xlabel('真实TOC值')
plt.ylabel('预测TOC值')
plt.title('交叉验证预测结果 (5折)')
plt.legend()
plt.grid()
plt.savefig(path + '交叉验证预测图.png')
plt.show()

# 可视化训练集结果
plt.figure(figsize=(12, 6))
plt.scatter(train_target, train_predict, alpha=0.5, label='训练集预测值')
plt.plot([min(train_target), max(train_target)],
         [min(train_target), max(train_target)],
         'r--', label='理想线')
plt.xlabel('真实TOC值')
plt.ylabel('预测TOC值')
plt.title('训练集预测结果')
plt.legend()
plt.grid()
plt.savefig(path + '训练集预测图.png')
plt.show()

# 可视化测试集结果
plt.figure(figsize=(12, 6))
plt.scatter(test_target, test_predict, alpha=0.5, label='测试集预测值')
plt.plot([min(test_target), max(test_target)],
         [min(test_target), max(test_target)],
         'r--', label='理想线')
plt.xlabel('真实TOC值')
plt.ylabel('预测TOC值')
plt.title('测试集预测结果')
plt.legend()
plt.grid()
plt.savefig(path + '测试集预测图.png')
plt.show()

# 保存模型
joblib.dump({
    'model': best_svr,
    'scaler': scaler,
    'features': features,
    'target': target
}, os.path.join(path, '模型', 'svr_cv_model.m'))

# 保存预测结果
def save_predictions(filename, true_values, pred_values):
    with open(path + filename, 'w', newline='', encoding='gbk') as f:
        writer = csv.writer(f)
        writer.writerow(['真实值', '预测值', '相对误差'])
        for true, pred in zip(true_values, pred_values):
            writer.writerow([true, pred, abs((pred-true)/(true + 1e-10))])

save_predictions('交叉验证预测结果.csv', train_target, cv_predictions)
save_predictions('训练集预测结果.csv', train_target, train_predict)
save_predictions('测试集预测结果.csv', test_target, test_predict)