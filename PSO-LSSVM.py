import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# 最小二乘支持向量机实现
class LSSVM:
    def __init__(self, gamma=1.0, kernel='rbf', sigma=1.0):
        self.gamma = gamma  # 正则化参数
        self.kernel = kernel  # 核函数类型
        self.sigma = sigma  # RBF核参数
        self.alpha = None
        self.b = None
        self.X_train = None

    def _kernel_function(self, x, y):
        if self.kernel == 'rbf':
            return np.exp(-np.linalg.norm(x - y) ** 2 / (2 * self.sigma ** 2))
        elif self.kernel == 'linear':
            return np.dot(x, y)
        else:
            raise ValueError("不支持的核函数类型")

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.X_train = X

        # 构建核矩阵
        K = np.zeros((n_samples, n_samples))
        for i in range(n_samples):
            for j in range(n_samples):
                K[i, j] = self._kernel_function(X[i], X[j])

        # 构建LSSVM方程组
        Omega = K + np.eye(n_samples) / self.gamma
        ones = np.ones(n_samples)
        A = np.vstack((np.hstack(([0], ones.T)),
                       np.hstack((ones, Omega))))
        b = np.hstack(([0], y))

        # 解方程组
        solution = np.linalg.solve(A, b)
        self.b = solution[0]
        self.alpha = solution[1:]

    def predict(self, X):
        y_pred = np.zeros(X.shape[0])
        for i in range(X.shape[0]):
            s = 0
            for j in range(self.X_train.shape[0]):
                s += self.alpha[j] * self._kernel_function(X[i], self.X_train[j])
            y_pred[i] = s + self.b
        return np.sign(y_pred)


# 粒子群优化算法
class PSO:
    def __init__(self, n_particles, dimensions, bounds, max_iter, objective_func):
        self.n_particles = n_particles
        self.dimensions = dimensions
        self.bounds = bounds
        self.max_iter = max_iter
        self.objective_func = objective_func

        # 初始化粒子位置和速度
        self.positions = np.random.uniform(low=bounds[0], high=bounds[1],
                                           size=(n_particles, dimensions))
        self.velocities = np.random.uniform(low=-1, high=1,
                                            size=(n_particles, dimensions))

        # 初始化个体最优和全局最优
        self.pbest_positions = self.positions.copy()
        self.pbest_scores = np.full(n_particles, np.inf)
        self.gbest_position = None
        self.gbest_score = np.inf

        # PSO参数
        self.w = 0.729  # 惯性权重
        self.c1 = 1.49445  # 个体学习因子
        self.c2 = 1.49445  # 全局学习因子

    def optimize(self):
        for _ in range(self.max_iter):
            for i in range(self.n_particles):
                # 计算适应度
                current_score = self.objective_func(self.positions[i])

                # 更新个体最优
                if current_score < self.pbest_scores[i]:
                    self.pbest_scores[i] = current_score
                    self.pbest_positions[i] = self.positions[i].copy()

                # 更新全局最优
                if current_score < self.gbest_score:
                    self.gbest_score = current_score
                    self.gbest_position = self.positions[i].copy()

            # 更新速度和位置
            for i in range(self.n_particles):
                r1, r2 = np.random.random(), np.random.random()
                cognitive = self.c1 * r1 * (self.pbest_positions[i] - self.positions[i])
                social = self.c2 * r2 * (self.gbest_position - self.positions[i])
                self.velocities[i] = self.w * self.velocities[i] + cognitive + social

                # 限制速度范围
                self.velocities[i] = np.clip(self.velocities[i], -1, 1)

                # 更新位置
                self.positions[i] += self.velocities[i]

                # 限制位置在边界内
                self.positions[i] = np.clip(self.positions[i], self.bounds[0], self.bounds[1])

        return self.gbest_position, self.gbest_score


# 加载数据集并进行预处理
data = load_breast_cancer()
X = data.data
y = data.target
y[y == 0] = -1  # 将标签转换为-1和1

# 数据标准化
scaler = StandardScaler()
X = scaler.fit_transform(X)

# 划分训练集和测试集
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


# 定义目标函数（适应度函数）
def objective_function(params):
    gamma, sigma = params
    model = LSSVM(gamma=gamma, kernel='rbf', sigma=sigma)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_train)
    return 1 - accuracy_score(y_train, y_pred)  # 最小化错误率


# PSO参数设置
n_particles = 20
dimensions = 2  # gamma和sigma
bounds = [0.1, 100]  # gamma和sigma的范围
max_iter = 50

# 运行PSO优化
pso = PSO(n_particles=n_particles, dimensions=dimensions, bounds=bounds,
          max_iter=max_iter, objective_func=objective_function)
best_params, best_score = pso.optimize()

print(f"最佳参数: gamma={best_params[0]}, sigma={best_params[1]}")
print(f"最佳训练准确率: {1 - best_score:.4f}")

# 使用最佳参数在测试集上评估
best_gamma, best_sigma = best_params
final_model = LSSVM(gamma=best_gamma, kernel='rbf', sigma=best_sigma)
final_model.fit(X_train, y_train)
y_pred = final_model.predict(X_test)
test_accuracy = accuracy_score(y_test, y_pred)
print(f"测试集准确率: {test_accuracy:.4f}")