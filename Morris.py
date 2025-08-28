import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Callable
from sklearn.preprocessing import MinMaxScaler


def morris_screening(
        model: Callable,
        param_ranges: np.ndarray,
        num_trajectories: int = 20,
        levels: int = 10,
        grid_jump: int = 5
) -> dict:
    """
    Morris Screening (Elementary Effects)方法完整实现

    参数:
        model: 要分析的模型函数，输入为参数数组，输出为标量
        param_ranges: 参数范围数组，形状为(n_params, 2)，每行表示一个参数的[min, max]
        num_trajectories: 要生成的轨迹数量(默认20)
        levels: 参数离散化的水平数(默认10)
        grid_jump: 网格跳跃大小(默认5)

    返回:
        包含以下结果的字典:
            - 'mu': 各参数基本效应的均值
            - 'mu_star': 各参数基本效应绝对值的均值
            - 'sigma': 各参数基本效应的标准差
            - 'trajectories': 所有生成的轨迹
            - 'elementary_effects': 基本效应计算结果
    """
    # 参数数量
    n_params = param_ranges.shape[0]

    # 生成采样矩阵
    trajectories = _generate_trajectories(n_params, num_trajectories, levels, grid_jump)

    # 将采样点从[0, levels-1]映射到实际参数范围
    scaled_trajectories = _scale_trajectories(trajectories, param_ranges, levels)

    # 计算基本效应
    elementary_effects = _compute_elementary_effects(model, scaled_trajectories, param_ranges, levels, grid_jump)

    # 计算统计量
    mu = np.mean(elementary_effects, axis=0)
    mu_star = np.mean(np.abs(elementary_effects), axis=0)
    sigma = np.std(elementary_effects, axis=0)

    return {
        'mu': mu.tolist(),  # 转换为list以便JSON序列化
        'mu_star': mu_star.tolist(),
        'sigma': sigma.tolist(),
        'trajectories': trajectories.tolist(),
        'elementary_effects': elementary_effects.tolist()
    }


def _generate_trajectories(
        n_params: int,
        num_trajectories: int,
        levels: int,
        grid_jump: int
) -> np.ndarray:
    """生成Morris方法的轨迹(改进版)"""
    trajectories = []

    for _ in range(num_trajectories):
        while True:  # 确保生成有效的轨迹
            # 随机选择起点
            start_point = np.random.randint(0, levels, size=n_params)

            # 随机排列参数顺序
            param_order = np.random.permutation(n_params)

            # 构建轨迹
            trajectory = [start_point.copy()]
            current_point = start_point.copy()
            changed_params = []  # 记录哪些参数发生了变化

            for param in param_order:
                # 随机决定是增加还是减少
                delta = grid_jump if np.random.rand() > 0.5 else -grid_jump

                # 确保在网格范围内
                new_value = current_point[param] + delta
                new_value = np.clip(new_value, 0, levels - 1)

                # 只有当值实际发生变化时才添加到轨迹
                if new_value != current_point[param]:
                    current_point[param] = new_value
                    trajectory.append(current_point.copy())
                    changed_params.append(param)

            # 确保所有参数都发生了变化
            if len(set(changed_params)) == n_params and len(trajectory) == n_params + 1:
                trajectories.append(np.array(trajectory))
                break

    return np.array(trajectories)


def _scale_trajectories(
        trajectories: np.ndarray,
        param_ranges: np.ndarray,
        levels: int
) -> np.ndarray:
    """将轨迹从离散网格映射到实际参数范围"""
    scaled = np.zeros_like(trajectories, dtype=float)

    for i in range(trajectories.shape[0]):  # 遍历每个轨迹
        for j in range(trajectories.shape[1]):  # 遍历轨迹中的每个点
            # 线性映射到参数范围
            scaled[i, j, :] = param_ranges[:, 0] + (param_ranges[:, 1] - param_ranges[:, 0]) * trajectories[i, j, :] / (
                    levels - 1)

    return scaled


def _compute_elementary_effects(
        model: Callable,
        scaled_trajectories: np.ndarray,
        param_ranges: np.ndarray,
        levels: int,
        grid_jump: int
) -> np.ndarray:
    """计算基本效应(改进版)"""
    n_trajectories = scaled_trajectories.shape[0]
    n_params = scaled_trajectories.shape[2]

    elementary_effects = np.zeros((n_trajectories, n_params))

    for r in range(n_trajectories):
        trajectory = scaled_trajectories[r]
        n_steps = trajectory.shape[0] - 1

        # 计算模型输出
        y = np.array([model(point) for point in trajectory])

        # 计算每个步骤的基本效应
        for i in range(n_steps):
            # 找出哪个参数发生了变化
            diff_indices = np.where(trajectory[i + 1] != trajectory[i])[0]

            if len(diff_indices) == 0:
                raise ValueError(f"轨迹 {r} 中第 {i} 到 {i + 1} 步没有参数变化")

            changed_param = diff_indices[0]

            # 计算delta (实际变化量)
            delta = (trajectory[i + 1, changed_param] - trajectory[i, changed_param]) / (
                    param_ranges[changed_param, 1] - param_ranges[changed_param, 0]) * (levels - 1)

            # 确保delta不为零
            if np.abs(delta) < 1e-10:
                raise ValueError(f"参数 {changed_param} 的变化量太小 (delta={delta})")

            # 计算基本效应
            elementary_effects[r, changed_param] = (y[i + 1] - y[i]) / delta

    return elementary_effects


def load_and_preprocess_data(filepath: str) -> pd.DataFrame:
    """加载和预处理测井数据(支持Excel文件)"""
    # 读取Excel文件
    if filepath.endswith('.xlsx') or filepath.endswith('.xls'):
        data = pd.read_excel(filepath)
    else:
        raise ValueError("仅支持.xlsx或.xls格式的Excel文件")

    # 检查数据是否包含所需列
    required_columns = ['GR', 'SP', 'PE', 'RD', 'AC', 'CNL', 'DEN', 'U', 'TH', 'K', 'TOC']
    missing_cols = [col for col in required_columns if col not in data.columns]
    if missing_cols:
        raise ValueError(f"数据文件中缺少必要的列: {missing_cols}")

    # 选择需要的列并删除缺失值
    data = data[required_columns].dropna()

    # 数据标准化 (0-1范围)
    scaler = MinMaxScaler()
    data_scaled = pd.DataFrame(scaler.fit_transform(data), columns=required_columns)

    return data_scaled


def create_model(data: pd.DataFrame, target_var: str) -> Callable:
    """创建用于Morris分析的模型"""
    # 准备数据
    X = data.drop(columns=[target_var]).values
    y = data[target_var].values

    # 这里使用简单的KNN模型作为示例
    from sklearn.neighbors import KNeighborsRegressor
    model = KNeighborsRegressor(n_neighbors=5)
    model.fit(X, y)

    # 返回预测函数
    return lambda x: model.predict([x])[0]


def analyze_all_variables(data: pd.DataFrame) -> dict:
    """分析所有变量之间的关系"""
    results = {}
    variables = data.columns.tolist()

    for target_var in variables:
        print(f"Analyzing dependencies for {target_var}...")

        # 创建模型
        model = create_model(data, target_var)

        # 参数范围 (0-1，因为数据已经标准化)
        param_ranges = np.array([[0, 1]] * (len(variables) - 1))

        # 运行Morris分析
        try:
            morris_results = morris_screening(
                model=model,
                param_ranges=param_ranges,
                num_trajectories=30,
                levels=10,
                grid_jump=5
            )

            # 存储结果
            results[target_var] = {
                'mu': morris_results['mu'],
                'mu_star': morris_results['mu_star'],
                'sigma': morris_results['sigma'],
                'input_vars': [v for v in variables if v != target_var]
            }
        except Exception as e:
            print(f"分析 {target_var} 时出错: {e}")
            continue

    return results


def visualize_results(results: dict):
    """可视化Morris分析结果"""
    for target_var, result in results.items():
        plt.figure(figsize=(12, 6))

        # 创建DataFrame便于绘图
        df = pd.DataFrame({
            'Variable': result['input_vars'],
            'mu_star': result['mu_star'],
            'sigma': result['sigma']
        }).sort_values('mu_star', ascending=False)

        # 绘制条形图
        plt.bar(df['Variable'], df['mu_star'], color='skyblue')

        # 添加误差线表示sigma
        plt.errorbar(df['Variable'], df['mu_star'], yerr=df['sigma'],
                     fmt='o', color='red', capsize=5)

        plt.title(f"Morris Analysis for {target_var}\nμ* (importance) with σ (nonlinearity)")
        plt.ylabel("μ* ± σ")
        plt.xticks(rotation=45)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.show()


def save_results(results: dict, filename: str):
    """保存结果到JSON文件(处理numpy数组的序列化)"""
    import json
    from json import JSONEncoder

    class NumpyArrayEncoder(JSONEncoder):
        def default(self, obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, (np.int_, np.intc, np.intp, np.int8,
                                  np.int16, np.int32, np.int64, np.uint8,
                                  np.uint16, np.uint32, np.uint64)):
                return int(obj)
            elif isinstance(obj, (np.float_, np.float16, np.float32,
                                  np.float64)):
                return float(obj)
            return JSONEncoder.default(self, obj)

    with open(filename, 'w') as f:
        json.dump(results, f, indent=4, cls=NumpyArrayEncoder)


def main():
    try:
        # 1. 加载数据 (替换为您的Excel文件路径)
        data = load_and_preprocess_data('YY3_TOC.xlsx')  # 修改为您的Excel文件名

        # 2. 检查数据
        print("数据预览:")
        print(data.head())

        # 3. 分析所有变量关系
        results = analyze_all_variables(data)

        # 4. 可视化结果
        visualize_results(results)

        # 5. 保存结果
        save_results(results, 'morris_results.json')
        print("分析结果已保存到 morris_results.json")

    except Exception as e:
        print(f"发生错误: {e}")
        print("请检查:")
        print("1. 文件路径是否正确")
        print("2. 文件是否为Excel格式(.xlsx或.xls)")
        print("3. 文件是否包含GR,SP,PE,RD,AC,CNL,DEN,U,TH,K,TOC列")
        print("4. 文件是否损坏")


if __name__ == "__main__":
    main()