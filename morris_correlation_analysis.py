import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from SALib.sample import morris as morris_sampler
from SALib.analyze import morris as morris_analyzer
from sklearn.preprocessing import StandardScaler
import os
import inspect  # 用于检查函数签名
import matplotlib.font_manager as fm  # 用于字体管理

# 解决负号显示问题
plt.rcParams['axes.unicode_minus'] = False


class MorrisCorrelationAnalyzer:
    def __init__(self, data_path=None, output_dir='./results'):
        """初始化分析器"""
        self.data = None
        self.results = None
        self.data_path = data_path
        self.output_dir = output_dir

        # 设置中文字体
        self.setup_matplotlib_fonts()

        self.create_output_directory()

        # 定义测井曲线名称和TOC
        self.curve_names = ['GR', 'SP', 'PE', 'RD', 'AC', 'CNL', 'DEN', 'U', 'TH', 'K']
        self.target = 'TOC'

        # 定义Morris分析问题
        self.problem = {
            'num_vars': len(self.curve_names),
            'names': self.curve_names,
            'bounds': [[-3, 3]] * len(self.curve_names)  # 标准化后的数据范围大致为[-3,3]
        }

    def setup_matplotlib_fonts(self):
        """设置matplotlib支持中文显示"""
        # 定义可能的中文字体列表
        chinese_fonts = ['SimHei', 'WenQuanYi Micro Hei', 'Heiti TC',
                         'Microsoft YaHei', 'SimSun', 'Arial Unicode MS']

        # 检测系统中可用的中文字体
        available_fonts = [f.name for f in fm.fontManager.ttflist]
        available_chinese_fonts = [font for font in chinese_fonts if font in available_fonts]

        if available_chinese_fonts:
            # 使用第一个可用的中文字体
            plt.rcParams["font.family"] = available_chinese_fonts[0]
            print(f"使用可用的中文字体: {available_chinese_fonts[0]}")
        else:
            # 如果没有找到中文字体，使用默认字体并显示警告
            print("警告: 未找到可用的中文字体，图表中的中文可能无法正确显示")
            print(f"可用字体列表: {available_fonts[:10]}... (仅显示前10个)")
            plt.rcParams["font.family"] = ["sans-serif"]

    def create_output_directory(self):
        """创建输出目录"""
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

    def load_data(self, data_path=None):
        """加载数据"""
        if data_path:
            self.data_path = data_path

        if not self.data_path:
            # 生成示例数据
            np.random.seed(42)
            n_samples = 100
            X = np.random.randn(n_samples, len(self.curve_names))
            # 假设TOC与GR、AC、DEN有较强相关性
            y = 2 * X[:, 0] - 1.5 * X[:, 4] + 1.2 * X[:, 5] + 0.5 * np.random.randn(n_samples)

            self.data = pd.DataFrame(X, columns=self.curve_names)
            self.data[self.target] = y
            print("使用生成的示例数据")
        else:
            # 从文件加载数据
            try:
                file_ext = os.path.splitext(self.data_path)[1].lower()
                if file_ext == '.csv':
                    self.data = pd.read_csv(self.data_path)
                elif file_ext in ['.xlsx', '.xls']:
                    self.data = pd.read_excel(self.data_path)
                else:
                    raise ValueError(f"不支持的文件格式: {file_ext}")

                print(f"成功从{self.data_path}加载数据")

                # 检查必要的列是否存在
                missing_columns = [col for col in self.curve_names + [self.target] if col not in self.data.columns]
                if missing_columns:
                    raise ValueError(f"数据中缺少必要的列: {', '.join(missing_columns)}")

            except Exception as e:
                print(f"加载数据失败: {e}")
                # 生成示例数据作为备用
                self.load_data()

        return self.data

    def preprocess_data(self):
        """数据预处理：标准化"""
        if self.data is None:
            self.load_data()

        # 分离特征和目标
        X = self.data[self.curve_names].values
        y = self.data[self.target].values

        # 标准化特征
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        # 更新数据
        self.data[self.curve_names] = X_scaled

        return self.data

    def detect_salib_version(self):
        """检测SALib版本并返回兼容配置"""
        import SALib

        # 获取版本号
        try:
            version = SALib.__version__
            print(f"检测到SALib版本: {version}")
        except AttributeError:
            print("警告: 无法获取SALib版本号，使用通用兼容模式")
            version = "unknown"

        # 版本兼容性配置
        config = {
            'morris_sample_params': {},
            'morris_analyze_params': {}
        }

        # 检查Morris采样函数参数
        sig = inspect.signature(morris_sampler.sample)

        # 尝试找到步长参数
        step_params = ['grid_jump', 'grid_step']
        found_step_param = None

        for param in step_params:
            if param in sig.parameters:
                found_step_param = param
                break

        if found_step_param:
            config['morris_sample_params'][found_step_param] = 2
            print(f"使用Morris采样参数: {found_step_param}=2")
        else:
            print("警告: 未找到步长参数，使用默认配置")

        # 检查Morris分析函数参数
        analyze_sig = inspect.signature(morris_analyzer.analyze)
        if 'print_to_console' in analyze_sig.parameters:
            config['morris_analyze_params']['print_to_console'] = False

        return config

    def run_morris_analysis(self, n_trajectories=100):
        """运行Morris敏感性分析"""
        if self.data is None:
            self.preprocess_data()

        # 检测SALib版本和兼容参数
        version_config = self.detect_salib_version()

        try:
            # 使用检测到的参数配置
            param_values = morris_sampler.sample(
                self.problem,
                N=n_trajectories,
                num_levels=4,
                **version_config['morris_sample_params']
            )
        except Exception as e:
            # 尝试使用默认参数
            print(f"警告: 使用版本检测参数失败，尝试默认配置: {e}")
            try:
                param_values = morris_sampler.sample(
                    self.problem,
                    N=n_trajectories,
                    num_levels=4
                )
            except Exception as e2:
                raise ValueError(f"无法运行Morris采样: {e2}")

        # 定义模型函数 - 使用数据中的关系
        def model_function(params):
            # 找到最接近的实际数据点
            distances = np.sum((self.data[self.curve_names].values - params) ** 2, axis=1)
            closest_idx = np.argmin(distances)
            return self.data[self.target].values[closest_idx]

        # 运行模型并收集输出
        Y = np.array([model_function(params) for params in param_values])

        # 分析结果，使用兼容参数
        try:
            self.results = morris_analyzer.analyze(
                self.problem,
                param_values,
                Y,
                conf_level=0.95,
                **version_config['morris_analyze_params']
            )
        except Exception as e:
            # 尝试基本参数
            print(f"警告: 使用高级参数分析失败，尝试基本配置: {e}")
            self.results = morris_analyzer.analyze(
                self.problem,
                param_values,
                Y,
                conf_level=0.95
            )

        return self.results

    def plot_elementary_effects(self):
        """绘制基本效应图"""
        if self.results is None:
            self.run_morris_analysis()

        fig, axes = plt.subplots(2, 5, figsize=(20, 10))
        axes = axes.flatten()

        for i, curve in enumerate(self.curve_names):
            sns.scatterplot(x=self.data[curve], y=self.data[self.target], ax=axes[i])
            axes[i].set_title(f'{curve} vs {self.target}')
            axes[i].set_xlabel(curve)
            axes[i].set_ylabel(self.target)

        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/elementary_effects.png', dpi=300)
        return fig

    def plot_morris_results(self):
        """绘制Morris分析结果"""
        if self.results is None:
            self.run_morris_analysis()

        # 绘制均值和标准差
        fig, ax = plt.subplots(figsize=(10, 6))

        # 提取结果
        mu = self.results['mu']
        mu_star = self.results['mu_star']
        sigma = self.results['sigma']
        names = self.results['names']

        # 按mu_star排序
        idx = np.argsort(mu_star)[::-1]
        mu = mu[idx]
        mu_star = mu_star[idx]
        sigma = sigma[idx]
        names = [names[i] for i in idx]

        # 绘制散点图
        scatter = ax.scatter(mu_star, sigma, s=100, c=range(len(names)),
                             cmap='viridis', alpha=0.7)

        # 添加标签
        for i, (name, m, s) in enumerate(zip(names, mu_star, sigma)):
            ax.annotate(name, (m, s), xytext=(5, 5), textcoords='offset points')

        # 添加参考线
        ax.axhline(y=np.mean(sigma), color='r', linestyle='--', alpha=0.5)
        ax.axvline(x=np.mean(mu_star), color='g', linestyle='--', alpha=0.5)

        # 设置坐标轴和标题
        ax.set_xlabel('μ* (均值绝对值)', fontsize=12)
        ax.set_ylabel('σ (标准差)', fontsize=12)
        ax.set_title('Morris敏感性分析结果', fontsize=14)
        ax.grid(True, linestyle='--', alpha=0.7)

        # 添加颜色条表示参数顺序
        cbar = plt.colorbar(scatter)
        cbar.set_label('参数重要性排序', rotation=270, labelpad=20)

        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/morris_sensitivity.png', dpi=300)
        return fig

    def create_results_table(self):
        """创建结果表格"""
        if self.results is None:
            self.run_morris_analysis()

        # 提取结果
        mu = self.results['mu']
        mu_star = self.results['mu_star']
        sigma = self.results['sigma']
        names = self.results['names']

        # 创建DataFrame
        results_df = pd.DataFrame({
            '参数': names,
            'μ*': mu_star,
            'μ': mu,
            'σ': sigma,
            'μ*/σ': mu_star / sigma
        })

        # 按mu_star排序
        results_df = results_df.sort_values(by='μ*', ascending=False)
        results_df = results_df.reset_index(drop=True)

        # 添加排名
        results_df['排名'] = results_df.index + 1

        # 保存为CSV
        results_df.to_csv(f'{self.output_dir}/morris_results.csv', index=False)

        return results_df

    def select_optimal_parameters(self, threshold_mu_star=0.2, threshold_sigma=0.2):
        """参数优选"""
        if self.results is None:
            self.run_morris_analysis()

        results_df = self.create_results_table()

        # 优选标准
        # 1. 高μ*值：表示参数对输出的影响大
        # 2. 低σ值：表示参数的影响较稳定
        # 3. 高μ*/σ比值：表示参数的影响既大又稳定

        # 应用阈值
        selected_params = results_df[
            (results_df['μ*'] > threshold_mu_star) &
            (results_df['σ'] < threshold_sigma)
            ]

        # 如果没有参数满足两个条件，选择μ*最高的参数
        if len(selected_params) == 0:
            selected_params = results_df.sort_values(by='μ*', ascending=False).head(3)

        # 保存优选结果
        selected_params.to_csv(f'{self.output_dir}/optimal_parameters.csv', index=False)

        return selected_params

    def visualize_correlation_matrix(self):
        """可视化相关系数矩阵"""
        if self.data is None:
            self.preprocess_data()

        # 计算相关系数矩阵
        corr_matrix = self.data.corr()

        # 创建画布
        plt.figure(figsize=(12, 10))

        # 绘制热力图
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f',
                    square=True, linewidths=.5, cbar_kws={"shrink": .8})

        plt.title('测井曲线与TOC的相关系数矩阵', fontsize=15)
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/correlation_matrix.png', dpi=300)

        return corr_matrix

    def run_full_analysis(self):
        """运行完整分析流程"""
        print("开始Morris相关性分析...")

        # 加载和预处理数据
        self.preprocess_data()

        # 运行Morris分析
        self.run_morris_analysis()

        # 绘制基本效应图
        self.plot_elementary_effects()
        print("已生成基本效应图")

        # 绘制Morris分析结果
        self.plot_morris_results()
        print("已生成Morris敏感性分析图")

        # 创建结果表格
        results_table = self.create_results_table()
        print("已生成敏感性分析结果表格")

        # 参数优选
        optimal_params = self.select_optimal_parameters()
        print("已完成参数优选")

        # 可视化相关系数矩阵
        self.visualize_correlation_matrix()
        print("已生成相关系数矩阵热力图")

        print(f"分析完成，结果已保存至{self.output_dir}目录")

        return {
            'results_table': results_table,
            'optimal_params': optimal_params
        }


# 主程序入口
if __name__ == "__main__":
    # 创建分析器实例，指定Excel文件路径
    analyzer = MorrisCorrelationAnalyzer(data_path="YY3_TOC.xlsx")

    # 运行完整分析
    results = analyzer.run_full_analysis()

    # 打印结果
    print("\n敏感性分析结果:")
    print(results['results_table'])

    print("\n优选参数:")
    print(results['optimal_params'])