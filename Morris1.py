import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from SALib.sample import morris as morris_sampler
from SALib.analyze import morris as morris_analyzer
from sklearn.preprocessing import StandardScaler
import os
import inspect
import matplotlib.font_manager as fm

plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题


class MorrisCorrelationAnalyzer:
    def __init__(self, data_path=None, output_dir='./Morris'):
        """Initialize analyzer"""
        self.data = None
        self.results = None
        self.data_path = data_path
        self.output_dir = output_dir

        self.setup_matplotlib_fonts()
        self.create_output_directory()

        # Define log curve names and TOC (English labels)
        self.curve_names = ['GR', 'SP', 'PE', 'RD', 'AC', 'CNL', 'DEN', 'U', 'TH', 'K']
        self.target = 'TOC'  # Keep as English abbreviation

        # Define Morris analysis problem
        self.problem = {
            'num_vars': len(self.curve_names),
            'names': self.curve_names,
            'bounds': [[-3, 3]] * len(self.curve_names)
        }

    def setup_matplotlib_fonts(self):
        """Set up Matplotlib fonts (English display by default)"""
        plt.rcParams["font.family"] = "sans-serif"
        print("Using sans-serif font for English display")

    def create_output_directory(self):
        """Create output directory"""
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
            print(f"Directory created: {self.output_dir}")

    def load_data(self, data_path=None):
        """Load dataset"""
        if data_path:
            self.data_path = data_path

        if not self.data_path:
            # Generate sample data
            np.random.seed(42)
            n_samples = 100
            X = np.random.randn(n_samples, len(self.curve_names))
            y = 2 * X[:, 0] - 1.5 * X[:, 4] + 1.2 * X[:, 5] + 0.5 * np.random.randn(n_samples)

            self.data = pd.DataFrame(X, columns=self.curve_names)
            self.data[self.target] = y
            print("Using generated sample data")
        else:
            # Load from file (modified to YY3_TOC1.xlsx)
            try:
                file_ext = os.path.splitext(self.data_path)[1].lower()
                if file_ext == '.csv':
                    self.data = pd.read_csv(self.data_path)
                elif file_ext in ['.xlsx', '.xls']:
                    self.data = pd.read_excel(self.data_path)  # Load Excel file
                else:
                    raise ValueError(f"Unsupported file format: {file_ext}")

                print(f"Data loaded from: {self.data_path}")

                # Check required columns (English names)
                missing_columns = [col for col in self.curve_names + [self.target] if col not in self.data.columns]
                if missing_columns:
                    raise ValueError(f"Missing columns: {', '.join(missing_columns)}")

            except Exception as e:
                print(f"Data loading failed: {e}")
                self.load_data()

        return self.data

    def preprocess_data(self):
        """Preprocess data: Standardization"""
        if self.data is None:
            self.load_data()

        X = self.data[self.curve_names].values
        y = self.data[self.target].values

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        self.data[self.curve_names] = X_scaled

        return self.data

    def detect_salib_version(self):
        """Detect SALib version for compatibility"""
        import SALib

        try:
            version = SALib.__version__
            print(f"SALib version detected: {version}")
        except AttributeError:
            print("Warning: SALib version unknown, using generic compatibility mode")
            version = "unknown"

        config = {
            'morris_sample_params': {},
            'morris_analyze_params': {}
        }

        sig = inspect.signature(morris_sampler.sample)
        step_params = ['grid_jump', 'grid_step']
        found_step_param = None

        for param in step_params:
            if param in sig.parameters:
                found_step_param = param
                break

        if found_step_param:
            config['morris_sample_params'][found_step_param] = 2
            print(f"Using Morris sampling parameter: {found_step_param}=2")
        else:
            print("Warning: Step parameter not found, using default configuration")

        analyze_sig = inspect.signature(morris_analyzer.analyze)
        if 'print_to_console' in analyze_sig.parameters:
            config['morris_analyze_params']['print_to_console'] = False

        return config

    def run_morris_analysis(self, n_trajectories=100):
        """Run Morris sensitivity analysis"""
        if self.data is None:
            self.preprocess_data()

        version_config = self.detect_salib_version()

        try:
            param_values = morris_sampler.sample(
                self.problem,
                N=n_trajectories,
                num_levels=4,
                **version_config['morris_sample_params']
            )
        except Exception as e:
            print(f"Warning: Version-specific sampling failed, using default parameters: {e}")
            try:
                param_values = morris_sampler.sample(
                    self.problem,
                    N=n_trajectories,
                    num_levels=4
                )
            except Exception as e2:
                raise ValueError(f"Morris sampling failed: {e2}")

        # Model function (English comments)
        def model_function(params):
            distances = np.sum((self.data[self.curve_names].values - params) ** 2, axis=1)
            closest_idx = np.argmin(distances)
            return self.data[self.target].values[closest_idx]

        Y = np.array([model_function(params) for params in param_values])

        try:
            self.results = morris_analyzer.analyze(
                self.problem,
                param_values,
                Y,
                conf_level=0.95,
                **version_config['morris_analyze_params']
            )
        except Exception as e:
            print(f"Warning: Advanced analysis parameters failed, using basic configuration: {e}")
            self.results = morris_analyzer.analyze(
                self.problem,
                param_values,
                Y,
                conf_level=0.95
            )

        return self.results

    def plot_elementary_effects(self):
        """Plot elementary effects with linear regression equations and R²"""
        if self.results is None:
            self.run_morris_analysis()

        fig, axes = plt.subplots(2, 5, figsize=(20, 12))  # Increased figure height for text
        axes = axes.flatten()

        for i, curve in enumerate(self.curve_names):
            x = self.data[curve]
            y = self.data[self.target]

            # Plot scatter plot
            sns.scatterplot(x=x, y=y, ax=axes[i], alpha=0.6, edgecolor='w')

            # Calculate linear regression
            slope, intercept = np.polyfit(x, y, 1)
            r_squared = np.corrcoef(x, y)[0, 1] ** 2

            # Format equations
            eqn = f'y = {slope:.2f}x + {intercept:.2f}'
            r2 = f'R² = {r_squared:.2f}'

            # Add text annotations with white background
            ax = axes[i]
            ax.text(0.95, 0.95, eqn, transform=ax.transAxes,
                    ha='right', va='top', fontsize=10,
                    bbox=dict(facecolor='white', alpha=0.8))
            ax.text(0.95, 0.90, r2, transform=ax.transAxes,
                    ha='right', va='top', fontsize=10,
                    bbox=dict(facecolor='white', alpha=0.8))

            # Set labels and title
            ax.set_title(f'{curve} vs {self.target}', fontsize=12)
            ax.set_xlabel(curve, fontsize=10)
            ax.set_ylabel(self.target, fontsize=10)
            ax.grid(True, linestyle='--', alpha=0.3)

        plt.tight_layout(pad=3)  # Adjust padding between subplots
        plt.savefig(f'{self.output_dir}/elementary_effects.png', dpi=300)
        return fig

    def plot_morris_results(self):
        """Plot Morris analysis results (English labels)"""
        if self.results is None:
            self.run_morris_analysis()

        fig, ax = plt.subplots(figsize=(10, 6))

        mu = self.results['mu']
        mu_star = self.results['mu_star']
        sigma = self.results['sigma']
        names = self.results['names']

        idx = np.argsort(mu_star)[::-1]
        mu = mu[idx]
        mu_star = mu_star[idx]
        sigma = sigma[idx]
        names = [names[i] for i in idx]

        scatter = ax.scatter(mu_star, sigma, s=100, c=range(len(names)),
                             cmap='viridis', alpha=0.7)

        for i, (name, m, s) in enumerate(zip(names, mu_star, sigma)):
            ax.annotate(name, (m, s), xytext=(5, 5), textcoords='offset points', fontsize=10)

        ax.axhline(y=np.mean(sigma), color='r', linestyle='--', alpha=0.5)
        ax.axvline(x=np.mean(mu_star), color='g', linestyle='--', alpha=0.5)

        ax.set_xlabel('μ* (Mean Absolute Value)', fontsize=12)
        ax.set_ylabel('σ (Standard Deviation)', fontsize=12)
        ax.set_title('Morris Sensitivity Analysis Results', fontsize=14)
        ax.grid(True, linestyle='--', alpha=0.7)

        cbar = plt.colorbar(scatter)
        cbar.set_label('Parameter Importance Rank', rotation=270, labelpad=20)

        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/morris_sensitivity.png', dpi=300)
        return fig

    def create_results_table(self):
        """Create results table (English headers)"""
        if self.results is None:
            self.run_morris_analysis()

        mu = self.results['mu']
        mu_star = self.results['mu_star']
        sigma = self.results['sigma']
        names = self.results['names']

        results_df = pd.DataFrame({
            'Parameter': names,
            'μ*': mu_star,
            'μ': mu,
            'σ': sigma,
            'μ*/σ': mu_star / sigma
        })

        results_df = results_df.sort_values(by='μ*', ascending=False)
        results_df = results_df.reset_index(drop=True)
        results_df['Rank'] = results_df.index + 1

        results_df.to_csv(f'{self.output_dir}/morris_results.csv', index=False)
        return results_df

    def select_optimal_parameters(self, threshold_mu_star=0.2, threshold_sigma=0.2):
        """Select optimal parameters (English comments)"""
        if self.results is None:
            self.run_morris_analysis()

        results_df = self.create_results_table()

        selected_params = results_df[
            (results_df['μ*'] > threshold_mu_star) &
            (results_df['σ'] < threshold_sigma)
            ]

        if len(selected_params) == 0:
            selected_params = results_df.sort_values(by='μ*', ascending=False).head(3)

        selected_params.to_csv(f'{self.output_dir}/optimal_parameters.csv', index=False)
        return selected_params

    def visualize_correlation_matrix(self):
        """Visualize correlation matrix (English labels)"""
        if self.data is None:
            self.preprocess_data()

        corr_matrix = self.data.corr()

        plt.figure(figsize=(12, 10))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt='.2f',
                    square=True, linewidths=.5, cbar_kws={"shrink": .8})

        plt.title('Correlation Matrix of Log Curves and TOC', fontsize=15)
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/correlation_matrix.png', dpi=300)
        return corr_matrix

    def run_full_analysis(self):
        """Run full analysis pipeline (English messages)"""
        print("Starting Morris correlation analysis...")

        self.preprocess_data()
        self.run_morris_analysis()
        self.plot_elementary_effects()
        print("Elementary effects plot with regression equations generated")

        self.plot_morris_results()
        print("Morris sensitivity plot generated")

        results_table = self.create_results_table()
        print("Sensitivity results table generated")

        optimal_params = self.select_optimal_parameters()
        print("Optimal parameters selected")

        self.visualize_correlation_matrix()
        print("Correlation matrix plot generated")

        print(f"Analysis complete. Results saved to: {self.output_dir}")

        return {
            'results_table': results_table,
            'optimal_params': optimal_params
        }


# Main execution (modified input file to YY3_TOC1.xlsx)
if __name__ == "__main__":
    analyzer = MorrisCorrelationAnalyzer(data_path="YY3_TOC1.xlsx")  # Specify input file
    results = analyzer.run_full_analysis()

    print("\nSensitivity Analysis Results:")
    print(results['results_table'])

    print("\nOptimal Parameters:")
    print(results['optimal_params'])