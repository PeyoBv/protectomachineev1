"""
Compare Models Script for ProtectoMachineEV1.

This script reads metrics from regression and classification models,
generates comparative visualizations, creates LaTeX tables for reports,
and highlights the best performing models.

Usage:
    python -m protectomachineev1.extras.compare_models
    
    Or from project root:
    python src/protectomachineev1/extras/compare_models.py

Author: ProtectoMachineEV1 Team
Date: October 2025
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple
import warnings

warnings.filterwarnings('ignore')

# Configure matplotlib for better-looking plots
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")


class ModelComparator:
    """
    A class to compare machine learning models and generate reports.
    
    This class handles reading metrics, creating visualizations,
    and generating LaTeX tables for model comparison reports.
    """
    
    def __init__(self, data_path: str = "data/08_reporting"):
        """
        Initialize the ModelComparator.
        
        Args:
            data_path: Path to the reporting data directory
        """
        self.data_path = Path(data_path)
        self.figures_path = self.data_path / "figures"
        self.figures_path.mkdir(parents=True, exist_ok=True)
        
        # File paths
        self.regression_metrics_file = self.data_path / "regression_metrics.csv"
        self.classification_metrics_file = self.data_path / "classification_metrics.csv"
        
        # DataFrames to store metrics
        self.regression_df: pd.DataFrame = None
        self.classification_df: pd.DataFrame = None
        
        # Best models
        self.best_regression_model: str = None
        self.best_classification_model: str = None
        
    def _find_latest_versioned_file(self, base_path: Path) -> Path:
        """
        Find the latest versioned file (Kedro versioned datasets).
        
        Args:
            base_path: Base path to the versioned dataset
            
        Returns:
            Path to the latest versioned file
        """
        if base_path.is_file():
            # Direct file, not versioned
            return base_path
        
        if base_path.is_dir():
            # Find latest timestamp folder
            timestamp_dirs = [d for d in base_path.iterdir() if d.is_dir()]
            if timestamp_dirs:
                latest_dir = max(timestamp_dirs, key=lambda d: d.name)
                # Find CSV file in that directory
                csv_files = list(latest_dir.glob("*.csv"))
                if csv_files:
                    return csv_files[0]
        
        return None
    
    def load_metrics(self) -> Tuple[bool, bool]:
        """
        Load metrics from CSV files (handles Kedro versioned datasets).
        
        Returns:
            Tuple of (regression_loaded, classification_loaded) booleans
        """
        regression_loaded = False
        classification_loaded = False
        
        # Load regression metrics
        regression_file = self._find_latest_versioned_file(self.regression_metrics_file)
        if regression_file and regression_file.exists():
            try:
                # Try different encodings
                for encoding in ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']:
                    try:
                        self.regression_df = pd.read_csv(regression_file, encoding=encoding)
                        # Normalize column names
                        self.regression_df.columns = [col.lower().replace(' ', '_') for col in self.regression_df.columns]
                        # Map specific column names
                        if 'r2_test' in self.regression_df.columns:
                            self.regression_df['r2_score'] = self.regression_df['r2_test']
                        print(f"✅ Loaded regression metrics: {len(self.regression_df)} models")
                        print(f"   From: {regression_file}")
                        print(f"   Encoding: {encoding}")
                        print(f"   Columns: {list(self.regression_df.columns)}")
                        regression_loaded = True
                        break
                    except UnicodeDecodeError:
                        continue
            except Exception as e:
                print(f"❌ Error loading regression metrics: {e}")
        else:
            print(f"⚠️  Regression metrics file not found: {self.regression_metrics_file}")
        
        # Load classification metrics
        classification_file = self._find_latest_versioned_file(self.classification_metrics_file)
        if classification_file and classification_file.exists():
            try:
                # Try different encodings
                for encoding in ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']:
                    try:
                        self.classification_df = pd.read_csv(classification_file, encoding=encoding)
                        # Normalize column names
                        self.classification_df.columns = [col.lower().replace(' ', '_') for col in self.classification_df.columns]
                        print(f"✅ Loaded classification metrics: {len(self.classification_df)} models")
                        print(f"   From: {classification_file}")
                        print(f"   Encoding: {encoding}")
                        print(f"   Columns: {list(self.classification_df.columns)}")
                        classification_loaded = True
                        break
                    except UnicodeDecodeError:
                        continue
            except Exception as e:
                print(f"❌ Error loading classification metrics: {e}")
        else:
            print(f"⚠️  Classification metrics file not found: {self.classification_metrics_file}")
        
        return regression_loaded, classification_loaded
    
    def identify_best_models(self) -> None:
        """Identify the best performing models for each task."""
        # Best regression model (highest R²)
        if self.regression_df is not None and 'r2_score' in self.regression_df.columns:
            best_idx = self.regression_df['r2_score'].idxmax()
            self.best_regression_model = self.regression_df.loc[best_idx, 'model']
            print(f"\n🏆 Best Regression Model: {self.best_regression_model}")
            print(f"   R² Score: {self.regression_df.loc[best_idx, 'r2_score']:.4f}")
        
        # Best classification model (highest F1-Score)
        if self.classification_df is not None:
            # Check which F1 column exists
            f1_col = 'f1_score_test' if 'f1_score_test' in self.classification_df.columns else 'f1_score'
            if f1_col in self.classification_df.columns:
                best_idx = self.classification_df[f1_col].idxmax()
                self.best_classification_idx = best_idx
                self.best_classification_model = self.classification_df.loc[best_idx, 'model']
                print(f"\n🏆 Best Classification Model: {self.best_classification_model}")
                print(f"   F1-Score: {self.classification_df.loc[best_idx, f1_col]:.4f}")
    
    def plot_regression_metrics(self) -> None:
        """Generate comparative bar plots for regression metrics."""
        if self.regression_df is None:
            print("⚠️  No regression data to plot")
            return
        
        # Metrics to plot
        metrics = ['r2_score', 'rmse', 'mae']
        metric_names = ['R² Score', 'RMSE', 'MAE']
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle('Regression Models Comparison', fontsize=16, fontweight='bold')
        
        for idx, (metric, name) in enumerate(zip(metrics, metric_names)):
            if metric not in self.regression_df.columns:
                continue
            
            ax = axes[idx]
            
            # Prepare data
            models = self.regression_df['model'].values
            values = self.regression_df[metric].values
            
            # Create color array (highlight best model)
            colors = ['#2ecc71' if model == self.best_regression_model else '#3498db' 
                     for model in models]
            
            # Create bar plot
            bars = ax.bar(range(len(models)), values, color=colors, alpha=0.8, edgecolor='black')
            
            # Customize plot
            ax.set_xlabel('Model', fontsize=12, fontweight='bold')
            ax.set_ylabel(name, fontsize=12, fontweight='bold')
            ax.set_title(f'{name} by Model', fontsize=13, fontweight='bold')
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels(models, rotation=45, ha='right')
            ax.grid(axis='y', alpha=0.3)
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{value:.3f}',
                       ha='center', va='bottom', fontsize=9, fontweight='bold')
            
            # Add legend
            if idx == 2:
                from matplotlib.patches import Patch
                legend_elements = [
                    Patch(facecolor='#2ecc71', label='Best Model'),
                    Patch(facecolor='#3498db', label='Other Models')
                ]
                ax.legend(handles=legend_elements, loc='upper right')
        
        plt.tight_layout()
        output_file = self.figures_path / "regression_comparison.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✅ Saved regression comparison plot: {output_file}")
        plt.close()
    
    def plot_classification_metrics(self) -> None:
        """Generate comparative bar plots for classification metrics."""
        if self.classification_df is None:
            print("⚠️  No classification data to plot")
            return
        
        # Metrics to plot
        metrics = ['accuracy', 'precision', 'recall', 'f1_score_test', 'auc_roc']
        metric_names = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
        
        # Create subplots (2 rows, 3 columns)
        fig, axes = plt.subplots(2, 3, figsize=(18, 10))
        fig.suptitle('Classification Models Comparison', fontsize=16, fontweight='bold')
        axes = axes.flatten()
        
        for idx, (metric, name) in enumerate(zip(metrics, metric_names)):
            if metric not in self.classification_df.columns:
                continue
            
            ax = axes[idx]
            
            # Prepare data
            models = self.classification_df['model'].values
            values = self.classification_df[metric].values
            
            # Create color array (highlight best model)
            colors = ['#e74c3c' if model == self.best_classification_model else '#9b59b6' 
                     for model in models]
            
            # Create bar plot
            bars = ax.bar(range(len(models)), values, color=colors, alpha=0.8, edgecolor='black')
            
            # Customize plot
            ax.set_xlabel('Model', fontsize=12, fontweight='bold')
            ax.set_ylabel(name, fontsize=12, fontweight='bold')
            ax.set_title(f'{name} by Model', fontsize=13, fontweight='bold')
            ax.set_xticks(range(len(models)))
            ax.set_xticklabels(models, rotation=45, ha='right')
            ax.set_ylim(0, 1.05)  # Most classification metrics are 0-1
            ax.grid(axis='y', alpha=0.3)
            
            # Add value labels on bars
            for bar, value in zip(bars, values):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{value:.3f}',
                       ha='center', va='bottom', fontsize=9, fontweight='bold')
            
            # Add legend
            if idx == 4:
                from matplotlib.patches import Patch
                legend_elements = [
                    Patch(facecolor='#e74c3c', label='Best Model'),
                    Patch(facecolor='#9b59b6', label='Other Models')
                ]
                ax.legend(handles=legend_elements, loc='upper right')
        
        # Hide the last subplot if we have 5 metrics
        if len(metrics) == 5:
            axes[5].axis('off')
        
        plt.tight_layout()
        output_file = self.figures_path / "classification_comparison.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✅ Saved classification comparison plot: {output_file}")
        plt.close()
    
    def plot_combined_comparison(self) -> None:
        """Generate a combined comparison plot showing best models."""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
        fig.suptitle('Best Models Summary', fontsize=16, fontweight='bold')
        
        # Regression metrics (best model only)
        if self.regression_df is not None and self.best_regression_model:
            best_reg_row = self.regression_df[
                self.regression_df['model'] == self.best_regression_model
            ].iloc[0]
            
            metrics_reg = ['r2_score', 'rmse', 'mae']
            values_reg = [best_reg_row.get(m, 0) for m in metrics_reg]
            labels_reg = ['R²', 'RMSE', 'MAE']
            
            bars1 = ax1.bar(labels_reg, values_reg, color=['#27ae60', '#e67e22', '#e74c3c'], 
                           alpha=0.8, edgecolor='black')
            ax1.set_title(f'Best Regression Model: {self.best_regression_model}', 
                         fontsize=13, fontweight='bold')
            ax1.set_ylabel('Metric Value', fontsize=12)
            ax1.grid(axis='y', alpha=0.3)
            
            # Add value labels
            for bar, value in zip(bars1, values_reg):
                height = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width()/2., height,
                        f'{value:.3f}',
                        ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        # Classification metrics (best model only)
        if self.classification_df is not None and self.best_classification_model:
            best_clf_row = self.classification_df[
                self.classification_df['model'] == self.best_classification_model
            ].iloc[0]
            
            metrics_clf = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
            values_clf = [best_clf_row.get(m, 0) for m in metrics_clf]
            labels_clf = ['Accuracy', 'Precision', 'Recall', 'F1', 'AUC']
            
            bars2 = ax2.bar(labels_clf, values_clf, 
                           color=['#3498db', '#9b59b6', '#e74c3c', '#27ae60', '#f39c12'], 
                           alpha=0.8, edgecolor='black')
            ax2.set_title(f'Best Classification Model: {self.best_classification_model}', 
                         fontsize=13, fontweight='bold')
            ax2.set_ylabel('Metric Value', fontsize=12)
            ax2.set_ylim(0, 1.05)
            ax2.grid(axis='y', alpha=0.3)
            
            # Add value labels
            for bar, value in zip(bars2, values_clf):
                height = bar.get_height()
                ax2.text(bar.get_x() + bar.get_width()/2., height,
                        f'{value:.3f}',
                        ha='center', va='bottom', fontsize=11, fontweight='bold')
        
        plt.tight_layout()
        output_file = self.figures_path / "best_models_summary.png"
        plt.savefig(output_file, dpi=300, bbox_inches='tight')
        print(f"✅ Saved best models summary plot: {output_file}")
        plt.close()
    
    def generate_latex_table_regression(self) -> str:
        """
        Generate LaTeX table for regression metrics.
        
        Returns:
            LaTeX table as string
        """
        if self.regression_df is None:
            return ""
        
        latex = []
        latex.append("\\begin{table}[htbp]")
        latex.append("\\centering")
        latex.append("\\caption{Regression Models Performance Comparison}")
        latex.append("\\label{tab:regression_metrics}")
        latex.append("\\begin{tabular}{lccc}")
        latex.append("\\hline")
        latex.append("\\textbf{Model} & \\textbf{R² Score} & \\textbf{RMSE} & \\textbf{MAE} \\\\")
        latex.append("\\hline")
        
        for _, row in self.regression_df.iterrows():
            model = row['model'].replace('_', '\\_')
            r2 = f"{row['r2_score']:.4f}" if 'r2_score' in row else 'N/A'
            rmse = f"{row['rmse']:.2f}" if 'rmse' in row else 'N/A'
            mae = f"{row['mae']:.2f}" if 'mae' in row else 'N/A'
            
            # Highlight best model
            if row['model'] == self.best_regression_model:
                latex.append(f"\\textbf{{{model}}} & \\textbf{{{r2}}} & \\textbf{{{rmse}}} & \\textbf{{{mae}}} \\\\")
            else:
                latex.append(f"{model} & {r2} & {rmse} & {mae} \\\\")
        
        latex.append("\\hline")
        latex.append("\\end{tabular}")
        latex.append("\\end{table}")
        
        return "\n".join(latex)
    
    def generate_latex_table_classification(self) -> str:
        """
        Generate LaTeX table for classification metrics.
        
        Returns:
            LaTeX table as string
        """
        if self.classification_df is None:
            return ""
        
        latex = []
        latex.append("\\begin{table}[htbp]")
        latex.append("\\centering")
        latex.append("\\caption{Classification Models Performance Comparison}")
        latex.append("\\label{tab:classification_metrics}")
        latex.append("\\begin{tabular}{lccccc}")
        latex.append("\\hline")
        latex.append("\\textbf{Model} & \\textbf{Accuracy} & \\textbf{Precision} & \\textbf{Recall} & \\textbf{F1-Score} & \\textbf{AUC-ROC} \\\\")
        latex.append("\\hline")
        
        for _, row in self.classification_df.iterrows():
            model = row['model'].replace('_', '\\_')
            acc = f"{row['accuracy']:.4f}" if 'accuracy' in row else 'N/A'
            prec = f"{row['precision']:.4f}" if 'precision' in row else 'N/A'
            rec = f"{row['recall']:.4f}" if 'recall' in row else 'N/A'
            
            # Check which F1 and AUC columns exist
            f1_col = 'f1_score_test' if 'f1_score_test' in self.classification_df.columns else 'f1_score'
            auc_col = 'auc_roc' if 'auc_roc' in self.classification_df.columns else 'roc_auc'
            
            f1 = f"{row[f1_col]:.4f}" if f1_col in row else 'N/A'
            auc = f"{row[auc_col]:.4f}" if auc_col in row else 'N/A'
            
            # Highlight best model
            if row['model'] == self.best_classification_model:
                latex.append(f"\\textbf{{{model}}} & \\textbf{{{acc}}} & \\textbf{{{prec}}} & \\textbf{{{rec}}} & \\textbf{{{f1}}} & \\textbf{{{auc}}} \\\\")
            else:
                latex.append(f"{model} & {acc} & {prec} & {rec} & {f1} & {auc} \\\\")
        
        latex.append("\\hline")
        latex.append("\\end{tabular}")
        latex.append("\\end{table}")
        
        return "\n".join(latex)
    
    def save_latex_tables(self) -> None:
        """Save LaTeX tables to files."""
        # Regression table
        if self.regression_df is not None:
            latex_reg = self.generate_latex_table_regression()
            output_file = self.data_path / "regression_table.tex"
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(latex_reg)
            print(f"✅ Saved regression LaTeX table: {output_file}")
        
        # Classification table
        if self.classification_df is not None:
            latex_clf = self.generate_latex_table_classification()
            output_file = self.data_path / "classification_table.tex"
            with open(output_file, 'w', encoding='utf-8') as f:
                f.write(latex_clf)
            print(f"✅ Saved classification LaTeX table: {output_file}")
        
        # Combined table
        if self.regression_df is not None or self.classification_df is not None:
            output_file = self.data_path / "combined_tables.tex"
            with open(output_file, 'w', encoding='utf-8') as f:
                if self.regression_df is not None:
                    f.write(self.generate_latex_table_regression())
                    f.write("\n\n")
                if self.classification_df is not None:
                    f.write(self.generate_latex_table_classification())
            print(f"✅ Saved combined LaTeX tables: {output_file}")
    
    def generate_summary_report(self) -> None:
        """Generate a text summary report."""
        report = []
        report.append("=" * 80)
        report.append("MODEL COMPARISON REPORT")
        report.append("=" * 80)
        report.append(f"\nGenerated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
        report.append(f"Project: ProtectoMachineEV1 - Airbnb Seattle Analysis")
        
        # Regression summary
        if self.regression_df is not None:
            report.append("\n" + "=" * 80)
            report.append("REGRESSION MODELS (Price Prediction)")
            report.append("=" * 80)
            report.append(f"\nTotal models trained: {len(self.regression_df)}")
            report.append(f"Best model: {self.best_regression_model}")
            
            best_row = self.regression_df[
                self.regression_df['model'] == self.best_regression_model
            ].iloc[0]
            
            report.append("\nBest Model Metrics:")
            report.append(f"  • R² Score: {best_row['r2_score']:.4f}")
            report.append(f"  • RMSE: ${best_row['rmse']:.2f}")
            report.append(f"  • MAE: ${best_row['mae']:.2f}")
            
            report.append("\nAll Models Performance:")
            for _, row in self.regression_df.iterrows():
                marker = "🏆" if row['model'] == self.best_regression_model else "  "
                report.append(f"{marker} {row['model']:25s} | R²: {row['r2_score']:.4f} | RMSE: ${row['rmse']:.2f} | MAE: ${row['mae']:.2f}")
        
        # Classification summary
        if self.classification_df is not None:
            report.append("\n" + "=" * 80)
            report.append("CLASSIFICATION MODELS (Availability Prediction)")
            report.append("=" * 80)
            report.append(f"\nTotal models trained: {len(self.classification_df)}")
            report.append(f"Best model: {self.best_classification_model}")
            
            best_row = self.classification_df.loc[self.best_classification_idx]
            
            f1_col = 'f1_score_test' if 'f1_score_test' in self.classification_df.columns else 'f1_score'
            auc_col = 'auc_roc' if 'auc_roc' in self.classification_df.columns else 'roc_auc'
            
            report.append("\nBest Model Metrics:")
            report.append(f"  • Accuracy: {best_row['accuracy']:.4f} ({best_row['accuracy']*100:.2f}%)")
            report.append(f"  • Precision: {best_row['precision']:.4f}")
            report.append(f"  • Recall: {best_row['recall']:.4f}")
            report.append(f"  • F1-Score: {best_row[f1_col]:.4f}")
            report.append(f"  • AUC-ROC: {best_row[auc_col]:.4f}")
            
            report.append("\nAll Models Performance:")
            for _, row in self.classification_df.iterrows():
                marker = "🏆" if row['model'] == self.best_classification_model else "  "
                report.append(f"{marker} {row['model']:25s} | Acc: {row['accuracy']:.4f} | F1: {row[f1_col]:.4f} | AUC: {row[auc_col]:.4f}")
        
        report.append("\n" + "=" * 80)
        report.append("END OF REPORT")
        report.append("=" * 80)
        
        # Save to file
        report_text = "\n".join(report)
        output_file = self.data_path / "model_comparison_report.txt"
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(report_text)
        print(f"✅ Saved summary report: {output_file}")
        
        # Print to console
        print("\n" + report_text)
    
    def run(self) -> None:
        """Run the complete comparison workflow."""
        print("\n" + "=" * 80)
        print("MODEL COMPARISON TOOL - ProtectoMachineEV1")
        print("=" * 80)
        
        # Load metrics
        print("\n📂 Loading metrics...")
        reg_loaded, clf_loaded = self.load_metrics()
        
        if not reg_loaded and not clf_loaded:
            print("\n❌ No metrics found. Please run the pipelines first:")
            print("   kedro run --pipeline=data_science")
            print("   kedro run --pipeline=all_classification")
            return
        
        # Identify best models
        print("\n🔍 Identifying best models...")
        self.identify_best_models()
        
        # Generate plots
        print("\n📊 Generating visualizations...")
        if reg_loaded:
            self.plot_regression_metrics()
        if clf_loaded:
            self.plot_classification_metrics()
        if reg_loaded or clf_loaded:
            self.plot_combined_comparison()
        
        # Generate LaTeX tables
        print("\n📄 Generating LaTeX tables...")
        self.save_latex_tables()
        
        # Generate summary report
        print("\n📝 Generating summary report...")
        self.generate_summary_report()
        
        print("\n" + "=" * 80)
        print("✅ MODEL COMPARISON COMPLETED SUCCESSFULLY")
        print("=" * 80)
        print(f"\n📁 Output directory: {self.figures_path}")
        print("\nGenerated files:")
        print("  • regression_comparison.png")
        print("  • classification_comparison.png")
        print("  • best_models_summary.png")
        print("  • regression_table.tex")
        print("  • classification_table.tex")
        print("  • combined_tables.tex")
        print("  • model_comparison_report.txt")


def main():
    """Main entry point for the script."""
    comparator = ModelComparator()
    comparator.run()


if __name__ == "__main__":
    main()
