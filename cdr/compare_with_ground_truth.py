#!/usr/bin/env python3
"""
Compare CDR Data with Ground Truth Economic Data

Performs multivariate linear regression to compare CDR-derived
indicators with ground truth economic data (VASyR, CASLFS surveys).
"""

import pandas as pd
import numpy as np
import json
import os
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple
from datetime import datetime

class CDRGroundTruthComparison:
    """
    Compare CDR indicators with ground truth economic data
    """
    
    def __init__(self):
        """Initialize comparison analyzer"""
        self.scaler = StandardScaler()
        self.models = {}
        
    def load_cdr_data(self, data_dir: str = 'data/analysis') -> pd.DataFrame:
        """
        Load and process CDR analysis data
        
        Args:
            data_dir: Directory containing CDR analysis files
            
        Returns:
            DataFrame with aggregated CDR indicators
        """
        print(f"Loading CDR data from {data_dir}...")
        
        # Load all CDR metrics
        metrics = {}
        for metric in ['population', 'mobility', 'economic']:
            files = [f for f in os.listdir(data_dir) if f.startswith(f'cdr_{metric}_') and f.endswith('.csv')]
            if files:
                latest_file = sorted(files)[-1]
                filepath = os.path.join(data_dir, latest_file)
                metrics[metric] = pd.read_csv(filepath)
                metrics[metric]['date'] = pd.to_datetime(metrics[metric]['date'])
                metrics[metric]['year_month'] = metrics[metric]['date'].dt.to_period('M')
        
        # Merge all metrics
        # Focus on Syrian refugees (Touch operator)
        if not metrics:
            print("No CDR data found")
            return pd.DataFrame()
        
        # Start with population data
        base_df = metrics.get('population')
        if base_df is None:
            print("No population data found")
            return pd.DataFrame()
        
        # Filter for Syrian refugees
        base_df = base_df[base_df['population_group'].str.contains('Touch', na=False)]
        
        # Aggregate by month
        cdr_indicators = base_df.groupby('year_month').agg({
            'unique_subscribers': 'sum',
            'total_calls': 'sum',
            'data_usage_mb': 'sum',
            'population_share': 'mean'
        }).reset_index()
        
        # Add mobility indicators
        if 'mobility' in metrics:
            mobility_df = metrics['mobility']
            mobility_df = mobility_df[mobility_df['population_group'].str.contains('Touch', na=False)]
            mobility_agg = mobility_df.groupby('year_month').agg({
                'mobility_index': 'mean',
                'radius_of_gyration': 'mean',
                'unique_sites_visited': 'mean'
            }).reset_index()
            cdr_indicators = cdr_indicators.merge(mobility_agg, on='year_month', how='left')
        
        # Add economic indicators
        if 'economic' in metrics:
            econ_df = metrics['economic']
            econ_df = econ_df[econ_df['population_group'].str.contains('Touch', na=False)]
            econ_agg = econ_df.groupby('year_month').agg({
                'work_hour_ratio': 'mean',
                'upload_download_ratio': 'mean',
                'contact_diversity': 'mean',
                'avg_call_duration': 'mean'
            }).reset_index()
            cdr_indicators = cdr_indicators.merge(econ_agg, on='year_month', how='left')
        
        cdr_indicators.rename(columns={'year_month': 'period'}, inplace=True)
        
        print(f"Processed {len(cdr_indicators)} monthly periods")
        return cdr_indicators
    
    def load_ground_truth_data(self, filepath: str) -> pd.DataFrame:
        """
        Load ground truth economic data
        
        Expected format: CSV with columns including:
        - period (YYYY-MM format)
        - unemployment_rate
        - poverty_rate
        - average_income
        - humanitarian_aid_amount
        - etc.
        
        Args:
            filepath: Path to ground truth CSV
            
        Returns:
            DataFrame with ground truth indicators
        """
        print(f"Loading ground truth data from {filepath}...")
        
        df = pd.read_csv(filepath)
        df['period'] = pd.to_datetime(df['period']).dt.to_period('M')
        
        print(f"Loaded {len(df)} ground truth records")
        return df
    
    def merge_datasets(self, cdr_df: pd.DataFrame, ground_truth_df: pd.DataFrame) -> pd.DataFrame:
        """
        Merge CDR and ground truth data
        
        Args:
            cdr_df: CDR indicators DataFrame
            ground_truth_df: Ground truth DataFrame
            
        Returns:
            Merged DataFrame
        """
        merged = pd.merge(
            cdr_df,
            ground_truth_df,
            on='period',
            how='inner'
        )
        
        print(f"Merged dataset: {len(merged)} matching periods")
        return merged
    
    def perform_regression(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        target_name: str
    ) -> Dict:
        """
        Perform multivariate linear regression
        
        Args:
            X: Feature matrix (CDR indicators)
            y: Target variable (ground truth)
            target_name: Name of target variable
            
        Returns:
            Dictionary with regression results
        """
        print(f"\nPerforming regression for: {target_name}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.3, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train model
        model = LinearRegression()
        model.fit(X_train_scaled, y_train)
        
        # Predictions
        y_pred_train = model.predict(X_train_scaled)
        y_pred_test = model.predict(X_test_scaled)
        
        # Metrics
        r2_train = r2_score(y_train, y_pred_train)
        r2_test = r2_score(y_test, y_pred_test)
        rmse_test = np.sqrt(mean_squared_error(y_test, y_pred_test))
        mae_test = mean_absolute_error(y_test, y_pred_test)
        
        # Cross-validation
        cv_scores = cross_val_score(
            model, X_train_scaled, y_train,
            cv=5, scoring='r2'
        )
        
        # Feature importance (coefficients)
        feature_importance = pd.DataFrame({
            'feature': X.columns,
            'coefficient': model.coef_,
            'abs_coefficient': np.abs(model.coef_)
        }).sort_values('abs_coefficient', ascending=False)
        
        results = {
            'target': target_name,
            'model': model,
            'r2_train': r2_train,
            'r2_test': r2_test,
            'rmse_test': rmse_test,
            'mae_test': mae_test,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std(),
            'feature_importance': feature_importance,
            'y_test': y_test,
            'y_pred_test': y_pred_test,
            'X_test': X_test
        }
        
        # Store model
        self.models[target_name] = model
        
        print(f"R² (train): {r2_train:.3f}")
        print(f"R² (test): {r2_test:.3f}")
        print(f"RMSE (test): {rmse_test:.3f}")
        print(f"CV R² (mean ± std): {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
        
        return results
    
    def analyze_all_targets(
        self,
        merged_df: pd.DataFrame,
        target_columns: List[str],
        feature_columns: List[str]
    ) -> Dict[str, Dict]:
        """
        Perform regression for all target variables
        
        Args:
            merged_df: Merged CDR and ground truth data
            target_columns: List of target variable names
            feature_columns: List of feature column names
            
        Returns:
            Dictionary of results for each target
        """
        results = {}
        
        # Filter features that exist
        existing_features = [f for f in feature_columns if f in merged_df.columns]
        X = merged_df[existing_features]
        
        for target in target_columns:
            if target not in merged_df.columns:
                print(f"Warning: Target '{target}' not found in data")
                continue
            
            y = merged_df[target]
            results[target] = self.perform_regression(X, y, target)
        
        return results
    
    def plot_regression_results(self, results: Dict[str, Dict], output_dir: str):
        """
        Generate visualizations for regression results
        
        Args:
            results: Dictionary of regression results
            output_dir: Output directory for plots
        """
        os.makedirs(output_dir, exist_ok=True)
        
        for target_name, result in results.items():
            # Actual vs Predicted
            fig, axes = plt.subplots(2, 2, figsize=(16, 12))
            
            # 1. Actual vs Predicted scatter
            ax1 = axes[0, 0]
            ax1.scatter(
                result['y_test'],
                result['y_pred_test'],
                alpha=0.6,
                color='#3498db'
            )
            
            # Perfect prediction line
            min_val = min(result['y_test'].min(), result['y_pred_test'].min())
            max_val = max(result['y_test'].max(), result['y_pred_test'].max())
            ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2)
            
            ax1.set_xlabel('Actual Values', fontweight='bold')
            ax1.set_ylabel('Predicted Values', fontweight='bold')
            ax1.set_title(f'Actual vs Predicted: {target_name}', fontweight='bold')
            ax1.grid(True, alpha=0.3)
            
            # Add R² text
            ax1.text(
                0.05, 0.95,
                f"R² = {result['r2_test']:.3f}\nRMSE = {result['rmse_test']:.3f}",
                transform=ax1.transAxes,
                verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5)
            )
            
            # 2. Residuals plot
            ax2 = axes[0, 1]
            residuals = result['y_test'] - result['y_pred_test']
            ax2.scatter(
                result['y_pred_test'],
                residuals,
                alpha=0.6,
                color='#e74c3c'
            )
            ax2.axhline(y=0, color='black', linestyle='--', linewidth=2)
            ax2.set_xlabel('Predicted Values', fontweight='bold')
            ax2.set_ylabel('Residuals', fontweight='bold')
            ax2.set_title('Residuals Plot', fontweight='bold')
            ax2.grid(True, alpha=0.3)
            
            # 3. Feature importance
            ax3 = axes[1, 0]
            feature_imp = result['feature_importance'].head(10)
            colors = ['#2ecc71' if c > 0 else '#e74c3c' for c in feature_imp['coefficient']]
            
            ax3.barh(
                feature_imp['feature'],
                feature_imp['coefficient'],
                color=colors,
                edgecolor='black'
            )
            ax3.set_xlabel('Coefficient Value', fontweight='bold')
            ax3.set_ylabel('Feature', fontweight='bold')
            ax3.set_title('Feature Importance (Top 10)', fontweight='bold')
            ax3.grid(True, alpha=0.3, axis='x')
            
            # 4. Residuals distribution
            ax4 = axes[1, 1]
            ax4.hist(residuals, bins=20, color='#9b59b6', edgecolor='black', alpha=0.7)
            ax4.axvline(x=0, color='red', linestyle='--', linewidth=2)
            ax4.set_xlabel('Residual Value', fontweight='bold')
            ax4.set_ylabel('Frequency', fontweight='bold')
            ax4.set_title('Residuals Distribution', fontweight='bold')
            ax4.grid(True, alpha=0.3)
            
            plt.suptitle(
                f'Regression Analysis: {target_name}',
                fontsize=16,
                fontweight='bold',
                y=1.00
            )
            plt.tight_layout()
            
            filename = f'regression_{target_name.replace(" ", "_")}.png'
            plt.savefig(f'{output_dir}/{filename}', dpi=300, bbox_inches='tight')
            plt.close()
            
            print(f"Generated regression plot: {filename}")
    
    def generate_summary_report(self, results: Dict[str, Dict]) -> pd.DataFrame:
        """
        Generate summary report of all regressions
        
        Args:
            results: Dictionary of regression results
            
        Returns:
            DataFrame with summary statistics
        """
        summary_data = []
        
        for target_name, result in results.items():
            summary_data.append({
                'Target Variable': target_name,
                'R² (Train)': f"{result['r2_train']:.3f}",
                'R² (Test)': f"{result['r2_test']:.3f}",
                'RMSE': f"{result['rmse_test']:.3f}",
                'MAE': f"{result['mae_test']:.3f}",
                'CV Mean': f"{result['cv_mean']:.3f}",
                'CV Std': f"{result['cv_std']:.3f}",
                'Top Feature': result['feature_importance'].iloc[0]['feature']
            })
        
        return pd.DataFrame(summary_data)


def main():
    """
    Main execution function
    """
    print("=" * 70)
    print("CDR DATA vs GROUND TRUTH COMPARISON")
    print("=" * 70)
    
    # Initialize analyzer
    analyzer = CDRGroundTruthComparison()
    
    # Load CDR data
    cdr_df = analyzer.load_cdr_data(data_dir='data/analysis')
    
    if cdr_df.empty:
        print("Error: No CDR data found. Run cdr_processor.py first.")
        return
    
    # Load ground truth data
    ground_truth_file = 'data/ground_truth_economic_data.csv'
    
    if not os.path.exists(ground_truth_file):
        print(f"\nWarning: Ground truth file not found at {ground_truth_file}")
        print("Creating sample ground truth data for demonstration...")
        create_sample_ground_truth(ground_truth_file, cdr_df['period'])
    
    ground_truth_df = analyzer.load_ground_truth_data(ground_truth_file)
    
    # Merge datasets
    merged_df = analyzer.merge_datasets(cdr_df, ground_truth_df)
    
    if len(merged_df) == 0:
        print("Error: No matching periods between CDR and ground truth data")
        return
    
    # Define features and targets
    feature_columns = [
        'unique_subscribers',
        'total_calls',
        'data_usage_mb',
        'population_share',
        'mobility_index',
        'radius_of_gyration',
        'work_hour_ratio',
        'upload_download_ratio',
        'contact_diversity',
        'avg_call_duration'
    ]
    
    target_columns = [
        'unemployment_rate',
        'poverty_rate',
        'average_income',
        'humanitarian_aid'
    ]
    
    # Perform regression analysis
    print("\n" + "=" * 70)
    print("PERFORMING MULTIVARIATE LINEAR REGRESSION")
    print("=" * 70)
    
    results = analyzer.analyze_all_targets(merged_df, target_columns, feature_columns)
    
    # Generate visualizations
    print("\n" + "=" * 70)
    print("GENERATING VISUALIZATIONS")
    print("=" * 70)
    
    analyzer.plot_regression_results(results, output_dir='visualizations/regression')
    
    # Generate summary report
    summary_df = analyzer.generate_summary_report(results)
    
    print("\n" + "=" * 70)
    print("SUMMARY REPORT")
    print("=" * 70)
    print("\n" + summary_df.to_string(index=False))
    
    # Save summary
    summary_df.to_csv('visualizations/regression/summary_report.csv', index=False)
    print("\nSummary report saved to: visualizations/regression/summary_report.csv")
    
    print("\n" + "=" * 70)
    print("COMPARISON COMPLETE")
    print("=" * 70)


def create_sample_ground_truth(filepath: str, periods):
    """
    Create sample ground truth data for demonstration
    
    Args:
        filepath: Output file path
        periods: List of periods to generate data for
    """
    print("Creating sample ground truth data...")
    
    np.random.seed(42)
    
    data = []
    for period in periods:
        data.append({
            'period': str(period),
            'unemployment_rate': np.random.uniform(15, 40),
            'poverty_rate': np.random.uniform(50, 85),
            'average_income': np.random.uniform(300, 800),
            'humanitarian_aid': np.random.uniform(50000, 500000)
        })
    
    df = pd.DataFrame(data)
    os.makedirs(os.path.dirname(filepath) or 'data', exist_ok=True)
    df.to_csv(filepath, index=False)
    
    print(f"Sample ground truth data created at: {filepath}")


if __name__ == '__main__':
    main()
