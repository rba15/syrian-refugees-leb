#!/usr/bin/env python3
"""
Visualization Generator for CDR Data

Creates comprehensive visualizations for CDR analysis:
- Population distribution maps and charts
- Mobility pattern visualizations
- Economic indicator trends
- Border movement analysis
- Demographic pyramids
- Comparative analysis between populations
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from typing import Dict, List, Optional
from datetime import datetime
import json

class CDRVisualizer:
    """
    Visualization generator for CDR analysis results
    """
    
    def __init__(self, output_dir: str = 'visualizations'):
        """Initialize visualizer"""
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        
        # Set style
        sns.set_style('whitegrid')
        plt.rcParams['figure.figsize'] = (14, 8)
        
    def load_cdr_results(self, data_dir: str = 'data/analysis') -> Dict[str, pd.DataFrame]:
        """
        Load CDR analysis results
        
        Args:
            data_dir: Directory containing CDR analysis files
            
        Returns:
            Dictionary of DataFrames by metric type
        """
        results = {}
        
        # Find latest files for each metric
        for metric in ['population', 'mobility', 'economic', 'border_movement']:
            files = [f for f in os.listdir(data_dir) if f.startswith(f'cdr_{metric}_') and f.endswith('.csv')]
            if files:
                latest_file = sorted(files)[-1]
                filepath = os.path.join(data_dir, latest_file)
                results[metric] = pd.read_csv(filepath)
                print(f"Loaded {metric}: {len(results[metric])} records")
        
        return results
    
    def plot_population_distribution(self, df: pd.DataFrame):
        """
        Plot population distribution comparison
        
        Args:
            df: Population distribution DataFrame
        """
        print("Generating population distribution plots...")
        
        fig, axes = plt.subplots(2, 2, figsize=(18, 12))
        
        # Convert date column
        df['date'] = pd.to_datetime(df['date'])
        
        # 1. Total population by district (stacked bar)
        ax1 = axes[0, 0]
        pop_by_district = df.groupby(['district', 'population_group'])['unique_subscribers'].mean().unstack()
        pop_by_district.plot(kind='bar', stacked=True, ax=ax1, color=['#e74c3c', '#3498db'])
        ax1.set_xlabel('District', fontweight='bold')
        ax1.set_ylabel('Average Subscribers', fontweight='bold')
        ax1.set_title('Population Distribution by District', fontweight='bold', fontsize=14)
        ax1.legend(title='Population Group', fontsize=10)
        ax1.tick_params(axis='x', rotation=45)
        
        # 2. Population trend over time
        ax2 = axes[0, 1]
        for group in df['population_group'].unique():
            group_data = df[df['population_group'] == group]
            monthly_pop = group_data.groupby('date')['unique_subscribers'].sum()
            ax2.plot(monthly_pop.index, monthly_pop.values, label=group, linewidth=2, marker='o', markersize=4)
        
        ax2.set_xlabel('Date', fontweight='bold')
        ax2.set_ylabel('Total Subscribers', fontweight='bold')
        ax2.set_title('Population Trend Over Time', fontweight='bold', fontsize=14)
        ax2.legend(fontsize=10)
        ax2.grid(True, alpha=0.3)
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
        
        # 3. Population share by district (pie charts)
        ax3 = axes[1, 0]
        touch_data = df[df['population_group'].str.contains('Touch', na=False)]
        district_share = touch_data.groupby('district')['unique_subscribers'].sum()
        ax3.pie(district_share.values, labels=district_share.index, autopct='%1.1f%%', startangle=90)
        ax3.set_title('Syrian Refugee Distribution by District', fontweight='bold', fontsize=14)
        
        # 4. Comparative population share
        ax4 = axes[1, 1]
        total_by_group = df.groupby('population_group')['unique_subscribers'].sum()
        colors = ['#e74c3c', '#3498db']
        ax4.pie(total_by_group.values, labels=total_by_group.index, autopct='%1.1f%%', 
                colors=colors, startangle=90, textprops={'fontsize': 11, 'fontweight': 'bold'})
        ax4.set_title('Overall Population Distribution', fontweight='bold', fontsize=14)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/population_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Generated population distribution plots")
    
    def plot_mobility_patterns(self, df: pd.DataFrame):
        """
        Plot mobility pattern analysis
        
        Args:
            df: Mobility DataFrame
        """
        print("Generating mobility pattern plots...")
        
        fig, axes = plt.subplots(2, 2, figsize=(18, 12))
        
        df['date'] = pd.to_datetime(df['date'])
        
        # 1. Mobility index over time
        ax1 = axes[0, 0]
        for group in df['population_group'].unique():
            group_data = df[df['population_group'] == group]
            monthly_mobility = group_data.groupby('date')['mobility_index'].mean()
            ax1.plot(monthly_mobility.index, monthly_mobility.values, label=group, linewidth=2, marker='o')
        
        ax1.set_xlabel('Date', fontweight='bold')
        ax1.set_ylabel('Mobility Index', fontweight='bold')
        ax1.set_title('Mobility Index Over Time', fontweight='bold', fontsize=14)
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
        
        # 2. Radius of gyration comparison
        ax2 = axes[0, 1]
        mobility_comparison = df.groupby('population_group')['radius_of_gyration'].mean()
        bars = ax2.bar(mobility_comparison.index, mobility_comparison.values, 
                       color=['#e74c3c', '#3498db'], edgecolor='black', linewidth=1.5)
        ax2.set_ylabel('Average Radius of Gyration (km)', fontweight='bold')
        ax2.set_title('Average Movement Range', fontweight='bold', fontsize=14)
        ax2.tick_params(axis='x', rotation=15)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}', ha='center', va='bottom', fontweight='bold')
        
        # 3. Inter-district movement
        ax3 = axes[1, 0]
        for group in df['population_group'].unique():
            group_data = df[df['population_group'] == group]
            inter_district = group_data.groupby('date')['inter_district_calls'].sum()
            ax3.plot(inter_district.index, inter_district.values, label=group, linewidth=2)
        
        ax3.set_xlabel('Date', fontweight='bold')
        ax3.set_ylabel('Inter-District Calls', fontweight='bold')
        ax3.set_title('Inter-District Movement Activity', fontweight='bold', fontsize=14)
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3)
        plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)
        
        # 4. Unique sites visited
        ax4 = axes[1, 1]
        sites_by_group = df.groupby(['population_group', 'district'])['unique_sites_visited'].mean().unstack(fill_value=0)
        sites_by_group.T.plot(kind='bar', ax=ax4, color=['#e74c3c', '#3498db'])
        ax4.set_xlabel('District', fontweight='bold')
        ax4.set_ylabel('Average Sites Visited', fontweight='bold')
        ax4.set_title('Mobility by District', fontweight='bold', fontsize=14)
        ax4.legend(title='Population Group', fontsize=9)
        ax4.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/mobility_patterns.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Generated mobility pattern plots")
    
    def plot_economic_indicators(self, df: pd.DataFrame):
        """
        Plot economic indicator analysis
        
        Args:
            df: Economic indicators DataFrame
        """
        print("Generating economic indicator plots...")
        
        fig, axes = plt.subplots(2, 2, figsize=(18, 12))
        
        df['date'] = pd.to_datetime(df['date'])
        
        # 1. Work hour ratio (employment proxy)
        ax1 = axes[0, 0]
        for group in df['population_group'].unique():
            group_data = df[df['population_group'] == group]
            work_ratio = group_data.groupby('date')['work_hour_ratio'].mean()
            ax1.plot(work_ratio.index, work_ratio.values, label=group, linewidth=2, marker='o')
        
        ax1.set_xlabel('Date', fontweight='bold')
        ax1.set_ylabel('Work Hour Call Ratio', fontweight='bold')
        ax1.set_title('Employment Activity Indicator', fontweight='bold', fontsize=14)
        ax1.legend(fontsize=10)
        ax1.grid(True, alpha=0.3)
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
        
        # 2. Upload/Download ratio (economic activity)
        ax2 = axes[0, 1]
        ud_comparison = df.groupby('population_group')['upload_download_ratio'].mean()
        bars = ax2.bar(ud_comparison.index, ud_comparison.values,
                       color=['#e74c3c', '#3498db'], edgecolor='black', linewidth=1.5)
        ax2.set_ylabel('Upload/Download Ratio', fontweight='bold')
        ax2.set_title('Data Activity Pattern', fontweight='bold', fontsize=14)
        ax2.tick_params(axis='x', rotation=15)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.3f}', ha='center', va='bottom', fontweight='bold')
        
        # 3. Contact diversity (social capital)
        ax3 = axes[1, 0]
        for group in df['population_group'].unique():
            group_data = df[df['population_group'] == group]
            contacts = group_data.groupby('date')['contact_diversity'].mean()
            ax3.plot(contacts.index, contacts.values, label=group, linewidth=2, marker='o')
        
        ax3.set_xlabel('Date', fontweight='bold')
        ax3.set_ylabel('Average Unique Contacts', fontweight='bold')
        ax3.set_title('Social Network Size', fontweight='bold', fontsize=14)
        ax3.legend(fontsize=10)
        ax3.grid(True, alpha=0.3)
        plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)
        
        # 4. Average call duration
        ax4 = axes[1, 1]
        duration_by_group = df.groupby('population_group')['avg_call_duration'].mean()
        bars = ax4.bar(duration_by_group.index, duration_by_group.values,
                       color=['#e74c3c', '#3498db'], edgecolor='black', linewidth=1.5)
        ax4.set_ylabel('Average Call Duration (min)', fontweight='bold')
        ax4.set_title('Communication Patterns', fontweight='bold', fontsize=14)
        ax4.tick_params(axis='x', rotation=15)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.1f}', ha='center', va='bottom', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/economic_indicators.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Generated economic indicator plots")
    
    def plot_border_movement(self, df: pd.DataFrame):
        """
        Plot border movement analysis
        
        Args:
            df: Border movement DataFrame
        """
        print("Generating border movement plots...")
        
        fig, axes = plt.subplots(2, 2, figsize=(18, 12))
        
        df['date'] = pd.to_datetime(df['date'])
        
        # 1. Border activity by district
        ax1 = axes[0, 0]
        border_by_district = df.groupby('district')['unique_subscribers'].mean().sort_values(ascending=False)
        bars = ax1.barh(border_by_district.index, border_by_district.values,
                        color='#e67e22', edgecolor='black', linewidth=1.5)
        ax1.set_xlabel('Average Subscribers', fontweight='bold')
        ax1.set_ylabel('Border District', fontweight='bold')
        ax1.set_title('Population in Border Districts', fontweight='bold', fontsize=14)
        
        # 2. Border activity over time
        ax2 = axes[0, 1]
        for district in df['district'].unique():
            district_data = df[df['district'] == district]
            monthly_activity = district_data.groupby('date')['border_activity_index'].mean()
            ax2.plot(monthly_activity.index, monthly_activity.values, label=district, linewidth=2, marker='o', markersize=3)
        
        ax2.set_xlabel('Date', fontweight='bold')
        ax2.set_ylabel('Border Activity Index', fontweight='bold')
        ax2.set_title('Border Activity Trends', fontweight='bold', fontsize=14)
        ax2.legend(fontsize=9, loc='best')
        ax2.grid(True, alpha=0.3)
        plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
        
        # 3. International calls
        ax3 = axes[1, 0]
        intl_calls = df.groupby('date')['international_calls'].sum()
        ax3.fill_between(intl_calls.index, intl_calls.values, alpha=0.3, color='#9b59b6')
        ax3.plot(intl_calls.index, intl_calls.values, color='#8e44ad', linewidth=2)
        ax3.set_xlabel('Date', fontweight='bold')
        ax3.set_ylabel('International Calls', fontweight='bold')
        ax3.set_title('Cross-Border Communication', fontweight='bold', fontsize=14)
        ax3.grid(True, alpha=0.3)
        plt.setp(ax3.xaxis.get_majorticklabels(), rotation=45)
        
        # 4. Call patterns in border districts
        ax4 = axes[1, 1]
        avg_by_district = df.groupby('district').agg({
            'total_calls': 'mean',
            'international_calls': 'mean'
        })
        avg_by_district.plot(kind='bar', ax=ax4, color=['#3498db', '#e74c3c'], edgecolor='black')
        ax4.set_xlabel('Border District', fontweight='bold')
        ax4.set_ylabel('Average Calls', fontweight='bold')
        ax4.set_title('Call Distribution in Border Regions', fontweight='bold', fontsize=14)
        ax4.legend(['Total Calls', 'International Calls'], fontsize=10)
        ax4.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(f'{self.output_dir}/border_movement.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Generated border movement plots")
    
    def generate_all_visualizations(self, results: Dict[str, pd.DataFrame]):
        """
        Generate all visualizations
        
        Args:
            results: Dictionary of CDR analysis results
        """
        print(f"\nGenerating all visualizations...")
        
        if 'population' in results:
            self.plot_population_distribution(results['population'])
        
        if 'mobility' in results:
            self.plot_mobility_patterns(results['mobility'])
        
        if 'economic' in results:
            self.plot_economic_indicators(results['economic'])
        
        if 'border_movement' in results:
            self.plot_border_movement(results['border_movement'])
        
        print(f"\nAll visualizations saved to {self.output_dir}/")


def main():
    """
    Main execution function
    """
    print("=" * 60)
    print("CDR VISUALIZATION GENERATOR")
    print("=" * 60)
    
    # Initialize visualizer
    visualizer = CDRVisualizer(output_dir='visualizations')
    
    # Load CDR results
    print("\nLoading CDR analysis results...")
    results = visualizer.load_cdr_results(data_dir='data/analysis')
    
    if not results:
        print("Error: No CDR analysis results found. Run cdr_processor.py first.")
        return
    
    # Generate visualizations
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)
    
    visualizer.generate_all_visualizations(results)
    
    print("\n" + "=" * 60)
    print("VISUALIZATION COMPLETE")
    print("=" * 60)


if __name__ == '__main__':
    main()
