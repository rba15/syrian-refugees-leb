#!/usr/bin/env python3
"""
Call Detail Records (CDR) Processor

This script processes aggregated Call Detail Records (CDR) data
for Syrian refugees and Lebanese populations.

CDR Data Sources:
- Touch CDR: Proxy for Syrian refugees (Al Tawasol users)
- Alfa CDR: Proxy for Lebanese residents

Analysis includes:
- Population distribution
- Mobility patterns
- Economic activity indicators
- Border movement analysis
"""

import pandas as pd
import numpy as np
import json
import os
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')

class CDRProcessor:
    """
    Processor for aggregated Call Detail Records
    Maintains privacy through site/cell-level aggregation
    """
    
    def __init__(self, data_dir: str = 'data'):
        """
        Initialize CDR processor
        
        Args:
            data_dir: Directory containing CDR data files
        """
        self.data_dir = data_dir
        self.touch_data = None  # Syrian refugees proxy
        self.alfa_data = None   # Lebanese residents proxy
        
    def load_aggregated_cdr(
        self,
        filepath: str,
        operator: str = 'touch'
    ) -> pd.DataFrame:
        """
        Load aggregated CDR data at site/cell level
        
        Args:
            filepath: Path to CDR data file
            operator: Operator name ('touch' or 'alfa')
            
        Returns:
            DataFrame with aggregated CDR data
        """
        print(f"Loading {operator} CDR data from {filepath}...")
        
        try:
            # Assuming CSV format with aggregated monthly data
            df = pd.read_csv(filepath)
            
            # Convert date columns
            if 'date' in df.columns:
                df['date'] = pd.to_datetime(df['date'])
            
            print(f"Loaded {len(df)} records for {operator}")
            
            if operator == 'touch':
                self.touch_data = df
            elif operator == 'alfa':
                self.alfa_data = df
            
            return df
            
        except Exception as e:
            print(f"Error loading CDR data: {e}")
            return pd.DataFrame()
    
    def calculate_population_distribution(
        self,
        df: pd.DataFrame,
        group_by: str = 'district'
    ) -> pd.DataFrame:
        """
        Calculate population distribution from CDR data
        
        Args:
            df: CDR DataFrame
            group_by: Aggregation level ('district', 'governorate', 'site')
            
        Returns:
            DataFrame with population estimates
        """
        print(f"Calculating population distribution by {group_by}...")
        
        # Aggregate unique subscribers by geographic unit
        pop_dist = df.groupby([group_by, 'date']).agg({
            'unique_subscribers': 'sum',
            'total_calls': 'sum',
            'total_sms': 'sum',
            'data_usage_mb': 'sum'
        }).reset_index()
        
        # Calculate relative distribution
        total_subs = pop_dist.groupby('date')['unique_subscribers'].transform('sum')
        pop_dist['population_share'] = pop_dist['unique_subscribers'] / total_subs
        
        return pop_dist
    
    def calculate_mobility_patterns(
        self,
        df: pd.DataFrame,
        time_window: str = 'monthly'
    ) -> pd.DataFrame:
        """
        Analyze mobility patterns from CDR data
        
        Args:
            df: CDR DataFrame with location data
            time_window: Aggregation window ('daily', 'weekly', 'monthly')
            
        Returns:
            DataFrame with mobility metrics
        """
        print(f"Analyzing mobility patterns ({time_window})...")
        
        # Calculate mobility indicators
        mobility = df.groupby(['district', pd.Grouper(key='date', freq='M')]).agg({
            'unique_sites_visited': 'mean',  # Average sites visited
            'radius_of_gyration': 'mean',    # Average movement radius
            'inter_district_calls': 'sum',   # Calls to other districts
            'total_calls': 'sum'
        }).reset_index()
        
        # Calculate mobility index (inter-district calls / total calls)
        mobility['mobility_index'] = (
            mobility['inter_district_calls'] / mobility['total_calls']
        )
        
        return mobility
    
    def calculate_border_movement(
        self,
        df: pd.DataFrame,
        border_sites: Optional[List[str]] = None
    ) -> pd.DataFrame:
        """
        Analyze border crossing patterns
        
        Args:
            df: CDR DataFrame
            border_sites: List of cell sites near borders
            
        Returns:
            DataFrame with border movement statistics
        """
        print("Analyzing border movement patterns...")
        
        if border_sites is None:
            # Default border districts (Lebanon-Syria border)
            border_districts = ['Akkar', 'Hermel', 'Baalbek', 'Rashaya']
            df_border = df[df['district'].isin(border_districts)]
        else:
            df_border = df[df['site_id'].isin(border_sites)]
        
        # Aggregate border activity
        border_activity = df_border.groupby(['district', 'date']).agg({
            'unique_subscribers': 'sum',
            'total_calls': 'sum',
            'avg_call_duration': 'mean',
            'international_calls': 'sum'
        }).reset_index()
        
        # Calculate entry/exit cycles (approximate)
        border_activity['border_activity_index'] = (
            border_activity['international_calls'] / border_activity['total_calls']
        )
        
        return border_activity
    
    def calculate_economic_indicators(
        self,
        df: pd.DataFrame
    ) -> pd.DataFrame:
        """
        Calculate economic activity indicators from CDR
        
        Args:
            df: CDR DataFrame
            
        Returns:
            DataFrame with economic indicators
        """
        print("Calculating economic indicators...")
        
        # Economic indicators based on CDR patterns
        economic = df.groupby(['district', 'date']).agg({
            'avg_call_duration': 'mean',
            'calls_during_work_hours': 'sum',  # 8am-6pm calls
            'total_calls': 'sum',
            'data_upload_mb': 'sum',
            'data_download_mb': 'sum',
            'unique_contacts': 'mean'
        }).reset_index()
        
        # Calculate work hour ratio (indicator of formal employment)
        economic['work_hour_ratio'] = (
            economic['calls_during_work_hours'] / economic['total_calls']
        )
        
        # Upload/download ratio (indicator of economic activity)
        economic['upload_download_ratio'] = (
            economic['data_upload_mb'] / 
            (economic['data_download_mb'] + 1)  # Avoid division by zero
        )
        
        # Diversity of contacts (indicator of social capital)
        economic['contact_diversity'] = economic['unique_contacts']
        
        return economic
    
    def calculate_demographic_pyramid(
        self,
        df: pd.DataFrame,
        age_bins: Optional[List[int]] = None
    ) -> pd.DataFrame:
        """
        Create demographic pyramid from CDR age/gender data
        
        Args:
            df: CDR DataFrame with age and gender columns
            age_bins: Age group boundaries
            
        Returns:
            DataFrame with age-gender distribution
        """
        print("Creating demographic pyramid...")
        
        if age_bins is None:
            age_bins = [0, 15, 25, 35, 45, 55, 65, 100]
        
        # Categorize ages
        df['age_group'] = pd.cut(
            df['age'],
            bins=age_bins,
            labels=[f"{age_bins[i]}-{age_bins[i+1]}" for i in range(len(age_bins)-1)]
        )
        
        # Aggregate by age group and gender
        pyramid = df.groupby(['age_group', 'gender']).agg({
            'unique_subscribers': 'sum'
        }).reset_index()
        
        # Calculate percentages
        total_pop = pyramid['unique_subscribers'].sum()
        pyramid['percentage'] = (pyramid['unique_subscribers'] / total_pop) * 100
        
        return pyramid
    
    def compare_populations(
        self,
        metric: str = 'all'
    ) -> Dict[str, pd.DataFrame]:
        """
        Compare Touch (Syrian refugees) vs Alfa (Lebanese) populations
        
        Args:
            metric: Metric to compare ('population', 'mobility', 'economic', 'all')
            
        Returns:
            Dictionary of comparison DataFrames
        """
        print(f"Comparing populations on metric: {metric}...")
        
        results = {}
        
        if self.touch_data is None or self.alfa_data is None:
            print("Error: Both Touch and Alfa data must be loaded")
            return results
        
        if metric in ['population', 'all']:
            touch_pop = self.calculate_population_distribution(self.touch_data)
            alfa_pop = self.calculate_population_distribution(self.alfa_data)
            
            touch_pop['population_group'] = 'Syrian Refugees (Touch)'
            alfa_pop['population_group'] = 'Lebanese (Alfa)'
            
            results['population'] = pd.concat([touch_pop, alfa_pop], ignore_index=True)
        
        if metric in ['mobility', 'all']:
            touch_mobility = self.calculate_mobility_patterns(self.touch_data)
            alfa_mobility = self.calculate_mobility_patterns(self.alfa_data)
            
            touch_mobility['population_group'] = 'Syrian Refugees (Touch)'
            alfa_mobility['population_group'] = 'Lebanese (Alfa)'
            
            results['mobility'] = pd.concat([touch_mobility, alfa_mobility], ignore_index=True)
        
        if metric in ['economic', 'all']:
            touch_econ = self.calculate_economic_indicators(self.touch_data)
            alfa_econ = self.calculate_economic_indicators(self.alfa_data)
            
            touch_econ['population_group'] = 'Syrian Refugees (Touch)'
            alfa_econ['population_group'] = 'Lebanese (Alfa)'
            
            results['economic'] = pd.concat([touch_econ, alfa_econ], ignore_index=True)
        
        return results
    
    def save_results(self, results: Dict[str, pd.DataFrame], output_dir: str):
        """
        Save analysis results
        
        Args:
            results: Dictionary of result DataFrames
            output_dir: Output directory
        """
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        
        for metric, df in results.items():
            if not df.empty:
                csv_path = f'{output_dir}/cdr_{metric}_{timestamp}.csv'
                json_path = f'{output_dir}/cdr_{metric}_{timestamp}.json'
                
                df.to_csv(csv_path, index=False)
                df.to_json(json_path, orient='records', indent=2)
                
                print(f"Saved {metric} results to {output_dir}")


def main():
    """
    Main execution function
    """
    print("=" * 60)
    print("CDR PROCESSOR FOR SYRIAN REFUGEE ANALYSIS")
    print("=" * 60)
    
    # Initialize processor
    processor = CDRProcessor(data_dir='data')
    
    # Load data (example file paths - adjust as needed)
    print("\nLoading CDR data...")
    
    # Load Touch data (Syrian refugees proxy)
    touch_file = 'data/touch_aggregated_monthly.csv'
    if os.path.exists(touch_file):
        processor.load_aggregated_cdr(touch_file, operator='touch')
    else:
        print(f"Warning: Touch data file not found at {touch_file}")
        print("Creating sample data for demonstration...")
        # Create sample data structure
        sample_touch = create_sample_cdr_data(operator='touch')
        processor.touch_data = sample_touch
        # Save for future use
        os.makedirs('data', exist_ok=True)
        sample_touch.to_csv(touch_file, index=False)
    
    # Load Alfa data (Lebanese residents proxy)
    alfa_file = 'data/alfa_aggregated_monthly.csv'
    if os.path.exists(alfa_file):
        processor.load_aggregated_cdr(alfa_file, operator='alfa')
    else:
        print(f"Warning: Alfa data file not found at {alfa_file}")
        print("Creating sample data for demonstration...")
        sample_alfa = create_sample_cdr_data(operator='alfa')
        processor.alfa_data = sample_alfa
        # Save for future use
        sample_alfa.to_csv(alfa_file, index=False)
    
    # Perform analyses
    print("\n" + "=" * 60)
    print("RUNNING ANALYSES")
    print("=" * 60)
    
    # Compare populations across all metrics
    results = processor.compare_populations(metric='all')
    
    # Additional specific analyses
    if processor.touch_data is not None:
        print("\nAnalyzing border movement for Syrian refugees...")
        border_analysis = processor.calculate_border_movement(processor.touch_data)
        results['border_movement'] = border_analysis
    
    # Save results
    print("\n" + "=" * 60)
    print("SAVING RESULTS")
    print("=" * 60)
    processor.save_results(results, output_dir='data/analysis')
    
    # Print summary
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)
    for metric, df in results.items():
        print(f"{metric.upper()}: {len(df)} records")
    
    print("\nNext step: Run visualizations.py to create charts and plots")


def create_sample_cdr_data(operator: str = 'touch') -> pd.DataFrame:
    """
    Create sample CDR data for demonstration
    
    Args:
        operator: Operator name ('touch' or 'alfa')
        
    Returns:
        Sample CDR DataFrame
    """
    print(f"Creating sample {operator} CDR data...")
    
    districts = ['Beirut', 'Tripoli', 'Sidon', 'Tyre', 'Baalbek', 'Zahle', 'Akkar', 'Hermel']
    dates = pd.date_range('2016-01-01', '2019-12-31', freq='M')
    
    data = []
    for district in districts:
        for date in dates:
            data.append({
                'district': district,
                'date': date,
                'unique_subscribers': np.random.randint(1000, 50000),
                'total_calls': np.random.randint(10000, 500000),
                'total_sms': np.random.randint(5000, 100000),
                'data_usage_mb': np.random.randint(100000, 5000000),
                'avg_call_duration': np.random.uniform(2, 10),
                'calls_during_work_hours': np.random.randint(5000, 250000),
                'data_upload_mb': np.random.randint(10000, 500000),
                'data_download_mb': np.random.randint(50000, 2500000),
                'unique_contacts': np.random.randint(5, 50),
                'unique_sites_visited': np.random.randint(1, 10),
                'radius_of_gyration': np.random.uniform(0.5, 50),
                'inter_district_calls': np.random.randint(1000, 100000),
                'international_calls': np.random.randint(100, 10000),
                'age': np.random.randint(15, 65),
                'gender': np.random.choice(['M', 'F'])
            })
    
    return pd.DataFrame(data)


if __name__ == '__main__':
    main()
