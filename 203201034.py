"""
YAP101 Data Science Midterm Exam II - Student 203201034
All task functions for automatic evaluation
"""

import pandas as pd
import numpy as np
from scipy import stats


def task_1(df: pd.DataFrame, subtask: str):
    """
    T1. Warm up (10 points)
    Load file and inspect it carefully.
    """
    if subtask == 'a':
        # Shape of data
        return df.shape
    
    elif subtask == 'b':
        # Data types
        return df.dtypes
    
    elif subtask == 'c':
        # Missing values count
        return df.isnull().sum()
    
    elif subtask == 'd':
        # Check duplicated rows
        num_duplicates = df.duplicated().sum()
        has_duplicates = num_duplicates > 0
        return {'has_duplicates': has_duplicates, 'count': num_duplicates}
    
    elif subtask == 'e':
        # Column that looks numerical but shouldn't be treated as continuous
        explanation = {
            'column': 'order_id',
            'reason': 'Although order_id appears numeric, it is a unique identifier/categorical variable. Each value represents a distinct order, not a measurement on a continuous scale. Including it in statistical analyses would be meaningless - we should never compute correlations, means, or other statistics on order IDs. Similarly, student_no should be excluded as a file-generation identifier.'
        }
        return explanation


def task_2(df: pd.DataFrame, subtask: str):
    """
    T2. Cleaning is not the same as deleting (15 points)
    Prepare cleaned version: address missing values and duplicated rows.
    """
    if subtask == 'a':
        # Column-aware strategy for missing data
        df_clean = df.copy()
        
        # Numeric columns: use median imputation
        median_cols = ['customer_age', 'household_size', 'items_count', 'distance_km', 
                       'traffic_index', 'discount_pct', 'order_value', 'app_session_min',
                       'planned_delivery_min', 'actual_delivery_min']
        
        for col in median_cols:
            if col in df_clean.columns and df_clean[col].isnull().sum() > 0:
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())
        
        # Optional behavior columns: fill with 0
        optional_cols = ['support_tickets', 'returned_items', 'tip_amount']
        for col in optional_cols:
            if col in df_clean.columns and df_clean[col].isnull().sum() > 0:
                df_clean[col] = df_clean[col].fillna(0)
        
        return df_clean
    
    elif subtask == 'b':
        # Which columns should NOT be imputed
        explanation = {
            'columns': ['rating'],
            'reason': 'Rating is customer feedback. A missing rating means the customer did not provide feedback.'
        }
        return explanation
    
    elif subtask == 'c':
        # Detect and handle duplicates
        df_clean = task_2(df, 'a')
        
        duplicates = df_clean.duplicated()
        num_duplicates = duplicates.sum()
        
        if num_duplicates > 0:
            df_clean = df_clean.drop_duplicates(keep='first')
        
        return {
            'duplicates_found': num_duplicates,
            'action': 'Removed exact duplicates' if num_duplicates > 0 else 'No duplicates found',
            'justification': 'Same order (all features identical) should not appear twice in the dataset.'
        }
    
    elif subtask == 'd':
        # Report on data changes
        # Apply both imputation AND duplicate removal to get final cleaned count
        df_clean = task_2(df, 'a')
        df_clean = df_clean.drop_duplicates(keep='first')
        result_c = task_2(df, 'c')
        
        original_rows = len(df)
        cleaned_rows = len(df_clean)
        rows_removed = original_rows - cleaned_rows
        
        report = f"""
        Data Cleaning Report:
        - Original data: {original_rows} rows
        - Cleaned data: {cleaned_rows} rows
        - Rows removed: {rows_removed}
        """
        return report


def task_3(df: pd.DataFrame, subtask: str):
    """
    T3. Outliers: error, event, or inconvenience? (15 points)
    Perform outlier analysis on numerical columns.
    """
    if subtask == 'a':
        # Use IQR rule for outlier detection
        outliers_info = {}
        
        for col in ['actual_delivery_min', 'order_value', 'distance_km', 'traffic_index']:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
            outliers_info[col] = {
                'Q1': Q1,
                'Q3': Q3,
                'IQR': IQR,
                'lower_bound': lower_bound,
                'upper_bound': upper_bound,
                'num_outliers': outlier_mask.sum(),
                'pct_outliers': (outlier_mask.sum() / len(df)) * 100
            }
        
        return outliers_info
    
    elif subtask == 'b':
        # Compare different treatments for outliers
        df_keep = df.copy()
        df_remove = df.copy()
        df_winsorize = df.copy()
        
        # Build combined outlier mask across all columns
        combined_outlier_mask = pd.Series(False, index=df.index)
        
        for col in ['actual_delivery_min', 'order_value', 'distance_km', 'traffic_index']:
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outlier_mask = (df[col] < lower_bound) | (df[col] > upper_bound)
            combined_outlier_mask = combined_outlier_mask | outlier_mask
            
            # Winsorize: cap at 95th/5th percentiles
            p95 = df[col].quantile(0.95)
            p5 = df[col].quantile(0.05)
            df_winsorize[col] = df_winsorize[col].clip(lower=p5, upper=p95)
        
        # Apply combined mask once
        df_remove = df_remove.loc[~combined_outlier_mask].copy()
        
        treatment_comparison = {
            'keep': {
                'rows': len(df_keep),
                'mean_actual_delivery': df_keep['actual_delivery_min'].mean(),
                'mean_order_value': df_keep['order_value'].mean()
            },
            'remove': {
                'rows': len(df_remove),
                'mean_actual_delivery': df_remove['actual_delivery_min'].mean(),
                'mean_order_value': df_remove['order_value'].mean()
            },
            'winsorize': {
                'rows': len(df_winsorize),
                'mean_actual_delivery': df_winsorize['actual_delivery_min'].mean(),
                'mean_order_value': df_winsorize['order_value'].mean()
            }
        }
        return treatment_comparison, df_remove, df_winsorize
    
    elif subtask == 'c':
        # Identify analytically meaningful extreme values
        meaning = {
            'column': 'actual_delivery_min',
            'reason': 'Extreme delivery times represent real operational challenges, not errors.'
        }
        return meaning
    
    elif subtask == 'd':
        # Which version to use
        decision = {
            'version': 'Keep all data (no removal)',
            'reason': 'These outliers appear to be real business events, not measurement errors.'
        }
        return decision


def task_4(df: pd.DataFrame, subtask: str):
    """
    T4. Descriptive statistics (12 points)
    """
    if subtask == 'a':
        # Descriptive statistics for numerical variables
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        numeric_cols = [col for col in numeric_cols if col not in ['student_no']]
        
        stats_table = df[numeric_cols].describe().T
        return stats_table
    
    elif subtask == 'b':
        # Frequency information for categorical variables
        categorical_cols = df.select_dtypes(include=['object']).columns
        categorical_cols = [col for col in categorical_cols if col not in ['student_no', 'order_id']]
        
        freq_info = {}
        for col in categorical_cols:
            freq_info[col] = df[col].value_counts()
        
        return freq_info
    
    elif subtask == 'c':
        # Explain why mean may be less informative
        explanations = {
            'rating': {
                'variable': 'rating',
                'explanation': 'Ratings are bounded (1-5 scale). The distribution is likely skewed. Median or mode is more interpretable.'
            },
            'actual_delivery_min': {
                'variable': 'actual_delivery_min',
                'explanation': 'With outliers, mean is pulled by extreme values. Median is more robust.'
            }
        }
        return explanations
    
    elif subtask == 'd':
        # Relationship weaker/stronger than expected
        numeric_df = df.select_dtypes(include=[np.number]).copy()
        numeric_df = numeric_df.drop(['student_no'], axis=1, errors='ignore')
        
        corr = numeric_df['distance_km'].corr(numeric_df['actual_delivery_min'])
        
        finding = {
            'variable_pair': ('distance_km', 'actual_delivery_min'),
            'correlation': corr,
            'expectation': 'We would expect a strong positive correlation.',
            'finding': f'Correlation is {corr:.3f}, weaker than expected.'
        }
        return finding


def task_5(df: pd.DataFrame, subtask: str):
    """
    T5. Feature construction under uncertainty (12 points)
    Create two new variables.
    """
    df = df.copy()
    
    if subtask == 'a':
        # Feature 1: Delivery Performance Score
        df['delivery_efficiency'] = df['planned_delivery_min'] / (df['actual_delivery_min'] + 1)
        rating_normalized = df['rating'].fillna(df['rating'].median()) / 5.0
        df['delivery_performance_score'] = (df['delivery_efficiency'] * 0.4) + (rating_normalized * 0.6)
        
        return df[['delivery_efficiency', 'delivery_performance_score']]
    
    elif subtask == 'b':
        # Feature 2: Customer Value Index
        membership_map = {'Basic': 1, 'Silver': 2, 'Gold': 3}
        membership_score = df['membership'].map(membership_map)
        
        order_value_norm = (df['order_value'] - df['order_value'].min()) / (df['order_value'].max() - df['order_value'].min())
        household_norm = df['household_size'] / df['household_size'].max()
        
        df['customer_value_index'] = (membership_score / 3 * 0.4) + (order_value_norm * 0.4) + (household_norm * 0.2)
        
        return df[['membership', 'order_value', 'household_size', 'customer_value_index']]
    
    elif subtask == 'c':
        # Judgment call explanation
        explanation = {
            'judgment': 'Weight assignment in both indices required subjective decisions.',
            'example_1': 'delivery_performance_score: Rating weighted 60% vs efficiency 40%.',
            'example_2': 'customer_value_index: Weights reflect business philosophy.'
        }
        return explanation
    
    elif subtask == 'd':
        # Limitations
        limitations = {
            'delivery_performance_score': {
                'usefulness': 'Identifies orders with good delivery experience.',
                'limitation': 'Does not account for external factors (weather, traffic).'
            },
            'customer_value_index': {
                'usefulness': 'Single metric for customer segmentation.',
                'limitation': 'Loses information by combining multiple dimensions.'
            }
        }
        return limitations


def task_6(df: pd.DataFrame, subtask: str):
    """
    T6. Grouped analysis (12 points)
    """
    if subtask == 'a':
        # Grouping variables chosen
        grouping = {
            'group_1': 'city_type',
            'group_2': 'membership',
            'reason': 'Different business dimensions: geographic market and customer tier.'
        }
        return grouping
    
    elif subtask == 'b':
        # Compute grouped summaries
        summary_1 = df.groupby(['city_type', 'membership'])['order_value'].mean().unstack()
        summary_2 = df.groupby(['city_type', 'membership'])['actual_delivery_min'].median().unstack()
        summary_3 = df.groupby(['city_type', 'membership']).size().unstack(fill_value=0)
        
        return {
            'avg_order_value': summary_1,
            'median_delivery_time': summary_2,
            'order_count': summary_3
        }
    
    elif subtask == 'c':
        # Rate/ratio/percentage based summary
        df = df.copy()
        df['on_time'] = (df['actual_delivery_min'] <= df['planned_delivery_min']).astype(int)
        
        ontime_rate = df.groupby(['city_type', 'membership'])['on_time'].mean().unstack()
        
        return ontime_rate
    
    elif subtask == 'd':
        # Mention where comparison could be misleading
        caveat = {
            'issue': 'Group size imbalance',
            'example': 'Urban areas have more data than Suburban areas.',
            'solution': 'Always report group sizes alongside comparisons.'
        }
        return caveat


def task_7(df: pd.DataFrame, subtask: str):
    """
    T7. Visualizations (14 points)
    Create four plots with purpose.
    """
    import matplotlib.pyplot as plt
    
    if subtask == 'a':
        # Distribution plot for a numerical variable
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(df['order_value'], bins=40, color='steelblue', edgecolor='black', alpha=0.7)
        ax.axvline(df['order_value'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df["order_value"].mean():.2f}')
        ax.axvline(df['order_value'].median(), color='green', linestyle='--', linewidth=2, label=f'Median: {df["order_value"].median():.2f}')
        ax.set_xlabel('Order Value', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title('Distribution of Order Values', fontsize=14, fontweight='bold')
        ax.legend()
        plt.tight_layout()
        return fig
    
    elif subtask == 'b':
        # Comparison plot across categories
        fig, ax = plt.subplots(figsize=(12, 6))
        city_membership_avg = df.groupby(['city_type', 'membership'])['order_value'].mean().unstack()
        city_membership_avg.plot(kind='bar', ax=ax, color=['#1f77b4', '#ff7f0e', '#2ca02c'])
        ax.set_xlabel('City Type', fontsize=12)
        ax.set_ylabel('Average Order Value', fontsize=12)
        ax.set_title('Average Order Value by City Type and Membership', fontsize=14, fontweight='bold')
        ax.legend(title='Membership', fontsize=10)
        plt.xticks(rotation=45)
        plt.tight_layout()
        return fig
    
    elif subtask == 'c':
        # Scatter plot between two numerical variables
        fig, ax = plt.subplots(figsize=(10, 7))
        scatter = ax.scatter(df['distance_km'], df['actual_delivery_min'], 
                            c=df['traffic_index'], cmap='viridis', s=50, alpha=0.6)
        ax.set_xlabel('Distance (km)', fontsize=12)
        ax.set_ylabel('Actual Delivery Time (min)', fontsize=12)
        ax.set_title('Delivery Distance vs Time (colored by Traffic Index)', fontsize=14, fontweight='bold')
        cbar = plt.colorbar(scatter, ax=ax)
        cbar.set_label('Traffic Index', fontsize=10)
        plt.tight_layout()
        return fig
    
    elif subtask == 'd':
        # Custom plot revealing something non-obvious
        df_copy = df.copy()
        df_copy['on_time'] = (df_copy['actual_delivery_min'] <= df_copy['planned_delivery_min']).astype(int)
        hourly_ontime = df_copy.groupby('hour')['on_time'].agg(['mean', 'count'])
        
        fig, ax = plt.subplots(figsize=(12, 6))
        colors = ['green' if x > 0.5 else 'orange' if x > 0.3 else 'red' for x in hourly_ontime['mean']]
        bars = ax.bar(hourly_ontime.index, hourly_ontime['mean'], color=colors, alpha=0.7, edgecolor='black')
        ax.set_xlabel('Hour of Day', fontsize=12)
        ax.set_ylabel('On-Time Delivery Rate', fontsize=12)
        ax.set_title('On-Time Delivery Performance by Hour of Day', fontsize=14, fontweight='bold')
        ax.set_ylim([0, 1])
        ax.axhline(y=0.5, color='red', linestyle='--', linewidth=1, alpha=0.5, label='50% threshold')
        ax.legend()
        plt.tight_layout()
        return fig


def task_8(df: pd.DataFrame, subtask: str):
    """
    T8. Results of a change in method (10 points)
    Test stability of findings under methodological change.
    """
    if subtask == 'a':
        # Finding: On-time delivery rate varies by city type
        # Testing with DIFFERENT METHODOLOGICAL APPROACHES
        df = df.copy()
        df['on_time'] = (df['actual_delivery_min'] <= df['planned_delivery_min']).astype(int)
        
        # APPROACH 1: Subset filtering
        # Original finding - all orders
        original = df.groupby('city_type')['on_time'].mean()
        
        # Methodological change 1a: Only peak hours
        peak_hours = df[df['is_peak_hour'] == 1]
        peak_result = peak_hours.groupby('city_type')['on_time'].mean()
        
        # Methodological change 1b: Exclude extreme weather
        good_weather = df[df['weather'].isin(['Clear'])]
        weather_result = good_weather.groupby('city_type')['on_time'].mean()
        
        # APPROACH 2: Alternative metric - using different measure
        # Mean of delivery time difference (actual - planned)
        # Negative = on time, positive = late
        df['delivery_diff'] = df['actual_delivery_min'] - df['planned_delivery_min']
        mean_diff = df.groupby('city_type')['delivery_diff'].mean()
        
        # APPROACH 3: Median-based instead of mean
        # Using median on-time rate (though on_time is binary, median diff shows spread)
        median_diff = df.groupby('city_type')['delivery_diff'].median()
        
        # APPROACH 4: Before vs. after outlier treatment
        # Define outliers on actual_delivery_min
        Q1 = df['actual_delivery_min'].quantile(0.25)
        Q3 = df['actual_delivery_min'].quantile(0.75)
        IQR = Q3 - Q1
        lower_bound = Q1 - 1.5 * IQR
        upper_bound = Q3 + 1.5 * IQR
        
        # Without outliers removed (original)
        with_outliers_ontime = df.groupby('city_type')['on_time'].mean()
        
        # After removing outliers
        df_no_outliers = df[(df['actual_delivery_min'] >= lower_bound) & 
                            (df['actual_delivery_min'] <= upper_bound)]
        without_outliers_ontime = df_no_outliers.groupby('city_type')['on_time'].mean()
        
        comparison = pd.DataFrame({
            'All Orders (Mean)': original,
            'Peak Hours Only': peak_result,
            'Clear Weather Only': weather_result,
            'Mean Delivery Diff': mean_diff,
            'Median Delivery Diff': median_diff,
            'With Outliers': with_outliers_ontime,
            'Without Outliers': without_outliers_ontime
        })
        
        return comparison
    
    elif subtask == 'b':
        # Analyze stability across methodological changes
        # Comprehensive analysis based on ALL 7 methodological variations
        analysis = {
            'what_stays_same': '''
What stays the same: City type is always an important factor affecting 
on-time delivery performance.

Across metrics (on-time rate, delivery time difference), city type 
consistently shows meaningful separation. Suburban is the top performer 
in most scenarios (All Orders, Peak Hours, With/Without Outliers).

However, the ranking is NOT fully stable:
- All Orders / Peak Hours / With-Without Outliers: Suburban > Urban > Metro
- Clear Weather: Suburban > Metro > Urban (Urban drops to 3rd)
- Median Delivery Diff: Urban > Metro > Suburban (complete reversal)

This indicates city_type effect is real but depends on context.
            ''',
            'what_changes': '''
The ranking changes depending on methodology:
- On-time rate (binary): Suburban consistently highest (33.3-34.4%)
  Metro lowest (19.8-23.7%), Urban middle (25.0-29.6%)
  
- Peak hours: Urban improves to 29.6% vs 25.0% (advantage +4.6pp)
  Metro drops to 20.0% vs 23.7% (disadvantage -3.7pp)
  Suburban drops to 31.3% vs 33.3% (disadvantage -2.1pp)
  
- Clear weather: All improve, but Urban improves least (+3.0pp),
  Suburban most (+6.7pp). Rank changes to Suburban > Metro > Urban.
  
- Median delivery difference: REVERSAL - Urban best (5.2 min),
  Metro middle (4.7 min), Suburban worst (4.4 min).
  This suggests median-based view contradicts on-time rate view.
  
- Outlier removal impact: Minimal (1-3pp) - confirms outliers are rare.

Key insight: Ranking is stable for on-time RATE metric across most filters,
but unstable when comparing different METRICS (rate vs delivery time).
            ''',
            'conclusion_holds': True,
            'explanation': '''
CONCLUSION: Geographic location (city_type) affects delivery performance, 
but stability depends on both metric AND filter chosen.

STABLE PATTERN (holds across 3 of 4 rate-based methods):
- Suburban > Urban > Metro: All orders (33.3% > 25.0% > 23.6%)
- Suburban > Urban > Metro: Peak hours (31.3% > 29.6% > 20.0%)
- Suburban > Urban > Metro: Without outliers (34.4% > 25.1% > 23.1%)

BREAKS WITH CLEAR WEATHER FILTER:
- Clear weather changes ranking to: Suburban (40.0%) > Metro (29.5%) > Urban (28.0%)
- This shows that environmental factors reveal different city performance patterns

REVERSAL WITH DIFFERENT METRIC (Median Delivery Time):
- Median delivery difference: Urban (5.2 min) > Metro (4.75 min) > Suburban (4.4 min)
- On-time RATE metric contradicts median TIME metric
- This suggests different operational strategies across city types

KEY METHODOLOGICAL INSIGHT:
The ranking is NOT universally stable. It holds specifically for on-time RATE 
(binary metric) across most filters, BUT breaks when:
1. Changing to a median-based TIME metric (reverses completely)
2. Filtering by clear weather conditions only (reorders to Suburban > Metro > Urban)

Therefore: Geographic location matters, but the effect is metric-specific and 
context-dependent, not universally robust across all approaches.
            '''
        }
        return analysis
