"""
Data Reorganization for Runoff Time Series

This module reorganizes raw monthly runoff data from a year-by-row format
to a standardized time series format with year-month identifiers.

Input format: Rows as years, columns as months (1-12)
Output format: Single column time series with YYYYMM date identifiers
"""

import os
import pandas as pd

# Get the directory of this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))

# Data paths (relative to project root)
DATA_RAW_RUNOFF = os.path.join(PROJECT_ROOT, "data", "raw", "runoff")
DATA_PROCESSED = os.path.join(PROJECT_ROOT, "data", "processed")


def choose_date_period(sign, start_date, end_date, *data):
    """
    Filter data by date period and merge multiple datasets.
    
    Args:
        sign: Column name containing the date identifier
        start_date: Start date (YYYYMM format as integer)
        end_date: End date (YYYYMM format as integer)
        *data: Variable number of DataFrames to filter and merge
        
    Returns:
        Filtered and merged DataFrame
    """
    result = None
    for dataset in data:
        filtered_data = dataset[(dataset[sign] >= start_date) & (dataset[sign] <= end_date)]
        if result is None:
            result = filtered_data
        else:
            result = pd.merge(result, filtered_data, how='inner', on=sign)
    return result


def reorganize_runoff_data(df, year_col='年份'):
    """
    Reorganize runoff data from wide format to long format.
    
    Args:
        df: DataFrame with years as rows and months as columns
        year_col: Column name containing the year
        
    Returns:
        DataFrame with year-month and monthly runoff columns
    """
    data = []
    
    for index, row in df.iterrows():
        year = str(int(row[year_col]))
        
        # Iterate through months 1-12
        for month in range(1, 13):
            month_str = str(month).zfill(2)  # Convert to 2-digit string
            year_month = year + month_str     # Format: YYYYMM
            flow = row[month]
            data.append([year_month, flow])
    
    # Create new DataFrame with standardized format
    result_df = pd.DataFrame(data, columns=["年月", "monthly_runoff"])
    
    return result_df


def main():
    """Main function to reorganize runoff data."""
    
    # Configuration
    config = {
        'sign': '年月',
        'start_date': 196101,
        'end_date': 200212
    }
    
    # Load raw runoff data
    print("Loading raw runoff data...")
    input_file = os.path.join(DATA_RAW_RUNOFF, "raw_monthly_runoff.xlsx")
    df = pd.read_excel(input_file)
    df = df.fillna(0)
    
    # Reorganize to time series format
    print("Reorganizing to time series format...")
    df_reorganized = reorganize_runoff_data(df)
    
    # Filter by date period
    df_filtered = choose_date_period(
        config['sign'], config['start_date'], config['end_date'], 
        df_reorganized
    )
    
    # Save results
    os.makedirs(DATA_PROCESSED, exist_ok=True)
    output_file = os.path.join(DATA_PROCESSED, "monthly_runoff.xlsx")
    df_filtered.to_excel(output_file, index=False)
    print(f"Reorganized runoff data saved to: {output_file}")
    
    return df_filtered


if __name__ == "__main__":
    df_reorganized = main()
