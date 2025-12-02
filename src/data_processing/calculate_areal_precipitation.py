"""
Calculate Areal Mean Precipitation using Thiessen Polygon Method

This module calculates the areal mean precipitation for the Yalong River Basin
by weighting station precipitation data according to their Thiessen polygon areas.

Method:
    P_areal = Sum(P_i * w_i)
    where P_i is the precipitation at station i, and w_i is the area weight
    (proportion of basin area represented by that station's Thiessen polygon)
"""

import os
import pandas as pd

# Get the directory of this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))

# Data paths (relative to project root)
DATA_RAW_PRECIP = os.path.join(PROJECT_ROOT, "data", "raw", "precipitation")
DATA_PROCESSED = os.path.join(PROJECT_ROOT, "data", "processed")


def load_station_weights(file_path):
    """
    Load station area weights from Thiessen polygon analysis.
    
    Args:
        file_path: Path to Excel file containing station IDs and area proportions
        
    Returns:
        DataFrame with station ID and area weight columns
    """
    df = pd.read_excel(file_path)
    return df


def load_monthly_precipitation(file_path):
    """
    Load monthly precipitation data from all stations.
    
    Args:
        file_path: Path to Excel file with monthly precipitation by station
        
    Returns:
        Concatenated DataFrame of all sheets (stations)
    """
    xls = pd.ExcelFile(file_path)
    df_monthly = pd.DataFrame()
    
    for sheet_name in xls.sheet_names:
        df = xls.parse(sheet_name)
        df_monthly = pd.concat([df_monthly, df], ignore_index=True)
    
    return df_monthly


def calculate_areal_precipitation(precip_data, station_weights, station_col='站号'):
    """
    Calculate areal mean precipitation using Thiessen polygon weights.
    
    Args:
        precip_data: DataFrame with station precipitation data
        station_weights: DataFrame with station area weights
        station_col: Column name for station ID
        
    Returns:
        DataFrame with year-month and areal mean precipitation
    """
    # Merge precipitation data with station weights
    merged_df = pd.merge(precip_data, station_weights, on=station_col)
    
    # Calculate weighted precipitation for each station-month record
    merged_df['weighted_precip'] = merged_df['Total Precipitation'] * merged_df['面积占比']
    
    # Sum weighted precipitation by year-month to get areal mean
    result_df = merged_df.groupby(['年月'])['weighted_precip'].sum().reset_index()
    result_df.columns = ['年月', 'areal_precipitation']
    
    return result_df


def main():
    """Main function to calculate and save areal precipitation."""
    
    # Load station weights (from Thiessen polygon analysis)
    print("Loading station area weights...")
    weights_file = os.path.join(DATA_RAW_PRECIP, "station_weights.xlsx")
    station_weights = load_station_weights(weights_file)
    
    # Load monthly precipitation data
    print("Loading monthly precipitation data...")
    precip_file = os.path.join(DATA_RAW_PRECIP, "monthly_precipitation.xlsx")
    precip_data = load_monthly_precipitation(precip_file)
    
    # Calculate areal mean precipitation
    print("Calculating areal mean precipitation...")
    areal_precip = calculate_areal_precipitation(precip_data, station_weights)
    
    # Save results
    os.makedirs(DATA_PROCESSED, exist_ok=True)
    output_file = os.path.join(DATA_PROCESSED, "areal_precipitation.xlsx")
    areal_precip.to_excel(output_file, index=False)
    print(f"Areal precipitation saved to: {output_file}")
    
    return areal_precip


if __name__ == "__main__":
    areal_precip = main()