"""
Calculate Monthly Precipitation from Daily Records

This module aggregates daily precipitation data into monthly totals
for each rainfall station in the Yalong River Basin.

Input: Daily precipitation records with station ID, date, and precipitation
Output: Monthly precipitation totals with station coordinates
"""

import os
import pandas as pd

# Get the directory of this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))

# Data paths (relative to project root)
DATA_RAW_PRECIP = os.path.join(PROJECT_ROOT, "data", "raw", "precipitation")
DATA_PROCESSED = os.path.join(PROJECT_ROOT, "data", "processed")


def aggregate_daily_to_monthly(daily_data):
    """
    Aggregate daily precipitation to monthly totals.
    
    Args:
        daily_data: DataFrame with columns [station, year, month, daily_precip]
        
    Returns:
        DataFrame with monthly precipitation totals per station
    """
    monthly_precipitation = {}
    
    # Iterate through daily records
    for index, row in daily_data.iterrows():
        station = row['站点']
        year = row['年']
        month = row['月']
        precipitation = row['日降水量(0.1mm)']
        
        # Create unique key for station-year-month
        key = (station, year, month)
        
        # Accumulate precipitation
        if key in monthly_precipitation:
            monthly_precipitation[key] += precipitation
        else:
            monthly_precipitation[key] = precipitation
    
    # Convert to DataFrame
    summary_df = pd.DataFrame({
        'Station': [key[0] for key in monthly_precipitation.keys()],
        'Year': [key[1] for key in monthly_precipitation.keys()],
        'Month': [key[2] for key in monthly_precipitation.keys()],
        'Total Precipitation': list(monthly_precipitation.values())
    })
    
    return summary_df


def add_station_coordinates(precip_data, station_coords):
    """
    Add geographic coordinates to precipitation data.
    
    Args:
        precip_data: Monthly precipitation DataFrame
        station_coords: DataFrame with station coordinates
        
    Returns:
        DataFrame with added longitude and latitude columns
    """
    precip_data["Longitude"] = None
    precip_data["Latitude"] = None
    
    # Match station IDs and add coordinates
    for index, row in station_coords.iterrows():
        site_id = row["Station"]
        longitude = row["经度度"]
        latitude = row["纬度度"]
        
        # Update coordinates for matching stations
        precip_data.loc[precip_data["Station"] == site_id, "Longitude"] = longitude
        precip_data.loc[precip_data["Station"] == site_id, "Latitude"] = latitude
    
    return precip_data


def main():
    """Main function to process daily precipitation into monthly totals."""
    
    # Load daily precipitation data
    print("Loading daily precipitation data...")
    daily_file = os.path.join(DATA_RAW_PRECIP, "daily_precipitation.xlsx")
    daily_data = pd.read_excel(daily_file)
    
    # Aggregate to monthly
    print("Aggregating to monthly totals...")
    monthly_precip = aggregate_daily_to_monthly(daily_data)
    
    # Load station coordinates
    print("Adding station coordinates...")
    coords_file = os.path.join(DATA_RAW_PRECIP, "station_coordinates.xls")
    station_coords = pd.read_excel(coords_file)
    
    # Add coordinates
    monthly_precip = add_station_coordinates(monthly_precip, station_coords)
    
    # Save results
    os.makedirs(DATA_PROCESSED, exist_ok=True)
    output_file = os.path.join(DATA_PROCESSED, "monthly_precipitation.xlsx")
    monthly_precip.to_excel(output_file, index=False)
    print(f"Monthly precipitation saved to: {output_file}")
    
    return monthly_precip


if __name__ == "__main__":
    monthly_precip = main()