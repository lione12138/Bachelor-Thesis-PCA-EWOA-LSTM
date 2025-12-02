"""
Correlation Analysis for Feature Selection

This module performs cross-correlation analysis between atmospheric circulation
indices, precipitation, and runoff to determine optimal lag times for prediction.

Key analysis:
- Pearson correlation coefficient matrix
- Cross-correlation at different lag times
- Identification of optimal prediction lag (11 months for Yalong River Basin)
"""

import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Get the directory of this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))

# Data paths
DATA_PROCESSED = os.path.join(PROJECT_ROOT, "data", "processed")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output", "figures")


def load_data(file_path):
    """
    Load data and handle missing values.
    
    Args:
        file_path: Path to Excel file
        
    Returns:
        DataFrame with missing values filled with 0
    """
    data = pd.read_excel(file_path)
    data = data.fillna(0)
    return data


def calculate_correlation_matrix(df):
    """
    Calculate Pearson correlation coefficient matrix.
    
    Args:
        df: DataFrame with features to correlate
        
    Returns:
        Correlation matrix as DataFrame
    """
    correlation_matrix = df.corr()
    return correlation_matrix


def plot_correlation_heatmap(correlation_matrix, save_path=None):
    """
    Plot correlation matrix as a heatmap.
    
    Args:
        correlation_matrix: Correlation matrix DataFrame
        save_path: Optional path to save the figure
    """
    plt.figure(figsize=(12, 10))
    sns.heatmap(
        correlation_matrix, 
        annot=True, 
        cmap='coolwarm',
        center=0,
        fmt='.2f',
        square=True
    )
    plt.title('Correlation Matrix Heatmap', fontsize=14)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def calculate_cross_correlation(series1, series2, max_lag=24):
    """
    Calculate cross-correlation between two time series at different lags.
    
    Args:
        series1: First time series (e.g., predictor)
        series2: Second time series (e.g., target)
        max_lag: Maximum lag to calculate
        
    Returns:
        Dictionary mapping lag to correlation coefficient
    """
    correlations = {}
    
    for lag in range(max_lag + 1):
        if lag == 0:
            corr = np.corrcoef(series1, series2)[0, 1]
        else:
            # Shift series1 forward (series2 lags behind)
            corr = np.corrcoef(series1[:-lag], series2[lag:])[0, 1]
        correlations[lag] = corr
    
    return correlations


def find_optimal_lag(correlations):
    """
    Find the lag with maximum correlation.
    
    Args:
        correlations: Dictionary of lag -> correlation coefficient
        
    Returns:
        Tuple of (optimal_lag, max_correlation)
    """
    optimal_lag = max(correlations, key=lambda k: abs(correlations[k]))
    max_corr = correlations[optimal_lag]
    return optimal_lag, max_corr


def main():
    """Main function to perform correlation analysis."""
    
    # Load data
    print("Loading data...")
    data_file = os.path.join(DATA_PROCESSED, "merged_data.xlsx")
    df = load_data(data_file)
    
    # Calculate correlation matrix
    print("Calculating correlation matrix...")
    correlation_matrix = calculate_correlation_matrix(df)
    
    # Plot heatmap
    print("Generating correlation heatmap...")
    figure_path = os.path.join(OUTPUT_DIR, "correlation_heatmap.png")
    plot_correlation_heatmap(correlation_matrix, figure_path)
    
    # Display top correlations with target
    if '桐子林' in df.columns:  # Target column (Tongzilin station runoff)
        target_corr = correlation_matrix['桐子林'].sort_values(ascending=False)
        print("\nTop correlations with target (Tongzilin runoff):")
        print(target_corr.head(10))
    
    return correlation_matrix


if __name__ == "__main__":
    correlation_matrix = main()