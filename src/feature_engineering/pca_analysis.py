"""
Principal Component Analysis (PCA) for Atmospheric Circulation Indices

This module performs PCA dimensionality reduction on 130 atmospheric 
circulation indices to extract key features for monthly runoff prediction.

Key operations:
- Variance-based initial feature selection
- StandardScaler normalization
- PCA transformation with cumulative variance analysis
"""

import os
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

# Get the directory of this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))

# Data paths
DATA_RAW = os.path.join(PROJECT_ROOT, "data", "raw", "atmospheric_circulation")
DATA_PROCESSED = os.path.join(PROJECT_ROOT, "data", "processed")

def load_and_preprocess_data(file_path, variance_threshold=10000):
    """
    Load atmospheric circulation data and perform initial preprocessing.
    
    Args:
        file_path: Path to the Excel file
        variance_threshold: Minimum variance threshold for feature selection
    
    Returns:
        Preprocessed DataFrame
    """
    df = pd.read_excel(file_path)
    df.columns = df.columns.astype(str)
    
    # Remove columns with NaN values
    df = df.drop(df.columns[[94, 95, 97, 98, 99, 100, 101, 102, 103]], axis=1)
    df = df.drop(df.columns[34:45], axis=1)
    
    # Variance-based feature selection
    variances = df.var()
    selected_columns = variances[variances >= variance_threshold].index
    df = df[selected_columns]
    
    print(f"Number of features after variance filtering: {df.shape[1]}")
    
    return df

def perform_pca(df, n_components=9):
    """
    Perform PCA on the preprocessed data.
    
    Args:
        df: Preprocessed DataFrame
        n_components: Number of principal components to retain
    
    Returns:
        pca: Fitted PCA object
        df_pca: Transformed data
        df_normalized: Normalized input data
    """
    # Standardize the data
    scaler = StandardScaler()
    df_normalized = scaler.fit_transform(df)
    
    # Apply PCA
    pca = PCA(n_components=n_components)
    df_pca = pca.fit_transform(df_normalized)
    
    return pca, df_pca, df_normalized

def analyze_pca_results(pca, n_components):
    """
    Analyze and display PCA results.
    
    Args:
        pca: Fitted PCA object
        n_components: Number of components
    
    Returns:
        DataFrame with analysis results
    """
    explained_variance_ratio = pca.explained_variance_ratio_
    cumulative_variance_ratio = np.cumsum(explained_variance_ratio)
    eigenvalues = pca.explained_variance_
    
    print("\nPCA Analysis Results:")
    print("=" * 60)
    print(f"{'PC':<6} {'Variance Ratio':<18} {'Cumulative':<15} {'Eigenvalue':<12}")
    print("-" * 60)
    
    for i in range(n_components):
        print(f"PC{i+1:<4} {explained_variance_ratio[i]:<18.4f} "
              f"{cumulative_variance_ratio[i]:<15.4f} {eigenvalues[i]:<12.4f}")
    
    print("=" * 60)
    
    # Create results DataFrame
    results = pd.DataFrame({
        'Explained Variance Ratio': explained_variance_ratio,
        'Cumulative Variance Ratio': cumulative_variance_ratio,
        'Eigenvalues': eigenvalues
    }, index=[f'PC{i+1}' for i in range(n_components)])
    
    return results

def plot_cumulative_variance(cumulative_variance_ratio, save_path=None):
    """Plot cumulative explained variance ratio."""
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    x = list(range(1, len(cumulative_variance_ratio) + 1))
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(x, cumulative_variance_ratio, marker='o', linewidth=2, markersize=8)
    
    # Add value labels
    for i, y in enumerate(cumulative_variance_ratio):
        ax.text(x[i], y + 0.02, f"{y:.2f}", ha='center', va='bottom', fontsize=10)
    
    ax.set_xticks(x)
    ax.set_xlim(0, len(cumulative_variance_ratio) + 1)
    ax.set_ylim(0.4, 1.05)
    ax.set_xlabel('Number of Principal Components', fontsize=12)
    ax.set_ylabel('Cumulative Variance Ratio', fontsize=12)
    ax.set_title('PCA Cumulative Explained Variance', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis='both', labelsize=11)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def plot_scree(eigenvalues, save_path=None):
    """Plot scree plot (eigenvalues)."""
    n_components = len(eigenvalues)
    
    plt.figure(figsize=(10, 6))
    plt.plot(range(1, n_components + 1), eigenvalues, marker='o', linewidth=2, markersize=8)
    plt.xlabel('Principal Component', fontsize=12)
    plt.ylabel('Eigenvalue', fontsize=12)
    plt.title('Scree Plot', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.xticks(range(1, n_components + 1))
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main function to perform PCA analysis."""
    
    # Configuration
    config = {
        'variance_threshold': 10000,
        'n_components': 9
    }
    
    # Load and preprocess data
    print("Loading atmospheric circulation data...")
    input_file = os.path.join(DATA_RAW, "circulation_indices.xls")
    df = load_and_preprocess_data(input_file, config['variance_threshold'])
    
    # Perform PCA
    print(f"\nPerforming PCA with {config['n_components']} components...")
    pca, df_pca, df_normalized = perform_pca(df, config['n_components'])
    
    # Analyze results
    results = analyze_pca_results(pca, config['n_components'])
    
    # Save results
    os.makedirs(DATA_PROCESSED, exist_ok=True)
    
    # Save variance analysis
    output_file = os.path.join(DATA_PROCESSED, "pca_variance_analysis.xlsx")
    results.to_excel(output_file)
    print(f"\nVariance analysis saved to: {output_file}")
    
    # Save transformed data
    df_pca_df = pd.DataFrame(
        df_pca, 
        columns=[f'PC{i+1}' for i in range(config['n_components'])]
    )
    pca_output_file = os.path.join(DATA_PROCESSED, "pca_results.xlsx")
    df_pca_df.to_excel(pca_output_file, index=False)
    print(f"PCA transformed data saved to: {pca_output_file}")
    
    # Plot results
    print("\nGenerating plots...")
    plot_cumulative_variance(np.cumsum(pca.explained_variance_ratio_))
    plot_scree(pca.explained_variance_)
    
    return pca, df_pca, results

if __name__ == "__main__":
    pca, df_pca, results = main()
