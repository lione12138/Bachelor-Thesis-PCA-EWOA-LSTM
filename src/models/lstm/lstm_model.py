"""
LSTM Model for Monthly Runoff Prediction

This module implements a Long Short-Term Memory (LSTM) neural network
for predicting monthly runoff in the Yalong River Basin.

The model uses:
- 3-layer stacked LSTM architecture
- MinMax normalization for input features
- Adam optimizer with MSE loss function
"""

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import LSTM, Dense
from keras.models import load_model
import matplotlib.pyplot as plt

# Get the directory of this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))

# Data paths (relative to project root)
DATA_PROCESSED = os.path.join(PROJECT_ROOT, "data", "processed")
DATA_RAW_RUNOFF = os.path.join(PROJECT_ROOT, "data", "raw", "runoff")
OUTPUT_DIR = os.path.join(PROJECT_ROOT, "output")

def choose_date_period(sign, start_date, end_date, *data):
    """Filter data by date period and merge datasets."""
    result = None
    for dataset in data:
        filtered_data = dataset[(dataset[sign] >= start_date) & (dataset[sign] <= end_date)]
        if result is None:
            result = filtered_data
        else:
            result = pd.merge(result, filtered_data, how='inner', on=sign)
    return result

def scale(features, target):
    """Normalize features and target using MinMaxScaler."""
    scaler = MinMaxScaler()
    scaled_features = scaler.fit_transform(features)
    reshaped_target = target.reshape(-1, 1)
    scaled_target = scaler.fit_transform(reshaped_target)
    return scaler, scaled_features, scaled_target

def split_train_test(features, target, ratio):
    """Split data into training and testing sets."""
    train_size = int(len(features) * ratio)
    X_train, X_test = features[:train_size], features[train_size:]
    Y_train, Y_test = target[:train_size], target[train_size:]
    return X_train, X_test, Y_train, Y_test

def create_input(X_sample, Y_sample, time_step, features_dim):
    """Create input sequences for LSTM model."""
    X = []
    Y = []
    for i in range(len(X_sample) - time_step):
        X.append(X_sample[i:i+time_step])
        Y.append(Y_sample[i+time_step])
    # Reshape for LSTM: (batch_size, sequence_length, input_dim)
    X = np.array(X).reshape(len(X), time_step, features_dim)
    Y = np.array(Y).reshape(len(Y), 1)
    return X, Y

def create_lstm_model(neurons, denses, time_step, features_dim):
    """Create and compile LSTM model."""
    model = Sequential()
    model.add(LSTM(neurons, input_shape=(time_step, features_dim), return_sequences=True))
    model.add(LSTM(neurons, return_sequences=True))
    model.add(LSTM(neurons))
    model.add(Dense(denses))
    model.compile(loss='mean_squared_error', optimizer='adam', metrics=["mean_squared_error"])
    return model

def calculate_metrics(true_values, predicted_values):
    """
    Calculate evaluation metrics:
    - NSE (Nash-Sutcliffe Efficiency)
    - R² (Coefficient of Determination)
    - Standard Deviation Ratio
    - Mean Deviation Ratio
    """
    true_values = np.array(true_values, dtype="float").flatten()
    predicted_values = np.array(predicted_values, dtype="float").flatten()
    
    # NSE (Nash-Sutcliffe Efficiency)
    mean_observed = np.mean(true_values)
    numerator = np.sum((predicted_values - true_values) ** 2)
    denominator = np.sum((true_values - mean_observed) ** 2)
    nse = 1 - numerator / denominator
    
    # R² (Coefficient of Determination)
    correlation = np.corrcoef(true_values, predicted_values)[0, 1]
    r_squared = correlation ** 2
    
    # Standard Deviation Ratio
    std_ratio = np.std(predicted_values) / np.std(true_values)
    
    # Mean Deviation Ratio
    mean_ratio = (np.mean(predicted_values) - np.mean(true_values)) / np.mean(true_values)
    
    return nse, r_squared, std_ratio, mean_ratio

def plot_results(true_values, predicted_values, metrics, save_path=None):
    """Plot observed vs predicted values."""
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    plt.figure(figsize=(12, 6))
    plt.plot(true_values, label='Observed', linewidth=1.5)
    plt.plot(predicted_values, label='Predicted', linewidth=1.5, alpha=0.8)
    plt.legend(fontsize=12)
    
    # Add metrics text
    nse, r2, std_ratio, mean_ratio = metrics
    text = f"NSE = {nse:.3f}, R² = {r2:.3f}\nStd Ratio = {std_ratio:.3f}, Mean Ratio = {mean_ratio:.3f}"
    plt.text(0.02, 0.98, text, transform=plt.gca().transAxes, fontsize=10,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.xlabel('Month', fontsize=14)
    plt.ylabel('Runoff (m³/s)', fontsize=14)
    plt.title('LSTM Monthly Runoff Prediction', fontsize=16)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """Main function to run LSTM model training and prediction."""
    
    # Configuration
    config = {
        'sign': '年月',
        'start_date': 196101,
        'end_date': 200212,
        'drop_columns': ["PC5", "PC6", "PC7", "PC8", "PC9", "PC10", "PC11", 
                        "PC12", "PC13", "PC14", "PC15", "年月"],
        'target_column': '桐子林',
        'train_ratio': 0.8,
        'time_step': 11,
        'neurons': 800,
        'dense_units': 1,
        'epochs': 50,
        'batch_size': 100
    }
    
    # Load data
    print("Loading data...")
    pca_data = pd.read_excel(os.path.join(DATA_PROCESSED, "pca_results.xlsx"))
    precipitation_data = pd.read_excel(os.path.join(DATA_PROCESSED, "areal_precipitation.xlsx"))
    runoff_data = pd.read_excel(os.path.join(DATA_RAW_RUNOFF, "monthly_runoff.xlsx"))
    
    # Filter and merge data
    data = choose_date_period(config['sign'], config['start_date'], config['end_date'],
                              pca_data, precipitation_data, runoff_data)
    print(f"Data shape after filtering: {data.shape}")
    
    # Prepare features and target
    target = data[config['target_column']].values
    features = data.drop(config['drop_columns'], axis=1).values
    features_dim = features.shape[1]
    print(f"Number of features: {features_dim}")
    
    # Normalize data
    scaler, scaled_features, scaled_target = scale(features, target)
    
    # Split train/test
    X_train, X_test, Y_train, Y_test = split_train_test(
        scaled_features, scaled_target, config['train_ratio']
    )
    
    # Create LSTM input sequences
    X_train, Y_train = create_input(X_train, Y_train, config['time_step'], features_dim)
    X_test, Y_test = create_input(X_test, Y_test, config['time_step'], features_dim)
    print(f"Training samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")
    
    # Build and train model
    print("Building LSTM model...")
    model = create_lstm_model(
        config['neurons'], config['dense_units'], 
        config['time_step'], features_dim
    )
    model.summary()
    
    print("Training model...")
    history = model.fit(
        X_train, Y_train,
        epochs=config['epochs'],
        batch_size=config['batch_size'],
        validation_split=0.1,
        shuffle=False,
        verbose=1
    )
    
    # Predict
    print("Making predictions...")
    Y_pred = model.predict(X_test)
    
    # Inverse transform
    predicted_values = scaler.inverse_transform(Y_pred)
    true_values = scaler.inverse_transform(Y_test)
    
    # Calculate metrics
    metrics = calculate_metrics(true_values, predicted_values)
    nse, r2, std_ratio, mean_ratio = metrics
    
    print("\n" + "="*50)
    print("Model Evaluation Results:")
    print(f"  NSE (Nash-Sutcliffe Efficiency): {nse:.4f}")
    print(f"  R² (Coefficient of Determination): {r2:.4f}")
    print(f"  Standard Deviation Ratio: {std_ratio:.4f}")
    print(f"  Mean Deviation Ratio: {mean_ratio:.4f}")
    print("="*50)
    
    # Plot results
    plot_results(true_values, predicted_values, metrics)
    
    return model, history, metrics

if __name__ == "__main__":
    model, history, metrics = main()
