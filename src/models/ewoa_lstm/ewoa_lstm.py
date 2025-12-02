"""
EWOA-LSTM: Enhanced Whale Optimization Algorithm for LSTM Hyperparameter Tuning

This module implements an Enhanced Whale Optimization Algorithm (EWOA) for 
automatic hyperparameter tuning of LSTM networks in monthly runoff prediction.

Improvements over standard WOA:
1. Tent chaotic mapping initialization - Improves population diversity and 
   avoids premature convergence to local optima
2. Nonlinear inertia weight (omega) - Balances global exploration and local 
   exploitation capabilities throughout the optimization process

Reference:
    Mirjalili, S., & Lewis, A. (2016). The whale optimization algorithm.
    Advances in Engineering Software, 95, 51-67.
"""

import os
import random
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from keras.models import Sequential
from keras.layers import LSTM, Dense
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Get the directory of this script
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(SCRIPT_DIR)))

# Data paths
DATA_PROCESSED = os.path.join(PROJECT_ROOT, "data", "processed")
DATA_RAW_RUNOFF = os.path.join(PROJECT_ROOT, "data", "raw", "runoff")


# ==================== Data Processing Functions ====================

def choose_date_period(sign, start_date, end_date, *data):
    """Filter data by date period and merge multiple datasets."""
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
    X, Y = [], []
    for i in range(len(X_sample) - time_step):
        X.append(X_sample[i:i+time_step])
        Y.append(Y_sample[i+time_step])
    X = np.array(X).reshape(len(X), time_step, features_dim)
    Y = np.array(Y).reshape(len(Y), 1)
    return X, Y


# ==================== LSTM Model ====================

def create_lstm(neurons, units, time_step, features_dim):
    """Create and compile a 3-layer LSTM model."""
    model = Sequential()
    model.add(LSTM(neurons, input_shape=(time_step, features_dim), return_sequences=True))
    model.add(LSTM(neurons, return_sequences=True))
    model.add(LSTM(neurons))
    model.add(Dense(units))
    model.compile(loss='mean_squared_error', optimizer='adam', metrics=["mean_squared_error"])
    return model


# ==================== EWOA Core Algorithm ====================

def chaos_sequence(n):
    """Generate initial chaos sequence for population initialization."""
    return [random.uniform(0, 1) for _ in range(n)]


def tent_map(chaos_seq, scales):
    """
    Generate initial population positions using Tent chaotic mapping.
    
    Tent chaotic mapping formula:
    x(n+1) = 2*x(n)      if x(n) < 0.5
    x(n+1) = 2*(1-x(n))  if x(n) >= 0.5
    
    Args:
        chaos_seq: Initial chaos sequence
        scales: Upper bounds for each parameter [neurons_scale, epochs_scale, batch_scale]
    
    Returns:
        DataFrame: Initialized parameter combinations
    """
    population = []
    for scale in scales:
        param_list = []
        for j in chaos_seq:
            # Tent映射
            if j < 0.5:
                j = 2 * j
            else:
                j = 2 * (1 - j)
            param_list.append(int(j * scale))
        population.append(pd.DataFrame(param_list))
    
    population = pd.concat(population, axis=1)
    population.columns = ["neurons", "epochs", "batch_size"]
    return population


def update_omega(t, T_max, omega_start=0.9, omega_end=0.4):
    """
    Update nonlinear inertia weight.
    
    Formula: omega = omega_s + (omega_e - omega_s) * log10(1 + 10*t/T_max)
    
    Characteristics:
    - Large omega at early stage enhances global exploration
    - Small omega at later stage enhances local exploitation
    
    Args:
        t: Current iteration number
        T_max: Maximum number of iterations
        omega_start: Initial inertia weight
        omega_end: Final inertia weight
    
    Returns:
        omega: Current inertia weight
    """
    omega = omega_start + (omega_end - omega_start) * np.log10(1 + 10 * t / T_max)
    return omega


def update_coefficients(t, T_max):
    """
    Update WOA coefficients a, A, C, l.
    
    Args:
        t: Current iteration number
        T_max: Maximum number of iterations
    
    Returns:
        a, A, C, l: WOA algorithm coefficients
    """
    r1 = random.random()
    r2 = random.random()
    
    a = 2 - 2 * t / T_max  # a linearly decreases from 2 to 0
    A = 2 * a * r1 - a     # Shrinking encircling coefficient
    C = 2 * r2             # Spiral coefficient
    l = random.uniform(-1, 1)  # Spiral parameter
    
    return a, A, C, l


def objective_function(y_true, y_pred):
    """Objective function: Mean Squared Error (MSE)."""
    mse = np.mean((y_true - y_pred) ** 2)
    return mse


def cal_coefficient(true_values, predicted_values):
    """Calculate evaluation metrics: NSE, correlation coefficient, std ratio, mean ratio."""
    true_values = np.array(true_values, dtype="float").flatten()
    predicted_values = np.array(predicted_values, dtype="float").flatten()
    
    # Nash-Sutcliffe Efficiency (NSE)
    mean_observed = np.mean(true_values)
    numerator = np.sum((predicted_values - true_values) ** 2)
    denominator = np.sum((true_values - mean_observed) ** 2)
    nse = 1 - numerator / denominator
    
    # Correlation Coefficient
    r = np.corrcoef(true_values, predicted_values)[0, 1]
    
    # Standard Deviation Ratio
    std_ratio = np.std(predicted_values) / np.std(true_values)
    
    # Mean Deviation Ratio
    mean_ratio = (np.mean(predicted_values) - np.mean(true_values)) / np.mean(true_values)
    
    return nse, r, std_ratio, mean_ratio


# ==================== EWOA-LSTM Main Functions ====================

def find_best_init_params(population, X_train, Y_train, X_test, Y_test, 
                          scaler, time_step, features_dim, units=1):
    """
    Find the best parameter combination in the initial population.
    
    Args:
        population: Initial parameter combinations generated by Tent mapping
        X_train, Y_train: Training data
        X_test, Y_test: Testing data
        scaler: Data normalizer (MinMaxScaler)
        time_step: LSTM time step (sequence length)
        features_dim: Number of input features
        units: Number of output units
    
    Returns:
        population: Parameter combinations with MSE column
        best_mse: Best MSE value
        X_best: Best parameters
    """
    population["MSE"] = 0
    best_mse = float('inf')
    best_true = None
    best_pred = None
    
    print("Evaluating initial population...")
    for i in range(len(population)):
        neurons = int(population.iloc[i]["neurons"])
        epochs = int(population.iloc[i]["epochs"])
        batch_size = int(population.iloc[i]["batch_size"])
        
        # Parameter validity check
        neurons = max(10, neurons)
        epochs = max(5, epochs)
        batch_size = max(16, batch_size)
        
        try:
            model = create_lstm(neurons, units, time_step, features_dim)
            model.fit(X_train, Y_train, epochs=epochs, batch_size=batch_size, 
                     verbose=0, shuffle=False)
            
            Y_pred = model.predict(X_test, verbose=0)
            predicted_values = scaler.inverse_transform(Y_pred)
            true_values = scaler.inverse_transform(Y_test)
            
            mse = objective_function(true_values, predicted_values)
            population.at[i, "MSE"] = mse
            
            if mse < best_mse:
                best_mse = mse
                best_true = true_values
                best_pred = predicted_values
                
            print(f"  Agent {i+1}/{len(population)}: neurons={neurons}, "
                  f"epochs={epochs}, batch={batch_size}, MSE={mse:.2f}")
                  
        except Exception as e:
            population.at[i, "MSE"] = float('inf')
            print(f"  Agent {i+1}: Error - {e}")
    
    # Sort by MSE and get best parameters
    population = population.sort_values(by="MSE")
    X_best = population.iloc[0][["neurons", "epochs", "batch_size"]].tolist()
    
    nse, r, std_ratio, mean_ratio = cal_coefficient(best_true, best_pred)
    print(f"\nBest initial params: neurons={int(X_best[0])}, epochs={int(X_best[1])}, "
          f"batch_size={int(X_best[2])}")
    print(f"NSE={nse:.4f}, R={r:.4f}")
    
    return population, best_mse, X_best


def ewoa_optimize(X_train, Y_train, X_test, Y_test, scaler, time_step, features_dim,
                  population_size=10, max_iter=10, 
                  neurons_scale=500, epochs_scale=100, batch_scale=256,
                  omega_start=0.9, omega_end=0.4, units=1):
    """
    EWOA-LSTM Hyperparameter Optimization Main Function.
    
    Improvements over standard WOA:
    1. Tent chaotic mapping for population initialization
    2. Nonlinear inertia weight to balance global/local search
    
    Args:
        X_train, Y_train: Training data
        X_test, Y_test: Testing data
        scaler: Data normalizer
        time_step: LSTM time step (sequence length)
        features_dim: Number of input features
        population_size: Number of search agents (whales)
        max_iter: Maximum number of iterations
        neurons_scale, epochs_scale, batch_scale: Upper bounds for parameter search
        omega_start, omega_end: Initial and final inertia weights
        units: Number of output units
    
    Returns:
        best_params: Dictionary of optimal parameters
        best_mse: Optimal MSE value
        convergence: Convergence curve data
    """
    print("="*60)
    print("EWOA-LSTM Hyperparameter Optimization")
    print("="*60)
    print(f"Population size: {population_size}")
    print(f"Max iterations: {max_iter}")
    print(f"Search space: neurons[0,{neurons_scale}], epochs[0,{epochs_scale}], "
          f"batch[0,{batch_scale}]")
    print("="*60)
    
    # Step 1: Initialize population using Tent chaotic mapping
    print("\n[Step 1] Tent chaotic initialization...")
    init_chaos = chaos_sequence(population_size)
    scales = [neurons_scale, epochs_scale, batch_scale]
    population = tent_map(init_chaos, scales)
    
    # Step 2: Evaluate initial population to find initial optimum
    print("\n[Step 2] Evaluating initial population...")
    population, best_mse, X_best = find_best_init_params(
        population, X_train, Y_train, X_test, Y_test,
        scaler, time_step, features_dim, units
    )
    
    convergence = [best_mse]
    
    # Step 3: EWOA iterative optimization
    print(f"\n[Step 3] EWOA optimization ({max_iter} iterations)...")
    
    for t in range(max_iter):
        omega = update_omega(t, max_iter, omega_start, omega_end)
        
        for i in range(len(population) - 1):  # Preserve the best individual
            X = population.iloc[i][["neurons", "epochs", "batch_size"]].values.astype(float)
            a, A, C, l = update_coefficients(t, max_iter)
            p = random.random()
            
            for j in range(3):  # 3 parameter dimensions
                rand_idx = random.randint(0, len(population) - 1)
                X_rand = population.iloc[rand_idx][["neurons", "epochs", "batch_size"]].values.astype(float)
                
                if p < 0.5:
                    if abs(A) < 1:
                        # Shrinking encircling (exploit current best)
                        D = abs(C * X_best[j] - X[j])
                        X[j] = omega * X_best[j] - A * D
                    else:
                        # Random search (exploration)
                        D_rand = abs(C * X_rand[j] - X[j])
                        X[j] = omega * X_rand[j] - A * D_rand
                else:
                    # Spiral update mechanism
                    D_leader = abs(X_best[j] - X[j])
                    b = 1
                    X[j] = D_leader * np.exp(b * l) * np.cos(2 * np.pi * l) + X_best[j]
            
            # Boundary handling
            X[0] = np.clip(X[0], 10, neurons_scale)
            X[1] = np.clip(X[1], 5, epochs_scale)
            X[2] = np.clip(X[2], 16, batch_scale)
            
            # Update population
            population.iloc[i, :3] = X
        
        # Evaluate new population
        for i in range(len(population)):
            neurons = int(population.iloc[i]["neurons"])
            epochs = int(population.iloc[i]["epochs"])
            batch_size = int(population.iloc[i]["batch_size"])
            
            try:
                model = create_lstm(neurons, units, time_step, features_dim)
                model.fit(X_train, Y_train, epochs=epochs, batch_size=batch_size,
                         verbose=0, shuffle=False)
                Y_pred = model.predict(X_test, verbose=0)
                
                predicted = scaler.inverse_transform(Y_pred)
                true = scaler.inverse_transform(Y_test)
                mse = objective_function(true, predicted)
                population.at[i, "MSE"] = mse
                
                if mse < best_mse:
                    best_mse = mse
                    X_best = [neurons, epochs, batch_size]
            except:
                population.at[i, "MSE"] = float('inf')
        
        convergence.append(best_mse)
        print(f"  Iteration {t+1}/{max_iter}: Best MSE = {best_mse:.2f}, ω = {omega:.3f}")
    
    best_params = {
        'neurons': int(X_best[0]),
        'epochs': int(X_best[1]),
        'batch_size': int(X_best[2])
    }
    
    print("\n" + "="*60)
    print("Optimization Complete!")
    print(f"Best parameters: {best_params}")
    print(f"Best MSE: {best_mse:.4f}")
    print("="*60)
    
    return best_params, best_mse, convergence


def plot_convergence(convergence, save_path=None):
    """Plot EWOA optimization convergence curve."""
    plt.figure(figsize=(10, 6))
    plt.plot(convergence, 'b-o', linewidth=2, markersize=6)
    plt.xlabel('Iteration', fontsize=12)
    plt.ylabel('Best MSE', fontsize=12)
    plt.title('EWOA-LSTM Convergence Curve', fontsize=14)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


def plot_prediction(true_values, predicted_values, metrics, save_path=None):
    """Plot prediction results comparing observed and predicted values."""
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    nse, r, std_ratio, mean_ratio = metrics
    
    plt.figure(figsize=(12, 6))
    plt.plot(true_values, label='Observed', linewidth=1.5)
    plt.plot(predicted_values, label='Predicted', linewidth=1.5, alpha=0.8)
    plt.legend(fontsize=12)
    
    text = f"NSE = {nse:.3f}, R² = {r**2:.3f}"
    plt.text(0.02, 0.98, text, transform=plt.gca().transAxes, fontsize=11,
             verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    plt.xlabel('Month', fontsize=14)
    plt.ylabel('Discharge (m³/s)', fontsize=14)
    plt.title('EWOA-LSTM Monthly Runoff Prediction Results', fontsize=16)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


# ==================== Main Entry Point ====================

def main():
    """EWOA-LSTM main execution function."""
    
    # Configuration parameters
    config = {
        'sign': '年月',  # Date column name
        'start_date': 196101,
        'end_date': 200212,
        'drop_columns': ["PC5", "PC6", "PC7", "PC8", "PC9", "PC10", "PC11", 
                        "PC12", "PC13", "PC14", "PC15", "年月"],
        'target_column': '桐子林',
        'train_ratio': 0.8,
        'time_step': 11,
        'units': 1,
        # EWOA parameters
        'population_size': 10,  # Number of search agents
        'max_iter': 10,
        'neurons_scale': 500,
        'epochs_scale': 100,
        'batch_scale': 300,
        'omega_start': 0.9,
        'omega_end': 0.4
    }
    
    # Load data
    print("Loading data...")
    pca_data = pd.read_excel(os.path.join(DATA_PROCESSED, "pca_results.xlsx"))
    precipitation_data = pd.read_excel(os.path.join(DATA_PROCESSED, "areal_precipitation.xlsx"))
    runoff_data = pd.read_excel(os.path.join(DATA_RAW_RUNOFF, "monthly_runoff.xlsx"))
    
    # Filter and merge data by date period
    data = choose_date_period(config['sign'], config['start_date'], config['end_date'],
                              pca_data, precipitation_data, runoff_data)
    print(f"Data shape: {data.shape}")
    
    # Prepare features and target
    target = data[config['target_column']].values
    features = data.drop(config['drop_columns'], axis=1).values
    features_dim = features.shape[1]
    print(f"Features: {features_dim}")
    
    # Data preprocessing (normalization and train-test split)
    scaler, scaled_features, scaled_target = scale(features, target)
    X_train, X_test, Y_train, Y_test = split_train_test(
        scaled_features, scaled_target, config['train_ratio']
    )
    X_train, Y_train = create_input(X_train, Y_train, config['time_step'], features_dim)
    X_test, Y_test = create_input(X_test, Y_test, config['time_step'], features_dim)
    
    print(f"Train samples: {X_train.shape[0]}, Test samples: {X_test.shape[0]}")
    
    # EWOA优化
    best_params, best_mse, convergence = ewoa_optimize(
        X_train, Y_train, X_test, Y_test, scaler,
        config['time_step'], features_dim,
        population_size=config['population_size'],
        max_iter=config['max_iter'],
        neurons_scale=config['neurons_scale'],
        epochs_scale=config['epochs_scale'],
        batch_scale=config['batch_scale'],
        omega_start=config['omega_start'],
        omega_end=config['omega_end'],
        units=config['units']
    )
    
    # Train final model with optimized parameters
    print("\nTraining final model with optimized parameters...")
    final_model = create_lstm(
        best_params['neurons'], config['units'],
        config['time_step'], features_dim
    )
    final_model.fit(X_train, Y_train, 
                    epochs=best_params['epochs'],
                    batch_size=best_params['batch_size'],
                    verbose=1, shuffle=False)
    
    # Prediction and evaluation
    Y_pred = final_model.predict(X_test)
    predicted_values = scaler.inverse_transform(Y_pred)
    true_values = scaler.inverse_transform(Y_test)
    
    metrics = cal_coefficient(true_values, predicted_values)
    nse, r, std_ratio, mean_ratio = metrics
    
    print("\n" + "="*60)
    print("Final Model Results:")
    print(f"  NSE: {nse:.4f}")
    print(f"  R: {r:.4f}")
    print(f"  R²: {r**2:.4f}")
    print(f"  Std Ratio: {std_ratio:.4f}")
    print(f"  Mean Ratio: {mean_ratio:.4f}")
    print("="*60)
    
    # Generate plots
    plot_convergence(convergence)
    plot_prediction(true_values, predicted_values, metrics)
    
    return best_params, final_model, metrics


if __name__ == "__main__":
    best_params, model, metrics = main()
