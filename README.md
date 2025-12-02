# Monthly Runoff Prediction in Yalong River Basin Based on EWOA-LSTM

## Medium and Long-term Monthly Runoff Prediction Using Enhanced Whale Optimization Algorithm and LSTM Neural Network

This repository contains the code and data for my undergraduate thesis, which focuses on using an **Enhanced Whale Optimization Algorithm (EWOA)** to automatically tune LSTM hyperparameters for medium and long-term monthly runoff prediction in the Yalong River Basin, China.

---

## 📂 Project Structure

```
Bac_thesis/
├── README.md                           # Project description
├── requirements.txt                    # Python dependencies
├── docs/                               # Documentation
│   ├── thesis_english.md               # Full thesis in English (Markdown)
│   └── figures/                        # Figures and diagrams
│       ├── Basin_Overview_CN.jpg       # Basin overview map CN
│       ├── Basin_Overview_EN.jpg       # Basin overview map EN
│       ├── Methodology_Flowchart_CN.png # Methodology flowchart CN
│       ├── Methodology_Flowchart_EN.png # Methodology flowchart EN
├── src/                                # Source code
│   ├── data_processing/                # Data processing modules
│   │   ├── calculate_monthly_precipitation.py  # Aggregate daily to monthly precipitation
│   │   ├── calculate_areal_precipitation.py    # Thiessen polygon areal mean
│   │   └── data_reorganization.py              # Data format conversion
│   ├── feature_engineering/            # Feature engineering modules
│   │   ├── pca_analysis.py             # Principal Component Analysis (PCA)
│   │   ├── correlation_analysis.py     # Correlation analysis
│   │   └── acf_pacf_analysis.py        # ACF/PACF and cross-correlation
│   └── models/                         # Prediction models
│       ├── lstm/                       # Standard LSTM model
│       │   ├── lstm_model.py
│       │   └── lstm_notebook.ipynb
│       ├── ewoa_lstm/                  # 🐋 EWOA-LSTM model (Core)
│       │   ├── ewoa_lstm.py            # Enhanced WOA + LSTM implementation
│       │   └── ewoa_lstm_notebook.ipynb
│       ├── random_forest/              # Random Forest model (Baseline)
│       │   ├── rf_model.py
│       │   └── rf_notebook.ipynb
│       └── shap_analysis.ipynb         # SHAP interpretability analysis
├── data/                               # Data files
│   ├── raw/                            # Raw data
│   │   ├── atmospheric_circulation/    # Atmospheric circulation indices
│   │   ├── runoff/                     # Runoff data
│   │   └── precipitation/              # Precipitation data
│   └── processed/                      # Processed data
└── .gitignore
```

---

## 📖 Research Overview

### Background
The Yalong River Basin is a major tributary of the upper Yangtze River. Accurate monthly runoff prediction is crucial for water resources management, flood control, and hydropower operation scheduling.

### Methodology

1. **Data Preprocessing**: Collect atmospheric circulation indices, precipitation, and historical runoff data

2. **Feature Engineering**:
   - Variance-based filtering: Remove low-variance features
   - Cross-correlation analysis: Determine optimal lag time (**11 months**)
   - Principal Component Analysis (PCA): Reduce dimensionality of 130 circulation indices

3. **Model Development**:
   - **EWOA-LSTM**: Enhanced Whale Optimization Algorithm for LSTM hyperparameter tuning
   - **Standard LSTM**: Baseline deep learning model
   - **Random Forest**: Machine learning baseline for comparison

4. **Model Evaluation**: Nash-Sutcliffe Efficiency (NSE), R², RMSE, and other metrics

---

## 🐋 Enhanced Whale Optimization Algorithm (EWOA)

This project uses an **Enhanced Whale Optimization Algorithm (EWOA)** for automatic LSTM hyperparameter tuning.

### Improvements over Standard WOA:

| Improvement | Method | Effect |
|-------------|--------|--------|
| **Chaotic Initialization** | Tent mapping | Increases population diversity, avoids premature convergence |
| **Nonlinear Inertia Weight** | ω = ωs + (ωe-ωs)·log₁₀(1+10t/T) | Balances global exploration and local exploitation |

### Tent Chaotic Mapping
```
x(n+1) = 2·x(n)       if x(n) < 0.5
x(n+1) = 2·(1-x(n))   if x(n) >= 0.5
```

### Nonlinear Inertia Weight Strategy
- **Early stage**: Large ω → Enhances global search capability
- **Late stage**: Small ω → Enhances local search precision

### Optimized Hyperparameters
- `neurons`: Number of LSTM hidden units
- `epochs`: Number of training iterations
- `batch_size`: Training batch size

---

## 🛠️ Requirements

```
Python >= 3.8
numpy
pandas
scikit-learn
keras / tensorflow
matplotlib
seaborn
statsmodels
shap
```

Install dependencies:
```bash
pip install -r requirements.txt
```

---

## 📊 Data Description

### Raw Data
- `atmospheric_circulation/`: 130 atmospheric circulation indices (1954-2012)
- `runoff/`: Monthly runoff data from hydrological stations
- `precipitation/`: Daily precipitation from rainfall stations

### Processed Data
- `pca_results.xlsx`: PCA-transformed principal components
- `areal_precipitation.xlsx`: Thiessen polygon-weighted areal precipitation
- `correlation_coefficients.xlsx`: Correlation coefficients between predictors and runoff

---

## 🚀 Quick Start

1. Clone the repository
```bash
git clone https://github.com/yourusername/Bac_thesis.git
cd Bac_thesis
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Run models
```bash
# EWOA-LSTM (Enhanced WOA + LSTM) - Core model
python src/models/ewoa_lstm/ewoa_lstm.py

# Standard LSTM model
python src/models/lstm/lstm_model.py

# Random Forest model (Baseline)
python src/models/random_forest/rf_model.py
```

---

## 📈 Key Results

| Model | NSE | R | RMSE (m³/s) |
|-------|-----|---|-------------|
| Random Forest | 0.75 | 0.88 | 412 |
| Standard LSTM | 0.82 | 0.91 | 285 |
| **EWOA-LSTM** | **0.89** | **0.95** | **223** |

- **Optimal lag time**: 11 months
- EWOA-LSTM outperforms both standard LSTM and Random Forest
- SHAP analysis reveals feature importance for model interpretability

---

## 📄 Documentation

For the full thesis in English, see: [`docs/thesis_english.md`](docs/thesis_english.md)

---

## 📝 Citation

If you use this code or data, please cite this undergraduate thesis.

---

## 📧 Contact

For questions, please open an issue on GitHub.

---

## License

This project is for academic purposes.
