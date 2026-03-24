# MNQ Trading App - Setup & Usage Guide

## Installation

```bash
# Navigate to the app directory
cd /sessions/busy-nice-planck/mnt/ml-eng

# Install dependencies
pip install -r requirements.txt

# Run the Streamlit app
streamlit run app.py
```

The app will open at `http://localhost:8501`

---

## Quick Start

### 1. Prepare Your Data
Export OHLC data from TradingView in CSV format with columns:
- `time` (ISO datetime: `2026-03-24 09:30` or UNIX timestamp)
- `open` (opening price)
- `high` (high price)
- `low` (low price)
- `close` (closing price)

### 2. Upload CSV
Click "Upload TradingView CSV" in the sidebar and select your file.

### 3. Explore Data (Tab 1: Data Preview)
- View raw OHLC data
- See price history chart
- Check data summary statistics

### 4. Review Features (Tab 2: Feature Engineering)
- Understand 5 technical features
- View feature correlation matrix
- Examine engineered values

### 5. Train Model (Tab 3: Model Training)
- Click "Train Model" button
- Review model metrics:
  - **R² Score**: Coefficient of determination (0-1, higher is better)
  - **MAE**: Mean Absolute Error of predicted returns
  - **Direction Accuracy**: % of predictions with correct sign
- See feature importance (model coefficients)

### 6. Analyze Results (Tab 4: Results & Predictions)
- **Market Bias**: BULLISH/BEARISH/NEUTRAL indicator
- **Candlestick Chart**: Price with predicted price line overlay
- **Sentiment Chart**: Actual vs. predicted return differences
- **Predictions Table**: All predictions with metrics
- **Download CSV**: Export results for further analysis

---

## Technical Details

### Features Engineered (5 total)
1. **return** - Daily % change in close price
2. **candle_range** - High minus low (volatility)
3. **candle_body** - Abs(close - open) (strength)
4. **rolling_volatility** - 10-period rolling std of returns
5. **ema_20** - 20-period exponential moving average

### ML Model
- **Algorithm**: Linear Regression (scikit-learn)
- **Target**: 3-candle forward return
- **Train/Test**: 80/20 chronological split (no shuffle)
- **Normalization**: StandardScaler

### Market Bias Classification
- **BULLISH**: Average of last 5 predicted returns > 0.1%
- **BEARISH**: Average of last 5 predicted returns < -0.1%
- **NEUTRAL**: Between -0.1% and +0.1%

### Sentiment Calculation
```
sentiment = actual_return - predicted_return

Positive (green): Model was too bearish
Negative (red):   Model was too bullish
```

---

## File Structure

```
/sessions/busy-nice-planck/mnt/ml-eng/
├── app.py              # Main Streamlit application (488 lines)
├── utils.py            # Helper functions for data & ML (235 lines)
├── requirements.txt    # Python dependencies
└── SETUP.md           # This file
```

---

## Key Functions

### utils.py

```python
load_and_validate(df)          # Validate CSV, parse timestamps
engineer_features(df)          # Create 5 technical features
prepare_model_data(df)         # 80/20 split, feature scaling
train_and_predict(X_train, y_train, X_test)  # Train & predict
calculate_metrics(y_test, y_pred)  # R², MAE, direction accuracy
build_prediction_df(df_test, y_pred, y_test)  # Assembly results
get_latest_bias(y_pred)        # Bias classification
```

### app.py

- **Tab 1 (Data Preview)**: Raw data, price history, summary stats
- **Tab 2 (Feature Engineering)**: Feature definitions, correlation matrix
- **Tab 3 (Model Training)**: Training button, metrics, coefficients
- **Tab 4 (Results)**: Bias indicator, charts, predictions table, CSV export

---

## Example Workflow

1. Export MNQ 5-min candles from TradingView (last 500 candles)
2. Upload CSV to the app
3. Review data in Tab 1 (should show price trends)
4. Check feature correlations in Tab 2
5. Click "Train Model" in Tab 3
6. Review metrics:
   - Target R² > 0.05 (difficult to predict short-term returns)
   - Direction Accuracy > 50% is positive
7. Analyze predictions in Tab 4
8. Download CSV for backtesting

---

## Disclaimer

**This tool is for educational and research purposes only.**
- Past performance does not guarantee future results
- Use at your own risk
- Always conduct your own due diligence
- Never trade based on single ML model predictions

---

## Dependencies

All dependencies are in `requirements.txt`:
- **streamlit** - Web app framework
- **pandas** - Data manipulation
- **numpy** - Numerical computing
- **scikit-learn** - Machine learning
- **plotly** - Interactive visualizations

---

## Troubleshooting

### "Missing required columns" error
Ensure your CSV has: `time`, `open`, `high`, `low`, `close`

### "Could not parse 'time' column" error
Check that time is either:
- ISO format: `2026-03-24 09:30:00`
- UNIX timestamp: `1711261800` (seconds since epoch)

### Model won't train
Ensure you have at least 50 candles of data. More data = better results.

### Charts not showing
Try refreshing the page or rerunning the app (`R` key in Streamlit).

---

Built with Streamlit, Plotly, and scikit-learn. Happy trading!
