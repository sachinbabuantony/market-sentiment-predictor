"""
Utility functions for MNQ trading app data processing and ML modeling.
Handles data validation, feature engineering, and model training.
All key parameters are tunable via the Streamlit interface.

Models supported:
  - Linear Regression (OLS)
  - Ridge (L2 regularisation)
  - Lasso (L1 regularisation)
  - 1D CNN (Conv1D via Keras/TensorFlow) — deep learning on sliding windows of features
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error
from typing import Tuple, Dict, Any, Optional


def load_and_validate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Validate that input CSV contains required OHLC columns and parse timestamps.

    Args:
        df: Raw DataFrame loaded from TradingView CSV

    Returns:
        DataFrame with validated data and parsed 'time' column as datetime

    Raises:
        ValueError: If required columns are missing
    """
    required_cols = {'time', 'open', 'high', 'low', 'close'}

    # Normalize column names to lowercase for flexibility
    df = df.copy()
    df.columns = [c.strip().lower() for c in df.columns]

    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Expected: {required_cols}")

    # Parse time column — handle three formats:
    #   1. UNIX timestamp (integer seconds, e.g. 1700000000)
    #   2. ISO datetime string (e.g. "2026-03-24 09:30:00")
    #   3. Already a datetime object
    #
    # IMPORTANT: pd.to_datetime() silently accepts plain integers and treats
    # them as NANOSECONDS, giving Jan 1 1970 + tiny offset — wrong!
    # So we check for numeric values FIRST and treat them as UNIX seconds.
    raw = df['time']
    try:
        numeric_vals = pd.to_numeric(raw, errors='coerce')
        if numeric_vals.notna().all():
            # All values are numeric → UNIX timestamp in seconds
            df['time'] = pd.to_datetime(numeric_vals.astype(float), unit='s')
        else:
            # Contains strings → parse as ISO datetime
            df['time'] = pd.to_datetime(raw, infer_datetime_format=True, utc=False)
    except Exception as e:
        raise ValueError(
            f"Could not parse 'time' column. Expected ISO datetime string or UNIX timestamp "
            f"(integer seconds). Got: {raw.iloc[0]!r}. Error: {e}"
        )

    # Sort by time to ensure chronological order
    df = df.sort_values('time').reset_index(drop=True)

    # Ensure OHLC columns are numeric.
    # TradingView sometimes exports numbers with commas e.g. "20,450.50"
    # so we strip commas before converting.
    for col in ['open', 'high', 'low', 'close']:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.replace(',', '', regex=False)
        df[col] = pd.to_numeric(df[col], errors='coerce')

    # Drop any extra/unnamed columns that TradingView appends (volume, etc.)
    # Keep ONLY the columns we actually need to avoid phantom NaNs killing rows.
    cols_to_keep = ['time', 'open', 'high', 'low', 'close']
    # Also keep 'volume' if present and numeric — might be useful later
    extra_named = [c for c in df.columns if c not in cols_to_keep and not c.startswith('unnamed')]
    df = df[cols_to_keep + extra_named]

    # Drop rows where OHLC values are NaN (bad/missing data rows in the CSV)
    before = len(df)
    df = df.dropna(subset=['open', 'high', 'low', 'close']).reset_index(drop=True)
    dropped = before - len(df)
    if dropped > 0:
        import warnings
        warnings.warn(f"Dropped {dropped} rows with non-numeric OHLC values during load.")

    if len(df) == 0:
        raise ValueError(
            "All rows were dropped during OHLC parsing — likely the price columns "
            "contain non-numeric data. Check your CSV for text, commas in numbers, "
            "or extra header rows."
        )

    return df


def engineer_features(
    df: pd.DataFrame,
    ema_span: int = 20,
    vol_window: int = 10
) -> pd.DataFrame:
    """
    Create technical features for ML modeling.

    Features created:
    - return: percentage change of close price
    - candle_range: high - low (volatility measure)
    - candle_body: abs(close - open) (candle strength)
    - rolling_volatility: rolling std of returns (configurable window)
    - ema_fast: fast exponential moving average of close (configurable span)

    Args:
        df: DataFrame with OHLC data
        ema_span: Span for EMA calculation (default 20)
        vol_window: Window for rolling volatility (default 10)

    Returns:
        DataFrame with added feature columns
    """
    df = df.copy()

    # Basic return
    df['return'] = df['close'].pct_change()

    # Candle geometry features
    df['candle_range'] = df['high'] - df['low']
    df['candle_body'] = abs(df['close'] - df['open'])

    # Volatility: rolling standard deviation of returns
    df['rolling_volatility'] = df['return'].rolling(window=vol_window).std()

    # Trend: exponential moving average of close
    df[f'ema_{ema_span}'] = df['close'].ewm(span=ema_span, adjust=False).mean()

    # Store param names so prepare_model_data can pick them up
    df.attrs['ema_col'] = f'ema_{ema_span}'

    return df


def prepare_model_data(
    df: pd.DataFrame,
    forward_window: int = 3,
    train_ratio: float = 0.8,
    ema_span: int = 20
) -> Tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray, StandardScaler]:
    """
    Prepare training and test data for chronological ML split.

    Creates target variable (forward N-candle return) and performs
    configurable chronological train/test split.
    Scales features using StandardScaler fitted on training data only.

    Args:
        df: DataFrame with engineered features
        forward_window: How many candles ahead to predict (default 3)
        train_ratio: Fraction of data for training (default 0.8)
        ema_span: EMA span used in feature engineering (to find correct column)

    Returns:
        Tuple of (df_train, df_test, X_train_scaled, X_test_scaled, scaler)
    """
    df = df.copy()
    ema_col = f'ema_{ema_span}'

    # Target: forward N-candle return
    df['target'] = (df['close'].shift(-forward_window) / df['close']) - 1

    # Drop NaNs on ONLY the columns we use — never drop on unrelated columns.
    # This prevents extra/unnamed columns full of NaN from wiping all rows.
    cols_needed = ['return', 'candle_range', 'candle_body', 'rolling_volatility', ema_col, 'target']
    df = df.dropna(subset=cols_needed).reset_index(drop=True)

    # ── Guard: make sure we have enough rows to split sensibly ───────────────
    # Minimum: need at least 10 rows for train + 1 row for test
    min_rows_needed = 11
    if len(df) < min_rows_needed:
        raise ValueError(
            f"Not enough data after feature engineering: only {len(df)} usable rows remain. "
            f"Need at least {min_rows_needed}. "
            f"Try uploading more candles, or reduce EMA span / volatility window / forward window."
        )

    # Chronological split — never shuffle time series data
    split_idx = int(len(df) * train_ratio)

    # Clamp so train has at least 5 rows and test has at least 1
    split_idx = max(5, min(split_idx, len(df) - 1))

    df_train = df.iloc[:split_idx].reset_index(drop=True)
    df_test  = df.iloc[split_idx:].reset_index(drop=True)

    # Feature columns
    feature_cols = ['return', 'candle_range', 'candle_body', 'rolling_volatility', ema_col]

    X_train = df_train[feature_cols].values
    X_test  = df_test[feature_cols].values

    # Fit scaler on training data ONLY — then transform both sets
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)

    return df_train, df_test, X_train_scaled, X_test_scaled, scaler


def train_and_predict(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    model_type: str = "Linear Regression",
    alpha: float = 1.0
) -> Tuple[np.ndarray, Any]:
    """
    Train a sklearn regression model and generate predictions on test set.

    Supports:
    - Linear Regression (OLS, no regularization)
    - Ridge Regression (L2 penalty — handles multicollinearity)
    - Lasso Regression (L1 penalty — automatic feature selection)

    Args:
        X_train: Scaled training features  (n_samples, n_features)
        y_train: Training targets (forward returns)
        X_test:  Scaled test features
        model_type: One of "Linear Regression", "Ridge", "Lasso"
        alpha: Regularization strength for Ridge/Lasso (ignored for OLS)

    Returns:
        Tuple of (y_pred array, fitted model object)
    """
    if model_type == "Ridge":
        model = Ridge(alpha=alpha)
    elif model_type == "Lasso":
        model = Lasso(alpha=alpha, max_iter=5000)
    else:
        model = LinearRegression()

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    return y_pred, model


# ─────────────────────────────────────────────────────────────────────────────
# 1D CNN — pure NumPy implementation (zero extra dependencies)
#
# Architecture:
#   Conv1D(filters, kernel) → ReLU
#   Conv1D(filters*2, kernel) → ReLU
#   GlobalAveragePool (collapse time axis)
#   Dense(dense_units) → ReLU
#   Dense(1) → predicted return
#
# Trained with mini-batch Adam and early stopping on validation MSE.
# ─────────────────────────────────────────────────────────────────────────────

def _relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)

def _relu_grad(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(float)

def _mse(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((pred - target) ** 2))

def _mae(pred: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean(np.abs(pred - target)))


def build_sequences(
    X: np.ndarray,
    y: np.ndarray,
    seq_len: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Slide a window of seq_len candles across X to create 3-D CNN inputs.

    Args:
        X: (n_samples, n_features) scaled feature matrix
        y: (n_samples,) target array
        seq_len: number of consecutive candles per sample

    Returns:
        Xs: (n_sequences, seq_len, n_features)
        ys: (n_sequences,) — target at the candle immediately after each window
    """
    Xs, ys = [], []
    for i in range(len(X) - seq_len):
        Xs.append(X[i : i + seq_len])
        ys.append(y[i + seq_len])
    return np.array(Xs, dtype=np.float32), np.array(ys, dtype=np.float32)


class NumpyCNN1D:
    """
    Lightweight 1D Convolutional Neural Network implemented in pure NumPy.

    Layers (in order):
      1. Conv1D  — filters kernels of shape (kernel_size, n_features)  → ReLU
      2. Conv1D  — filters*2 kernels of shape (kernel_size, filters)   → ReLU
      3. GlobalAveragePool — mean over the time axis → (batch, filters*2)
      4. Dense(dense_units) → ReLU
      5. Dense(1)           → scalar predicted return

    Trained with Adam (adaptive moment estimation) and MSE loss.
    """

    def __init__(
        self,
        seq_len: int,
        n_features: int,
        filters: int = 32,
        kernel_size: int = 3,
        dense_units: int = 32,
        dropout_rate: float = 0.2,
        learning_rate: float = 0.001,
        seed: int = 42,
    ):
        rng = np.random.default_rng(seed)

        self.seq_len      = seq_len
        self.n_features   = n_features
        self.filters      = filters
        self.kernel_size  = kernel_size
        self.dense_units  = dense_units
        self.dropout_rate = dropout_rate
        self.lr           = learning_rate

        # He initialisation — correct scale for ReLU activations
        def he(shape):
            fan_in = shape[0] * shape[1] if len(shape) == 2 else shape[0]
            return rng.standard_normal(shape).astype(np.float32) * np.sqrt(2.0 / fan_in)

        # Conv layer 1:  (kernel_size, n_features, filters)
        self.W1 = he((kernel_size, n_features, filters))
        self.b1 = np.zeros((filters,), dtype=np.float32)

        # Conv layer 2:  (kernel_size, filters, filters*2)
        self.W2 = he((kernel_size, filters, filters * 2))
        self.b2 = np.zeros((filters * 2,), dtype=np.float32)

        # Dense layer 1: (filters*2, dense_units)
        self.W3 = he((filters * 2, dense_units))
        self.b3 = np.zeros((dense_units,), dtype=np.float32)

        # Output layer:  (dense_units, 1)
        self.W4 = he((dense_units, 1))
        self.b4 = np.zeros((1,), dtype=np.float32)

        # Adam moment accumulators (first and second moment for each param)
        self._init_adam()

    def _init_adam(self):
        """Initialise Adam m/v buffers for all parameters."""
        self._t = 0
        params = [self.W1, self.b1, self.W2, self.b2,
                  self.W3, self.b3, self.W4, self.b4]
        self._m = [np.zeros_like(p) for p in params]
        self._v = [np.zeros_like(p) for p in params]

    def _adam_update(self, grads: list, beta1=0.9, beta2=0.999, eps=1e-8):
        """Apply Adam update to all parameters."""
        self._t += 1
        params = [self.W1, self.b1, self.W2, self.b2,
                  self.W3, self.b3, self.W4, self.b4]
        for i, (p, g) in enumerate(zip(params, grads)):
            self._m[i] = beta1 * self._m[i] + (1 - beta1) * g
            self._v[i] = beta2 * self._v[i] + (1 - beta2) * g ** 2
            m_hat = self._m[i] / (1 - beta1 ** self._t)
            v_hat = self._v[i] / (1 - beta2 ** self._t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

    def _conv1d(self, x: np.ndarray, W: np.ndarray, b: np.ndarray) -> np.ndarray:
        """
        Valid 1D convolution over a batch.

        x: (batch, time, in_channels)
        W: (kernel_size, in_channels, out_channels)
        returns: (batch, time - kernel_size + 1, out_channels)
        """
        batch, T, _ = x.shape
        k, _, out_ch = W.shape
        out_T = T - k + 1
        out = np.zeros((batch, out_T, out_ch), dtype=np.float32)
        for t in range(out_T):
            # x[:, t:t+k, :] is (batch, k, in_ch)
            # W reshaped to (k*in_ch, out_ch)
            patch = x[:, t : t + k, :].reshape(batch, -1)
            out[:, t, :] = patch @ W.reshape(-1, out_ch) + b
        return out

    def _conv1d_backward(
        self,
        dout: np.ndarray,
        x: np.ndarray,
        W: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Backprop through Conv1D.
        Returns (dx, dW, db).
        """
        batch, T, _ = x.shape
        k, in_ch, out_ch = W.shape
        out_T = T - k + 1

        dx = np.zeros_like(x)
        dW = np.zeros_like(W)
        db = dout.sum(axis=(0, 1))

        W_flat = W.reshape(-1, out_ch)
        for t in range(out_T):
            patch = x[:, t : t + k, :].reshape(batch, -1)   # (batch, k*in_ch)
            dW += (patch.T @ dout[:, t, :]).reshape(k, in_ch, out_ch)
            dpatch = dout[:, t, :] @ W_flat.T                # (batch, k*in_ch)
            dx[:, t : t + k, :] += dpatch.reshape(batch, k, in_ch)

        return dx, dW, db

    def forward(self, X: np.ndarray, training: bool = False) -> np.ndarray:
        """
        Full forward pass.

        X: (batch, seq_len, n_features)
        Returns: (batch,) predicted returns
        """
        # Conv block 1
        self._z1 = self._conv1d(X, self.W1, self.b1)   # (batch, T1, filters)
        self._a1 = _relu(self._z1)

        # Conv block 2
        self._z2 = self._conv1d(self._a1, self.W2, self.b2)  # (batch, T2, filters*2)
        self._a2 = _relu(self._z2)

        # GlobalAveragePool: mean over time axis
        self._gap = self._a2.mean(axis=1)               # (batch, filters*2)

        # Dense 1
        self._z3 = self._gap @ self.W3 + self.b3        # (batch, dense_units)
        self._a3 = _relu(self._z3)

        # Dropout (only during training — randomly zero out neurons)
        if training and self.dropout_rate > 0:
            mask = (np.random.rand(*self._a3.shape) > self.dropout_rate).astype(np.float32)
            self._dropout_mask = mask / (1.0 - self.dropout_rate)  # inverted dropout
            self._a3_drop = self._a3 * self._dropout_mask
        else:
            self._dropout_mask = np.ones_like(self._a3)
            self._a3_drop = self._a3

        # Output
        out = self._a3_drop @ self.W4 + self.b4         # (batch, 1)
        return out.flatten()

    def backward(self, X: np.ndarray, y: np.ndarray) -> list:
        """
        Full backward pass. Returns list of gradients [dW1,db1,dW2,db2,dW3,db3,dW4,db4].
        """
        batch = X.shape[0]
        pred  = self.forward(X, training=True)

        # MSE gradient: d(loss)/d(pred)
        d_out = 2.0 * (pred - y) / batch                  # (batch,)
        d_out = d_out[:, None]                             # (batch, 1)

        # Output layer
        dW4 = self._a3_drop.T @ d_out                     # (dense_units, 1)
        db4 = d_out.sum(axis=0)
        d_a3_drop = d_out @ self.W4.T                     # (batch, dense_units)

        # Dropout
        d_a3 = d_a3_drop * self._dropout_mask

        # Dense 1
        d_z3 = d_a3 * _relu_grad(self._z3)
        dW3  = self._gap.T @ d_z3
        db3  = d_z3.sum(axis=0)
        d_gap = d_z3 @ self.W3.T                          # (batch, filters*2)

        # GlobalAveragePool backward: distribute gradient evenly over time steps
        T2    = self._a2.shape[1]
        d_a2  = np.repeat(d_gap[:, None, :], T2, axis=1) / T2

        # Conv block 2 backward
        d_z2  = d_a2 * _relu_grad(self._z2)
        d_a1, dW2, db2 = self._conv1d_backward(d_z2, self._a1, self.W2)

        # Conv block 1 backward
        d_z1  = d_a1 * _relu_grad(self._z1)
        _,     dW1, db1 = self._conv1d_backward(d_z1, X, self.W1)

        return [dW1, db1, dW2, db2, dW3, db3, dW4, db4]

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Inference-mode forward pass (no dropout)."""
        return self.forward(X, training=False)


def train_cnn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    seq_len: int = 20,
    filters: int = 32,
    kernel_size: int = 3,
    dense_units: int = 32,
    dropout_rate: float = 0.2,
    learning_rate: float = 0.001,
    epochs: int = 50,
    batch_size: int = 32,
    patience: int = 10,
) -> Tuple[np.ndarray, 'NumpyCNN1D', Dict]:
    """
    Build sequences, train the pure-NumPy 1D CNN, and predict on test set.

    No TensorFlow or PyTorch required — runs on numpy alone.

    Args:
        X_train, y_train: Scaled training features and targets
        X_test,  y_test:  Scaled test features and targets
        seq_len:       Sliding window length in candles
        filters:       Number of Conv1D filters
        kernel_size:   Convolutional kernel width in candles
        dense_units:   Units in the Dense layer
        dropout_rate:  Inverted dropout rate during training
        learning_rate: Adam optimiser step size
        epochs:        Maximum training epochs
        batch_size:    Mini-batch size
        patience:      Early stopping patience on val MSE

    Returns:
        (y_pred, model, history_dict)
    """
    rng = np.random.default_rng(42)

    Xs_train, ys_train = build_sequences(X_train, y_train, seq_len)
    Xs_test,  ys_test  = build_sequences(X_test,  y_test,  seq_len)

    if len(Xs_train) == 0:
        raise ValueError(
            f"Not enough training rows ({len(X_train)}) for seq_len={seq_len}. "
            f"Need at least {seq_len + 1} rows. Reduce Sequence Length or upload more candles."
        )
    if len(Xs_test) == 0:
        raise ValueError(
            f"Not enough test rows ({len(X_test)}) for seq_len={seq_len}. "
            f"Need at least {seq_len + 1} rows. Reduce Sequence Length or lower Train %."
        )

    n_features = X_train.shape[1]
    model = NumpyCNN1D(
        seq_len=seq_len, n_features=n_features,
        filters=filters, kernel_size=kernel_size,
        dense_units=dense_units, dropout_rate=dropout_rate,
        learning_rate=learning_rate,
    )

    n_train = len(Xs_train)
    train_losses, val_losses = [], []
    best_val, best_weights, wait = np.inf, None, 0

    for epoch in range(epochs):
        # Shuffle training sequences each epoch
        idx = rng.permutation(n_train)
        Xs_shuf, ys_shuf = Xs_train[idx], ys_train[idx]

        # Mini-batch gradient descent
        for start in range(0, n_train, batch_size):
            Xb = Xs_shuf[start : start + batch_size]
            yb = ys_shuf[start : start + batch_size]
            grads = model.backward(Xb, yb)
            model._adam_update(grads)

        # Epoch metrics
        tr_pred  = model.predict(Xs_train)
        val_pred = model.predict(Xs_test)
        tr_loss  = _mse(tr_pred, ys_train)
        val_loss = _mse(val_pred, ys_test)
        train_losses.append(tr_loss)
        val_losses.append(val_loss)

        # Early stopping — save best weights
        if val_loss < best_val - 1e-7:
            best_val = val_loss
            best_weights = (
                model.W1.copy(), model.b1.copy(),
                model.W2.copy(), model.b2.copy(),
                model.W3.copy(), model.b3.copy(),
                model.W4.copy(), model.b4.copy(),
            )
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    # Restore best weights
    if best_weights is not None:
        (model.W1, model.b1, model.W2, model.b2,
         model.W3, model.b3, model.W4, model.b4) = best_weights

    y_pred_final = model.predict(Xs_test)

    history = {
        'loss':       train_losses,
        'val_loss':   val_losses,
        'mae':        [],
        'val_mae':    [],
        'epochs_run': len(train_losses),
        'seq_offset': seq_len,
    }

    return y_pred_final, model, history


def calculate_metrics(y_test: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """
    Calculate model performance metrics.

    Args:
        y_test: Actual test targets
        y_pred: Predicted targets

    Returns:
        Dictionary with R², MAE, and directional accuracy
    """
    r2  = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)

    # Directional accuracy: did model get the sign right?
    correct_direction    = np.sum((y_test * y_pred) > 0)
    directional_accuracy = correct_direction / len(y_test)

    return {
        'r2_score':            r2,
        'mae':                 mae,
        'directional_accuracy': directional_accuracy
    }


def build_prediction_df(
    df_test: pd.DataFrame,
    y_pred: np.ndarray,
    y_test: np.ndarray
) -> pd.DataFrame:
    """
    Assemble results dataframe with predictions and sentiment.

    Args:
        df_test: Test subset with original OHLC data
        y_pred: Predicted forward returns
        y_test: Actual forward returns

    Returns:
        DataFrame with time, close, predicted_price, predicted_return,
        actual_return, sentiment
    """
    results = pd.DataFrame({
        'time':             df_test['time'].values,
        'open':             df_test['open'].values,
        'high':             df_test['high'].values,
        'low':              df_test['low'].values,
        'close':            df_test['close'].values,
        'actual_return':    y_test,
        'predicted_return': y_pred,
    })

    # Predicted price: close * (1 + predicted_return)
    results['predicted_price'] = results['close'] * (1 + results['predicted_return'])

    # Sentiment: positive = model underestimated upside (too bearish)
    results['sentiment'] = results['actual_return'] - results['predicted_return']

    return results


def get_latest_bias(y_pred: np.ndarray, threshold: float = 0.001, lookback: int = 5) -> str:
    """
    Determine current market bias from latest predicted returns.

    Args:
        y_pred: Array of predicted returns
        threshold: Return threshold for bullish/bearish classification
        lookback: How many recent predictions to average

    Returns:
        "BULLISH", "BEARISH", or "NEUTRAL"
    """
    window      = min(lookback, len(y_pred))
    recent_avg  = np.mean(y_pred[-window:])

    if recent_avg > threshold:
        return "BULLISH"
    elif recent_avg < -threshold:
        return "BEARISH"
    else:
        return "NEUTRAL"
