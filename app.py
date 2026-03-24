# Setup:
# pip install -r requirements.txt
# streamlit run app.py

"""
MNQ Trading App: Micro Nasdaq Futures Market Analysis with ML Predictions
========================================================================

Fully tunable via the sidebar — change any parameter and retrain instantly.
No page reloads needed. All controls live in the ⚙️ Tuning Panel sidebar.
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime

from utils import (
    load_and_validate,
    engineer_features,
    prepare_model_data,
    train_and_predict,
    train_cnn,
    calculate_metrics,
    build_prediction_df,
    get_latest_bias
)

# ============================================================================
# PAGE CONFIG
# ============================================================================

st.set_page_config(
    page_title="MNQ ML Trading App",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("📈 MNQ ML Trading App")
st.caption("Upload TradingView OHLC data · Tune parameters · Train · Predict")

# ============================================================================
# SIDEBAR — FILE UPLOAD + FULL TUNING PANEL
# ============================================================================

with st.sidebar:
    st.header("📂 Data Upload")
    uploaded_file = st.file_uploader(
        "TradingView CSV",
        type=["csv"],
        help="Requires: time, open, high, low, close columns"
    )

    if uploaded_file:
        st.success("✓ File loaded")

    st.markdown("---")

    # ── MODEL SELECTION ──────────────────────────────────────────────────────
    st.header("🤖 Model")

    model_type = st.selectbox(
        "Algorithm",
        options=["Linear Regression", "Ridge", "Lasso", "1D CNN"],
        index=0,
        help=(
            "Linear Regression = OLS, no penalty\n"
            "Ridge = L2 regularization (reduces large coefficients)\n"
            "Lasso = L1 regularization (can zero-out weak features)\n"
            "1D CNN = Convolutional Neural Net on sliding candle windows (TensorFlow)"
        )
    )

    alpha = 1.0
    if model_type in ("Ridge", "Lasso"):
        alpha = st.slider(
            "Regularization α",
            min_value=0.0001,
            max_value=10.0,
            value=1.0,
            step=0.05,
            format="%.4f",
            help="Higher α = stronger regularization = simpler model"
        )

    st.markdown("---")

    # ── CNN HYPERPARAMETERS (only shown when 1D CNN is selected) ─────────────
    cnn_params = {}
    if model_type == "1D CNN":
        st.header("🧠 CNN Hyperparameters")

        cnn_params['seq_len'] = st.slider(
            "Sequence Length (candles)",
            min_value=5, max_value=60, value=20, step=5,
            help="How many consecutive candles form one input to the CNN. "
                 "Think of it as the model's memory window."
        )
        cnn_params['filters'] = st.select_slider(
            "Conv Filters",
            options=[16, 32, 64, 128],
            value=64,
            help="Number of patterns the convolutional layers learn. "
                 "More filters = more expressive but slower to train."
        )
        cnn_params['kernel_size'] = st.slider(
            "Kernel Size",
            min_value=2, max_value=7, value=3, step=1,
            help="Width of each convolutional filter in candles. "
                 "Smaller = detects very local patterns; larger = broader patterns."
        )
        cnn_params['dense_units'] = st.select_slider(
            "Dense Units",
            options=[16, 32, 64, 128],
            value=32,
            help="Neurons in the fully-connected layer before the output."
        )
        cnn_params['dropout_rate'] = st.slider(
            "Dropout Rate",
            min_value=0.0, max_value=0.5, value=0.2, step=0.05,
            help="Fraction of neurons randomly dropped during training "
                 "to prevent overfitting. 0 = no dropout."
        )
        cnn_params['learning_rate'] = st.select_slider(
            "Learning Rate",
            options=[0.0001, 0.0005, 0.001, 0.005, 0.01],
            value=0.001,
            help="Step size for the Adam optimiser. "
                 "Lower = more stable but slower convergence."
        )
        cnn_params['epochs'] = st.slider(
            "Max Epochs",
            min_value=10, max_value=200, value=50, step=10,
            help="Maximum training passes over the data. "
                 "Early stopping will halt training sooner if validation loss plateaus."
        )
        cnn_params['batch_size'] = st.select_slider(
            "Batch Size",
            options=[8, 16, 32, 64],
            value=32,
            help="Number of sequences per gradient update step."
        )
        cnn_params['patience'] = st.slider(
            "Early Stopping Patience",
            min_value=3, max_value=30, value=10, step=1,
            help="Stop training if validation loss does not improve "
                 "for this many consecutive epochs."
        )
        st.markdown("---")

    # ── DATA SPLIT ───────────────────────────────────────────────────────────
    st.header("✂️ Train / Test Split")

    train_ratio = st.slider(
        "Training data %",
        min_value=50,
        max_value=90,
        value=80,
        step=5,
        format="%d%%",
        help="Chronological split. Remaining % is the test/prediction window."
    ) / 100.0

    st.caption(f"Train: {int(train_ratio*100)}%  |  Test: {int((1-train_ratio)*100)}%")

    st.markdown("---")

    # ── FEATURE ENGINEERING ──────────────────────────────────────────────────
    st.header("🔧 Feature Engineering")

    ema_span = st.slider(
        "EMA Span",
        min_value=5,
        max_value=100,
        value=20,
        step=5,
        help="Exponential Moving Average period. Shorter = more reactive."
    )

    vol_window = st.slider(
        "Volatility Window",
        min_value=3,
        max_value=50,
        value=10,
        step=1,
        help="Rolling std-dev window for the rolling_volatility feature."
    )

    st.markdown("---")

    # ── TARGET / PREDICTION HORIZON ──────────────────────────────────────────
    st.header("🎯 Prediction Horizon")

    forward_window = st.slider(
        "Forward Candles",
        min_value=1,
        max_value=20,
        value=3,
        step=1,
        help="How many candles ahead to predict. Target = close[n+k]/close[n] - 1"
    )

    st.markdown("---")

    # ── BIAS DETECTION ───────────────────────────────────────────────────────
    st.header("🧭 Bias Detection")

    bias_threshold = st.slider(
        "Bias Threshold (%)",
        min_value=0.01,
        max_value=1.0,
        value=0.10,
        step=0.01,
        format="%.2f%%",
        help="Min predicted return to declare Bullish/Bearish. Below = Neutral."
    ) / 100.0

    bias_lookback = st.slider(
        "Bias Lookback (candles)",
        min_value=1,
        max_value=20,
        value=5,
        step=1,
        help="How many recent predictions to average for the bias signal."
    )

    st.markdown("---")

    # ── TRAIN BUTTON ─────────────────────────────────────────────────────────
    train_btn = st.button(
        "▶️  Train & Predict",
        use_container_width=True,
        type="primary"
    )

    if train_btn:
        st.session_state.model_trained = False   # force full retrain
        st.session_state.trigger_train = True

    # Reset button
    if st.button("🔄  Reset", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

# ============================================================================
# LANDING PAGE (no file uploaded)
# ============================================================================

if uploaded_file is None:
    st.info("👈 Upload a TradingView CSV to get started.")
    st.markdown("""
    ### Expected CSV Format
    | time | open | high | low | close |
    |------|------|------|-----|-------|
    | 2026-03-24 09:30 | 20450.50 | 20475.00 | 20440.00 | 20465.25 |

    Accepts ISO datetime **or** UNIX timestamp in the `time` column.
    """)
    st.stop()

# ============================================================================
# LOAD & VALIDATE DATA
# ============================================================================

try:
    df_raw = pd.read_csv(uploaded_file)

    # ── Raw CSV debug: show exactly what came in before any processing ────
    with st.expander("🔬 Raw CSV Debug (click to inspect your file)", expanded=False):
        st.markdown(f"**Shape:** {df_raw.shape[0]} rows × {df_raw.shape[1]} columns")
        st.markdown(f"**Columns detected:** `{list(df_raw.columns)}`")
        st.markdown("**First 5 rows (raw):**")
        st.dataframe(df_raw.head(5), use_container_width=True)
        st.markdown("**Column dtypes (before parsing):**")
        st.dataframe(
            df_raw.dtypes.reset_index().rename(columns={'index': 'column', 0: 'dtype'}),
            use_container_width=True, height=200
        )
        # Highlight NaN counts per column
        nan_counts = df_raw.isnull().sum()
        if nan_counts.any():
            st.warning(f"⚠️ NaN values found in raw CSV: {nan_counts[nan_counts > 0].to_dict()}")
        else:
            st.success("✓ No NaN values in raw CSV")

    df = load_and_validate(df_raw)

except Exception as e:
    st.error(f"❌ Data validation failed: {e}")
    st.markdown("""
    **Common causes:**
    - Column names don't match `time, open, high, low, close` — expand the debug panel above to check
    - Price values contain commas (e.g. `20,450.50`) — now handled automatically
    - Time column in an unrecognised format
    - Extra header rows or footer rows in the CSV
    """)
    st.stop()

# ============================================================================
# TABS
# ============================================================================

tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Data Preview",
    "🔧 Features",
    "🤖 Model",
    "📈 Predictions"
])

# ────────────────────────────────────────────────────────────────────────────
# TAB 1 — DATA PREVIEW
# ────────────────────────────────────────────────────────────────────────────

with tab1:
    st.subheader("Raw OHLC Data")

    col1, col2 = st.columns([2, 1])

    with col1:
        st.dataframe(df.head(30), use_container_width=True, height=420)

    with col2:
        st.metric("Total Candles",  len(df))
        st.metric("Start Date",     str(df['time'].min().date()))
        st.metric("End Date",       str(df['time'].max().date()))
        st.metric("Close Min",      f"${df['close'].min():.2f}")
        st.metric("Close Max",      f"${df['close'].max():.2f}")
        st.metric("Close Last",     f"${df['close'].iloc[-1]:.2f}")

    fig_price = go.Figure()
    fig_price.add_trace(go.Scatter(
        x=df['time'], y=df['close'],
        mode='lines', name='Close',
        line=dict(color='#00b4d8', width=1.5)
    ))
    fig_price.update_layout(
        title="Price History", height=350,
        xaxis_title="Time", yaxis_title="Price ($)",
        hovermode='x unified', margin=dict(t=40)
    )
    st.plotly_chart(fig_price, use_container_width=True)

# ────────────────────────────────────────────────────────────────────────────
# TAB 2 — FEATURE ENGINEERING
# ────────────────────────────────────────────────────────────────────────────

with tab2:
    st.subheader("Engineered Features")

    # Always re-compute features with current sidebar settings
    df_features = engineer_features(df, ema_span=ema_span, vol_window=vol_window)
    ema_col     = f'ema_{ema_span}'

    with st.expander("📋 Feature Definitions", expanded=True):
        st.markdown(f"""
        | Feature | Formula | Current Setting |
        |---------|---------|----------------|
        | `return` | pct_change(close) | — |
        | `candle_range` | high − low | — |
        | `candle_body` | abs(close − open) | — |
        | `rolling_volatility` | rolling std(return) | window = **{vol_window}** |
        | `ema_{ema_span}` | EWM(close) | span = **{ema_span}** |
        | `target` | close[n+k]/close[n] − 1 | k = **{forward_window}** candles |
        """)

    feature_cols = ['time', 'close', 'return', 'candle_range', 'candle_body',
                    'rolling_volatility', ema_col]
    st.dataframe(df_features[feature_cols].dropna().head(40),
                 use_container_width=True, height=380)

    # Correlation heatmap
    st.markdown("### 🔗 Feature Correlation")
    numeric_cols = ['return', 'candle_range', 'candle_body', 'rolling_volatility', ema_col]
    corr = df_features[numeric_cols].corr()

    fig_corr = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.columns,
        colorscale='RdBu', zmid=0, zmin=-1, zmax=1,
        text=corr.values, texttemplate='%.2f', textfont={"size": 10}
    ))
    fig_corr.update_layout(height=380, margin=dict(t=10))
    st.plotly_chart(fig_corr, use_container_width=True)

# ────────────────────────────────────────────────────────────────────────────
# TAB 3 — MODEL TRAINING
# ────────────────────────────────────────────────────────────────────────────

with tab3:
    st.subheader("Model Training & Evaluation")

    # Show current tuning summary
    with st.expander("⚙️ Active Configuration", expanded=True):
        c1, c2, c3 = st.columns(3)
        c1.metric("Algorithm",          model_type)
        c2.metric("Train / Test",        f"{int(train_ratio*100)}% / {int((1-train_ratio)*100)}%")
        c3.metric("Forward Window",      f"{forward_window} candles")
        c1.metric("EMA Span",            ema_span)
        c2.metric("Volatility Window",   vol_window)
        c3.metric("Alpha (λ)",           alpha if model_type in ("Ridge", "Lasso") else "N/A")

        if model_type == "1D CNN" and cnn_params:
            st.markdown("**CNN settings:**")
            cc1, cc2, cc3, cc4 = st.columns(4)
            cc1.metric("Seq Length",    cnn_params.get('seq_len', 20))
            cc2.metric("Filters",       cnn_params.get('filters', 64))
            cc3.metric("Kernel",        cnn_params.get('kernel_size', 3))
            cc4.metric("Max Epochs",    cnn_params.get('epochs', 50))

    # ── Pre-flight data check: show how many rows survive after dropna ───────
    with st.expander("🔍 Data Diagnostics (check before training)", expanded=True):
        _df_check = engineer_features(df, ema_span=ema_span, vol_window=vol_window).copy()
        _df_check['_target'] = (_df_check['close'].shift(-forward_window) / _df_check['close']) - 1
        _ema_col  = f'ema_{ema_span}'
        _check_cols = ['return', 'candle_range', 'candle_body', 'rolling_volatility', _ema_col, '_target']
        _usable = _df_check.dropna(subset=_check_cols)
        _total  = len(df)
        _lost   = _total - len(_usable)
        _train_n = int(len(_usable) * train_ratio)
        _test_n  = len(_usable) - _train_n

        dc1, dc2, dc3, dc4 = st.columns(4)
        dc1.metric("Raw candles",    _total)
        dc2.metric("Usable (after dropna)", len(_usable),
                   delta=f"-{_lost} lost to NaN warmup" if _lost else "0 lost",
                   delta_color="inverse")
        dc3.metric("Train rows",  _train_n)
        dc4.metric("Test rows",   _test_n,
                   delta="⚠️ too small!" if _test_n < 5 else "✓ OK",
                   delta_color="inverse" if _test_n < 5 else "normal")

        # Show per-column NaN breakdown — critical for diagnosing zero-usable-rows
        _nan_counts = _df_check.isnull().sum()
        _nan_counts = _nan_counts[_nan_counts > 0]
        if not _nan_counts.empty:
            st.markdown("**NaN breakdown per feature** (expected for warmup rows only):")
            _nan_df = _nan_counts.reset_index()
            _nan_df.columns = ['Feature', 'NaN count']
            _nan_df['% of rows'] = (_nan_df['NaN count'] / _total * 100).round(1).astype(str) + '%'
            st.dataframe(_nan_df, use_container_width=True, hide_index=True)

            # If any column has 100% NaN — that's the bug, call it out explicitly
            _all_nan_cols = [r['Feature'] for _, r in _nan_df.iterrows() if r['NaN count'] == _total]
            if _all_nan_cols:
                st.error(
                    f"🚨 **These columns are 100% NaN** — this is why 0 rows are usable: "
                    f"`{_all_nan_cols}`. "
                    f"This usually means the CSV price values are strings (e.g. `'20,450'`). "
                    f"Try re-exporting from TradingView without thousand-separator commas."
                )

        if len(_usable) == 0:
            st.error("❌ Zero usable rows after feature engineering. See NaN breakdown above.")
        elif _test_n < 5:
            st.error(
                f"❌ Only **{_test_n}** test rows. Upload more candles, or "
                f"reduce EMA span ({ema_span}), volatility window ({vol_window}), "
                f"or forward window ({forward_window}), or lower the train % slider."
            )
        else:
            st.success(f"✓ {len(_usable)} usable rows · {_train_n} train · {_test_n} test — ready to train.")

    if not st.session_state.get('trigger_train', False) and \
       not st.session_state.get('model_trained', False):
        st.info("👈 Adjust settings in the sidebar, then click **▶️ Train & Predict**.")
        st.stop()

    # ── TRAINING ─────────────────────────────────────────────────────────────

    # Re-engineer features with current params (in case tab2 wasn't visited)
    if 'df_features' not in st.session_state or \
       st.session_state.get('trigger_train', False):

        with st.spinner("Engineering features..."):
            df_features = engineer_features(df, ema_span=ema_span, vol_window=vol_window)

        try:
            with st.spinner("Splitting data and scaling features..."):
                df_train, df_test, X_train_sc, X_test_sc, scaler = prepare_model_data(
                    df_features,
                    forward_window=forward_window,
                    train_ratio=train_ratio,
                    ema_span=ema_span
                )
            y_train = df_train['target'].values
            y_test  = df_test['target'].values

            cnn_history = None   # only populated for CNN runs

            if model_type == "1D CNN":
                # ── CNN path ─────────────────────────────────────────────────
                seq_len = cnn_params.get('seq_len', 20)

                with st.spinner(
                    f"Training 1D CNN · seq={seq_len} · "
                    f"filters={cnn_params.get('filters',64)} · "
                    f"epochs≤{cnn_params.get('epochs',50)} "
                    f"(early stopping patience={cnn_params.get('patience',10)})…"
                ):
                    y_pred_cnn, model, cnn_history = train_cnn(
                        X_train_sc, y_train,
                        X_test_sc,  y_test,
                        seq_len      = seq_len,
                        filters      = cnn_params.get('filters',      64),
                        kernel_size  = cnn_params.get('kernel_size',   3),
                        dense_units  = cnn_params.get('dense_units',  32),
                        dropout_rate = cnn_params.get('dropout_rate', 0.2),
                        learning_rate= cnn_params.get('learning_rate',0.001),
                        epochs       = cnn_params.get('epochs',        50),
                        batch_size   = cnn_params.get('batch_size',    32),
                        patience     = cnn_params.get('patience',      10),
                    )

                # CNN sequences consume the first seq_len rows of the test set
                # Align df_test and y_test to the predicted window
                offset   = seq_len
                y_pred   = y_pred_cnn
                y_test   = y_test[offset:]
                df_test  = df_test.iloc[offset:].reset_index(drop=True)

            else:
                # ── sklearn path ──────────────────────────────────────────────
                with st.spinner(f"Training {model_type}..."):
                    y_pred, model = train_and_predict(
                        X_train_sc, y_train, X_test_sc,
                        model_type=model_type,
                        alpha=alpha
                    )

            metrics = calculate_metrics(y_test, y_pred)

            # Persist results in session state
            st.session_state.df_train      = df_train
            st.session_state.df_test       = df_test
            st.session_state.y_pred        = y_pred
            st.session_state.y_test        = y_test
            st.session_state.model         = model
            st.session_state.metrics       = metrics
            st.session_state.cnn_history   = cnn_history
            st.session_state.model_trained  = True
            st.session_state.trigger_train  = False

            # Save active params for display consistency
            st.session_state.active_params = dict(
                model_type=model_type, alpha=alpha,
                ema_span=ema_span, vol_window=vol_window,
                forward_window=forward_window, train_ratio=train_ratio,
                cnn_params=cnn_params
            )

        except Exception as e:
            st.error(f"❌ Training failed: {e}")
            st.stop()

    # Pull from session state
    df_train  = st.session_state.df_train
    df_test   = st.session_state.df_test
    y_pred    = st.session_state.y_pred
    y_test    = st.session_state.y_test
    model     = st.session_state.model
    metrics   = st.session_state.metrics

    st.success(f"✓ **{st.session_state.active_params['model_type']}** trained successfully!")

    # Metrics row
    c1, c2, c3 = st.columns(3)
    r2 = metrics['r2_score']
    c1.metric("R² Score",           f"{r2:.4f}",
              delta=f"{r2*100:.1f}%" if r2 > 0 else None,
              help="Coefficient of determination (higher is better)")
    c2.metric("MAE",                f"{metrics['mae']*100:.3f}%",
              help="Mean Absolute Error in return space")
    c3.metric("Direction Accuracy", f"{metrics['directional_accuracy']*100:.1f}%",
              help="% of predictions with correct up/down sign")

    # Data split info
    st.markdown("### 📊 Data Split")
    c1, c2 = st.columns(2)
    c1.metric("Training candles",  len(df_train))
    c1.metric("Training period",   f"{df_train['time'].min().date()} → {df_train['time'].max().date()}")
    c2.metric("Test candles",      len(df_test))
    c2.metric("Test period",       f"{df_test['time'].min().date()} → {df_test['time'].max().date()}")

    active_model_type = st.session_state.active_params['model_type']

    if active_model_type == "1D CNN":
        # ── CNN: show training / validation loss curve ────────────────────────
        cnn_hist = st.session_state.get('cnn_history')
        if cnn_hist:
            st.markdown("### 📉 Training History")

            epochs_run = cnn_hist['epochs_run']
            ep_axis    = list(range(1, epochs_run + 1))

            # Info row
            c1, c2, c3 = st.columns(3)
            c1.metric("Epochs run",        epochs_run,
                      help="Training stopped early if val_loss plateaued")
            c2.metric("Final train loss",  f"{cnn_hist['loss'][-1]:.6f}")
            c3.metric("Final val loss",    f"{cnn_hist['val_loss'][-1]:.6f}")

            fig_hist = go.Figure()
            fig_hist.add_trace(go.Scatter(
                x=ep_axis, y=cnn_hist['loss'],
                mode='lines', name='Train Loss (MSE)',
                line=dict(color='#3498db', width=2)
            ))
            fig_hist.add_trace(go.Scatter(
                x=ep_axis, y=cnn_hist['val_loss'],
                mode='lines', name='Val Loss (MSE)',
                line=dict(color='#f39c12', width=2, dash='dash')
            ))
            fig_hist.update_layout(
                title='CNN Loss Curve — Train vs Validation',
                xaxis_title='Epoch', yaxis_title='MSE Loss',
                height=320, hovermode='x unified',
                legend=dict(orientation='h', y=1.02),
                margin=dict(t=40)
            )
            st.plotly_chart(fig_hist, use_container_width=True)
            st.caption(
                "Good training: both lines decrease and converge. "
                "If val_loss rises while train_loss falls → overfitting. "
                "Try increasing Dropout Rate or reducing Filters."
            )

        # Show CNN architecture summary
        st.markdown("### 🏗️ CNN Architecture")
        p = st.session_state.active_params.get('cnn_params', {})
        arch_data = {
            "Layer": ["Input", "Conv1D (causal)", "BatchNorm", "Conv1D (causal)", "BatchNorm",
                      "GlobalAvgPool1D", "Dense", "Dropout", "Output"],
            "Shape / Detail": [
                f"(seq={p.get('seq_len',20)}, features=5)",
                f"filters={p.get('filters',64)}, kernel={p.get('kernel_size',3)}",
                "normalise activations",
                f"filters={p.get('filters',64)*2}, kernel={p.get('kernel_size',3)}",
                "normalise activations",
                "collapse time dimension → (batch, filters×2)",
                f"units={p.get('dense_units',32)}, relu",
                f"rate={p.get('dropout_rate',0.2)}",
                "1 unit, linear → predicted return"
            ]
        }
        st.dataframe(
            pd.DataFrame(arch_data),
            use_container_width=True, hide_index=True, height=350
        )

    else:
        # ── sklearn: show feature coefficients ───────────────────────────────
        st.markdown("### 🎯 Feature Coefficients")
        ema_col_active = f"ema_{st.session_state.active_params['ema_span']}"
        feature_names  = ['return', 'candle_range', 'candle_body', 'rolling_volatility', ema_col_active]
        coef_df = pd.DataFrame({
            'Feature':     feature_names,
            'Coefficient': model.coef_
        }).sort_values('Coefficient', key=abs, ascending=True)

        fig_coef = go.Figure(go.Bar(
            x=coef_df['Coefficient'],
            y=coef_df['Feature'],
            orientation='h',
            marker_color=['#2ecc71' if x > 0 else '#e74c3c' for x in coef_df['Coefficient']]
        ))
        fig_coef.update_layout(
            height=280,
            xaxis_title="Coefficient (scaled feature space)",
            margin=dict(t=10)
        )
        st.plotly_chart(fig_coef, use_container_width=True)
        st.caption("Green = bullish signal when feature is high · Red = bearish")

# ────────────────────────────────────────────────────────────────────────────
# TAB 4 — RESULTS & PREDICTIONS
# ────────────────────────────────────────────────────────────────────────────

with tab4:
    if not st.session_state.get('model_trained', False):
        st.warning("⚠️ Train the model first (sidebar → **▶️ Train & Predict**).")
        st.stop()

    df_test = st.session_state.df_test
    y_pred  = st.session_state.y_pred
    y_test  = st.session_state.y_test

    results_df = build_prediction_df(df_test, y_pred, y_test)

    # ── BIAS INDICATOR ───────────────────────────────────────────────────────

    st.subheader("🧭 Current Market Bias")

    bias = get_latest_bias(y_pred, threshold=bias_threshold, lookback=bias_lookback)

    bias_color = {"BULLISH": "#2ecc71", "BEARISH": "#e74c3c", "NEUTRAL": "#3498db"}
    bias_emoji = {"BULLISH": "📈",       "BEARISH": "📉",       "NEUTRAL": "➡️"}

    # Big centered bias display
    c1, c2, c3 = st.columns([1, 2, 1])
    with c2:
        st.markdown(
            f"<h1 style='color:{bias_color[bias]};text-align:center;letter-spacing:4px;'>"
            f"{bias_emoji[bias]} {bias}</h1>",
            unsafe_allow_html=True
        )

    avg_pred = np.mean(y_pred[-bias_lookback:]) * 100
    st.info(
        f"**Avg predicted return (last {bias_lookback} candles):** {avg_pred:+.3f}%  ·  "
        f"**Threshold:** ±{bias_threshold*100:.2f}%  ·  "
        f"**Forward window:** {st.session_state.active_params['forward_window']} candles"
    )

    st.markdown("---")

    fw = st.session_state.active_params["forward_window"]

    # ── CHART 1: CANDLESTICK + SHIFTED PREDICTION LINE ───────────────────────
    # The prediction line is shifted RIGHT by forward_window candles so it
    # visually lands at the candle it is actually predicting, not the signal candle.

    st.subheader(f"📊 Chart 1 — Candlestick + Where the Model Thinks Price Will Be")
    st.caption(
        f"🟠 Orange dashed line = predicted price, plotted **{fw} candle(s) ahead** of the signal. "
        f"It shows *where the model expected price to be* at each future point."
    )

    # Shift the predicted price line forward by fw candles in time
    times      = results_df['time'].values
    pred_price = results_df['predicted_price'].values

    # Build shifted time array: for each row i, the prediction is FOR candle i+fw
    # We can only do this where i+fw < len(times), so trim accordingly
    if len(times) > fw:
        shifted_times  = times[fw:]          # the future timestamps
        shifted_prices = pred_price[:-fw]    # predictions made fw steps earlier
    else:
        shifted_times  = times
        shifted_prices = pred_price

    fig_candles = go.Figure()

    fig_candles.add_trace(go.Candlestick(
        x=df_test['time'],
        open=df_test['open'], high=df_test['high'],
        low=df_test['low'],   close=df_test['close'],
        name='Actual OHLC',
        increasing_line_color='#2ecc71',
        decreasing_line_color='#e74c3c'
    ))

    fig_candles.add_trace(go.Scatter(
        x=shifted_times,
        y=shifted_prices,
        mode='lines',
        name=f'Predicted price (made {fw}c earlier)',
        line=dict(color='#f39c12', width=2, dash='dash'),
        hovertemplate='<b>Predicted</b>: $%{y:.2f}<br>(predicted %{customdata} candles ago)<extra></extra>',
        customdata=[fw] * len(shifted_times)
    ))

    # Add actual close line for easy visual comparison
    fig_candles.add_trace(go.Scatter(
        x=df_test['time'],
        y=df_test['close'],
        mode='lines',
        name='Actual Close',
        line=dict(color='#3498db', width=1.5),
        opacity=0.6,
        hovertemplate='<b>Actual Close</b>: $%{y:.2f}<extra></extra>'
    ))

    fig_candles.update_layout(
        title=f'MNQ · {st.session_state.active_params["model_type"]} · '
              f'{fw}-candle forecast (prediction shifted to target candle)',
        yaxis_title='Price ($)', xaxis_title='Time',
        height=520, hovermode='x unified',
        xaxis_rangeslider_visible=False,
        legend=dict(orientation='h', y=1.02)
    )
    st.plotly_chart(fig_candles, use_container_width=True)

    # ── CHART 2: ACTUAL vs PREDICTED RETURN (side by side) ───────────────────

    st.subheader("📊 Chart 2 — Actual Return vs Predicted Return per Candle")
    st.caption(
        "🔵 Blue = what actually happened · 🟠 Orange = what the model predicted. "
        "A good model tracks blue closely. Gaps = model error."
    )

    fig_ret = go.Figure()

    fig_ret.add_trace(go.Bar(
        x=results_df['time'],
        y=results_df['actual_return'] * 100,
        name='Actual Return',
        marker_color='#3498db',
        opacity=0.7,
        hovertemplate='<b>Actual</b>: %{y:+.3f}%<extra></extra>'
    ))

    fig_ret.add_trace(go.Scatter(
        x=results_df['time'],
        y=results_df['predicted_return'] * 100,
        mode='lines+markers',
        name='Predicted Return',
        line=dict(color='#f39c12', width=2),
        marker=dict(size=4),
        hovertemplate='<b>Predicted</b>: %{y:+.3f}%<extra></extra>'
    ))

    fig_ret.add_hline(y=0, line_dash='dot', line_color='gray')
    fig_ret.update_layout(
        title='Actual vs Predicted Forward Return (%)',
        yaxis_title=f'Return % ({fw}-candle forward)',
        xaxis_title='Signal Time',
        height=420, hovermode='x unified',
        barmode='overlay',
        legend=dict(orientation='h', y=1.02)
    )
    st.plotly_chart(fig_ret, use_container_width=True)

    # ── CHART 3: PREDICTION ERROR (SENTIMENT) ────────────────────────────────

    st.subheader("📊 Chart 3 — Prediction Error (Sentiment)")
    st.caption(
        "How wrong was the model on each candle? "
        "🟢 Green = model underestimated upside (too bearish). "
        "🔴 Red = model overestimated upside (too bullish)."
    )

    colors_sentiment = ['#2ecc71' if x > 0 else '#e74c3c' for x in results_df['sentiment']]
    fig_sent = go.Figure()
    fig_sent.add_trace(go.Bar(
        x=results_df['time'],
        y=results_df['sentiment'] * 100,
        name='Error (Actual − Predicted)',
        marker_color=colors_sentiment,
        hovertemplate='<b>Error</b>: %{y:+.3f}%<extra></extra>'
    ))
    fig_sent.add_hline(y=0, line_dash='dash', line_color='gray', annotation_text='Zero error')

    # Rolling average error line to show drift
    rolling_err = pd.Series(results_df['sentiment'].values).rolling(window=min(10, len(results_df))).mean() * 100
    fig_sent.add_trace(go.Scatter(
        x=results_df['time'],
        y=rolling_err,
        mode='lines',
        name='Rolling avg error (10c)',
        line=dict(color='white', width=2, dash='dot'),
        hovertemplate='<b>Rolling avg</b>: %{y:+.3f}%<extra></extra>'
    ))

    fig_sent.update_layout(
        title='Prediction Error per Candle (Actual − Predicted Return)',
        yaxis_title='Error (%)',
        xaxis_title='Time',
        height=360, hovermode='x unified', margin=dict(t=40),
        legend=dict(orientation='h', y=1.02)
    )
    st.plotly_chart(fig_sent, use_container_width=True)

    # ── PREDICTIONS TABLE ────────────────────────────────────────────────────

    st.subheader("📋 Detailed Predictions")

    display_df = results_df.copy()
    display_df['predicted_return'] = display_df['predicted_return'].map(lambda x: f"{x*100:+.3f}%")
    display_df['actual_return']    = display_df['actual_return'].map(lambda x: f"{x*100:+.3f}%")
    display_df['sentiment']        = display_df['sentiment'].map(lambda x: f"{x*100:+.3f}%")
    display_df['close']            = display_df['close'].map(lambda x: f"${x:.2f}")
    display_df['predicted_price']  = display_df['predicted_price'].map(lambda x: f"${x:.2f}")

    st.dataframe(display_df, use_container_width=True, height=480)

    # ── DOWNLOAD ─────────────────────────────────────────────────────────────

    st.subheader("⬇️ Export")

    # Add metadata columns to exported CSV
    export_df = results_df.copy()
    p = st.session_state.active_params
    export_df['model']           = p['model_type']
    export_df['forward_window']  = p['forward_window']
    export_df['train_ratio']     = p['train_ratio']
    export_df['ema_span']        = p['ema_span']
    export_df['vol_window']      = p['vol_window']

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    st.download_button(
        label="📥 Download Predictions CSV",
        data=export_df.to_csv(index=False),
        file_name=f"mnq_predictions_{ts}.csv",
        mime="text/csv",
        use_container_width=True
    )

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.caption(
    "⚠️ For educational and research purposes only. "
    "Not financial advice. Past performance ≠ future results. "
    "Built with Streamlit · Plotly · scikit-learn"
)
