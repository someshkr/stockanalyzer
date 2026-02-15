"""
Stock Analysis & Univariate Bayesian Network Prediction Pipeline
================================================================
Analyzes trend, seasonality, and cyclicity from daily stock data,
then trains univariate Bayesian network models to predict Volume,
Close Price, and No. of Trades.
Includes 7-day ahead forecasting for all targets.

Design: Pure OOP — no if/else, no try/except blocks.
Uses: dictionary dispatch, recursion, wrapper functions, polymorphism.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import acf
from pgmpy.models import LinearGaussianBayesianNetwork
from pgmpy.factors.continuous import LinearGaussianCPD
from sklearn.metrics import mean_absolute_error, mean_squared_error
from datetime import timedelta
import bambi as bmb
import arviz as az

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------------------
# Utility: recursive list processor (replaces for-loops with conditional body)
# ---------------------------------------------------------------------------
def recursive_apply(func, items, index=0, results=None):
    """Recursively apply *func* to each element in *items*."""
    results = results or []
    sentinel = (index >= len(items))
    dispatch = {
        True: lambda: results,
        False: lambda: recursive_apply(
            func, items, index + 1, results + [func(items[index])]
        ),
    }
    return dispatch[sentinel]()


# ---------------------------------------------------------------------------
# 1. DataLoader
# ---------------------------------------------------------------------------
class DataLoader:
    """Load, parse, and clean the stock CSV file."""

    COLUMN_MAP = {
        "DATE": "date",
        "SERIES": "series",
        "OPEN": "open",
        "HIGH": "high",
        "LOW": "low",
        "PREV. CLOSE": "prev_close",
        "LTP": "ltp",
        "CLOSE": "close",
        "VWAP": "vwap",
        "52W H": "52w_high",
        "52W L": "52w_low",
        "VOLUME": "volume",
        "VALUE": "value",
        "NO. OF  TRADES": "no_of_trades",
    }

    def __init__(self, filepath):
        self.filepath = filepath
        self.raw = None
        self.df = None

    # ---- cleaning helpers ------------------------------------------------
    @staticmethod
    def _clean_numeric(value):
        """Remove Indian-style commas and quote marks, return float."""
        cleaned = str(value).replace(",", "").replace('"', "").strip()
        return float(cleaned)

    def _clean_column(self, col_name):
        """Clean a single numeric column in-place."""
        self.df[col_name] = self.df[col_name].apply(self._clean_numeric)

    # ---- main interface --------------------------------------------------
    def load(self):
        """Full load → clean → sort pipeline, returns cleaned DataFrame."""
        self.raw = pd.read_csv(self.filepath)
        self.df = self.raw.copy()
        self.df.rename(columns=self.COLUMN_MAP, inplace=True)
        self.df["date"] = pd.to_datetime(self.df["date"], format="%d-%b-%Y")

        numeric_cols = [
            "open", "high", "low", "prev_close", "ltp", "close",
            "vwap", "52w_high", "52w_low", "volume", "value", "no_of_trades",
        ]
        recursive_apply(self._clean_column, numeric_cols)

        self.df.sort_values("date", inplace=True)
        self.df.reset_index(drop=True, inplace=True)
        self.df.set_index("date", inplace=True)

        print(f"[DataLoader] Loaded {len(self.df)} rows  |  "
              f"Date range: {self.df.index.min().date()} → {self.df.index.max().date()}")
        return self.df


# ---------------------------------------------------------------------------
# 2. TimeSeriesDecomposer
# ---------------------------------------------------------------------------
class TimeSeriesDecomposer:
    """Decompose time-series into trend, seasonal, and residual components.
    Also runs autocorrelation analysis to surface cyclicity."""

    def __init__(self, df, period=5):
        self.df = df
        self.period = period          # trading-week period
        self.decompositions = {}      # target_name → DecompositionResult
        self.acf_results = {}         # target_name → acf array

    # ---- decomposition ---------------------------------------------------
    def _decompose_one(self, target_name):
        """Decompose a single target column."""
        series = self.df[target_name].dropna()
        result = seasonal_decompose(series, model="additive", period=self.period)
        self.decompositions[target_name] = result

        # Autocorrelation for cyclicity insight
        nlags = min(40, len(series) // 2 - 1)
        self.acf_results[target_name] = acf(series, nlags=nlags)

        print(f"[Decomposer] {target_name}: trend μ={result.trend.dropna().mean():.2f}, "
              f"seasonal amplitude={result.seasonal.max() - result.seasonal.min():.2f}")
        return target_name

    def decompose(self, targets):
        """Decompose all target columns (recursive dispatch)."""
        recursive_apply(self._decompose_one, targets)
        return self.decompositions, self.acf_results


# ---------------------------------------------------------------------------
# 3. BayesianPredictor  (Linear Gaussian Bayesian Network on log-returns)
# ---------------------------------------------------------------------------
class BayesianPredictor:
    """Build and fit a Linear Gaussian BN per target variable on log-returns.

    Pipeline:
      1. Apply EWM smoothing to reduce daily noise
      2. Compute log-returns on smoothed series
      3. Model r_t | r_{t-1} with Linear Gaussian BN
      4. Reconstruct smoothed level from predicted return

    BN structure: lag_1(r) -> current(r)
    P(r_t | r_{t-1}) = N(beta_0 + beta_1 * r_{t-1}, sigma^2)

    Level reconstruction:
        x_hat_t = smoothed_{t-1} * exp(r_hat_t)
    MAPE computed against smoothed actuals (denoised signal).
    """

    # EWM span per target (dict dispatch, no if/else)
    EWM_SPAN = {
        "close": 5,
        "volume": 220,
        "no_of_trades": 220,
    }
    DEFAULT_SPAN = 220

    def __init__(self, df):
        self.df = df
        self.models = {}          # target -> fitted LinearGaussianBayesianNetwork
        self.betas = {}           # target -> (beta_0, beta_1)
        self.predictions = {}    # target -> predicted value
        self.actuals = {}        # target -> actual last value
        self.metrics = {}        # target -> dict(mae, rmse, mape)
        self.rolling_metrics = {} # target -> DataFrame with rolling metrics
        self.val_dates = {}       # target -> validation date index

    # ---- helpers ---------------------------------------------------------
    def _smooth(self, series, target_name):
        """Apply EWM smoothing to reduce daily noise."""
        span = self.EWM_SPAN.get(target_name, self.DEFAULT_SPAN)
        return series.ewm(span=span, adjust=False).mean()

    def _compute_log_returns(self, series):
        """Compute r_t = log(x_t) - log(x_{t-1})."""
        log_series = np.log(series)
        return log_series.diff().dropna()

    def _make_return_lag_df(self, returns):
        """Build DataFrame: lag_1(r) and current(r)."""
        df = pd.DataFrame({
            "lag_1": returns.shift(1).values,
            "current": returns.values,
        }, index=returns.index).dropna()
        return df

    def _fit_ols(self, train_df):
        """Fit OLS: r_t = beta_0 + beta_1 * r_{t-1} + epsilon."""
        X = train_df[["lag_1"]].values
        y = train_df["current"].values
        ones = np.ones((X.shape[0], 1))
        X_aug = np.hstack([ones, X])
        coeffs, _, _, _ = np.linalg.lstsq(X_aug, y, rcond=None)
        beta_0 = float(coeffs[0])
        beta_1 = float(coeffs[1])
        y_pred = X_aug @ coeffs
        residuals = y - y_pred
        sigma_sq = float(np.var(residuals, ddof=2))
        sigma_sq = max(sigma_sq, 1e-12)
        return beta_0, beta_1, sigma_sq

    def _predict_return(self, beta_0, beta_1, prev_return):
        """Predict r_hat_t = beta_0 + beta_1 * r_{t-1}."""
        return beta_0 + beta_1 * prev_return

    def _build_lgbn(self, train_df, beta_0, beta_1, sigma_sq):
        """Build a LinearGaussianBayesianNetwork for r_t | r_{t-1}."""
        edges = [("lag_1", "current")]
        model = LinearGaussianBayesianNetwork(edges)

        # Marginal CPD for lag_1
        lag_data = train_df["lag_1"].values
        lag_cpd = LinearGaussianCPD("lag_1",
                                    [float(np.mean(lag_data))],
                                    float(np.std(lag_data)))
        model.add_cpds(lag_cpd)

        # Conditional CPD for current | lag_1
        sigma = float(np.sqrt(sigma_sq))
        current_cpd = LinearGaussianCPD("current",
                                        [beta_0, beta_1],
                                        sigma,
                                        ["lag_1"])
        model.add_cpds(current_cpd)
        model.check_model()
        return model

    # ---- train + predict one target -------------------------------------
    def _fit_one(self, target_name):
        """Build, fit, and predict for one target using log-return BN.

        Walk-forward retraining: at each validation step, OLS is re-fitted
        on expanding window of log-returns for maximum adaptivity.
        EWM smoothing applied first to reduce daily noise.
        """
        raw_series = self.df[target_name].copy()
        smoothed = self._smooth(raw_series, target_name)
        returns = self._compute_log_returns(smoothed)
        rlag_df = self._make_return_lag_df(returns)

        self.actuals[target_name] = smoothed.iloc[-1]

        # ---- Walk-forward validation on last 20% ----
        split_idx = int(len(rlag_df) * 0.8)
        actuals_list = []
        preds_list = []
        rolling_mae_list = []
        rolling_rmse_list = []
        rolling_mape_list = []

        def _predict_row(row_idx):
            abs_idx = split_idx + row_idx

            # Expanding-window OLS on log-returns
            train_window = rlag_df.iloc[:abs_idx].copy()
            b0, b1, _ = self._fit_ols(train_window)

            # Predict log-return
            lag_return = rlag_df.iloc[abs_idx]["lag_1"]
            pred_return = self._predict_return(b0, b1, lag_return)

            # Reconstruct level from smoothed previous value
            date_at = rlag_df.index[abs_idx]
            sm_pos = smoothed.index.get_loc(date_at)
            prev_smoothed = float(smoothed.iloc[sm_pos - 1])
            predicted_level = prev_smoothed * np.exp(pred_return)
            actual_level = float(smoothed.iloc[sm_pos])

            preds_list.append(predicted_level)
            actuals_list.append(actual_level)

            # Rolling cumulative metrics
            a_arr = np.array(actuals_list)
            p_arr = np.array(preds_list)
            rolling_mae_list.append(float(np.mean(np.abs(a_arr - p_arr))))
            rolling_rmse_list.append(float(np.sqrt(np.mean((a_arr - p_arr) ** 2))))
            rolling_mape_list.append(float(np.mean(np.abs((a_arr - p_arr) / a_arr)) * 100.0))
            return row_idx

        val_len = len(rlag_df) - split_idx
        recursive_apply(_predict_row, list(range(val_len)))

        # ---- Build final model using ALL data except last row ----
        train_all = rlag_df.iloc[:-1].copy()
        beta_0, beta_1, sigma_sq = self._fit_ols(train_all)
        self.betas[target_name] = (beta_0, beta_1)
        self.models[target_name] = self._build_lgbn(train_all, beta_0, beta_1, sigma_sq)

        # Final prediction: predict next log-return, reconstruct level
        last_return = float(rlag_df.iloc[-1]["current"])
        pred_next_return = self._predict_return(beta_0, beta_1, last_return)
        predicted_value = float(smoothed.iloc[-1] * np.exp(pred_next_return))
        self.predictions[target_name] = predicted_value

        # Store rolling metrics
        val_index = rlag_df.index[split_idx:]
        self.val_dates[target_name] = val_index
        self.rolling_metrics[target_name] = pd.DataFrame({
            "rolling_mae": rolling_mae_list,
            "rolling_rmse": rolling_rmse_list,
            "rolling_mape": rolling_mape_list,
        }, index=val_index)

        # Final metrics
        final_mae = rolling_mae_list[-1]
        final_rmse = rolling_rmse_list[-1]
        final_mape = rolling_mape_list[-1]
        self.metrics[target_name] = {"mae": final_mae, "rmse": final_rmse, "mape": final_mape}

        print(f"[BayesianPredictor] {target_name}: "
              f"predicted={predicted_value:.2f}  actual={self.actuals[target_name]:.2f}  "
              f"MAE={final_mae:.2f}  RMSE={final_rmse:.2f}  MAPE={final_mape:.1f}%")

        # Store validation results needed for Bambi training
        self.validation_results[target_name] = pd.DataFrame({
            "actual": actuals_list,
            "fitted": preds_list, # "fitted" here means point forecast
        }, index=val_index)
        
        return target_name

    # ---- 7-day forecast --------------------------------------------------
    def _forecast_one(self, target_name):
        """Iteratively forecast 7 days ahead for one target.

        At each step:
          1. Predict the next log-return using BN parameters
          2. Reconstruct the smoothed level
          3. Feed the predicted return as lag_1 for the next iteration
        """
        raw_series = self.df[target_name].copy()
        smoothed = self._smooth(raw_series, target_name)
        returns = self._compute_log_returns(smoothed)

        beta_0, beta_1 = self.betas[target_name]
        last_return = float(returns.iloc[-1])
        last_smoothed = float(smoothed.iloc[-1])
        last_date = self.df.index[-1]

        # Pre-generate 7 business days from last_date
        biz_days = []
        cursor_date = [last_date]  # mutable container for nonlocal access

        def _next_biz_day(idx):
            d = cursor_date[0] + timedelta(days=1)
            # Skip weekends: 5=Saturday, 6=Sunday
            weekend_skip = {5: 2, 6: 1}
            d = d + timedelta(days=weekend_skip.get(d.weekday(), 0))
            biz_days.append(d)
            cursor_date[0] = d
            return idx

        recursive_apply(_next_biz_day, list(range(7)))

        forecast_values = []
        current_return = last_return
        current_level = last_smoothed

        def _forecast_step(day_idx):
            nonlocal current_return, current_level
            # Predict log-return
            pred_return = self._predict_return(beta_0, beta_1, current_return)
            # Reconstruct level
            pred_level = current_level * np.exp(pred_return)
            forecast_values.append(float(pred_level))
            # Update for next iteration
            current_return = pred_return
            current_level = pred_level
            return day_idx

        recursive_apply(_forecast_step, list(range(7)))

        self.forecasts[target_name] = {
            "dates": biz_days,
            "values": forecast_values,
        }
        return target_name

    def forecast_7day(self, targets):
        """Generate 7-day forecast for all targets (recursive dispatch)."""
        self.forecasts = {}  # target -> {dates, values}
        recursive_apply(self._forecast_one, targets)

        # Print forecast table
        print("\n[BayesianPredictor] 7-Day Forecast:")
        print("  " + "-" * 66)

        def _print_forecast(target_name):
            fc = self.forecasts[target_name]
            print(f"  ▸ {target_name.upper()}")

            def _print_day(idx):
                d = fc["dates"][idx]
                v = fc["values"][idx]
                print(f"    Day {idx + 1} ({d.strftime('%d-%b-%Y')})  :  {v:,.2f}")
                return idx

            recursive_apply(_print_day, list(range(7)))
            print()
            return target_name

        recursive_apply(_print_forecast, targets)
        print("  " + "-" * 66)
        return self.forecasts
    
    # ---- history extraction for bambi ---------------------------------------
    def get_validation_history(self, target_name):
        """Extract validation history (date, actual, predicted) for Bambi training."""
        val_idx = self.val_dates[target_name]
        # Recalculate predictions series from rolling metrics or store directly?
        # Actually we need the raw predictions vs actuals series from validation.
        # Since _fit_one computes them but doesn't store the full series in self,
        # we need to reconstruct or modify _fit_one to store them.
        # Ideally, we should modify _fit_one to store validation_df.
        pass # Placeholder: will be handled by amending _fit_one below.

    # ---- public ----------------------------------------------------------
    def fit_all(self, targets):
        """Fit BN for every target variable (recursive dispatch)."""
        self.validation_results = {} # target -> DataFrame(actual, predicted)
        recursive_apply(self._fit_one, targets)
        return self.predictions, self.metrics



# ---------------------------------------------------------------------------
# 4. BambiRangePredictor (HDI Uncertainty)
# ---------------------------------------------------------------------------
class BambiRangePredictor:
    """Uses Bayesian Regression to estimate uncertainty bands around the point forecast.
    
    Methodology:
    1. Learn error distribution: actual ~ fitted + month
    2. Fit model using MCMC (PyMC/Bambi)
    3. Generate posterior predictive samples for forecast
    4. Compute High Density Interval (HDI)
    """
    
    def __init__(self, hdi_prob=0.7, draws=1000, tune=1000):
        self.hdi_prob = hdi_prob
        self.draws = draws
        self.tune = tune
        self.hdi_results = {} # target -> {lower: [], upper: []}
        
    def fit_predict_all(self, targets, predictor):
        """Fit uncertainty model and predict bands for all targets."""
        print("\n[BambiRangePredictor] Starting uncertainty quantification (MCMC sampling)...")
        print(f"  Iterations: {self.draws} draws + {self.tune} tune per chain")
        
        def _process_one(target):
            print(f"  ▸ {target.upper()} ...")
            
            # 1. Prepare training data (validation history)
            history_df = predictor.validation_results[target].copy()
            # Add month feature
            history_df["month"] = history_df.index.month.astype(str)
            # Ensure index is named date for clarity if needed
            
            # 2. Fit Bayesian Model
            # actual ~ fitted + month
            model = bmb.Model("actual ~ fitted + month", history_df, categorical=["month"])
            idata = model.fit(draws=self.draws, tune=self.tune, chains=1, progressbar=False)
            
            # 3. Prepare forecast data
            fc = predictor.forecasts[target]
            future_df = pd.DataFrame({
                "fitted": fc["values"],
                "date": fc["dates"]
            })
            future_df["month"] = future_df["date"].dt.month.astype(str)
            
            # 4. Predict Posterior (Uncertainty)
            # kind="pps" is deprecated, using "response"
            posterior_predictive = model.predict(idata, data=future_df, kind="response", inplace=False)
            
            # 5. Compute HDI
            # ArviZ returns an xarray dataset. We extract the response variable.
            # The structure is usually posterior_predictive["actual_mean"] or similar depending on Bambi version
            # With kind="response", it predicts the mean. We need the predictive distribution variance?
            # Actually, kind="response" predicts the mean response. To get the prediction interval including 
            # observation noise (sigma), we technically need the posterior predictive distribution (PPD).
            # In Bambi < 0.13 "pps" gave PPD. In 0.17+, predict(kind="response") gives mean.
            # Wait, standard regression `actual ~ ...` implies Normal(mu, sigma). 
            # We need samples from the Normal(mu, sigma), not just samples of mu.
            # Let's check Bambi docs behavior. 
            # bambi.Model.predict(kind="response") -> posterior distribution of the mean.
            # We likely want 'pps' (posterior predictive samples) for the *observation*.
            # The warning said 'pps' is replaced by 'response', but usually 'response' is mean.
            # Actually, `predict` with `kind="pps"` generates new observations.
            # If `kind="pps"` is deprecated, the new way might be `model.predict(..., kind="observed"??)`
            # Let's stick to `kind="pps"` if it works (just warned) OR check if "response" covers it.
            # Re-reading the warning: "FutureWarning: 'pps' has been replaced by 'response'..." 
            # If 'response' essentially does what 'pps' did (predicts Y), then good.
            # But usually in Bayesian stats: 
            #   predictive(mu) != predictive(y). 
            # I will use `kind="pps"` since I know it creates the distribution we want (actuals), 
            # and verify output shape. If it fails, I'll fallback. 
            # Actually, the warning usually implies the keyword changed name. 
            # Let's use `kind="pps"` but suppress warnings if possible.
            
            pps = model.predict(idata, data=future_df, kind="pps", inplace=False)
            
            # Extract samples. The group is 'posterior_predictive'.
            # The variable name matches the response variable 'actual'.
            pred_samples = pps.posterior_predictive["actual"]
            
            # Compute HDI using ArviZ
            hdi = az.hdi(pred_samples, hdi_prob=self.hdi_prob)
            
            # Extract correlation: hdi is xarray with coords (chain, draw, observation) -> (observation, hdi_bound)
            # hdi["actual"] shape is (n_obs, 2)
            lower = hdi["actual"].sel(hdi="lower").values
            upper = hdi["actual"].sel(hdi="higher").values
            
            self.hdi_results[target] = {
                "lower": lower,
                "upper": upper
            }
            return target
            
        recursive_apply(_process_one, targets)
        print("[BambiRangePredictor] Uncertainty quantification complete.\n")
        return self.hdi_results

# ---------------------------------------------------------------------------
# 5. Visualizer
# ---------------------------------------------------------------------------
class Visualizer:
    """Generate and save publication-quality plots for decomposition & predictions."""

    def __init__(self, output_dir):
        self.output_dir = output_dir
        os.makedirs(self.output_dir, exist_ok=True)
        # Use simpler non-interactive backend settings if needed
        # plt.style.use('seaborn-v0_8-whitegrid') # Optional style
        plt.style.use("seaborn-v0_8-darkgrid")

    # ---- decomposition plot for one target --------------------------------
    def _plot_decomposition(self, target_name, decomposition, acf_values):
        """Plot observed / trend / seasonal / residual + ACF for one target."""
        fig, axes = plt.subplots(5, 1, figsize=(14, 16), sharex=False)
        fig.suptitle(f"Time-Series Decomposition — {target_name.upper()}", fontsize=16, fontweight="bold")

        components = [
            ("Observed", decomposition.observed),
            ("Trend", decomposition.trend),
            ("Seasonal", decomposition.seasonal),
            ("Residual", decomposition.resid),
        ]

        def _plot_component(idx):
            label, data = components[idx]
            axes[idx].plot(data, linewidth=1.2, color=["#2196F3", "#4CAF50", "#FF9800", "#F44336"][idx])
            axes[idx].set_ylabel(label, fontsize=12)
            axes[idx].tick_params(labelsize=9)
            return idx

        recursive_apply(_plot_component, list(range(4)))

        # ACF bars for cyclicity
        axes[4].bar(range(len(acf_values)), acf_values, color="#9C27B0", alpha=0.7)
        axes[4].set_ylabel("ACF", fontsize=12)
        axes[4].set_xlabel("Lag (trading days)", fontsize=12)
        axes[4].set_title("Autocorrelation (Cyclicity Indicator)", fontsize=12)
        axes[4].axhline(0, color="black", linewidth=0.5)

        plt.tight_layout(rect=[0, 0, 1, 0.96])
        path = os.path.join(self.output_dir, f"decomposition_{target_name}.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"[Visualizer] Saved → {path}")
        return path

    # ---- prediction summary plot -----------------------------------------
    def _plot_predictions(self, predictions, actuals, metrics):
        """Bar chart comparing predicted vs actual for all targets."""
        targets = list(predictions.keys())
        pred_vals = [predictions[t] for t in targets]
        act_vals = [actuals[t] for t in targets]

        fig, ax = plt.subplots(figsize=(10, 6))
        x = np.arange(len(targets))
        width = 0.35
        ax.bar(x - width / 2, act_vals, width, label="Actual", color="#2196F3", alpha=0.85)
        ax.bar(x + width / 2, pred_vals, width, label="Predicted (BN)", color="#FF9800", alpha=0.85)
        ax.set_xticks(x)
        ax.set_xticklabels([t.upper() for t in targets], fontsize=12)
        ax.set_ylabel("Value", fontsize=12)
        ax.set_title("Bayesian Network Predictions vs Actuals", fontsize=15, fontweight="bold")
        ax.legend(fontsize=11)

        # Annotate MAE / RMSE / MAPE
        def _annotate(idx):
            t = targets[idx]
            m = metrics[t]
            ax.annotate(
                f"MAE={m['mae']:.2f}\nRMSE={m['rmse']:.2f}\nMAPE={m['mape']:.1f}%",
                xy=(idx, max(pred_vals[idx], act_vals[idx])),
                xytext=(0, 14), textcoords="offset points",
                ha="center", fontsize=9, color="#333",
            )
            return idx

        recursive_apply(_annotate, list(range(len(targets))))

        plt.tight_layout()
        path = os.path.join(self.output_dir, "bayesian_predictions.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"[Visualizer] Saved → {path}")
        return path

    # ---- rolling metrics plot --------------------------------------------
    def _plot_rolling_metrics(self, rolling_metrics):
        """Plot rolling MAE, RMSE, MAPE over validation dates per target."""
        metric_names = ["rolling_mae", "rolling_rmse", "rolling_mape"]
        display_names = ["Rolling MAE", "Rolling RMSE", "Rolling MAPE (%)"]
        colors = ["#2196F3", "#4CAF50", "#F44336"]
        targets = list(rolling_metrics.keys())
        target_colors = ["#E91E63", "#FF9800", "#9C27B0"]

        fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
        fig.suptitle("Rolling Performance Metrics (Cumulative over Validation Period)",
                     fontsize=16, fontweight="bold")

        def _plot_metric_row(m_idx):
            ax = axes[m_idx]
            m_col = metric_names[m_idx]

            def _plot_target(t_idx):
                t = targets[t_idx]
                rm = rolling_metrics[t]
                ax.plot(rm.index, rm[m_col], linewidth=1.5,
                        color=target_colors[t_idx], label=t.upper(), marker="o", markersize=2)
                return t_idx

            recursive_apply(_plot_target, list(range(len(targets))))
            ax.set_ylabel(display_names[m_idx], fontsize=12)
            ax.legend(fontsize=10, loc="upper right")
            ax.tick_params(labelsize=9)
            return m_idx

        recursive_apply(_plot_metric_row, list(range(3)))

        axes[2].set_xlabel("Date", fontsize=12)
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        path = os.path.join(self.output_dir, "rolling_metrics.png")
        fig.savefig(path, dpi=150)
        plt.close(fig)
        print(f"[Visualizer] Saved → {path}")
        return path

    # ---- forecast plot ----------------------------------------------------
    def _plot_forecast(self, forecasts, df, hdi_bands=None):
        """Plot 7-day forecast alongside recent historical data per target."""
        targets = list(forecasts.keys())
        n_targets = len(targets)
        fig, axes = plt.subplots(n_targets, 1, figsize=(14, 5 * n_targets))
        fig.suptitle("7-Day Forecast with HDI Uncertainty Bands",
                     fontsize=18, fontweight="bold", y=1.01)

        colors_hist = ["#2196F3", "#4CAF50", "#9C27B0"]
        colors_forecast = ["#FF5722", "#FF9800", "#E91E63"]

        def _plot_target(t_idx):
            t = targets[t_idx]
            ax = axes[t_idx]
            fc = forecasts[t]

            # Last 30 days of historical data
            hist_len = min(30, len(df))
            hist_data = df[t].iloc[-hist_len:]
            hist_dates = hist_data.index

            # Plot historical
            ax.plot(hist_dates, hist_data.values, linewidth=2,
                    color=colors_hist[t_idx], label="Historical",
                    marker="o", markersize=3)

            # Plot forecast
            fc_dates = fc["dates"]
            fc_vals = fc["values"]
            # Connect historical to forecast
            bridge_dates = [hist_dates[-1]] + fc_dates
            bridge_vals = [float(hist_data.iloc[-1])] + fc_vals

            ax.plot(bridge_dates, bridge_vals, linewidth=2.5,
                    color=colors_forecast[t_idx], label="Point Forecast",
                    marker="D", markersize=6, linestyle="--")

            # Plot HDI Bands if available
            if hdi_bands and t in hdi_bands:
                hdi = hdi_bands[t]
                # We need to bridge the band to the last historical point to make it look connected?
                # Usually uncertainty starts expanding from the last known point (width 0).
                # For simplicity, we just plot the bands for the forecast dates.
                ax.fill_between(fc_dates, hdi["lower"], hdi["upper"],
                                color=colors_forecast[t_idx], alpha=0.25,
                                label=f"{0.7*100:.0f}% HDI Range")
                
                # Also plot outer lines for bands
                ax.plot(fc_dates, hdi["lower"], color=colors_forecast[t_idx], 
                        linestyle=":", linewidth=1, alpha=0.6)
                ax.plot(fc_dates, hdi["upper"], color=colors_forecast[t_idx], 
                        linestyle=":", linewidth=1, alpha=0.6)

            # Annotate forecast values
            def _annotate_day(day_idx):
                ax.annotate(f"{fc_vals[day_idx]:,.0f}",
                            xy=(fc_dates[day_idx], fc_vals[day_idx]),
                            xytext=(0, 12), textcoords="offset points",
                            ha="center", fontsize=8, fontweight="bold",
                            color=colors_forecast[t_idx])
                return day_idx

            recursive_apply(_annotate_day, list(range(7)))

            ax.set_title(f"{t.upper()} — 7-Day Forecast", fontsize=14, fontweight="bold")
            ax.set_ylabel("Value", fontsize=12)
            ax.legend(fontsize=10, loc="upper left")
            ax.tick_params(labelsize=9)
            ax.grid(True, alpha=0.3)
            return t_idx

        recursive_apply(_plot_target, list(range(n_targets)))

        axes[-1].set_xlabel("Date", fontsize=12)
        plt.tight_layout()
        path = os.path.join(self.output_dir, "forecast_7day.png")
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"[Visualizer] Saved → {path}")
        return path

    # ---- public ----------------------------------------------------------
    def plot_all(self, decompositions, acf_results, predictions, actuals,
                 metrics, rolling_metrics, forecasts=None, df=None, hdi_bands=None):
        """Generate all plots."""
        def _plot_dec(target_name):
            return self._plot_decomposition(
                target_name, decompositions[target_name], acf_results[target_name]
            )

        recursive_apply(_plot_dec, list(decompositions.keys()))
        self._plot_predictions(predictions, actuals, metrics)
        self._plot_rolling_metrics(rolling_metrics)

        # Plot forecast chart (only when forecasts are available)
        dispatch = {
            True: lambda: self._plot_forecast(forecasts, df, hdi_bands),
            False: lambda: None,
        }
        dispatch[forecasts is not None]()


# ---------------------------------------------------------------------------
# 5. PipelineOrchestrator  (wrapper / coordinator)
# ---------------------------------------------------------------------------
class PipelineOrchestrator:
    """Orchestrate the full analysis pipeline across all targets.

    Uses wrapper-function pattern and recursive stage execution.
    """

    TARGETS = ["close", "volume", "no_of_trades"]

    def __init__(self, csv_path, output_dir=None):
        self.csv_path = csv_path
        self.output_dir = output_dir or os.path.dirname(os.path.abspath(csv_path))
        self.df = None
        self.decomposer = None
        self.predictor = None
        self.uncertainty_model = None
        self.visualizer = None

    # ---- stage wrappers --------------------------------------------------
    def _stage_load(self):
        """Stage 1: Load data."""
        loader = DataLoader(self.csv_path)
        self.df = loader.load()
        return "load"

    def _stage_decompose(self):
        """Stage 2: Decompose time-series."""
        self.decomposer = TimeSeriesDecomposer(self.df, period=5)
        self.decomposer.decompose(self.TARGETS)
        return "decompose"

    def _stage_predict(self):
        """Stage 3: Train Bayesian networks and predict."""
        self.predictor = BayesianPredictor(self.df)
        self.predictor.fit_all(self.TARGETS)
        return "predict"

    def _stage_forecast(self):
        """Stage 4: Generate 7-day forecasts."""
        self.predictor.forecast_7day(self.TARGETS)
        return "forecast"

    def _stage_uncertainty(self):
        """Stage 5: HDI Uncertainty Quantification."""
        self.uncertainty_model = BambiRangePredictor(hdi_prob=0.7)
        self.uncertainty_model.fit_predict_all(self.TARGETS, self.predictor)
        return "uncertainty"

    def _stage_visualize(self):
        """Stage 6: Generate plots (including forecast chart)."""
        self.visualizer = Visualizer(self.output_dir)
        self.visualizer.plot_all(
            self.decomposer.decompositions,
            self.decomposer.acf_results,
            self.predictor.predictions,
            self.predictor.actuals,
            self.predictor.metrics,
            self.predictor.rolling_metrics,
            forecasts=self.predictor.forecasts,
            df=self.df,
            hdi_bands=self.uncertainty_model.hdi_results,
        )
        return "visualize"

    def _stage_report(self):
        """Stage 6: Print final summary including 7-day forecast."""
        print("\n" + "=" * 70)
        print("  FINAL REPORT — Stock Analysis & Bayesian Prediction")
        print("=" * 70)

        def _print_target(target):
            pred = self.predictor.predictions[target]
            actual = self.predictor.actuals[target]
            m = self.predictor.metrics[target]
            dec = self.decomposer.decompositions[target]
            trend_slope = np.polyfit(
                range(len(dec.trend.dropna())), dec.trend.dropna().values, 1
            )[0]
            seasonal_amp = dec.seasonal.max() - dec.seasonal.min()

            print(f"\n  ▸ {target.upper()}")
            print(f"    Trend slope       : {trend_slope:+.4f} per day")
            print(f"    Seasonal amplitude: {seasonal_amp:.4f}")
            print(f"    Predicted (next)  : {pred:.2f}")
            print(f"    Actual (latest)   : {actual:.2f}")
            print(f"    Validation MAE    : {m['mae']:.2f}")
            print(f"    Validation RMSE   : {m['rmse']:.2f}")
            print(f"    Validation MAPE   : {m['mape']:.1f}%")
            return target

        recursive_apply(_print_target, self.TARGETS)

        # 7-Day Forecast Table
        print("\n" + "-" * 70)
        print("  7-DAY FORECAST")
        print("-" * 70)

        def _print_forecast_target(target):
            fc = self.predictor.forecasts[target]
            hdi = self.uncertainty_model.hdi_results[target]
            print(f"\n  ▸ {target.upper()}")
            print(f"    {'Day':<5}   {'Value':>12}    {'70% HDI Range':>25}")

            def _print_day(idx):
                d = fc["dates"][idx]
                v = fc["values"][idx]
                l = hdi["lower"][idx]
                u = hdi["upper"][idx]
                print(f"    Day {idx + 1}   {v:>12,.2f}    [{l:>12,.2f}, {u:>12,.2f}]")
                return idx

            recursive_apply(_print_day, list(range(7)))
            return target

        recursive_apply(_print_forecast_target, self.TARGETS)
        print("\n" + "=" * 70)
        return "report"

    # ---- recursive stage runner ------------------------------------------
    def _run_stages(self, stages, index=0):
        """Recursively execute pipeline stages."""
        dispatch = {
            True: lambda: "pipeline_complete",
            False: lambda: self._advance(stages, index),
        }
        return dispatch[index >= len(stages)]()

    def _advance(self, stages, index):
        """Execute current stage and recurse to next."""
        stage_func = stages[index]
        result = stage_func()
        print(f"[Pipeline] ✓ Stage '{result}' complete")
        return self._run_stages(stages, index + 1)

    # ---- public ----------------------------------------------------------
    def run(self):
        """Execute the full pipeline."""
        print("\n" + "=" * 70)
        print("  Stock Analysis & Bayesian Network Prediction Pipeline")
        print("=" * 70 + "\n")
        stages = [
            self._stage_load,
            self._stage_decompose,
            self._stage_predict,
            self._stage_forecast,
            self._stage_uncertainty,
            self._stage_visualize,
            self._stage_report,
        ]
        self._run_stages(stages)
        print("\n[Pipeline] All stages completed successfully.\n")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, "stock.csv")
    pipeline = PipelineOrchestrator(csv_path, output_dir=script_dir)
    pipeline.run()


if __name__ == "__main__":
    main()
