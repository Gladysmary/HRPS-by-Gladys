"""Forecasting models, all with the same fit/predict interface (class diagram, Figure 3.5).

    model.fit(Y, exog=None)   Y: wide DataFrame, months x series (revenue > 0)
    model.predict(horizon)    -> DataFrame, future months x series (revenue)

Statistical models (seasonal naive, Holt-Winters, SARIMA) are fitted to each series on its own.
Random Forest and XGBoost are GLOBAL models: one model is trained on all series together,
using the direct strategy (see features.py).
If a model cannot be fitted to a series, its forecast for that series is NaN and the model
is then not considered for that series.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

from engine.features import build_rows

SEED = 42
SARIMA_CANDIDATES = [(0, 1), (1, 1), (1, 0)]   # (p, q) pairs tried; lowest AIC is kept


def future_index(Y, horizon):
    return pd.date_range(Y.index[-1] + pd.DateOffset(months=1), periods=horizon, freq="MS")


class Forecaster:
    name = "base"

    def fit(self, Y, exog=None):
        self.Y = Y
        self.exog = exog
        return self

    def predict(self, horizon=12):
        raise NotImplementedError


class SeasonalNaive(Forecaster):
    """Baseline: the forecast for a month is the value in the same month a year earlier."""
    name = "Seasonal naive"

    def predict(self, horizon=12):
        last_year = self.Y.values[-12:]
        rows = [last_year[(h - 1) % 12] for h in range(1, horizon + 1)]
        return pd.DataFrame(rows, index=future_index(self.Y, horizon), columns=self.Y.columns)


class _LocalLogModel(Forecaster):
    """Fits a statistical model to log revenue of each series separately."""

    def fit(self, Y, exog=None):
        super().fit(Y, exog)
        self.fitted = {}
        for col in Y.columns:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self.fitted[col] = self._fit_one(np.log(Y[col].values))
            except Exception:              # a model that cannot be fitted is skipped for this series
                self.fitted[col] = None
        return self

    def predict(self, horizon=12):
        out = {}
        for col, res in self.fitted.items():
            if res is None:
                out[col] = np.full(horizon, np.nan)
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f = np.exp(np.asarray(res.forecast(horizon)))
            out[col] = f if np.all(np.isfinite(f)) else np.full(horizon, np.nan)
        return pd.DataFrame(out, index=future_index(self.Y, horizon))[list(self.Y.columns)]


class HoltWinters(_LocalLogModel):
    """Holt-Winters: damped additive trend + additive seasonality (period 12) on log revenue."""
    name = "Holt-Winters"

    def _fit_one(self, log_y):
        return ExponentialSmoothing(log_y, trend="add", damped_trend=True, seasonal="add",
                                    seasonal_periods=12, initialization_method="estimated").fit()


class Sarima(_LocalLogModel):
    """SARIMA(p,1,q)(0,1,1)12 on log revenue; (p,q) chosen by AIC from SARIMA_CANDIDATES."""
    name = "SARIMA"

    def fit(self, Y, exog=None):
        self.orders = {}
        return super().fit(Y, exog)

    def _fit_one(self, log_y):
        best = None
        for p, q in SARIMA_CANDIDATES:
            try:
                res = SARIMAX(log_y, order=(p, 1, q), seasonal_order=(0, 1, 1, 12)).fit(disp=False)
            except Exception:
                continue
            if np.isfinite(res.aic) and (best is None or res.aic < best.aic):
                best = res
        if best is None:
            raise ValueError("no SARIMA candidate could be fitted")
        return best


class _GlobalML(Forecaster):
    """Global direct-strategy model: one regressor for all series and all horizons."""

    def make_regressor(self):
        raise NotImplementedError

    def fit(self, Y, exog=None, horizon=12):
        super().fit(Y, exog)
        X, target, _ = build_rows(Y, exog, horizon=horizon)
        self.columns = list(X.columns)
        self.reg = self.make_regressor().fit(X.values, target)
        return self

    def predict(self, horizon=12):
        X, _, info = build_rows(self.Y, self.exog, horizon=horizon, origin="last")
        change = self.reg.predict(X[self.columns].values)
        last = self.Y.iloc[-1]
        info = info.assign(value=last[info["_series"]].values * np.exp(change))
        out = info.pivot(index="h", columns="_series", values="value")[list(self.Y.columns)]
        out.index = future_index(self.Y, horizon)
        out.columns.name = None
        return out


class RandomForest(_GlobalML):
    name = "Random Forest"

    def make_regressor(self):
        return RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)


class XGBoost(_GlobalML):
    name = "XGBoost"

    def make_regressor(self):
        return XGBRegressor(n_estimators=400, max_depth=4, learning_rate=0.04,
                            random_state=SEED, n_jobs=4, verbosity=0)


ALL_MODELS = [SeasonalNaive, HoltWinters, Sarima, RandomForest, XGBoost]
BASELINE = SeasonalNaive.name
