"""
df_mlforecast.py
Production-ready MLForecast forecasting module.

This module provides three forecasting strategies for ML models:
1. One-step ahead forecasting (cross_validation with h=1: each forecast from real data)
2. Multi-step recursive forecasting (iterative predictions)
3. Multi-output direct forecasting (one model per horizon - via max_horizon)

Author: Dr. Pedram Jahangiry, Deep Forecasting course
Extended by Caleb Dissel (final project): the MULTI-MODEL API section near the bottom
runs several models in one rolling back-test, with prediction intervals.
Models: XGBoost, LightGBM, RandomForest, CatBoost (if available)
"""

from typing import Dict, List, Literal, Optional, Tuple, Union, Any
import pandas as pd
import numpy as np
from mlforecast import MLForecast
from mlforecast.target_transforms import Differences
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

# Try to import optional ML libraries. Not only ImportError: on a Mac without Homebrew's libomp,
# XGBoost raises XGBoostError and LightGBM raises OSError when they load.
try:
    from xgboost import XGBRegressor
    XGBOOST_AVAILABLE = True
except Exception:
    XGBOOST_AVAILABLE = False

try:
    from lightgbm import LGBMRegressor
    LIGHTGBM_AVAILABLE = True
except Exception:
    LIGHTGBM_AVAILABLE = False

try:
    from catboost import CatBoostRegressor
    CATBOOST_AVAILABLE = True
except Exception:
    CATBOOST_AVAILABLE = False


class MLForecastForecaster:
    """
    Production-ready forecaster using MLForecast with tree-based models.

    Supports XGBoost, LightGBM, RandomForest, CatBoost with three forecasting modes:
    - one_step: One-step ahead forecasting (cross_validation, h=1, step_size=1)
    - multi_step: Multi-step recursive forecasting (default MLForecast behavior)
    - multi_output: Multi-output direct forecasting (via max_horizon parameter)

    Parameters
    ----------
    model_type : str
        Type of model to use. Options: 'xgboost', 'lightgbm', 'random_forest',
        'catboost', 'linear'
    freq : str
        Frequency of the time series (e.g., 'MS', 'D', 'H')
    lags : list of int, optional
        List of lags to use as features (e.g., [1, 12])
    lag_transforms : dict, optional
        Dictionary of lag transformations (e.g., {'lag': [1], 'rolling_mean': 3})
    date_features : list, optional
        List of date features to extract (e.g., ['month', 'dayofweek'])
    target_transforms : list, optional
        List of target transformations (e.g., [Differences([1])])
    **model_params : dict
        Additional model-specific parameters
    """

    def __init__(
        self,
        model_type: Literal['xgboost', 'lightgbm', 'random_forest', 'catboost', 'linear'],
        freq: str = 'MS',
        lags: Optional[List[int]] = None,
        lag_transforms: Optional[Dict] = None,
        date_features: Optional[List[str]] = None,
        target_transforms: Optional[List] = None,
        **model_params
    ):
        self.model_type = model_type.lower()
        self.freq = freq
        self.lags = lags if lags is not None else [1, 12]
        self.lag_transforms = lag_transforms
        self.date_features = date_features if date_features is not None else []
        self.target_transforms = target_transforms if target_transforms is not None else []
        self.model_params = model_params
        self.mlf = None
        self._validate_model_type()

    def _validate_model_type(self) -> None:
        """Validate that the model type is supported and available."""
        if self.model_type == 'xgboost' and not XGBOOST_AVAILABLE:
            raise ImportError("XGBoost is not installed. Install with: pip install xgboost")
        elif self.model_type == 'lightgbm' and not LIGHTGBM_AVAILABLE:
            raise ImportError("LightGBM is not installed. Install with: pip install lightgbm")
        elif self.model_type == 'catboost' and not CATBOOST_AVAILABLE:
            raise ImportError("CatBoost is not installed. Install with: pip install catboost")

    def _create_model(self):
        """Create the ML model instance."""
        if self.model_type == 'xgboost':
            default_params = {
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'random_state': 42,
                'n_jobs': -1
            }
            default_params.update(self.model_params)
            return XGBRegressor(**default_params)

        elif self.model_type == 'lightgbm':
            default_params = {
                'n_estimators': 100,
                'max_depth': 6,
                'learning_rate': 0.1,
                'random_state': 42,
                'n_jobs': -1,
                'verbose': -1
            }
            default_params.update(self.model_params)
            return LGBMRegressor(**default_params)

        elif self.model_type == 'random_forest':
            default_params = {
                'n_estimators': 100,
                'max_depth': 10,
                'random_state': 42,
                'n_jobs': -1
            }
            default_params.update(self.model_params)
            return RandomForestRegressor(**default_params)

        elif self.model_type == 'catboost':
            default_params = {
                'iterations': 100,
                'depth': 6,
                'learning_rate': 0.1,
                'random_state': 42,
                'verbose': 0
            }
            default_params.update(self.model_params)
            return CatBoostRegressor(**default_params)

        elif self.model_type == 'linear':
            return LinearRegression(**self.model_params)

        else:
            raise ValueError(f"Unknown model_type: {self.model_type}")

    def _prepare_data(
        self,
        data: pd.DataFrame,
        target_col: str = 'y',
        date_col: str = 'ds',
        unique_id: str = 'series_1'
    ) -> pd.DataFrame:
        """
        Prepare data in MLForecast format.

        Parameters
        ----------
        data : pd.DataFrame
            Input dataframe
        target_col : str
            Name of target column
        date_col : str
            Name of date column
        unique_id : str
            Unique identifier for the series

        Returns
        -------
        pd.DataFrame
            Data in MLForecast format with columns [unique_id, ds, y]
        """
        df = data.copy()

        # Handle index as date column if needed
        if date_col not in df.columns and isinstance(df.index, pd.DatetimeIndex):
            df = df.reset_index()
            df = df.rename(columns={df.columns[0]: 'ds'})
        elif date_col in df.columns:
            df = df.rename(columns={date_col: 'ds'})

        # Rename target column
        if target_col in df.columns:
            df = df.rename(columns={target_col: 'y'})

        # Add unique_id
        df['unique_id'] = unique_id

        # Ensure correct column order
        df = df[['unique_id', 'ds', 'y']]

        # Ensure ds is datetime
        df['ds'] = pd.to_datetime(df['ds'])

        return df

    def one_step_forecast(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        target_col: str = 'y',
        date_col: str = 'ds',
        unique_id: str = 'series_1',
        refit: Union[bool, int] = False
    ) -> Dict[str, Union[pd.DataFrame, Dict[str, float]]]:
        """
        One-step ahead forecasting: every test period is forecast from the ACTUAL values before it.

        Runs MLForecast's cross_validation with h=1 and one window per test period (step_size=1), so
        each forecast is exactly one step ahead of real data and no forecast is ever fed back in.
        Same idea as the Nixtla walkthrough on the channel (Deep Forecasting 2027).

        refit=False (default): the model is trained once, on the training data, and then reused
            for every window. The lag features of each window are built from the real values.
        refit=True: the model is re-trained before every forecast (expanding window). Also one step
            ahead, but 12 test months means 12 trainings.
        refit=n (int): re-trained every n windows.

        Docs: https://nixtlaverse.nixtla.io/mlforecast/forecast.html#mlforecast-cross_validation

        Parameters
        ----------
        train_df : pd.DataFrame
            Training data
        test_df : pd.DataFrame
            Test data (its actual values are used as inputs for the later forecasts)
        target_col, date_col : str
            Names of the target and date columns
        unique_id : str
            Series identifier
        refit : bool or int
            See above.

        Returns
        -------
        dict
            'forecasts': DataFrame [unique_id, ds, y_true, y_pred]; 'metrics': MAE, RMSE, MAPE
        """
        train_long = self._prepare_data(train_df, target_col, date_col, unique_id)
        test_long = self._prepare_data(test_df, target_col, date_col, unique_id)
        full = pd.concat([train_long, test_long], ignore_index=True)

        mlf = MLForecast(
            models=[self._create_model()],
            freq=self.freq,
            lags=self.lags,
            lag_transforms=self.lag_transforms,
            date_features=self.date_features,
            target_transforms=self.target_transforms
        )
        cv = mlf.cross_validation(df=full, n_windows=len(test_long), h=1, step_size=1, refit=refit)

        # Columns other than these hold the model's forecasts
        pred_col = [c for c in cv.columns if c not in ('unique_id', 'ds', 'cutoff', 'y')][0]
        forecast_df = pd.DataFrame({
            'unique_id': unique_id,
            'ds': cv['ds'].values,
            'y_true': cv['y'].values,
            'y_pred': cv[pred_col].values,
        })
        metrics = evaluate_forecasts(forecast_df['y_true'].values, forecast_df['y_pred'].values)

        return {
            'forecasts': forecast_df,
            'metrics': metrics
        }

    def multi_step_forecast(
        self,
        train_df: pd.DataFrame,
        horizon: int,
        target_col: str = 'y',
        date_col: str = 'ds',
        unique_id: str = 'series_1',
        test_df: Optional[pd.DataFrame] = None
    ) -> Dict[str, Union[pd.DataFrame, Dict[str, float]]]:
        """
        Multi-step recursive forecasting.

        For each timestamp t:
        1. Predict using model
        2. Use previous predictions as input
        3. Iterate through entire horizon

        This simulates real deployment where future actuals are unknown.
        This is the DEFAULT MLForecast behavior when you call predict(h).

        Parameters
        ----------
        train_df : pd.DataFrame
            Training data
        horizon : int
            Forecast horizon
        target_col : str
            Name of target column
        date_col : str
            Name of date column
        unique_id : str
            Series identifier
        test_df : pd.DataFrame, optional
            Test data for metric calculation

        Returns
        -------
        dict
            Dictionary with keys:
            - 'forecasts': DataFrame with predictions
            - 'metrics': Dictionary with MAE, MAPE, RMSE (if test_df provided)
        """
        # Prepare data
        train_long = self._prepare_data(train_df, target_col, date_col, unique_id)

        # Create MLForecast model
        model = self._create_model()
        mlf = MLForecast(
            models=[model],
            freq=self.freq,
            lags=self.lags,
            lag_transforms=self.lag_transforms,
            date_features=self.date_features,
            target_transforms=self.target_transforms
        )

        # Fit model
        mlf.fit(df=train_long)

        # Recursive forecasting (default behavior)
        forecast = mlf.predict(h=horizon)

        # Extract predictions
        pred_col = forecast.columns[-1]
        forecast_df = forecast.copy()
        forecast_df = forecast_df.rename(columns={pred_col: 'y_pred'})

        # Calculate metrics if test data provided
        metrics = None
        if test_df is not None:
            test_long = self._prepare_data(test_df, target_col, date_col, unique_id)

            # Merge with actuals
            forecast_df = forecast_df.merge(
                test_long[['ds', 'y']],
                on='ds',
                how='left'
            )
            forecast_df = forecast_df.rename(columns={'y': 'y_true'})

            # Calculate metrics
            actuals = forecast_df['y_true'].values
            predictions = forecast_df['y_pred'].values

            # Only calculate where we have actuals
            mask = ~pd.isna(actuals)
            if mask.sum() > 0:
                errors = actuals[mask] - predictions[mask]
                metrics = {
                    'mae': float(np.mean(np.abs(errors))),
                    'rmse': float(np.sqrt(np.mean(errors ** 2))),
                    'mape': float(np.mean(np.abs(errors / actuals[mask])) * 100) if np.all(actuals[mask] != 0) else np.nan
                }

        return {
            'forecasts': forecast_df,
            'metrics': metrics
        }

    def multi_output_forecast(
        self,
        train_df: pd.DataFrame,
        horizon: int,
        target_col: str = 'y',
        date_col: str = 'ds',
        unique_id: str = 'series_1',
        test_df: Optional[pd.DataFrame] = None
    ) -> Dict[str, Union[pd.DataFrame, Dict[str, float]]]:
        """
        Multi-output direct forecasting (one model per horizon).

        Trains H separate models, each specialized to predict t+k horizon directly.
        This is implemented via MLForecast's max_horizon parameter.

        Advantages:
        - No error accumulation (each step predicted independently)
        - Better accuracy for longer horizons

        Disadvantages:
        - More training time (H models vs 1)
        - Requires more data

        Parameters
        ----------
        train_df : pd.DataFrame
            Training data
        horizon : int
            Forecast horizon
        target_col : str
            Name of target column
        date_col : str
            Name of date column
        unique_id : str
            Series identifier
        test_df : pd.DataFrame, optional
            Test data for metric calculation

        Returns
        -------
        dict
            Dictionary with keys:
            - 'forecasts': DataFrame with predictions
            - 'metrics': Dictionary with MAE, MAPE, RMSE (if test_df provided)
        """
        # Prepare data
        train_long = self._prepare_data(train_df, target_col, date_col, unique_id)

        # Create MLForecast model
        model = self._create_model()
        mlf = MLForecast(
            models=[model],
            freq=self.freq,
            lags=self.lags,
            lag_transforms=self.lag_transforms,
            date_features=self.date_features,
            target_transforms=self.target_transforms
        )

        # Fit with max_horizon to train one model per step
        mlf.fit(df=train_long, max_horizon=horizon)

        # Predict using direct strategy
        forecast = mlf.predict(h=horizon)

        # Extract predictions
        pred_col = forecast.columns[-1]
        forecast_df = forecast.copy()
        forecast_df = forecast_df.rename(columns={pred_col: 'y_pred'})

        # Calculate metrics if test data provided
        metrics = None
        if test_df is not None:
            test_long = self._prepare_data(test_df, target_col, date_col, unique_id)

            # Merge with actuals
            forecast_df = forecast_df.merge(
                test_long[['ds', 'y']],
                on='ds',
                how='left'
            )
            forecast_df = forecast_df.rename(columns={'y': 'y_true'})

            # Calculate metrics
            actuals = forecast_df['y_true'].values
            predictions = forecast_df['y_pred'].values

            # Only calculate where we have actuals
            mask = ~pd.isna(actuals)
            if mask.sum() > 0:
                errors = actuals[mask] - predictions[mask]
                metrics = {
                    'mae': float(np.mean(np.abs(errors))),
                    'rmse': float(np.sqrt(np.mean(errors ** 2))),
                    'mape': float(np.mean(np.abs(errors / actuals[mask])) * 100) if np.all(actuals[mask] != 0) else np.nan
                }

        return {
            'forecasts': forecast_df,
            'metrics': metrics
        }


def train_test_split_ts(
    data: pd.DataFrame,
    test_size: Union[int, float] = 0.2,
    target_col: str = 'y'
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split time series data into train and test sets.

    Parameters
    ----------
    data : pd.DataFrame
        Time series data
    test_size : int or float
        If int, number of observations for test set
        If float, proportion of data for test set
    target_col : str
        Name of target column

    Returns
    -------
    tuple
        (train_df, test_df)
    """
    if isinstance(test_size, float):
        test_size = int(len(data) * test_size)

    train_df = data.iloc[:-test_size].copy()
    test_df = data.iloc[-test_size:].copy()

    return train_df, test_df


def evaluate_forecasts(
    y_true: np.ndarray,
    y_pred: np.ndarray
) -> Dict[str, float]:
    """
    Calculate forecast evaluation metrics.

    Parameters
    ----------
    y_true : np.ndarray
        Actual values
    y_pred : np.ndarray
        Predicted values

    Returns
    -------
    dict
        Dictionary with MAE, MAPE, RMSE
    """
    errors = y_true - y_pred

    metrics = {
        'mae': float(np.mean(np.abs(errors))),
        'rmse': float(np.sqrt(np.mean(errors ** 2))),
        'mape': float(np.mean(np.abs(errors / y_true)) * 100) if np.all(y_true != 0) else np.nan
    }

    return metrics


# =============================================================================
# MULTI-MODEL API (added for the final project)
# -----------------------------------------------------------------------------
# Several ML models in one MLForecast object share ONE feature table (lags,
# rolling means, calendar features), so the comparison between them is fair:
# only the learning algorithm changes.
# =============================================================================

from mlforecast.lag_transforms import RollingMean
from mlforecast.target_transforms import LocalStandardScaler
from mlforecast.utils import PredictionIntervals
from sklearn.linear_model import Ridge

ML_MODELS = {
    "lightgbm": {
        "label": "LightGBM", "alias": "LightGBM",
        "docs": "https://lightgbm.readthedocs.io/en/stable/pythonapi/lightgbm.LGBMRegressor.html",
        "about": "Gradient-boosted trees grown leaf-wise: fast and usually the strongest tree model on lag features.",
        "available": LIGHTGBM_AVAILABLE,
    },
    "xgboost": {
        "label": "XGBoost", "alias": "XGBoost",
        "docs": "https://xgboost.readthedocs.io/en/stable/python/python_api.html#xgboost.XGBRegressor",
        "about": "Gradient-boosted trees grown level-wise, with regularisation on the leaves.",
        "available": XGBOOST_AVAILABLE,
    },
    "random_forest": {
        "label": "Random Forest", "alias": "RandomForest",
        "docs": "https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestRegressor.html",
        "about": "Averages many deep trees fit on bootstrap samples. Can't extrapolate a trend on its own, "
                 "which is why differencing the target matters for it.",
        "available": True,
    },
    "ridge": {
        "label": "Ridge regression", "alias": "Ridge",
        "docs": "https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html",
        "about": "A linear autoregression on the lag features with an L2 penalty: an AR model fit by ML tooling.",
        "available": True,
    },
}

MLF_DOCS = "https://nixtlaverse.nixtla.io/mlforecast/index.html"


def build_ml_models(selected: List[str], n_estimators: int = 300, learning_rate: float = 0.05,
                    max_depth: int = 6, seed: int = 42) -> Dict[str, Any]:
    """Model objects keyed by the column name they will get in the results.

    min_child_samples / min_samples_leaf are kept small because a monthly series often has under
    200 training rows, and LightGBM's default (20 rows per leaf) would barely let it split.
    """
    models: Dict[str, Any] = {}
    for key in selected:
        if key not in ML_MODELS:
            raise ValueError(f"Unknown MLForecast model '{key}'. Options: {list(ML_MODELS)}")
        if not ML_MODELS[key]["available"]:
            continue  # e.g. XGBoost without OpenMP on a Mac: skip it rather than crash
        alias = ML_MODELS[key]["alias"]
        if key == "lightgbm":
            models[alias] = LGBMRegressor(n_estimators=n_estimators, learning_rate=learning_rate,
                                          max_depth=max_depth, num_leaves=31, min_child_samples=5,
                                          random_state=seed, verbose=-1, n_jobs=1)
        elif key == "xgboost":
            models[alias] = XGBRegressor(n_estimators=n_estimators, learning_rate=learning_rate,
                                         max_depth=max_depth, random_state=seed, n_jobs=1)
        elif key == "random_forest":
            models[alias] = RandomForestRegressor(n_estimators=n_estimators, max_depth=None,
                                                  min_samples_leaf=2, random_state=seed, n_jobs=1)
        elif key == "ridge":
            models[alias] = Ridge(alpha=1.0)
    return models


def default_date_features(freq: str) -> List[str]:
    """Calendar features that make sense for the data's frequency (pandas DatetimeIndex attributes)."""
    if freq.startswith("W") or freq in ("MS", "M", "ME"):
        return ["month"]
    if freq in ("D", "B"):
        return ["dayofweek", "month"]
    if freq == "h":
        return ["hour", "dayofweek"]
    if freq in ("QS", "Q", "QE"):
        return ["quarter"]
    return []


def build_feature_spec(
    season_length: int,
    freq: str,
    n_lags: Optional[int] = None,
    rolling_windows: Optional[List[int]] = None,
    use_date_features: bool = True,
    differencing: str = "first",
    scale: bool = False,
) -> Dict[str, Any]:
    """A plain-dict description of the features (easy to save in the JSON config and show in the UI).

    differencing:
      'none'     model the level directly (trees then can't follow a trend outside the training range)
      'first'    model the change from last period: y_t - y_{t-1}
      'seasonal' model the change from one season ago: y_t - y_{t-s}
      'both'     first and seasonal difference
    """
    sl = max(int(season_length), 1)
    if n_lags is None:
        n_lags = min(sl, 12) if sl > 1 else 6
    lags = list(range(1, n_lags + 1))
    if sl > 1 and sl not in lags:
        lags.append(sl)  # the 'same period last season' lag carries the seasonality
    if rolling_windows is None:
        rolling_windows = [w for w in sorted({3, sl}) if w > 1] if sl <= 24 else [4, 13]
    return {
        "lags": lags,
        "rolling_windows": rolling_windows,
        "date_features": default_date_features(freq) if use_date_features else [],
        "differencing": differencing,
        "scale": scale,
        "season_length": sl,
    }


def _features_from_spec(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Build FRESH transform objects from the spec. Target transforms keep state (the differences
    they removed), so each MLForecast object must get its own instances."""
    sl = spec["season_length"]
    diffs = {"none": [], "first": [1], "seasonal": [sl] if sl > 1 else [1],
             "both": [1, sl] if sl > 1 else [1]}[spec["differencing"]]
    target_transforms = [Differences(diffs)] if diffs else []
    if spec.get("scale"):
        target_transforms.append(LocalStandardScaler())
    lag_transforms = {1: [RollingMean(window_size=w) for w in spec["rolling_windows"]]} if spec["rolling_windows"] else None
    return {
        "lags": spec["lags"],
        "lag_transforms": lag_transforms,
        "date_features": spec["date_features"],
        "target_transforms": target_transforms,
    }


def make_mlforecast(models: Dict[str, Any], freq: str, spec: Dict[str, Any]) -> MLForecast:
    """One MLForecast object holding all the ML models and the shared feature recipe."""
    return MLForecast(models=models, freq=freq, **_features_from_spec(spec))


def cross_validate_ml(
    df: pd.DataFrame,
    models: Dict[str, Any],
    freq: str,
    spec: Dict[str, Any],
    h: int,
    n_windows: int,
    step_size: int,
    strategy: str = "recursive",
    level: Optional[List[int]] = None,
    refit: Union[bool, int] = True,
) -> Tuple[pd.DataFrame, List[str]]:
    """Rolling-origin back-test of every ML model on the same windows as StatsForecast.

    strategy='recursive': one model predicts t+1 and its forecast is fed back in as a lag (MLForecast's default).
    strategy='direct':    max_horizon=h trains h separate models, one per step ahead (multi-output).

    Intervals are conformal: MLForecast holds back extra windows inside each training set, measures
    the model's errors there, and uses those error quantiles as the band. If the training set is too
    short for that, we retry without intervals and return a note.

    Docs: https://nixtlaverse.nixtla.io/mlforecast/docs/how-to-guides/prediction_intervals.html
    """
    notes: List[str] = []
    kwargs = dict(df=df, n_windows=n_windows, h=h, step_size=step_size, refit=refit)
    if strategy == "direct":
        kwargs["max_horizon"] = h
    if level:
        try:
            cv = make_mlforecast(models, freq, spec).cross_validation(
                **kwargs, prediction_intervals=PredictionIntervals(n_windows=2, h=h), level=level)
            return cv, notes
        except Exception as e:  # mostly "not enough data to calibrate the intervals"
            notes.append(f"MLForecast intervals skipped ({str(e).splitlines()[0][:120]}). "
                         "Point forecasts are still scored.")
    cv = make_mlforecast(models, freq, spec).cross_validation(**kwargs)
    return cv, notes


def forecast_ml(
    df: pd.DataFrame,
    models: Dict[str, Any],
    freq: str,
    spec: Dict[str, Any],
    h: int,
    strategy: str = "recursive",
    level: Optional[List[int]] = None,
) -> Tuple[pd.DataFrame, Optional[pd.DataFrame], List[str]]:
    """Fit on ALL the data and forecast h periods ahead. Returns (forecasts, fitted, notes).

    Fitted values (for residual diagnostics) are only defined for the recursive strategy:
    the direct strategy has h different models, so there's no single in-sample fit.
    """
    notes: List[str] = []
    fit_kwargs: Dict[str, Any] = {"max_horizon": h} if strategy == "direct" else {"fitted": True}
    mlf = make_mlforecast(models, freq, spec)
    use_level = level
    if level:
        try:
            mlf.fit(df, prediction_intervals=PredictionIntervals(n_windows=2, h=h), **fit_kwargs)
        except Exception as e:
            notes.append(f"MLForecast intervals skipped ({str(e).splitlines()[0][:120]}).")
            mlf = make_mlforecast(models, freq, spec)
            mlf.fit(df, **fit_kwargs)
            use_level = None
    else:
        mlf.fit(df, **fit_kwargs)
    fc = mlf.predict(h=h, level=use_level)
    fitted = mlf.forecast_fitted_values() if strategy != "direct" else None
    return fc, fitted, notes


# Example usage functions
def example_one_step():
    """Example of one-step ahead forecasting with RandomForest."""
    # Load sample data
    data = pd.DataFrame({
        'ds': pd.date_range('2020-01-01', periods=144, freq='MS'),
        'y': np.random.randn(144).cumsum() + 100
    })

    # Split data
    train, test = train_test_split_ts(data, test_size=12)

    # Create forecaster
    forecaster = MLForecastForecaster(
        model_type='random_forest',
        freq='MS',
        lags=[1, 12],
        target_transforms=[Differences([1])],
        n_estimators=200,
        random_state=42
    )

    # One-step ahead forecast
    results = forecaster.one_step_forecast(train, test)

    print("One-step Ahead Forecasting Results (Random Forest):")
    print(f"MAE: {results['metrics']['mae']:.2f}")
    print(f"RMSE: {results['metrics']['rmse']:.2f}")
    print(f"MAPE: {results['metrics']['mape']:.2f}%")

    return results


def example_multi_step():
    """Example of multi-step recursive forecasting with XGBoost."""
    if not XGBOOST_AVAILABLE:
        print("XGBoost not available. Using RandomForest instead.")
        model_type = 'random_forest'
    else:
        model_type = 'xgboost'

    # Load sample data
    data = pd.DataFrame({
        'ds': pd.date_range('2020-01-01', periods=144, freq='MS'),
        'y': np.random.randn(144).cumsum() + 100
    })

    # Split data
    train, test = train_test_split_ts(data, test_size=12)

    # Create forecaster
    forecaster = MLForecastForecaster(
        model_type=model_type,
        freq='MS',
        lags=[1, 12],
        target_transforms=[Differences([1])],
        n_estimators=100,
        random_state=42
    )

    # Multi-step forecast
    results = forecaster.multi_step_forecast(
        train,
        horizon=12,
        test_df=test
    )

    print(f"Multi-step Recursive Forecasting Results ({model_type.upper()}):")
    print(f"MAE: {results['metrics']['mae']:.2f}")
    print(f"RMSE: {results['metrics']['rmse']:.2f}")
    print(f"MAPE: {results['metrics']['mape']:.2f}%")

    return results


def example_multi_output():
    """Example of multi-output direct forecasting with LightGBM."""
    if not LIGHTGBM_AVAILABLE:
        print("LightGBM not available. Using RandomForest instead.")
        model_type = 'random_forest'
    else:
        model_type = 'lightgbm'

    # Load sample data
    data = pd.DataFrame({
        'ds': pd.date_range('2020-01-01', periods=144, freq='MS'),
        'y': np.random.randn(144).cumsum() + 100
    })

    # Split data
    train, test = train_test_split_ts(data, test_size=12)

    # Create forecaster
    forecaster = MLForecastForecaster(
        model_type=model_type,
        freq='MS',
        lags=[1, 12],
        target_transforms=[Differences([1])],
        n_estimators=100,
        random_state=42
    )

    # Multi-output direct forecast
    results = forecaster.multi_output_forecast(
        train,
        horizon=12,
        test_df=test
    )

    print(f"Multi-output Direct Forecasting Results ({model_type.upper()}):")
    print(f"MAE: {results['metrics']['mae']:.2f}")
    print(f"RMSE: {results['metrics']['rmse']:.2f}")
    print(f"MAPE: {results['metrics']['mape']:.2f}%")

    return results


if __name__ == "__main__":
    print("="*80)
    print("MLForecast Forecasting Module - Examples")
    print("="*80)

    print("\n1. One-Step Ahead Forecasting:")
    print("-" * 80)
    example_one_step()

    print("\n2. Multi-Step Recursive Forecasting:")
    print("-" * 80)
    example_multi_step()

    print("\n3. Multi-Output Direct Forecasting:")
    print("-" * 80)
    example_multi_output()
