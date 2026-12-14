"""
Google TimesFM 3 as an AutoGluon time-series model, so it races against Chronos-Bolt, Chronos-2, ETS ...
on the same backtest and can join AutoGluon's weighted ensemble.

TimesFM 3 is zero-shot: nothing is trained on your data, it reads the history and forecasts.
Columns known in the future (forecast.covariates, e.g. price or holiday) are passed as
"past-future covariates", which TimesFM 3 supports natively.
Weights: google/timesfm-3.0-pytorch (downloaded once to the Hugging Face cache, ~1.3 GB).
Needs the optional extra:  uv sync --extra timeseries
"""
import numpy as np
import pandas as pd
from autogluon.timeseries import TimeSeriesDataFrame
from autogluon.timeseries.models.abstract import AbstractTimeSeriesModel

CHECKPOINT = "google/timesfm-3.0-pytorch"
LEVELS = np.round(np.arange(0.1, 1.0, 0.1), 1)   # the 9 quantiles TimesFM 3 outputs
_forecaster = None                               # loaded once per process (takes a few seconds)


def forecaster():
    global _forecaster
    if _forecaster is None:
        import timesfm
        # batches of 32: ~1.75x faster than the default 4 on CPU; 64 gained nothing and needs more memory
        _forecaster = timesfm.TimesFM3Forecaster.from_pretrained(CHECKPOINT, per_core_batch_size=32)
    return _forecaster


def _clean(values) -> np.ndarray:
    s = pd.Series(values, dtype=float).interpolate(limit_direction="both")
    return s.fillna(0.0).to_numpy(dtype=np.float32)


class TimesFM3Model(AbstractTimeSeriesModel):
    """Zero-shot TimesFM 3. Hyperparameters: max_context (default 1024 steps of history).
    On Kaggle Store Sales (300 series), 512 / 1024 / 2048 days gave the same accuracy (RMSLE 0.401-0.403)
    while 1024 was 1.7x faster than 2048 and needs less memory; 1024 still covers ~3 yearly cycles of daily data."""

    def __init__(self, name: str = None, **kwargs):
        super().__init__(name=name or "TimesFM3", **kwargs)

    def _get_default_hyperparameters(self) -> dict:
        return {"max_context": 1024}

    @property
    def allowed_hyperparameters(self) -> list:
        return super().allowed_hyperparameters + ["max_context"]

    def _fit(self, train_data, val_data=None, time_limit=None, **kwargs) -> None:
        pass   # zero-shot: nothing to learn

    def _more_tags(self) -> dict:
        return {"allow_nan": True, "can_use_train_data": False, "can_use_val_data": False}

    def _predict(self, data: TimeSeriesDataFrame, known_covariates: TimeSeriesDataFrame = None,
                 **kwargs) -> TimeSeriesDataFrame:
        ctx = int(self.get_hyperparameter("max_context"))
        covs = list(self.covariate_metadata.known_covariates_real)
        contexts, future_covs, ids = [], [], []
        for item_id, g in data.groupby(level="item_id", sort=False):
            y = _clean(g[self.target].values)[-ctx:]
            contexts.append(y)
            ids.append(item_id)
            if covs and known_covariates is not None:
                past = np.stack([_clean(g[c].values)[-len(y):] for c in covs])
                fut = known_covariates.loc[item_id]
                future = np.stack([_clean(fut[c].values) for c in covs])
                future_covs.append(np.concatenate([past, future], axis=1))
        outputs = forecaster().predict_batch(
            contexts, horizon=self.prediction_length,
            past_future_covariates=future_covs if future_covs else None, return_quantiles=True)
        rows = []
        for out in outputs:
            q = np.asarray(out.quantiles)                       # (horizon, 9)
            block = {"mean": np.asarray(out.forecast)}
            for level in self.quantile_levels:                  # any level AutoGluon asks for
                block[str(level)] = np.array([np.interp(level, LEVELS, row) for row in q])
            rows.append(pd.DataFrame(block))
        df = pd.concat(rows, ignore_index=True)
        df.index = self.get_forecast_horizon_index(data)
        return TimeSeriesDataFrame(df)
