"""Compare weather-based power prediction models on a chronological holdout."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import joblib
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline


ROOT = Path(__file__).resolve().parent
TIME = 'Time(year-month-day h:m:s)'
TARGET = 'Power (MW)'


def evaluate(source):
    frame = pd.read_csv(source)
    frame[TIME] = pd.to_datetime(frame[TIME], errors='coerce')
    frame[TARGET] = pd.to_numeric(frame[TARGET], errors='coerce')
    frame = frame.dropna(subset=[TIME, TARGET]).sort_values(TIME)
    timestamps = frame[TIME].drop_duplicates().sort_values().reset_index(drop=True)
    cutoff = timestamps.iloc[int(len(timestamps) * .8)]
    train = frame[frame[TIME] < cutoff]
    test = frame[frame[TIME] >= cutoff]
    features = frame.columns.drop([TIME, TARGET])
    x_train = train[features].apply(pd.to_numeric, errors='coerce')
    x_test = test[features].apply(pd.to_numeric, errors='coerce')
    informative = x_train.columns[x_train.notna().any()]
    x_train, x_test = x_train[informative], x_test[informative]
    models = {
        'mean_baseline': DummyRegressor(strategy='mean'),
        'linear_regression': LinearRegression(),
        'hist_gradient_boosting': HistGradientBoostingRegressor(max_iter=100, random_state=42),
    }
    results = {'train_rows': len(train), 'test_rows': len(test), 'cutoff': str(cutoff),
               'train_end': str(train[TIME].max()), 'test_end': str(test[TIME].max()),
               'features': list(informative), 'models': {}}
    assert train[TIME].max() < test[TIME].min()
    for name, model in models.items():
        pipeline = make_pipeline(SimpleImputer(strategy='median'), model)
        pipeline.fit(x_train, train[TARGET])
        predictions = pipeline.predict(x_test)
        results['models'][name] = {
            'mae_mw': float(mean_absolute_error(test[TARGET], predictions)),
            'rmse_mw': float(np.sqrt(mean_squared_error(test[TARGET], predictions))),
            'r2': float(r2_score(test[TARGET], predictions)),
        }
        if name == 'hist_gradient_boosting':
            artifacts = ROOT / 'artifacts'
            artifacts.mkdir(exist_ok=True)
            kind = source.stem.split('_')[1]
            joblib.dump({'model': pipeline, 'features': list(informative)}, artifacts / f'{kind}.joblib')
            errors = pd.DataFrame({'month': test[TIME].dt.strftime('%Y-%m'),
                                   'actual_mw': test[TARGET].to_numpy(), 'predicted_mw': predictions})
            errors['absolute_error_mw'] = (errors.actual_mw - errors.predicted_mw).abs()
            results['monthly_errors'] = errors.groupby('month').agg(
                observations=('actual_mw', 'size'), mae_mw=('absolute_error_mw', 'mean'),
                actual_mean_mw=('actual_mw', 'mean'), predicted_mean_mw=('predicted_mw', 'mean')).reset_index().to_dict('records')
            results['feature_ranges'] = {column: {'min': float(x_train[column].min()), 'max': float(x_train[column].max()),
                                                 'median': float(x_train[column].median())} for column in informative}
    return results


if __name__ == '__main__':
    results = {kind: evaluate(ROOT / 'data' / f'combined_{kind}_data.csv') for kind in ('solar', 'wind')}
    (ROOT / 'evaluation.json').write_text(json.dumps(results, indent=2) + '\n')
    print(json.dumps(results, indent=2))
