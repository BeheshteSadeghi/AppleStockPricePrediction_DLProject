import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error
from sklearn.preprocessing import MinMaxScaler


ROOT = Path(__file__).resolve().parent


def read_open(filename):
    data = pd.read_csv(ROOT / filename, parse_dates=['Date']).sort_values('Date')
    return data['Open'].to_numpy(dtype=float)


def windows(values, size):
    blocks = np.lib.stride_tricks.sliding_window_view(values.ravel(), size + 1)
    return blocks[:, :-1, None].copy(), blocks[:, -1].copy()


def main():
    parser = argparse.ArgumentParser(description='Backtest recurrent models on historical AAPL opens.')
    parser.add_argument('--epochs', type=int, default=12)
    parser.add_argument('--baseline-only', action='store_true')
    args = parser.parse_args()
    historic = read_open('AAPL.xls')
    holdout = read_open('AAPL - Jan2018.xls')
    print(f'January 2018 observations: {len(holdout)}')
    print(f'Previous trading day MAE: {mean_absolute_error(holdout, np.r_[historic[-1], holdout[:-1]]):.3f}')
    if args.baseline_only:
        return
    if args.epochs < 1:
        parser.error('--epochs must be positive')

    from tensorflow import keras

    keras.utils.set_random_seed(42)
    window = 20
    scaler = MinMaxScaler().fit(historic.reshape(-1, 1))
    train_x, train_y = windows(scaler.transform(historic.reshape(-1, 1)), window)
    context = np.r_[historic[-window:], holdout]
    test_x, _ = windows(scaler.transform(context.reshape(-1, 1)), window)
    for layer in (keras.layers.SimpleRNN, keras.layers.LSTM):
        model = keras.Sequential([keras.Input((window, 1)), layer(32), keras.layers.Dense(1)])
        model.compile(optimizer='adam', loss='mse')
        model.fit(train_x, train_y, epochs=args.epochs, batch_size=32, shuffle=False, verbose=0)
        prediction = scaler.inverse_transform(model.predict(test_x, verbose=0)).ravel()
        print(f'{layer.__name__} MAE: {mean_absolute_error(holdout, prediction):.3f}')


if __name__ == '__main__':
    main()
