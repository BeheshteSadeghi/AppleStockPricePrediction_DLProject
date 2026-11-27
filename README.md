# AAPL Opening Price Backtest

Compares recurrent networks and a previous-day baseline on a fixed chronological stock-price holdout.

[Run the project](#quick-start) · [Verification](#verification) · [Files](#repository-map)

| | |
| --- | --- |
| Stack | TensorFlow · scikit-learn · Python |
| Entry point | [`compare_models.py`](compare_models.py) |
| Focus | lstm · recurrent-neural-networks · backtesting · time-series |

## How it works

`Earlier prices → train-only scaling → sliding windows → SimpleRNN and LSTM → January 2018 holdout`

## Quick start

```sh
python -m pip install -r requirements.txt
python compare_models.py
```

Use `--baseline-only` for a quick check or `--epochs 1` to exercise both networks. The recurrent models train from scratch on the earlier data. Scaling is fit on that training period. Each holdout prediction uses the 20 most recent observed opens before the target day.

Both bundled files use plain CSV text despite the `.xls` extensions. [Apple Stock Price Prediction.ipynb](Apple%20Stock%20Price%20Prediction.ipynb) preserves the original exploration. The runnable experiment uses separate training and test data and does not require saved model artifacts.

## Verification

The held-out 20 observations give a previous-day MAE of 1.484. Both networks completed a one-epoch smoke run.

## Repository map

| Path | Purpose |
| --- | --- |
| [`compare_models.py`](compare_models.py) | Reproducible backtest |
| [`Apple Stock Price Prediction.ipynb`](Apple%20Stock%20Price%20Prediction.ipynb) | Original exploration |
| [`AAPL.xls`](AAPL.xls) | CSV-formatted training data |

## Scope

The January 2018 historical sample is short. This experiment describes prediction error under the stated setup.
