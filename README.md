# AAPL Opening Price Backtest

Compare a simple recurrent network, an LSTM, and a previous-observation baseline on a historical series of Apple opening prices. The experiment holds out January 2018 in chronological order and reports mean absolute error in the dataset's price units.

```sh
python -m pip install -r requirements.txt
python compare_models.py
```

Use `--baseline-only` for a quick check or `--epochs 1` to exercise both networks. The recurrent models train from scratch on the earlier data. Scaling is fit on that training period. Each holdout prediction uses the 20 most recent observed opens before the target day.

Both bundled files use plain CSV text despite the `.xls` extensions. [Apple Stock Price Prediction.ipynb](Apple%20Stock%20Price%20Prediction.ipynb) preserves the original exploration. The runnable experiment uses separate training and test data and does not require saved model artifacts.

## Example result

The previous-trading-day baseline has a **1.484 MAE** on the 20 holdout observations. Run the two recurrent models to compare their results under your training settings.
