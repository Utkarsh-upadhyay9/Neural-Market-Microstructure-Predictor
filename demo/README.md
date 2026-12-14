# Backtest demo

`docs/index.html` replays out-of-sample next-day predictions on saved historical prices.
It is a backtest, not a live feed.

Rebuild the replay data (trains an LSTM, a CNN and an attention model on 41 indicators):

```bash
pip install tensorflow-cpu pandas numpy
python -I demo/build_demo.py --raw src/data/data/raw --out docs/data.json
```

The script reads every `*_yahoo_1y.csv` in the folder. To use more stocks or a longer
history, add CSVs with the same columns (`Date, open, high, low, close, volume`) and rerun.
All numbers on the page come from `docs/data.json`, which the script writes.
