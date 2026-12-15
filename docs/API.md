# Backtest API contract

The page (`index.html`) asks one endpoint for everything it draws:

```
GET <api-base>/api/backtest      ->  200, Content-Type: application/json
```

`<api-base>` comes from `<meta name="api-base" content="">` in the page head. Leave it empty when
Flask serves the page itself (same origin). Set it to the API's address, for example
`http://localhost:5000`, when the page is served from somewhere else. That case also needs
CORS on the endpoint (see below).

If the request fails, returns a non-200 status or returns JSON without `meta` and `series`, the
page falls back to `data.json` (the public repo's 7-stock sample) and labels it as a sample.

## Response shape

The same shape as `data.json`:

```json
{
  "meta": {
    "tickers": ["AAPL", "AMZN", "..."],
    "test": ["2025-06-18", "2025-08-01", 217],
    "majority_baseline": 0.5668,
    "metrics": {
      "LSTM":      { "acc": 0.567, "ci95": 0.066, "params": 10017 },
      "CNN":       { "acc": 0.516, "ci95": 0.066, "params": 7617 },
      "Attention": { "acc": 0.548, "ci95": 0.066, "params": 6177 },
      "Ensemble":  { "acc": 0.571, "ci95": 0.066 }
    }
  },
  "series": {
    "AAPL": [ { "d": "2025-06-18", "c": 196.58, "y": 1, "p": 0.4804 } ]
  }
}
```

| Field | Meaning | Used for |
|---|---|---|
| `meta.tickers` | Stock symbols, in the order the list shows them | Stock list, picker, "All N" row |
| `meta.test` | `[first test date, last test date, row count]`, dates as `YYYY-MM-DD` | Date range in the list header |
| `meta.majority_baseline` | Share of test days that closed up (0 to 1) | The "Always up" row and dashed line |
| `meta.metrics.<model>.acc` | Held-out direction accuracy (0 to 1) | Accuracy table |
| `meta.metrics.<model>.ci95` | Half-width of the 95% interval (0 to 1). Optional: omit it and the row shows no range | Accuracy table band |
| `meta.metrics.<model>.params` | Parameter count. Optional, not drawn today | Nothing yet |
| `series.<ticker>[]` | One object per test day, oldest first | Replay chart and tally |
| `d` | Trading date, `YYYY-MM-DD` | Chart axis, readout |
| `c` | Closing price that day | Chart line, readout |
| `y` | What happened: `1` closed up, `0` closed down | Right or wrong |
| `p` | Ensemble probability of up (0 to 1); a call is "up" when `p >= 0.5` | The call and how sure it was |

A model named `Ensemble` is listed first in the table. The others are sorted by accuracy.
Every ticker in `meta.tickers` needs a `series` entry with at least two days.

## Flask sketch

```python
from flask import Flask, jsonify, send_from_directory

app = Flask(__name__, static_folder="docs", static_url_path="")

@app.get("/api/backtest")
def backtest():
    return jsonify(build_backtest())   # your function: returns the dict above

@app.get("/")
def page():
    return send_from_directory("docs", "index.html")
```

Served this way, the page and API share an origin and `api-base` stays empty. If the page is
served from a different origin, allow it on the endpoint, for example with `flask-cors`:
`CORS(app, resources={r"/api/*": {"origins": "https://your-page-host"}})`.

The figures in the page's static copy come from the resume, not from the API: 26 stocks,
5 years, 40+ indicators, up to 4.56M parameters, 90.7% accuracy. Update them in `index.html`
if the backend's numbers differ.
