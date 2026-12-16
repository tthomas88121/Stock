# AI Taiwan Stock Dashboard

Ranks about 1,970 Taiwan stocks by how strong they are likely to be the next
trading day, publishes the result in a bilingual Streamlit dashboard, and keeps
score of every prediction.

For research only. Not investment advice.

## Run it

```
pip install -r requirements.txt
streamlit run app.py              # dashboard
python src/daily_pipeline.py      # full daily update
python -m pytest                  # tests
```

## How it fits together

| File | Job |
|---|---|
| `src/daily_update.py` | Downloads 3 years of prices in batches |
| `src/features.py` | The only place indicators are calculated |
| `src/modeling.py` | Model, calibration, walk-forward test, backtest |
| `src/history.py` | Stores predictions and checks them against reality |
| `src/supabase_store.py` | Optional Supabase archive |
| `app.py`, `src/charts.py`, `src/text.py` | Dashboard, charts, wording |

GitHub Actions runs the pipeline after each trading day and commits the results.

## Supabase (optional)

Without it, history is kept in `data/predictions/`, one file per month.

1. Run `supabase/schema.sql` in the Supabase SQL editor.
2. In GitHub, under Settings > Secrets and variables > Actions, add
   `SUPABASE_URL` and `SUPABASE_SECRET_KEY`.
3. In Render, under Environment, add `SUPABASE_URL` and
   `SUPABASE_PUBLISHABLE_KEY`. Never put the secret key there.

The next daily run copies all old history across, and removes a month from the
repo only after confirming Supabase holds every row. The last three months stay
as a fallback.
