# tally

Metrics query engine. Samples are stored in Postgres, queries are evaluated in memory
with NumPy.

`tally.py` is a starting point: a minimal time-series query script over a flat data model
(series name, labels, timestamp, value). The level-aware engine will replace that data
model; Postgres for storage and NumPy for evaluation carry over.

```
pip install numpy "psycopg[binary]"
export TALLY_DATABASE_URL="postgresql://localhost/tally"
python tally.py init
python tally.py seed
python tally.py query 'avg(cpu_usage{host="a"}) * 100'
```
