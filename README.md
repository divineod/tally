# tally

Metrics query engine. Samples are stored in Postgres, queries are evaluated in memory
with NumPy.

```
pip install numpy "psycopg[binary]"
export TALLY_DATABASE_URL="postgresql://localhost/tally"
python tally.py init
python tally.py seed
python tally.py query 'avg(cpu_usage{host="a"}) * 100'
```
