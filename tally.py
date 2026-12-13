import json
import os
import re
import sys
import time
import warnings

import numpy as np
import psycopg

SCHEMA = """
CREATE TABLE IF NOT EXISTS series (
    id      bigserial PRIMARY KEY,
    name    text NOT NULL,
    labels  jsonb NOT NULL DEFAULT '{}',
    UNIQUE (name, labels)
);
CREATE TABLE IF NOT EXISTS samples (
    series_id  bigint NOT NULL REFERENCES series (id),
    ts         timestamptz NOT NULL,
    value      double precision NOT NULL,
    PRIMARY KEY (series_id, ts)
);
"""

TOKEN = re.compile(r'\s*(?:(\d+\.?\d*)|([a-zA-Z_]\w*)|"([^"]*)"|(.))')
AGGREGATIONS = {"sum": np.nansum, "avg": np.nanmean, "min": np.nanmin, "max": np.nanmax}
OPS = {"+": np.add, "-": np.subtract, "*": np.multiply, "/": np.divide}
LOOKBACK = 300


def tokenize(src):
    out = []
    for num, name, string, op in TOKEN.findall(src):
        if num:
            out.append(("num", float(num)))
        elif name:
            out.append(("name", name))
        elif not op:
            out.append(("str", string))
        else:
            out.append(("op", op))
    out.append(("end", None))
    return out


class Parser:
    def __init__(self, src):
        self.tokens = tokenize(src)
        self.i = 0

    def peek(self):
        return self.tokens[self.i]

    def take(self, value=None):
        tok = self.tokens[self.i]
        if value is not None and tok[1] != value:
            raise SyntaxError(f"expected {value!r}, got {tok[1]!r}")
        self.i += 1
        return tok

    def parse(self):
        node = self.expr()
        if self.peek()[0] != "end":
            raise SyntaxError(f"unexpected {self.peek()[1]!r}")
        return node

    def expr(self):
        node = self.term()
        while self.peek()[1] in ("+", "-"):
            node = ("op", self.take()[1], node, self.term())
        return node

    def term(self):
        node = self.factor()
        while self.peek()[1] in ("*", "/"):
            node = ("op", self.take()[1], node, self.factor())
        return node

    def factor(self):
        kind, value = self.take()
        if kind == "num":
            return ("num", value)
        if value == "(":
            node = self.expr()
            self.take(")")
            return node
        if kind == "name" and value in AGGREGATIONS:
            self.take("(")
            node = self.expr()
            self.take(")")
            return ("agg", value, node)
        if kind == "name":
            labels = {}
            if self.peek()[1] == "{":
                self.take()
                while self.peek()[1] != "}":
                    key = self.take()[1]
                    self.take("=")
                    labels[key] = self.take()[1]
                    if self.peek()[1] == ",":
                        self.take()
                self.take("}")
            return ("select", value, labels)
        raise SyntaxError(f"unexpected {value!r}")


def fetch(conn, name, labels, grid):
    rows = conn.execute(
        """
        SELECT s.id, s.labels, extract(epoch FROM p.ts), p.value
        FROM series s JOIN samples p ON p.series_id = s.id
        WHERE s.name = %s AND s.labels @> %s::jsonb
          AND p.ts > to_timestamp(%s) AND p.ts <= to_timestamp(%s)
        ORDER BY s.id, p.ts
        """,
        (name, json.dumps(labels), grid[0] - LOOKBACK, grid[-1]),
    ).fetchall()

    series = {}
    for sid, lab, ts, value in rows:
        series.setdefault(sid, (lab, [], []))
        series[sid][1].append(float(ts))
        series[sid][2].append(value)

    keys, matrix = [], []
    for lab, ts, values in series.values():
        ts, values = np.array(ts), np.array(values)
        idx = np.searchsorted(ts, grid, side="right") - 1
        ok = (idx >= 0) & (grid - ts[np.maximum(idx, 0)] <= LOOKBACK)
        matrix.append(np.where(ok, values[np.maximum(idx, 0)], np.nan))
        keys.append(json.dumps(lab, sort_keys=True))
    return keys, np.array(matrix).reshape(len(keys), len(grid))


def evaluate(node, conn, grid):
    kind = node[0]
    if kind == "num":
        return None, np.full(len(grid), node[1])
    if kind == "select":
        return fetch(conn, node[1], node[2], grid)
    if kind == "agg":
        _, values = evaluate(node[2], conn, grid)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return None, AGGREGATIONS[node[1]](np.atleast_2d(values), axis=0)
    _, op, left, right = node
    lk, lv = evaluate(left, conn, grid)
    rk, rv = evaluate(right, conn, grid)
    with np.errstate(all="ignore"):
        if lk is None or rk is None:
            return lk if lk is not None else rk, OPS[op](lv, rv)
        index = {k: i for i, k in enumerate(rk)}
        pairs = [(i, index[k]) for i, k in enumerate(lk) if k in index]
        li, ri = [p[0] for p in pairs], [p[1] for p in pairs]
        return [lk[i] for i in li], OPS[op](lv[li], rv[ri])


def seed(conn, hours=6, interval=15):
    rng = np.random.default_rng(0)
    now = time.time()
    ts = np.arange(now - hours * 3600, now, interval)
    for host in ("a", "b", "c"):
        for name, values in (
            ("cpu_usage", np.clip(0.4 + rng.normal(0, 0.1, len(ts)), 0, 1)),
            ("requests_total", np.cumsum(rng.poisson(20, len(ts))).astype(float)),
        ):
            sid = conn.execute(
                "INSERT INTO series (name, labels) VALUES (%s, %s::jsonb) "
                "ON CONFLICT (name, labels) DO UPDATE SET name = EXCLUDED.name RETURNING id",
                (name, json.dumps({"host": host})),
            ).fetchone()[0]
            with conn.cursor().copy("COPY samples (series_id, ts, value) FROM STDIN") as copy:
                for t, v in zip(ts, values):
                    copy.write_row((sid, time.strftime("%Y-%m-%d %H:%M:%S+00", time.gmtime(t)), v))
    conn.commit()


def main():
    if len(sys.argv) < 2:
        sys.exit("usage: tally.py init | seed | query EXPR [START_AGO_SECONDS] [STEP_SECONDS]")
    conn = psycopg.connect(os.environ["TALLY_DATABASE_URL"])
    cmd = sys.argv[1]
    if cmd == "init":
        conn.execute(SCHEMA)
        conn.commit()
    elif cmd == "seed":
        seed(conn)
    elif cmd == "query":
        ago = float(sys.argv[3]) if len(sys.argv) > 3 else 3600
        step = float(sys.argv[4]) if len(sys.argv) > 4 else 60
        end = time.time() // step * step
        grid = np.arange(end - ago, end + step / 2, step)
        keys, values = evaluate(Parser(sys.argv[2]).parse(), conn, grid)
        for key, row in zip(keys or ["{}"], np.atleast_2d(values)):
            print(key, f"last={row[-1]:.4g}", f"mean={np.nanmean(row):.4g}")


if __name__ == "__main__":
    main()
