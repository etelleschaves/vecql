# vecql

`vecql` evaluates SQL against columns, processing 4,096 rows at a time with a selection vector. There are no per-row Python loops.

![NYC Yellow Taxi OLAP Benchmark](artifacts/olap_benchmark.svg)

## Overview

`vecql` can read tables from Parquet, CSV, and a native `.vql` file format. Columns in a `.vql` file each occupy a separate range of bytes, may be compressed with `zlib` and have a CRC32 checksum, and have zone maps giving min and max values over ranges of 65,536 rows. So it is possible to avoid reading many columns and ranges of rows when evaluating a query. Columns may be stored as-is, dictionary-encoded, run-length encoded, or delta-encoded.

The rest of the engine consists of a recursive descent parser, 5 optimization passes (fold constants, push down filters, remove unneeded projections, select best side to build for joins, combine Sort and Limit), hash join, 2-pass hash aggregate, `argpartition` to find top N, window functions, and dividing work into morsels to run in multiple threads.

There are 105 generated SQL queries and 5 Hypothesis tests, all differential tested against DuckDB 2.0.1. Results from optimized `vecql`, unoptimized `vecql`, and DuckDB are compared to ensure they all return the same rows with the same values, including `NULL`s.

## Benchmark: 2.96M NYC Yellow Taxi Trips

All benchmarks use the set of trips for January 2024 from the NYC Yellow Taxi data set (2,964,624 rows, 47.6 MB as a Parquet file) and a table of 265 taxi zones in a CSV file. When sorted by `PULocationID` and converted to `.vql` format, this results in 46 row groups of 65,536 rows each, occupying 58.5 MB. Each benchmark query was run 3 times on an Apple Silicon machine using Python 3.12, and the median time is reported. In each case the results agreed with those from DuckDB.

| Query | `vecql` unopt | `vecql` opt 1T | `vecql` opt 4T | SQLite 3 | DuckDB | Row groups pruned | vs SQLite |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Q1_zonemap_jfk` (`PULocationID = 132` agg) | 217.1 ms | **8.1 ms** | 8.2 ms | 65.1 ms | 2.8 ms | 43 / 46 (93.5%) | **7.91x** |
| `Q2_groupby_having` (multi-key `GROUP BY` + `HAVING`) | 385.8 ms | 220.2 ms | **189.5 ms** | 770.7 ms | 6.6 ms | 0 / 46 | **4.07x** |
| `Q3_star_join` (`trips JOIN zones` by Borough) | 715.8 ms | 427.9 ms | **417.0 ms** | 752.7 ms | 5.9 ms | 0 / 47 | **1.80x** |
| `Q4_topn_fares` (`ORDER BY ... LIMIT 25`) | 1,104.8 ms | 305.3 ms | **304.2 ms** | 144.4 ms | 5.5 ms | 0 / 46 | 0.47x |
| `Q5_case_buckets` (`CASE WHEN` + `COUNT(DISTINCT)`) | 750.0 ms | **572.0 ms** | 616.0 ms | 756.6 ms | 14.8 ms | 0 / 46 | **1.23x** |
| `Q6_window_rank` (CTE join + `ROW_NUMBER()` over Borough) | 995.2 ms | 691.3 ms | **688.9 ms** | 1,911.3 ms | 12.7 ms | 0 / 47 | **2.77x** |
| `Q7_selective_range_join` (`BETWEEN 132 AND 138` + join) | 353.0 ms | **18.7 ms** | 20.7 ms | 70.1 ms | 2.9 ms | 41 / 47 (87.2%) | **3.39x** |

Full raw JSON output is saved in [artifacts/nyc_taxi_benchmark.json](artifacts/nyc_taxi_benchmark.json).

For `Q1`, selecting trips with `PULocationID` 132 (JFK airport), the zone maps allow 43 of the 46 row groups to be skipped. Time is reduced from 217.1 ms to 8.1 ms, or 7.91 times as fast as SQLite 3 (65.1 ms). For `Q7`, selecting trips with `PULocationID` between 132 and 138 and joining to the `zones` table, 41 of 47 row groups can be skipped. Time is reduced from 353.0 ms to 18.7 ms, compared to 70.1 ms for SQLite 3. Overall, the 7 queries take 2.24 seconds, compared to 4.47 seconds for SQLite 3, a geometric mean speedup of 2.28x. The optimizations give a geometric mean speedup of 3.73x over unoptimized plans.

### Limitations

`Q4` selects 6 columns for the top 25 trips ordered by `total_amount` and `trip_distance`, so all row groups need to be read. Combining the Sort and Limit operations using `argpartition` reduces time from 1,104.8 ms to 304.2 ms. However SQLite 3 takes only 144.4 ms, benefiting from being written in C.

Using 4 threads reduces time for `Q2` from 220.2 ms to 189.5 ms, as both `zlib` and NumPy operations release the GIL. However time for `Q5` increases from 572.0 ms to 616.0 ms because of GIL contention when building sets for `COUNT(DISTINCT)`. DuckDB takes 51.2 ms for all 7 queries, a geometric mean of 24.5x faster than `vecql`.

## `EXPLAIN ANALYZE`

```text
Sort [trips DESC] | rows=7 -> 7, time=22.06ms
└── Project [Zone, trips, avg_total] | rows=7 -> 7, time=0.00ms
    └── Aggregate group_by=[zones.Zone] aggs=[COUNT(*) AS count(*), AVG(trips.total_amount) AS avg(total_amount)] | rows=67365 -> 7, time=21.73ms
        └── Join (INNER, build=right) keys=[trips.PULocationID = zones.LocationID] | rows=67630 -> 67365, time=14.51ms
            ├── Scan trips cols=3/19 [passenger_count, PULocationID, total_amount] filters=[PULocationID BETWEEN 132 AND 138, passenger_count >= 2] | rows=327680 -> 67365, time=10.16ms, row_groups_pruned=41/46
            └── Scan zones cols=2/4 [LocationID, Zone] | rows=265 -> 265, time=0.02ms, row_groups_pruned=0/1
```

The `EXPLAIN ANALYZE` plan shows filters pushed down to the Scan of `trips` so 41 out of 46 row groups can be skipped, only 3 out of 19 columns need to be read, and the `zones` table, with only 265 rows, is chosen to build the hash table.

## Layout

| Module | Role |
| --- | --- |
| `src/vecql/parser.py` | SQL lexer and recursive-descent / precedence-climbing parser |
| `src/vecql/storage.py` | `.vql` columnar format (`VQL1`), CRC32 checks, encodings, zone maps, Parquet/CSV readers |
| `src/vecql/expr.py` | Vectorized NumPy expression evaluation, 3VL NULL logic, selection vectors, zone-map pruner |
| `src/vecql/optimizer.py` | Logical planner, 5-pass optimizer, `EXPLAIN` tree formatter |
| `src/vecql/join.py` | Splitmix64 CSR hash join (`INNER`, `LEFT`, `RIGHT`, `SEMI`, `ANTI`, `CROSS`) |
| `src/vecql/aggregate.py` | Two-phase mergeable hash aggregation (`COUNT`, `SUM`, `AVG`, `MIN`, `MAX`, `STDDEV`) and `DISTINCT` |
| `src/vecql/sort_window.py` | Rank-encoded sort, `argpartition` Top-N, peer-aware window functions |
| `src/vecql/engine.py` | Catalog, morsel-driven thread pool execution, runtime profiler |
| `src/vecql/oracle.py` | DuckDB 2.0.1 differential oracle and SQLancer query generator |
| `src/vecql/benchmark.py`, `cli.py` | NYC Taxi OLAP benchmark runner, SVG renderer, `vecql` CLI / REPL |

## Quickstart

```bash
uv sync --extra dev
uv run pytest
```

Convert a Parquet file into a sorted `.vql` file and run a query:

```bash
uv run vecql convert data/yellow_tripdata_2024-01.parquet data/yellow_tripdata_2024-01.vql --sort-by PULocationID
uv run vecql query "SELECT payment_type, COUNT(*) AS trips, AVG(tip_amount) AS avg_tip FROM trips WHERE PULocationID = 132 GROUP BY payment_type ORDER BY trips DESC" \
  --table trips=data/yellow_tripdata_2024-01.vql
uv run vecql explain --analyze "SELECT COUNT(*) FROM trips WHERE PULocationID = 132" \
  --table trips=data/yellow_tripdata_2024-01.vql
```

Reproduce the NYC Yellow Taxi benchmark (downloads the two public TLC files into `data/`):

```bash
mkdir -p data
curl -fsSL -o data/yellow_tripdata_2024-01.parquet https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2024-01.parquet
curl -fsSL -o data/taxi_zone_lookup.csv https://d37ci6vzurychx.cloudfront.net/misc/taxi_zone_lookup.csv
uv run vecql benchmark --data-dir data --out-dir artifacts --threads 4 --repeats 3
```
