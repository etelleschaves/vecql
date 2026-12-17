"""Command-line interface and interactive SQL REPL for vecql."""

from __future__ import annotations

import inspect
import json
import time
from pathlib import Path
from typing import Annotated, Any

import pyarrow.csv as pa_csv
import pyarrow.parquet as pq
import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from vecql import __version__
from vecql.benchmark import (
    _convert_parquet_to_vql,
    _create_engine,
    _execute_vecql,
    _format_bytes_mb,
    _format_ms,
    _register_table,
    run_nyc_taxi_benchmark,
)
from vecql.types import DataChunk, QueryProfile, TableSchema

app = typer.Typer(
    name="vecql",
    help="Vectorized columnar mini-OLAP SQL engine with zone-map pruning and morsel parallelism.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()
err_console = Console(stderr=True)


def _parse_table_specs(table_specs: list[str]) -> list[tuple[str, Path]]:
    """Parse repeatable `--table name=path` arguments into `(name, Path)` pairs."""
    parsed: list[tuple[str, Path]] = []
    for spec in table_specs:
        if "=" not in spec:
            raise typer.BadParameter(
                f"Invalid --table value '{spec}'. Expected format: name=path (e.g. trips=data.vql)."
            )
        name, raw_path = spec.split("=", 1)
        name = name.strip()
        path = Path(raw_path.strip())
        if not name:
            raise typer.BadParameter(f"Empty table name in --table '{spec}'.")
        if not path.exists():
            raise typer.BadParameter(f"Table file not found for '{name}': {path}")
        parsed.append((name, path))
    return parsed


def _render_chunk_table(chunk: DataChunk, max_rows: int = 50) -> Table:
    """Format a DataChunk as a crisp Rich table."""
    mat = chunk.materialize()
    table = Table(show_header=True, header_style="bold cyan")
    for col_name in mat.column_names:
        table.add_column(col_name)

    total_rows = mat.num_rows
    display_rows = total_rows if max_rows <= 0 else min(total_rows, max_rows)
    if display_rows > 0:
        sliced = mat.slice(0, display_rows)
        col_lists = [sliced.columns[c].to_pylist() for c in sliced.column_names]
        for row_idx in range(display_rows):
            vals = []
            for col_idx in range(len(sliced.column_names)):
                v = col_lists[col_idx][row_idx]
                if v is None:
                    vals.append("[dim]NULL[/dim]")
                elif isinstance(v, float):
                    vals.append(f"{v:.4f}" if abs(v) < 1e6 else f"{v:,.2f}")
                else:
                    vals.append(str(v))
            table.add_row(*vals)
    return table


def _format_profile_footer(chunk: DataChunk, elapsed_ms: float, profile: QueryProfile | None) -> str:
    parts = [f"{chunk.num_rows:,} row(s)", f"{elapsed_ms:.2f} ms"]
    if profile is not None:
        if profile.row_groups_total > 0:
            pct = 100.0 * profile.row_groups_pruned / profile.row_groups_total
            parts.append(
                f"zone-map pruned {profile.row_groups_pruned}/{profile.row_groups_total} "
                f"row groups ({pct:.1f}%)"
            )
        parts.append(f"opt={'on' if profile.optimized else 'off'}")
        parts.append(f"threads={profile.threads}")
    return " · ".join(parts)


def _explain_vecql(
    engine: Any,
    sql: str,
    *,
    analyze: bool,
    optimize: bool,
    threads: int,
) -> str:
    """Invoke `engine.explain(...)` (falling back to EXPLAIN SQL if needed)."""
    explain_fn = getattr(engine, "explain", None)
    if explain_fn is not None:
        sig = inspect.signature(explain_fn)
        params = sig.parameters
        kwargs: dict[str, Any] = {}
        if "analyze" in params:
            kwargs["analyze"] = analyze
        if "optimize" in params:
            kwargs["optimize"] = optimize
        if "threads" in params:
            kwargs["threads"] = threads
        res = explain_fn(sql, **kwargs)
        if isinstance(res, str):
            return res
        if isinstance(res, DataChunk):
            rows = res.to_rows()
            return "\n".join(" | ".join(str(x) for x in r) for r in rows)
        return str(res)

    prefix = "EXPLAIN ANALYZE " if analyze else "EXPLAIN "
    chunk, _ = _execute_vecql(engine, prefix + sql, optimize=optimize, threads=threads)
    return "\n".join(" | ".join(str(x) for x in r) for r in chunk.to_rows())


def _inspect_vql_info(path: Path) -> dict[str, Any]:
    """Read schema, row count, row group count, and zone maps from a `.vql` file."""
    from vecql import storage

    reader: Any = None
    for cls_name in ("VqlTable", "VQLReader", "VQLTable", "VQLSource", "read_vql_meta"):
        obj = getattr(storage, cls_name, None)
        if obj is not None:
            reader = obj(path)
            break
    if reader is None:
        raise RuntimeError("vecql.storage does not expose a VQL metadata reader")

    schema = getattr(reader, "schema", None)
    row_groups = getattr(reader, "row_groups", None) or getattr(reader, "row_group_metas", None) or []
    num_rows = getattr(reader, "num_rows", None) or getattr(reader, "row_count", None)
    if num_rows is None and row_groups:
        num_rows = sum(getattr(rg, "row_count", 0) for rg in row_groups)

    columns: list[tuple[str, str, bool]] = []
    if isinstance(schema, TableSchema):
        columns = [(c.name, c.dtype.value, c.nullable) for c in schema.columns]
    elif schema is not None and hasattr(schema, "columns"):
        for c in schema.columns:
            dtype_str = c.dtype.value if hasattr(c.dtype, "value") else str(c.dtype)
            columns.append((c.name, dtype_str, bool(getattr(c, "nullable", True))))

    zone_summary: dict[str, dict[str, Any]] = {}
    for rg in row_groups:
        zms = getattr(rg, "zone_maps", {}) or {}
        for col_name, zm in zms.items():
            entry = zone_summary.setdefault(
                col_name, {"min": None, "max": None, "nulls": 0}
            )
            if zm.min_val is not None and (entry["min"] is None or zm.min_val < entry["min"]):
                entry["min"] = zm.min_val
            if zm.max_val is not None and (entry["max"] is None or zm.max_val > entry["max"]):
                entry["max"] = zm.max_val
            entry["nulls"] += int(zm.null_count)

    return {
        "format": "VQL",
        "size_bytes": path.stat().st_size,
        "row_count": int(num_rows or 0),
        "row_groups": len(row_groups),
        "columns": columns,
        "zone_summary": zone_summary,
    }


def _inspect_file(path: Path) -> dict[str, Any]:
    """Inspect a `.vql`, `.parquet`, or `.csv` file for the `info` command."""
    suffix = path.suffix.lower()
    if suffix == ".vql":
        return _inspect_vql_info(path)
    if suffix == ".parquet":
        pf = pq.ParquetFile(path)
        ts = TableSchema.from_arrow(pf.schema_arrow)
        return {
            "format": "Parquet",
            "size_bytes": path.stat().st_size,
            "row_count": int(pf.metadata.num_rows),
            "row_groups": int(pf.metadata.num_row_groups),
            "columns": [(c.name, c.dtype.value, c.nullable) for c in ts.columns],
            "zone_summary": {},
        }
    if suffix == ".csv":
        tbl = pa_csv.read_csv(path)
        ts = TableSchema.from_arrow(tbl.schema)
        return {
            "format": "CSV",
            "size_bytes": path.stat().st_size,
            "row_count": int(tbl.num_rows),
            "row_groups": 1,
            "columns": [(c.name, c.dtype.value, c.nullable) for c in ts.columns],
            "zone_summary": {},
        }
    raise typer.BadParameter(f"Unsupported file format '{suffix}'. Expected .vql, .parquet, or .csv.")


@app.command()
def version() -> None:
    """Print the vecql version."""
    typer.echo(f"vecql {__version__}")


@app.command()
def info(
    file: Annotated[Path, typer.Argument(help="Path to a .vql, .parquet, or .csv file.")],
) -> None:
    """Inspect schema, row counts, row groups, and zone-map statistics for a data file."""
    if not file.exists():
        err_console.print(f"[red]Error:[/red] File not found: {file}")
        raise typer.Exit(code=1)

    meta = _inspect_file(file)
    size_mb = meta["size_bytes"] / (1024 * 1024)
    header = (
        f"[bold]{file.name}[/bold] ({meta['format']}) · "
        f"{meta['row_count']:,} rows · {len(meta['columns'])} columns · "
        f"{meta['row_groups']} row group(s) · {size_mb:.2f} MB ({meta['size_bytes']:,} bytes)"
    )
    console.print(Panel(header, title="vecql info", border_style="blue"))

    schema_tbl = Table(show_header=True, header_style="bold cyan")
    schema_tbl.add_column("Column")
    schema_tbl.add_column("Type")
    schema_tbl.add_column("Nullable")
    has_zm = bool(meta["zone_summary"])
    if has_zm:
        schema_tbl.add_column("Min")
        schema_tbl.add_column("Max")
        schema_tbl.add_column("Nulls", justify="right")

    for name, dtype, nullable in meta["columns"]:
        row = [name, dtype, "yes" if nullable else "no"]
        if has_zm:
            zm = meta["zone_summary"].get(name, {})
            row.extend(
                [
                    str(zm.get("min", "—")),
                    str(zm.get("max", "—")),
                    f"{zm.get('nulls', 0):,}",
                ]
            )
        schema_tbl.add_row(*row)
    console.print(schema_tbl)


@app.command()
def convert(
    input_parquet: Annotated[Path, typer.Argument(help="Input Parquet file path.")],
    output_vql: Annotated[Path, typer.Argument(help="Output .vql file path.")],
    sort_by: Annotated[
        str | None,
        typer.Option("--sort-by", help="Optional column name to sort by for zone-map pruning."),
    ] = None,
    row_group_size: Annotated[
        int,
        typer.Option("--row-group-size", min=1, help="Rows per row group in the .vql file."),
    ] = 65536,
) -> None:
    """Convert a Parquet file into a compressed columnar .vql file with zone maps."""
    if not input_parquet.exists():
        err_console.print(f"[red]Error:[/red] Input Parquet not found: {input_parquet}")
        raise typer.Exit(code=1)

    stats = _convert_parquet_to_vql(
        parquet_path=input_parquet,
        vql_path=output_vql,
        row_group_size=row_group_size,
        sort_by=sort_by,
    )
    ratio = stats["vql_bytes"] / stats["parquet_bytes"] if stats["parquet_bytes"] else 0.0
    console.print(
        Panel(
            f"Converted [bold]{input_parquet.name}[/bold] → [bold]{output_vql}[/bold]\n"
            f"Rows: {stats['row_count']:,} · Row groups: {stats['row_groups']} "
            f"(size={row_group_size:,}, sort_by={sort_by or 'none'})\n"
            f"Size: {_format_bytes_mb(stats['parquet_bytes'])} (.parquet) → "
            f"{_format_bytes_mb(stats['vql_bytes'])} (.vql, {ratio:.2f}x) in {stats['convert_ms']:.1f} ms",
            title="vecql convert",
            border_style="green",
        )
    )


@app.command()
def query(
    sql: Annotated[str, typer.Argument(help="SQL query to execute.")],
    table: Annotated[
        list[str] | None,
        typer.Option("--table", "-t", help="Table mapping in name=path format (repeatable)."),
    ] = None,
    threads: Annotated[
        int,
        typer.Option("--threads", "-j", min=1, help="Number of worker threads."),
    ] = 4,
    no_optimize: Annotated[
        bool,
        typer.Option("--no-optimize", help="Disable logical/physical query optimizer."),
    ] = False,
    max_rows: Annotated[
        int,
        typer.Option("--max-rows", min=0, help="Maximum rows to display (0 = all)."),
    ] = 50,
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit results as JSON instead of a formatted table."),
    ] = False,
) -> None:
    """Execute a SQL query over one or more registered .vql / .parquet / .csv tables."""
    specs = _parse_table_specs(table or [])
    optimize = not no_optimize
    engine = _create_engine(threads=threads, optimize=optimize)
    for name, path in specs:
        _register_table(engine, name, path)

    t0 = time.perf_counter()
    chunk, profile = _execute_vecql(engine, sql, optimize=optimize, threads=threads)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if json_output:
        typer.echo(json.dumps(chunk.to_dicts(), default=str, indent=2))
        return

    console.print(_render_chunk_table(chunk, max_rows=max_rows))
    if max_rows > 0 and chunk.num_rows > max_rows:
        console.print(f"[dim]... showing first {max_rows:,} of {chunk.num_rows:,} rows[/dim]")
    console.print(f"[dim]{_format_profile_footer(chunk, elapsed_ms, profile)}[/dim]")


@app.command()
def explain(
    sql: Annotated[str, typer.Argument(help="SQL query to plan/explain.")],
    table: Annotated[
        list[str] | None,
        typer.Option("--table", "-t", help="Table mapping in name=path format (repeatable)."),
    ] = None,
    analyze: Annotated[
        bool,
        typer.Option("--analyze", help="Execute query and include operator runtime statistics."),
    ] = False,
    threads: Annotated[
        int,
        typer.Option("--threads", "-j", min=1, help="Number of worker threads."),
    ] = 4,
    no_optimize: Annotated[
        bool,
        typer.Option("--no-optimize", help="Disable logical/physical query optimizer."),
    ] = False,
) -> None:
    """Show the logical/physical execution plan (and optional runtime profile) for a SQL query."""
    specs = _parse_table_specs(table or [])
    optimize = not no_optimize
    engine = _create_engine(threads=threads, optimize=optimize)
    for name, path in specs:
        _register_table(engine, name, path)

    plan_text = _explain_vecql(
        engine,
        sql,
        analyze=analyze,
        optimize=optimize,
        threads=threads,
    )
    title = "EXPLAIN ANALYZE" if analyze else "EXPLAIN"
    console.print(Panel(Text(plan_text), title=title, border_style="cyan"))


@app.command()
def shell(
    table: Annotated[
        list[str] | None,
        typer.Option("--table", "-t", help="Table mapping in name=path format (repeatable)."),
    ] = None,
    threads: Annotated[
        int,
        typer.Option("--threads", "-j", min=1, help="Number of worker threads."),
    ] = 4,
    no_optimize: Annotated[
        bool,
        typer.Option("--no-optimize", help="Start shell with optimizer disabled."),
    ] = False,
) -> None:
    """Launch an interactive vecql SQL REPL."""
    specs = _parse_table_specs(table or [])
    optimize = not no_optimize
    show_timer = True
    registered: dict[str, Path] = {}

    engine = _create_engine(threads=threads, optimize=optimize)
    for name, path in specs:
        _register_table(engine, name, path)
        registered[name] = path

    console.print(
        Panel(
            f"[bold]vecql {__version__}[/bold] interactive SQL shell\n"
            f"Loaded tables: {', '.join(registered) if registered else '(none)'}\n"
            "Type SQL ending with ';' or meta-commands (.tables, .load, .optimize, .threads, .timer, .help, .quit).",
            border_style="blue",
        )
    )

    buffer: list[str] = []
    while True:
        prompt = "vecql> " if not buffer else "   ...> "
        try:
            line = input(prompt)
        except EOFError:
            console.print("\nBye.")
            break
        except KeyboardInterrupt:
            buffer.clear()
            console.print("\n[dim]Interrupted.[/dim]")
            continue

        stripped = line.strip()
        if not buffer and not stripped:
            continue

        if not buffer and (stripped.startswith(".") or stripped.lower() in {"exit", "quit"}):
            cmd_parts = stripped.split()
            cmd = cmd_parts[0].lower()
            if cmd in {".quit", ".exit", "quit", "exit"}:
                console.print("Bye.")
                break
            if cmd == ".help":
                console.print(
                    ".tables              List registered tables\n"
                    ".load <name> <path>  Register a .vql / .parquet / .csv file\n"
                    ".optimize on|off     Toggle query optimizer\n"
                    ".threads <n>         Set worker thread count\n"
                    ".timer on|off        Toggle timing footer\n"
                    ".quit                Exit shell"
                )
            elif cmd == ".tables":
                if not registered:
                    console.print("[dim]No tables registered.[/dim]")
                else:
                    for tname, tpath in registered.items():
                        console.print(f"  {tname} -> {tpath}")
            elif cmd == ".load" and len(cmd_parts) >= 3:
                tname = cmd_parts[1]
                tpath = Path(" ".join(cmd_parts[2:]))
                if not tpath.exists():
                    err_console.print(f"[red]File not found:[/red] {tpath}")
                else:
                    _register_table(engine, tname, tpath)
                    registered[tname] = tpath
                    console.print(f"Registered [bold]{tname}[/bold] from {tpath}")
            elif cmd == ".optimize" and len(cmd_parts) == 2:
                optimize = cmd_parts[1].lower() in {"on", "true", "1"}
                console.print(f"Optimizer: {'on' if optimize else 'off'}")
            elif cmd == ".threads" and len(cmd_parts) == 2 and cmd_parts[1].isdigit():
                threads = max(1, int(cmd_parts[1]))
                console.print(f"Threads: {threads}")
            elif cmd == ".timer" and len(cmd_parts) == 2:
                show_timer = cmd_parts[1].lower() in {"on", "true", "1"}
                console.print(f"Timer: {'on' if show_timer else 'off'}")
            else:
                err_console.print(f"[yellow]Unknown meta-command:[/yellow] {stripped}")
            continue

        buffer.append(line)
        full_sql = "\n".join(buffer).strip()
        if not full_sql.endswith(";"):
            continue
        buffer.clear()
        sql_stmt = full_sql.rstrip(";").strip()
        if not sql_stmt:
            continue

        try:
            t0 = time.perf_counter()
            chunk, profile = _execute_vecql(engine, sql_stmt, optimize=optimize, threads=threads)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            console.print(_render_chunk_table(chunk, max_rows=50))
            if show_timer:
                console.print(f"[dim]{_format_profile_footer(chunk, elapsed_ms, profile)}[/dim]")
        except Exception as exc:
            err_console.print(f"[red]Error:[/red] {exc}")


@app.command()
def benchmark(
    data_dir: Annotated[
        Path,
        typer.Option("--data-dir", help="Directory containing NYC TLC parquet and zone CSV files."),
    ] = Path("data"),
    out_dir: Annotated[
        Path,
        typer.Option("--out-dir", help="Directory where JSON report and SVG chart are written."),
    ] = Path("artifacts"),
    threads: Annotated[
        int,
        typer.Option("--threads", "-j", min=1, help="Worker thread count for vecql and DuckDB."),
    ] = 4,
    repeats: Annotated[
        int,
        typer.Option("--repeats", "-r", min=1, help="Timed runs per query (median is reported)."),
    ] = 3,
    sqlite_limit: Annotated[
        int | None,
        typer.Option("--sqlite-limit", help="Optional row limit for SQLite ingestion."),
    ] = None,
) -> None:
    """Run the NYC Yellow Taxi OLAP benchmark suite and generate JSON + SVG reports."""
    report = run_nyc_taxi_benchmark(
        data_dir=data_dir,
        out_dir=out_dir,
        threads=threads,
        repeats=repeats,
        sqlite_limit=sqlite_limit,
    )

    summary = report.get("summary", {})
    meta = report.get("metadata", {})

    tbl = Table(
        title=f"vecql NYC Taxi OLAP Benchmark ({meta.get('row_count', 0):,} rows, {threads}T)",
        show_header=True,
        header_style="bold cyan",
    )
    tbl.add_column("Query", no_wrap=True)
    tbl.add_column("vecql opt", justify="right")
    tbl.add_column("vecql unopt", justify="right")
    tbl.add_column("SQLite3", justify="right")
    tbl.add_column("DuckDB", justify="right")
    tbl.add_column("vs SQLite", justify="right")
    tbl.add_column("Pruned", justify="right")
    tbl.add_column("Oracle", justify="center")

    for q in report.get("queries", []):
        prune_str = f"{q['row_groups_pruned']}/{q['row_groups_total']} ({q['prune_rate_pct']:.0f}%)"
        oracle_str = "[green]PASS[/green]" if q.get("duckdb_exact_match") else "[red]FAIL[/red]"
        tbl.add_row(
            q["id"],
            _format_ms(float(q["vecql_opt_mt_ms"])),
            _format_ms(float(q["vecql_unopt_ms"])),
            _format_ms(float(q["sqlite3_ms"])),
            _format_ms(float(q["duckdb_ms"])),
            f"{q['speedup_vs_sqlite']:.2f}x",
            prune_str,
            oracle_str,
        )

    console.print(tbl)
    console.print(
        f"Oracle: [bold]{summary.get('duckdb_exact_matches', 0)}/{summary.get('queries_total', 0)}[/bold] exact · "
        f"Geo-mean vs SQLite: [bold]{summary.get('geomean_speedup_vs_sqlite', 0):.2f}x[/bold] · "
        f"Geo-mean vs unopt: [bold]{summary.get('geomean_speedup_vs_unopt', 0):.2f}x[/bold]"
    )
    console.print(f"Report JSON: {out_dir / 'nyc_taxi_benchmark.json'}")
    console.print(f"Chart SVG:   {out_dir / 'olap_benchmark.svg'}")


if __name__ == "__main__":
    app()
