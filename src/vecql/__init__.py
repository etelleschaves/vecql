"""vecql: Vectorized columnar mini-OLAP SQL engine."""

__version__ = "0.1.0"

from vecql.types import (
    ColumnSchema,
    ColumnVector,
    DataChunk,
    DataType,
    ExecutionError,
    OperatorStats,
    ParseError,
    PlanError,
    QueryProfile,
    RowGroupMeta,
    TableSchema,
    VecQLError,
    ZoneMap,
)

__all__ = [
    "__version__",
    "ColumnSchema",
    "ColumnVector",
    "DataChunk",
    "DataType",
    "ExecutionError",
    "OperatorStats",
    "ParseError",
    "PlanError",
    "QueryProfile",
    "RowGroupMeta",
    "TableSchema",
    "VecQLError",
    "ZoneMap",
]
