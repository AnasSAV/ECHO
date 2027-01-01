"""Reads the numbers behind charts that people attach to a question. Nothing of it is stored."""
import io
import json
from typing import Any, Optional

import pandas as pd

_SHOWN_ROWS = 12
_SMALL_TABLE = 60             # rows; up to this many are shown in full
_SHOWN_TEXT = 9000
_MOST_COLUMNS = 40


class BadAttachment(ValueError):
    """With a message for the person who attached it"""


def table(name: str, text: str) -> pd.DataFrame:
    try:
        rows = pd.read_csv(io.StringIO(text), nrows=200_000)
    except (ValueError, pd.errors.ParserError) as e:
        raise BadAttachment(f"{name} can't be read. Remove it and attach it again.") from e
    rows.columns = [str(c).strip() for c in rows.columns]
    if rows.empty or not len(rows.columns):
        raise BadAttachment(f"{name} has no numbers yet.")
    return rows


def _value(value: Any) -> Any:
    if pd.isna(value):
        return None
    if isinstance(value, (int, float)) or hasattr(value, "dtype"):
        value = value.item() if hasattr(value, "item") else value
        return round(value, 4) if isinstance(value, float) else value
    return str(value)[:200]


def describe_table(rows: pd.DataFrame) -> dict:
    """What is in a table, without all of its rows"""
    columns = []
    for column in rows.columns[:_MOST_COLUMNS]:
        values = rows[column].dropna()
        about: dict[str, Any] = {"column": column, "empty": int(rows[column].isna().sum())}
        if pd.api.types.is_numeric_dtype(values) and not pd.api.types.is_bool_dtype(values) and len(values):
            about.update({name: _value(float(getattr(values, name)())) for name in ("mean", "median", "min", "max")})
        else:
            counts = values.astype(str).value_counts()
            about["different_values"] = len(counts)
            if len(counts) <= 12:
                about["rows_per_value"] = {str(k)[:60]: int(v) for k, v in counts.items()}
        columns.append(about)
    is_small = len(rows) <= _SMALL_TABLE
    shown = rows.iloc[:len(rows) if is_small else _SHOWN_ROWS, :_MOST_COLUMNS]
    return {"rows": len(rows), "columns": columns, "all_rows" if is_small else f"first_{_SHOWN_ROWS}_rows": [
        {c: _value(v) for c, v in row.items()} for row in shown.to_dict("records")]}


def shorten(text: str, limit: int = _SHOWN_TEXT) -> str:
    return text if len(text) <= limit else f"{text[:limit]}\n… ({len(text) - limit:,} more letters are not shown)"


_COMPARISONS = {
    "is": lambda column, value: column.astype(str).str.strip().str.casefold() == str(value).strip().casefold(),
    "is_not": lambda column, value: column.astype(str).str.strip().str.casefold() != str(value).strip().casefold(),
    "contains": lambda column, value: column.astype(str).str.contains(str(value), case=False, regex=False),
    "above": lambda column, value: pd.to_numeric(column, errors="coerce") > float(value),
    "below": lambda column, value: pd.to_numeric(column, errors="coerce") < float(value),
}
_MEASURES = ("mean", "median", "min", "max", "sum")


def query_table(rows: pd.DataFrame, conditions: list[dict], measure: str, column: Optional[str], by: Optional[str]) -> dict:
    """Counts the rows that meet all conditions, or takes the mean, ... of a column, for each group if asked."""
    def known(name: Optional[str]) -> str:
        found = next((c for c in rows.columns if c.casefold() == str(name).strip().casefold()), None)
        if found is None:
            raise ValueError(f"There is no column {name}. The columns are: {', '.join(map(str, rows.columns[:_MOST_COLUMNS]))}")
        return found

    chosen = rows
    for condition in conditions:
        name = known(condition["column"])
        try:
            chosen = chosen[_COMPARISONS[condition["comparison"]](chosen[name], condition["value"])]
        except ValueError as e:
            raise ValueError(f"{condition['value']} isn't a number, which {condition['comparison']} needs") from e
    result: dict[str, Any] = {"rows_in_table": len(rows), "rows_that_match": len(chosen),
                              "share_of_all_rows": f"{100 * len(chosen) / max(len(rows), 1):.1f}%"}
    if measure != "count" and not column:
        raise ValueError(f"{measure} needs a column")
    if measure in _MEASURES:
        numbers = pd.to_numeric(chosen[known(column)], errors="coerce")
        if not numbers.notna().any():
            raise ValueError(f"The column {column} has no numbers in these rows")
        chosen = chosen.assign(**{known(column): numbers})
    if by:
        groups = chosen.groupby(chosen[known(by)].astype(str))
        values = groups.size() if measure == "count" else getattr(groups[known(column)], measure)()
        values = values.sort_values(ascending=False)
        sizes = groups.size()
        result["groups"] = [{by: str(k)[:80], "rows": int(sizes[k]), **({} if measure == "count" else {f"{measure}_of_{column}": _value(float(v))})}
                            for k, v in values.head(30).items()]
        if len(values) > 30:
            result["groups_not_shown"] = len(values) - 30
    elif measure != "count":
        result[f"{measure}_of_{column}"] = _value(float(getattr(chosen[known(column)], measure)()))
    else:
        result["examples"] = [{c: _value(v) for c, v in row.items()} for row in chosen.iloc[:5, :_MOST_COLUMNS].to_dict("records")]
    return result


def as_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(", ", ": "), default=str)
