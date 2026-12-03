"""Minimal pure-Python Plotly API shim strictly for A4 Arm A isolated subprocesses."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Pure stdlib implementation emitted into a temp dir so python -I -S can import plotly.*
# without adding plotly or pandas to pyproject.toml.
_PLOTLY_INIT_CODE = '''"""Minimal Plotly shim package for M6 Ablation #4 Arm A sandbox."""
from plotly import express, graph_objects

__all__ = ["express", "graph_objects"]
'''

_PLOTLY_GO_CODE = '''"""Minimal plotly.graph_objects shim emitting standard Plotly JSON."""
from __future__ import annotations
import json
from typing import Any


class _BaseTrace(dict):
    def __init__(self, trace_type: str, **kwargs: Any) -> None:
        super().__init__(type=trace_type, **kwargs)


class Bar(_BaseTrace):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__("bar", **kwargs)


class Scatter(_BaseTrace):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__("scatter", **kwargs)


class Box(_BaseTrace):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__("box", **kwargs)


class Violin(_BaseTrace):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__("violin", **kwargs)


class Heatmap(_BaseTrace):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__("heatmap", **kwargs)


class Sankey(_BaseTrace):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__("sankey", **kwargs)


class Histogram(_BaseTrace):
    def __init__(self, **kwargs: Any) -> None:
        super().__init__("histogram", **kwargs)


def _merge_dict(target: dict[str, Any], updates: dict[str, Any]) -> None:
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge_dict(target[key], value)
        else:
            target[key] = value


class Figure:
    def __init__(
        self,
        data: list[dict[str, Any]] | dict[str, Any] | None = None,
        layout: dict[str, Any] | None = None,
        config: dict[str, Any] | None = None,
    ) -> None:
        if data is None:
            self.data: list[dict[str, Any]] = []
        elif isinstance(data, dict):
            self.data = [dict(data)]
        else:
            self.data = [dict(item) for item in data]
        self.layout: dict[str, Any] = dict(layout or {})
        self.config: dict[str, Any] = dict(config or {"responsive": True, "displaylogo": False})

    def add_trace(self, trace: dict[str, Any]) -> "Figure":
        self.data.append(dict(trace))
        return self

    def update_layout(self, **kwargs: Any) -> "Figure":
        if isinstance(kwargs.get("title"), str):
            kwargs["title"] = {"text": kwargs["title"]}
        _merge_dict(self.layout, kwargs)
        return self

    def update_xaxes(self, **kwargs: Any) -> "Figure":
        ax = self.layout.setdefault("xaxis", {})
        if isinstance(kwargs.get("title_text"), str):
            kwargs["title"] = {"text": kwargs.pop("title_text")}
        elif isinstance(kwargs.get("title"), str):
            kwargs["title"] = {"text": kwargs["title"]}
        _merge_dict(ax, kwargs)
        return self

    def update_yaxes(self, **kwargs: Any) -> "Figure":
        ax = self.layout.setdefault("yaxis", {})
        if isinstance(kwargs.get("title_text"), str):
            kwargs["title"] = {"text": kwargs.pop("title_text")}
        elif isinstance(kwargs.get("title"), str):
            kwargs["title"] = {"text": kwargs["title"]}
        _merge_dict(ax, kwargs)
        return self

    def add_annotation(self, **kwargs: Any) -> "Figure":
        anns = self.layout.setdefault("annotations", [])
        anns.append(dict(kwargs))
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "data": list(self.data),
            "layout": dict(self.layout),
            "config": dict(self.config),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=True)
'''

_PLOTLY_PX_CODE = '''"""Minimal plotly.express shim emitting standard Plotly JSON Figures."""
from __future__ import annotations
from typing import Any
from plotly.graph_objects import Bar, Box, Figure, Histogram, Scatter


def _extract_columns(data_frame: Any) -> dict[str, list[Any]]:
    if isinstance(data_frame, dict):
        return {str(k): list(v) for k, v in data_frame.items()}
    if isinstance(data_frame, list):
        cols: dict[str, list[Any]] = {}
        keys: list[str] = []
        for row in data_frame:
            if isinstance(row, dict):
                for k in row:
                    if k not in keys:
                        keys.append(str(k))
        for k in keys:
            cols[k] = [row.get(k) if isinstance(row, dict) else None for row in data_frame]
        return cols
    return {}


def _base_layout(title: str | None, x: str | None, y: str | None) -> dict[str, Any]:
    layout: dict[str, Any] = {}
    if title:
        layout["title"] = {"text": title}
    if x:
        layout["xaxis"] = {"title": {"text": x}}
    if y:
        layout["yaxis"] = {"title": {"text": y}}
    return layout


def bar(
    data_frame: Any = None,
    x: str | None = None,
    y: str | None = None,
    color: str | None = None,
    orientation: str = "v",
    title: str | None = None,
    **kwargs: Any,
) -> Figure:
    del kwargs
    cols = _extract_columns(data_frame)
    xs = cols.get(x or "", [])
    ys = cols.get(y or "", [])
    if not color or color not in cols:
        trace = Bar(x=xs, y=ys, orientation=orientation, name=y or "count")
        return Figure(data=[trace], layout=_base_layout(title, x, y))

    grouped: dict[str, tuple[list[Any], list[Any]]] = {}
    for xi, yi, ci in zip(xs, ys, cols[color]):
        key = str(ci)
        gx, gy = grouped.setdefault(key, ([], []))
        gx.append(xi)
        gy.append(yi)
    traces = [
        Bar(x=gx, y=gy, orientation=orientation, name=name)
        for name, (gx, gy) in grouped.items()
    ]
    return Figure(data=traces, layout=_base_layout(title, x, y))


def line(
    data_frame: Any = None,
    x: str | None = None,
    y: str | None = None,
    color: str | None = None,
    title: str | None = None,
    **kwargs: Any,
) -> Figure:
    del kwargs
    cols = _extract_columns(data_frame)
    xs = cols.get(x or "", [])
    ys = cols.get(y or "", [])
    if not color or color not in cols:
        trace = Scatter(x=xs, y=ys, mode="lines+markers", name=y or "series")
        return Figure(data=[trace], layout=_base_layout(title, x, y))

    grouped: dict[str, tuple[list[Any], list[Any]]] = {}
    for xi, yi, ci in zip(xs, ys, cols[color]):
        key = str(ci)
        gx, gy = grouped.setdefault(key, ([], []))
        gx.append(xi)
        gy.append(yi)
    traces = [
        Scatter(x=gx, y=gy, mode="lines+markers", name=name)
        for name, (gx, gy) in grouped.items()
    ]
    return Figure(data=traces, layout=_base_layout(title, x, y))


def scatter(
    data_frame: Any = None,
    x: str | None = None,
    y: str | None = None,
    color: str | None = None,
    title: str | None = None,
    **kwargs: Any,
) -> Figure:
    del kwargs
    cols = _extract_columns(data_frame)
    xs = cols.get(x or "", [])
    ys = cols.get(y or "", [])
    if not color or color not in cols:
        trace = Scatter(x=xs, y=ys, mode="markers", name=y or "points")
        return Figure(data=[trace], layout=_base_layout(title, x, y))

    grouped: dict[str, tuple[list[Any], list[Any]]] = {}
    for xi, yi, ci in zip(xs, ys, cols[color]):
        key = str(ci)
        gx, gy = grouped.setdefault(key, ([], []))
        gx.append(xi)
        gy.append(yi)
    traces = [
        Scatter(x=gx, y=gy, mode="markers", name=name)
        for name, (gx, gy) in grouped.items()
    ]
    return Figure(data=traces, layout=_base_layout(title, x, y))


def box(
    data_frame: Any = None,
    x: str | None = None,
    y: str | None = None,
    title: str | None = None,
    **kwargs: Any,
) -> Figure:
    del kwargs
    cols = _extract_columns(data_frame)
    trace = Box(x=cols.get(x or "", []) if x else None, y=cols.get(y or "", []), name=y or "box")
    return Figure(data=[trace], layout=_base_layout(title, x, y))


def histogram(
    data_frame: Any = None,
    x: str | None = None,
    title: str | None = None,
    **kwargs: Any,
) -> Figure:
    del kwargs
    cols = _extract_columns(data_frame)
    trace = Histogram(x=cols.get(x or "", []), name=x or "histogram")
    return Figure(data=[trace], layout=_base_layout(title, x, "Count"))
'''


def materialize_shim_package(target_dir: Path) -> Path:
    """Write pure-Python plotly shim package inside target_dir for isolated python -I -S runs."""
    pkg_dir = target_dir / "plotly"
    pkg_dir.mkdir(parents=True, exist_ok=True)
    (pkg_dir / "__init__.py").write_text(_PLOTLY_INIT_CODE, encoding="utf-8")
    (pkg_dir / "graph_objects.py").write_text(_PLOTLY_GO_CODE, encoding="utf-8")
    (pkg_dir / "express.py").write_text(_PLOTLY_PX_CODE, encoding="utf-8")
    return pkg_dir


def validate_plotly_json_shape(raw_json: str) -> dict[str, Any]:
    """Parse and structurally validate emitted Plotly JSON dict."""
    parsed = json.loads(raw_json)
    if not isinstance(parsed, dict):
        raise ValueError("Plotly output JSON must decode to a dict.")
    if not isinstance(parsed.get("data"), list) or not isinstance(parsed.get("layout"), dict):
        raise ValueError("Plotly JSON must contain list 'data' and dict 'layout'.")
    return parsed


__all__ = ["materialize_shim_package", "validate_plotly_json_shape"]
