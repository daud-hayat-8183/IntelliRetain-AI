"""Unified transparent-background Apache ECharts 6.1 chart builders for IntelliRetain AI.

Every chart shares identical Dark Liquid Glass colors, crisp typography,
transparent canvas integration, rich hover tooltips, and accessible `alt=` names.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

COLORS = {
    "cyan": "#72DDF7",
    "indigo": "#9286ED",
    "success": "#41D9A8",
    "warning": "#F5B75E",
    "danger": "#FF727E",
    "info": "#72B6FF",
    "slate": "#9AAEC5",
    "grid": "rgba(148, 175, 206, 0.13)",
    "axis": "rgba(154, 174, 197, 0.45)",
    "text": "#EAF2FC",
    "muted": "#9AAEC5",
    "tooltip_bg": "rgba(9, 17, 32, 0.94)",
    "tooltip_border": "rgba(114, 221, 247, 0.34)",
}

SERIES_PALETTE = [
    COLORS["cyan"],
    COLORS["indigo"],
    COLORS["success"],
    COLORS["warning"],
    COLORS["danger"],
    COLORS["info"],
]


def base_chart_option(
    *,
    legend: bool = True,
    tooltip_trigger: str = "axis",
    grid: dict[str, Any] | None = None,
) -> dict[str, Any]:
    opt: dict[str, Any] = {
        "backgroundColor": "transparent",
        "color": SERIES_PALETTE,
        "textStyle": {
            "color": COLORS["text"],
            "fontFamily": "Plus Jakarta Sans, sans-serif",
            "fontSize": 12,
        },
        "tooltip": {
            "trigger": tooltip_trigger,
            "backgroundColor": COLORS["tooltip_bg"],
            "borderColor": COLORS["tooltip_border"],
            "borderWidth": 1,
            "textStyle": {"color": COLORS["text"], "fontSize": 12},
        },
        "grid": grid or {"left": 18, "right": 18, "top": 40 if legend else 20, "bottom": 36, "containLabel": True},
    }
    if legend:
        opt["legend"] = {
            "top": 0,
            "textStyle": {"color": COLORS["muted"], "fontSize": 12},
            "itemWidth": 12,
            "itemHeight": 8,
        }
    return opt


def axis_style(name: str = "", axis_type: str = "value", *, is_y: bool = False, **extra: Any) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "type": axis_type,
        "name": name,
        "nameLocation": "middle",
        "nameGap": 46 if is_y else 28,
        "nameTextStyle": {"color": COLORS["muted"], "fontSize": 11},
        "axisLine": {"lineStyle": {"color": COLORS["axis"]}},
        "axisLabel": {"color": COLORS["muted"], "fontSize": 11},
        "splitLine": {"lineStyle": {"color": COLORS["grid"], "type": "dashed"}},
    }
    cfg.update(extra)
    return cfg


def render_bar_chart(
    df: pd.DataFrame,
    *,
    x: str,
    y: str | list[str],
    alt: str,
    horizontal: bool = False,
    colors: list[str] | None = None,
    y_name: str = "",
    x_name: str = "",
    height: int = 310,
    key: str | None = None,
    stack: str | None = None,
    per_bar_colors: list[str] | None = None,
    value_formatter: str | None = None,
) -> None:
    """Render a clean, transparent ECharts bar chart."""
    y_cols = [y] if isinstance(y, str) else list(y)
    opt = base_chart_option(legend=len(y_cols) > 1, tooltip_trigger="axis")
    if colors:
        opt["color"] = colors
    if value_formatter:
        opt["tooltip"]["valueFormatter"] = value_formatter

    plot_df = df.copy()
    plot_df[x] = plot_df[x].astype(str)

    if per_bar_colors and len(y_cols) == 1:
        # Per-bar semantic coloring uses series.data with itemStyle
        cat_vals = plot_df[x].tolist()
        num_vals = [
            {
                "value": float(v) if pd.notna(v) else 0.0,
                "itemStyle": {"color": per_bar_colors[i % len(per_bar_colors)]},
            }
            for i, v in enumerate(plot_df[y_cols[0]].tolist())
        ]
        if horizontal:
            opt["grid"] = {"left": 12, "right": 22, "top": 38 if len(y_cols) > 1 else 16, "bottom": 38 if y_name else 24, "containLabel": True}
            opt["xAxis"] = axis_style(y_name, "value")
            opt["yAxis"] = axis_style(x_name, "category", is_y=True, data=cat_vals, splitLine={"show": False}, axisLabel={"color": COLORS["muted"], "fontSize": 11, "interval": 0})
        else:
            opt["grid"] = {"left": 24 if y_name else 14, "right": 16, "top": 38 if len(y_cols) > 1 else 16, "bottom": 38 if x_name else 26, "containLabel": True}
            cat_label_cfg = {"color": COLORS["muted"], "fontSize": 11}
            if len(cat_vals) <= 6:
                cat_label_cfg["interval"] = 0
            opt["xAxis"] = axis_style(x_name, "category", data=cat_vals, splitLine={"show": False}, axisLabel=cat_label_cfg)
            opt["yAxis"] = axis_style(y_name, "value", is_y=True)
        opt["series"] = [{"type": "bar", "name": y_cols[0], "data": num_vals, "barMaxWidth": 38}]
    else:
        opt["dataset"] = {"source": plot_df}
        if horizontal:
            opt["grid"] = {"left": 12, "right": 22, "top": 38 if len(y_cols) > 1 else 16, "bottom": 38 if y_name else 24, "containLabel": True}
            opt["xAxis"] = axis_style(y_name, "value")
            opt["yAxis"] = axis_style(x_name, "category", is_y=True, splitLine={"show": False}, axisLabel={"color": COLORS["muted"], "fontSize": 11, "interval": 0})
            opt["series"] = [
                {
                    "type": "bar",
                    "name": col,
                    "stack": stack,
                    "encode": {"x": col, "y": x},
                    "barMaxWidth": 34,
                }
                for col in y_cols
            ]
        else:
            opt["grid"] = {"left": 24 if y_name else 14, "right": 16, "top": 38 if len(y_cols) > 1 else 16, "bottom": 38 if x_name else 26, "containLabel": True}
            cat_label_cfg = {"color": COLORS["muted"], "fontSize": 11}
            if len(plot_df) <= 6:
                cat_label_cfg["interval"] = 0
            opt["xAxis"] = axis_style(x_name, "category", splitLine={"show": False}, axisLabel=cat_label_cfg)
            opt["yAxis"] = axis_style(y_name, "value", is_y=True)
            opt["series"] = [
                {
                    "type": "bar",
                    "name": col,
                    "stack": stack,
                    "encode": {"x": x, "y": col},
                    "barMaxWidth": 38,
                }
                for col in y_cols
            ]

    st.echarts_chart(opt, height=height, key=key, alt=alt)


def render_line_chart(
    df: pd.DataFrame,
    *,
    x: str,
    y: str | list[str],
    alt: str,
    y_name: str = "",
    x_name: str = "",
    height: int = 310,
    smooth: bool = True,
    area: bool = False,
    colors: list[str] | None = None,
    zoom: bool = False,
    key: str | None = None,
    mark_x: str | float | None = None,
    mark_label: str = "",
    y_min: float | None = None,
    y_max: float | None = None,
) -> None:
    """Render a transparent-background ECharts line or area chart."""
    y_cols = [y] if isinstance(y, str) else list(y)
    opt = base_chart_option(legend=len(y_cols) > 1, tooltip_trigger="axis")
    if colors:
        opt["color"] = colors
    plot_df = df.copy()
    is_numeric_x = pd.api.types.is_numeric_dtype(plot_df[x]) and not isinstance(mark_x, str)
    if not is_numeric_x:
        plot_df[x] = plot_df[x].astype(str)

    opt["grid"] = {
        "left": 28 if y_name else 16,
        "right": 18,
        "top": 40 if len(y_cols) > 1 else 20,
        "bottom": 42 if x_name else 28,
        "containLabel": True,
    }
    opt["dataset"] = {"source": plot_df}
    opt["xAxis"] = axis_style(
        x_name,
        "value" if is_numeric_x else "category",
        splitLine={"show": is_numeric_x, "lineStyle": {"color": COLORS["grid"], "type": "dashed"}},
    )
    y_extra: dict[str, Any] = {}
    if y_min is not None:
        y_extra["min"] = y_min
    if y_max is not None:
        y_extra["max"] = y_max
    opt["yAxis"] = axis_style(y_name, "value", is_y=True, **y_extra)

    if zoom:
        opt["dataZoom"] = [{"type": "inside"}]

    series_list = []
    for idx, col in enumerate(y_cols):
        s: dict[str, Any] = {
            "type": "line",
            "name": col,
            "smooth": smooth,
            "showSymbol": len(plot_df) <= 30,
            "symbolSize": 5,
            "lineStyle": {"width": 2.4},
            "encode": {"x": x, "y": col},
        }
        if area:
            s["areaStyle"] = {"opacity": 0.16}
        if idx == 0 and mark_x is not None:
            s["markLine"] = {
                "symbol": ["none", "none"],
                "lineStyle": {"type": "dashed", "color": COLORS["warning"], "width": 1.6},
                "label": {"formatter": mark_label or str(mark_x), "color": COLORS["warning"]},
                "data": [{"xAxis": mark_x}],
            }
        series_list.append(s)

    opt["series"] = series_list
    st.echarts_chart(opt, height=height, key=key, alt=alt)


def render_heatmap(
    matrix: np.ndarray | pd.DataFrame,
    *,
    x_labels: list[str],
    y_labels: list[str],
    alt: str,
    height: int = 310,
    vmin: float | None = None,
    vmax: float | None = None,
    color_stops: list[str] | None = None,
    precision: int = 2,
    key: str | None = None,
) -> None:
    """Render an annotated ECharts heatmap with transparent Liquid Glass styling."""
    arr = np.asarray(matrix, dtype=float)
    data = []
    for r in range(arr.shape[0]):
        for c in range(arr.shape[1]):
            v = float(arr[r, c])
            data.append([c, r, round(v, precision) if not np.isnan(v) else 0.0])

    lo = float(np.nanmin(arr)) if vmin is None else float(vmin)
    hi = float(np.nanmax(arr)) if vmax is None else float(vmax)
    if lo == hi:
        hi = lo + 1.0

    opt = base_chart_option(
        legend=False,
        tooltip_trigger="item",
        grid={"left": 18, "right": 18, "top": 14, "bottom": 62, "containLabel": True},
    )
    opt["tooltip"]["formatter"] = "{b}: {c}"
    x_label_cfg: dict[str, Any] = {"color": COLORS["muted"], "fontSize": 11}
    if len(x_labels) <= 8:
        x_label_cfg["interval"] = 0
    opt["xAxis"] = axis_style("", "category", data=x_labels, splitLine={"show": False}, axisLabel=x_label_cfg)
    opt["yAxis"] = axis_style("", "category", is_y=True, data=y_labels, splitLine={"show": False}, axisLabel={"color": COLORS["muted"], "fontSize": 11, "interval": 0})
    opt["visualMap"] = {
        "min": lo,
        "max": hi,
        "calculable": False,
        "orient": "horizontal",
        "left": "center",
        "bottom": 0,
        "textStyle": {"color": COLORS["muted"], "fontSize": 11},
        "inRange": {
            "color": color_stops or ["#0B1B30", "#193F69", "#2974AB", "#72DDF7"]
        },
    }
    opt["series"] = [
        {
            "type": "heatmap",
            "data": data,
            "label": {
                "show": len(x_labels) * len(y_labels) <= 64,
                "color": "#EAF2FC",
                "fontSize": 11,
                "fontFamily": "JetBrains Mono, monospace",
            },
            "itemStyle": {"borderColor": "rgba(6, 10, 18, 0.55)", "borderWidth": 2, "borderRadius": 5},
        }
    ]
    st.echarts_chart(opt, height=height, key=key, alt=alt)


def render_boxplot(
    groups: dict[str, list[float]],
    *,
    alt: str,
    y_name: str = "Net benefit (PKR)",
    height: int = 320,
    key: str | None = None,
) -> None:
    """Render an ECharts boxplot comparing distributions across policies/scenarios."""
    names = list(groups.keys())
    box_data = []
    for name in names:
        vals = np.asarray(groups[name], dtype=float)
        vals = vals[~np.isnan(vals)]
        if len(vals) == 0:
            box_data.append([0, 0, 0, 0, 0])
        else:
            q = np.percentile(vals, [0, 25, 50, 75, 100])
            box_data.append([round(float(v), 2) for v in q])

    opt = base_chart_option(legend=False, tooltip_trigger="item")
    opt["xAxis"] = axis_style("", "category", data=names, splitLine={"show": False})
    opt["yAxis"] = axis_style(y_name, "value")
    opt["series"] = [
        {
            "type": "boxplot",
            "name": y_name,
            "data": box_data,
            "itemStyle": {
                "color": "rgba(114, 221, 247, 0.22)",
                "borderColor": COLORS["cyan"],
                "borderWidth": 2,
            },
        }
    ]
    st.echarts_chart(opt, height=height, key=key, alt=alt)
