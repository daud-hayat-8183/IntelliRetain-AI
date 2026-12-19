"""Reusable Dark Liquid Glass UI components shared across all 8 views."""

from __future__ import annotations

import html
import re
from typing import Any

import streamlit as st


def _format_inline_markup(text: str) -> str:
    """Safely escape text and render inline `code` and **bold** spans."""
    escaped = html.escape(str(text))
    escaped = re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", escaped)
    return escaped


def render_sidebar_brand() -> None:
    """Render the restrained IntelliRetain AI geometric mark and identity in the sidebar."""
    st.html(
        """
        <div class="ir-brand-card">
          <div class="ir-brand-row">
            <span class="ir-brand-mark" aria-hidden="true">IR</span>
            <div>
              <div class="ir-brand-name" translate="no">IntelliRetain AI</div>
              <div class="ir-brand-sub">Retention Intelligence · COMSATS</div>
            </div>
          </div>
        </div>
        """
    )


def page_header(
    title: str,
    subtitle: str,
    *,
    pills: list[tuple[str, str]] | None = None,
) -> None:
    """Render a consistent top contextual page header with optional semantic pills.

    `pills` accepts a list of `(label, variant)` where variant is one of:
    `"info"`, `"success"`, `"warning"`, `"danger"`, `"indigo"`.
    """
    dot_colors = {
        "info": "#72B6FF",
        "success": "#41D9A8",
        "warning": "#F5B75E",
        "danger": "#FF727E",
        "indigo": "#9286ED",
    }
    pill_html = ""
    if pills:
        items = []
        for label, variant in pills:
            v = variant if variant in dot_colors else "info"
            dot = dot_colors[v]
            items.append(
                f'<span class="ir-pill ir-pill--{v}">'
                f'<span class="ir-pill-dot" style="background:{dot};" aria-hidden="true"></span>'
                f"{html.escape(label)}</span>"
            )
        pill_html = f'<div class="ir-page-meta">{"".join(items)}</div>'

    st.html(
        f"""
        <header class="ir-page-header">
          <div>
            <h1 class="ir-page-title">{html.escape(title)}</h1>
            <p class="ir-page-subtitle">{_format_inline_markup(subtitle)}</p>
          </div>
          {pill_html}
        </header>
        """
    )


def render_kpi_grid(cards: list[dict[str, Any]]) -> None:
    """Render a responsive Liquid Glass KPI metric grid.

    Each card dict supports: `label`, `value`, `sub` (optional), `accent`
    (`"cyan"` | `"success"` | `"warning"` | `"danger"`), `pill` (optional tuple).
    """
    chunks = []
    for c in cards:
        accent = c.get("accent", "cyan")
        label = html.escape(str(c["label"]))
        value = html.escape(str(c["value"]))
        sub = html.escape(str(c.get("sub", "")))
        pill = c.get("pill")
        pill_markup = ""
        if pill:
            p_text, p_var = pill
            pill_markup = f'<span class="ir-pill ir-pill--{p_var}" style="padding:0.15rem 0.5rem;font-size:0.7rem;">{html.escape(p_text)}</span>'
        sub_html = f'<div class="ir-kpi-sub">{pill_markup}<span>{sub}</span></div>' if (sub or pill_markup) else ""
        chunks.append(
            f"""
            <div class="ir-kpi-card ir-kpi-accent-{accent}">
              <div class="ir-kpi-label">{label}</div>
              <div class="ir-kpi-value">{value}</div>
              {sub_html}
            </div>
            """
        )
    st.html(f'<div class="ir-kpi-grid">{"".join(chunks)}</div>')


def section_header(title: str, note: str = "") -> None:
    """Render a crisp card section title with optional explanatory subtitle."""
    note_html = f'<p class="ir-section-note">{_format_inline_markup(note)}</p>' if note else ""
    st.html(
        f"""
        <div class="ir-section-head">
          <div>
            <h3 class="ir-section-title">{html.escape(title)}</h3>
            {note_html}
          </div>
        </div>
        """
    )


def probability_meter(
    label: str,
    probability: float,
    *,
    color: str = "#72DDF7",
    right_text: str | None = None,
) -> None:
    """Render a smooth animated probability or utilization bar inside a glass card."""
    pct = max(0.0, min(100.0, float(probability) * 100.0))
    display_right = right_text if right_text is not None else f"{pct:.1f}%"
    st.html(
        f"""
        <div class="ir-meter-wrap">
          <div class="ir-meter-labels">
            <span>{html.escape(label)}</span>
            <strong>{html.escape(display_right)}</strong>
          </div>
          <div class="ir-meter-track" role="progressbar" aria-valuenow="{pct:.1f}" aria-valuemin="0" aria-valuemax="100" aria-label="{html.escape(label)}">
            <div class="ir-meter-fill" style="width:{pct:.2f}%;background:linear-gradient(90deg,{color}99,{color});"></div>
          </div>
        </div>
        """
    )


def methodology_callout(title: str, body: str, *, variant: str = "info") -> None:
    """Render a clear methodology, provenance, or simulator-assumption disclosure."""
    cls = f"ir-callout ir-callout--{variant}" if variant in ("warning", "success") else "ir-callout"
    st.html(
        f"""
        <div class="{cls}">
          <strong>{html.escape(title)}:</strong> {_format_inline_markup(body)}
        </div>
        """
    )


def risk_badge_html(risk: str) -> str:
    """Return semantic pill HTML for low / medium / high risk labels."""
    r = str(risk).strip().lower()
    mapping = {
        "high": ("High Risk", "danger", "#FF727E"),
        "medium": ("Medium Risk", "warning", "#F5B75E"),
        "low": ("Low Risk", "success", "#41D9A8"),
        "at_risk": ("At-Risk", "danger", "#FF727E"),
        "neutral": ("Neutral", "warning", "#F5B75E"),
        "engaged": ("Engaged", "success", "#41D9A8"),
    }
    text, var, dot = mapping.get(r, (str(risk).title(), "info", "#72B6FF"))
    return (
        f'<span class="ir-pill ir-pill--{var}">'
        f'<span class="ir-pill-dot" style="background:{dot};" aria-hidden="true"></span>'
        f"{html.escape(text)}</span>"
    )
