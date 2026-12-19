"""Theme & Liquid Glass runtime loader for IntelliRetain AI.

Loads modular CSS from `assets/css/` (injected via style-only `st.html`) and
mounts the singleton living particle-network canvas, ambient light mesh,
cursor-responsive optical glass reflection engine, and Display-P3-safe SVG
refraction filters via a zero-height Streamlit Custom Component v2
(`st.components.v2.component`, immune to `st.html` DOMPurify script/SVG stripping).
"""

from __future__ import annotations

import base64
import math
import struct
import zlib
from pathlib import Path

import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
CSS_DIR = ROOT_DIR / "assets" / "css"
JS_DIR = ROOT_DIR / "assets" / "js"

# nordify/css-liquid-glass optical constants (MIT)
_REFR_BAND = 0.39
_REFR_DEPTH = 0.50
_REFR_LIP_BAND = 0.30
_REFR_LIP = 5.0
_REFR_LIP_POW = 5.0
_REFR_WIDTH = 1.1
_REFR_REACH = 1.5
_UNPACK_MATRIX = "1 0 0 0 0  0 0 0 2 -1  0 0 0 0 0  0 0 0 0 1"


def _refr_profile(q: float) -> float:
    s = 1.0 - (1.0 - q) / _REFR_WIDTH
    u = max(0.0, min(1.0, (s - (1.0 - _REFR_BAND)) / _REFR_BAND))
    v = max(0.0, min(1.0, (s - (1.0 - _REFR_LIP_BAND)) / _REFR_LIP_BAND))
    d = (_REFR_DEPTH * u * u * (3.0 - 2.0 * u) + _REFR_LIP * (v**_REFR_LIP_POW)) * _REFR_WIDTH
    if q <= 1e-6 or d <= 0.0:
        return 0.0
    cap = q * _REFR_REACH
    x = d / cap
    return (cap * x) / ((1.0 + x**4) ** 0.25)


_REFR_PEAK = max(1e-6, *(_refr_profile(i / 500.0) / (i / 500.0) for i in range(1, 501)))


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(tag + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)


@st.cache_data(show_spinner=False)
def _bake_optical_field_png(tw: int = 96, th: int = 48, corner_frac: float = 0.28) -> str:
    """Bake a compact Display-P3-safe grey+alpha PNG inward refraction field."""
    r = max(2.0, min(tw, th) * corner_frac)
    pixels = bytearray(tw * th * 2)
    for j in range(th):
        py = j + 0.5
        vy = py - max(r, min(th - r, py))
        row_off = j * tw * 2
        for i in range(tw):
            px = i + 0.5
            vx = px - max(r, min(tw - r, px))
            dist = math.hypot(vx, vy)
            dx = 0.0
            dy = 0.0
            if dist >= 1e-6:
                p_val = _refr_profile(min(1.0, dist / r)) / _REFR_PEAK
                dx = (-p_val * vx) / dist
                dy = (-p_val * vy) / dist
            ex = max(0, min(255, int(round(127.5 + dx * 127.0))))
            ey = max(0, min(255, int(round(127.5 + dy * 127.0))))
            idx = row_off + i * 2
            pixels[idx] = ex
            pixels[idx + 1] = max(0, min(255, int(round(127.5 + ey * 0.5))))

    row_len = tw * 2
    raw = bytearray((row_len + 1) * th)
    for y in range(th):
        raw[y * (row_len + 1)] = 0
        raw[y * (row_len + 1) + 1 : (y + 1) * (row_len + 1)] = pixels[y * row_len : (y + 1) * row_len]
    ihdr = struct.pack(">IIBBBBB", tw, th, 8, 4, 0, 0, 0)
    png = (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", zlib.compress(bytes(raw), level=6))
        + _png_chunk(b"IEND", b"")
    )
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


@st.cache_data(show_spinner=False)
def _load_bundled_css() -> str:
    order = [
        "tokens.css",
        "background.css",
        "liquid-glass.css",
        "components.css",
        "responsive.css",
    ]
    parts = [(CSS_DIR / name).read_text(encoding="utf-8") for name in order if (CSS_DIR / name).exists()]
    return "\n\n".join(parts)


def _build_runtime_engine_js() -> str:
    """Wrap assets/js/background-effects.js & glass-interaction.js in a CCv2 ES module."""
    bg_js = (JS_DIR / "background-effects.js").read_text(encoding="utf-8")
    glass_js = (JS_DIR / "glass-interaction.js").read_text(encoding="utf-8")
    return (
        "export default function (component) {\n"
        "  const { data } = component;\n"
        "  const cfg = data || {};\n"
        '  document.documentElement.dataset.irReduced = cfg.reduced ? "1" : "0";\n'
        f"{bg_js}\n"
        f"{glass_js}\n"
        "  if (window.__IR_GLASS_ENGINE__ && Array.isArray(cfg.filterSpecs)) {\n"
        "    window.__IR_GLASS_ENGINE__.installSvgFilters(cfg.filterSpecs);\n"
        "  }\n"
        "  if (window.__IR_BG_ENGINE__) {\n"
        "    window.__IR_BG_ENGINE__.syncReducedState();\n"
        "  }\n"
        "}\n"
    )


_OPTICAL_ENGINE_COMPONENT = st.components.v2.component(
    "intelliretain_optical_engine",
    html='<div class="ir-engine-anchor" aria-hidden="true"></div>',
    css=".ir-engine-anchor { display: none; width: 0; height: 0; margin: 0; padding: 0; }",
    js=_build_runtime_engine_js(),
    isolate_styles=False,
)


def mount_liquid_glass_system(reduced_effects: bool = False) -> None:
    """Inject Dark Liquid Glass CSS and mount the CCv2 optical & particle background engine."""
    # 1. Style-only payload (routed to Streamlit's event container -> zero layout height)
    st.html(f"<style>\n{_load_bundled_css()}\n</style>")

    # 2. Zero-height CCv2 module mounts #ir-ambient-mesh, #ir-bg-canvas, #ir-svg-defs & LERP optics
    metric_png = _bake_optical_field_png(96, 48, 0.28)
    ctrl_png = _bake_optical_field_png(128, 36, 0.34)
    filter_specs = [
        {"id": "ir-refract-metric", "href": metric_png, "unpack": _UNPACK_MATRIX, "scale": 0.018},
        {"id": "ir-refract-ctrl", "href": ctrl_png, "unpack": _UNPACK_MATRIX, "scale": 0.022},
    ]
    _OPTICAL_ENGINE_COMPONENT(
        data={"reduced": bool(reduced_effects), "filterSpecs": filter_specs},
        key="ir_optical_runtime",
        height="content",
    )
