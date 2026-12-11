"""Presentation layer for the FruitFreshnessAI research console.

Pure functions that turn verified evidence (reporting/history/predict) into
HTML and inline SVG. No file writes, no model calls and no invented numbers:
every renderer accepts real data and falls back to an explicit empty state.
"""

import base64
import html
import io
import math

import theme

UNKNOWN = "Not available"

MODEL_FAMILY = {
    "MobileNetV2": "CNN · transfer learning · ONNX Runtime",
    "k-NN": "Instance-based · RGB histogram",
    "Linear SVM": "Linear classifier · RGB histogram",
}
MODEL_ARTIFACT = {
    "MobileNetV2": "mobilenetv2.onnx",
    "k-NN": "baseline_knn.joblib",
    "Linear SVM": "baseline_linear_svm.joblib",
}
MODEL_COLOR = {
    "MobileNetV2": "var(--ff-emerald)",
    "k-NN": "var(--ff-cyan)",
    "Linear SVM": "var(--ff-orange)",
}

SCORE_LABELS = {
    "softmax": "Softmax model score (uncalibrated)",
    "vote_fraction": "Neighbour vote share (k=7, distance-weighted)",
    "margin": "Decision margin (not a probability)",
}
SCORE_NOTES = {
    "softmax": "Normalized over the six logits by softmax. It is a model score, not calibrated probability or accuracy.",
    "vote_fraction": "Share of the distance-weighted k=7 neighbour votes. Not a calibrated probability of correctness.",
    "margin": "Signed distance to the SVM decision hyperplane. It is not a percentage and is never converted to one.",
}

CLASS_ORDER_FALLBACK = [
    "fresh_apple",
    "fresh_banana",
    "fresh_orange",
    "rotten_apple",
    "rotten_banana",
    "rotten_orange",
]

_COMPARISON_METRICS = [
    ("test_accuracy", "Accuracy"),
    ("test_precision_macro", "Precision"),
    ("test_recall_macro", "Recall"),
    ("test_f1_macro", "F1"),
]


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def esc(value) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


def safe_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def safe_int(value):
    number = safe_float(value)
    if number is None or not number.is_integer() or number < 0:
        return None
    return int(number)


def fmt_int(value) -> str:
    number = safe_int(value)
    return f"{number:,}" if number is not None else UNKNOWN


def fmt_dec(value, digits: int = 2) -> str:
    number = safe_float(value)
    if number is None:
        return UNKNOWN
    return f"{number:,.{digits}f}"


def fmt_pct(value, digits: int = 2) -> str:
    """Accept a 0..1 ratio (or 1..100 percent) and format as a percentage."""
    number = safe_float(value)
    if number is None:
        return UNKNOWN
    if 0.0 <= number <= 1.0:
        number *= 100.0
    return f"{number:.{digits}f}%"


def fmt_bytes(value) -> str:
    number = safe_float(value)
    if number is None or number < 0:
        return UNKNOWN
    if number < 1024:
        return f"{number:.0f} B"
    if number < 1024 ** 2:
        return f"{number / 1024:.1f} KB"
    return f"{number / (1024 ** 2):.2f} MB"


def fmt_ms(value) -> str:
    number = safe_float(value)
    return f"{number:.1f} ms" if number is not None else "—"


def fmt_seconds(value) -> str:
    number = safe_float(value)
    if number is None:
        return UNKNOWN
    if number >= 3600:
        return f"{number / 3600:.2f} h"
    if number >= 60:
        return f"{number / 60:.1f} min"
    return f"{number:.1f} s"


def pretty_class(label) -> str:
    text = str(label or "").strip()
    if not text:
        return "Unknown"
    prefix, _, fruit = text.partition("_")
    fruit_name = fruit.replace("_", " ").strip().title() if fruit else ""
    if prefix == "fresh":
        return f"Fresh {fruit_name}".strip()
    if prefix == "rotten":
        return f"Rotten {fruit_name}".strip()
    return text.replace("_", " ").title()


def fruit_of(label) -> str:
    text = str(label or "").strip()
    _, _, fruit = text.partition("_")
    return (fruit or text).replace("_", " ").strip().title() or "Unknown"


def freshness_of(label) -> str:
    text = str(label or "").strip().lower()
    if text.startswith("fresh"):
        return "Fresh"
    if text.startswith("rotten"):
        return "Rotten"
    return "Unknown"


def freshness_modifier(label) -> str:
    value = freshness_of(label)
    return value.lower() if value in {"Fresh", "Rotten"} else "neutral"


def score_label(score_type) -> str:
    return SCORE_LABELS.get(str(score_type or ""), "No compatible model score")


def score_note(score_type) -> str:
    return SCORE_NOTES.get(str(score_type or ""), "This model did not expose a score for the prediction.")


def score_value_text(score, score_type) -> str:
    if score is None:
        return "—"
    if score_type == "margin":
        number = safe_float(score)
        return f"{number:.4f} (margin, not a percentage)" if number is not None else str(score)
    number = safe_float(score)
    return f"{number:.4f}" if number is not None else str(score)


def image_data_uri(image, max_side: int = 760) -> str:
    """Downscale an uploaded PIL image to a private data URI for the analysis panel."""
    try:
        work = image.copy().convert("RGB")
        work.thumbnail((max_side, max_side))
        buffer = io.BytesIO()
        work.save(buffer, format="JPEG", quality=84, optimize=True)
        encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{encoded}"
    except Exception:
        return ""


def pct_width(value, maximum: float = 1.0) -> float:
    number = safe_float(value)
    if number is None or maximum <= 0:
        return 0.0
    return max(0.0, min(100.0, number / maximum * 100.0))


# ---------------------------------------------------------------------------
# Shell: sidebar, top bar, page header
# ---------------------------------------------------------------------------

def _model_status_row(name: str, statuses: dict) -> str:
    info = statuses.get(name) if isinstance(statuses, dict) else None
    ok = bool(isinstance(info, dict) and info.get("ok"))
    error = str((info or {}).get("error") or "") if isinstance(info, dict) else "Status unavailable"
    dot = "ff-dot--ok" if ok else "ff-dot--bad"
    label = "Ready" if ok else "Error"
    title = "" if ok else f' title="{esc(error)}"'
    return (
        f'<div class="ff-status-row"{title}><span><i class="ff-dot {dot}"></i>{esc(name)}</span>'
        f'<span class="ff-status-state">{label}</span></div>'
    )


def sidebar_html(statuses: dict) -> str:
    nav = []
    for index, page in enumerate(theme.PAGE_META):
        active = " is-active" if index == 0 else ""
        current = ' aria-current="page"' if index == 0 else ""
        nav.append(
            f'<a href="#" class="ff-nav-item{active}" data-ff-nav="{index}"{current} title="{esc(page["label"])}">'
            f'{theme.icon(page["id"], 18)}<span class="ff-nav-label">{esc(page["label"])}</span></a>'
        )
    rows = "".join(_model_status_row(name, statuses) for name in ("MobileNetV2", "k-NN", "Linear SVM"))
    return f'''
<div class="ff-sidebar-inner">
  <div class="ff-brand">
    {theme.brand_mark(44)}
    <div class="ff-brand-text">
      <span class="ff-brand-name">FruitFreshness<em>AI</em></span>
      <span class="ff-brand-sub">Fruit Quality Intelligence</span>
    </div>
  </div>
  <div class="ff-side-head">
    <span class="ff-side-label">Workspace</span>
    <button class="ff-pin-btn" type="button" data-ff-action="toggle-pin" aria-label="Pin sidebar" aria-pressed="false" title="Pin sidebar">{theme.icon("pin", 15)}</button>
  </div>
  <nav class="ff-nav" aria-label="Primary navigation">{"".join(nav)}</nav>
  <div class="ff-side-status">
    <div class="ff-side-status-head">System status <span class="ff-live-dot"></span></div>
    {rows}
    <div class="ff-side-status-foot">Verified from model artifacts at startup · ONNX Runtime + joblib</div>
  </div>
  <button class="ff-theme-btn" type="button" data-ff-action="toggle-theme" aria-label="Switch theme">
    {theme.icon("moon", 17, "ff-when-dark")}{theme.icon("sun", 17, "ff-when-light")}
    <span class="ff-nav-label"><span class="ff-when-dark">Dark interface</span><span class="ff-when-light">Light interface</span></span>
    <span class="ff-switch" aria-hidden="true"></span>
  </button>
</div>'''


def topbar_html(statuses: dict) -> str:
    statuses = statuses if isinstance(statuses, dict) else {}
    ready = sum(1 for name in ("MobileNetV2", "k-NN", "Linear SVM") if (statuses.get(name) or {}).get("ok"))
    if ready == 3:
        tone, text, title = "ok", "3/3 models ready", "All model artifacts loaded and verified."
    elif ready:
        tone, text, title = "warn", f"{ready}/3 models ready", "At least one model artifact failed to load; see System status."
    else:
        tone, text, title = "bad", "Models unavailable", "Model artifacts could not be loaded; inference is unavailable."
    first = theme.PAGE_META[0]
    return f'''
<div class="ff-backdrop" data-ff-action="close-nav"></div>
<header class="ff-topbar">
  <button class="ff-icon-btn ff-menu-btn" type="button" data-ff-action="toggle-sidebar" aria-label="Toggle navigation" aria-controls="ff-sidebar" aria-expanded="false">{theme.icon("menu", 19)}</button>
  <div class="ff-topbar-context">
    <div class="ff-crumbs"><span>Research Console</span><span class="sep">/</span><span data-ff-page-eyebrow>{esc(first["eyebrow"])}</span></div>
    <div class="ff-topbar-title" data-ff-page-title>{esc(first["title"])}</div>
  </div>
  <div class="ff-topbar-actions">
    <span class="ff-status-pill ff-status-pill--{tone}" title="{esc(title)}"><i class="ff-dot ff-dot--{('ok' if tone == 'ok' else 'bad')}"></i>{esc(text)}</span>
    <button class="ff-icon-btn" type="button" data-ff-action="toggle-theme" aria-label="Switch theme" aria-pressed="false">
      {theme.icon("moon", 18, "ff-when-dark")}{theme.icon("sun", 18, "ff-when-light")}
    </button>
    <button class="ff-btn ff-btn-primary ff-btn-sm ff-topbar-cta" type="button" data-ff-nav="1">New analysis {theme.icon("arrow-right", 15)}</button>
  </div>
</header>'''


def figure_caption(title: str, files: str) -> str:
    return f'<div class="ff-figure-caption"><b>{esc(title)}</b><code>{esc(files)}</code></div>'


def page_head(eyebrow: str, title: str, subtitle: str, actions_html: str = "") -> str:
    actions = f'<div class="ff-page-actions">{actions_html}</div>' if actions_html else ""
    return f'''
<div class="ff-page-head">
  <div>
    <div class="ff-eyebrow">{theme.icon("sparkles", 13)} {esc(eyebrow)}</div>
    <h1 class="ff-page-title">{esc(title)}</h1>
    <p class="ff-page-sub">{esc(subtitle)}</p>
  </div>
  {actions}
</div>'''


def section_head(title: str, description: str = "", icon_name: str = "analytics", extra: str = "") -> str:
    desc = f"<p>{esc(description)}</p>" if description else ""
    return f'''
<div class="ff-section-head">
  <div><h2>{theme.icon(icon_name, 17)} {esc(title)}</h2>{desc}</div>
  {extra}
</div>'''


def callout(message_html: str, tone: str = "info", icon_name: str = "info") -> str:
    cls = {"warn": "ff-callout--warn", "ok": "ff-callout--ok", "danger": "ff-callout--danger"}.get(tone, "")
    return f'<div class="ff-callout {cls}">{theme.icon(icon_name, 16)}<div>{message_html}</div></div>'


def fold(title: str, body_html: str, open_fold: bool = False) -> str:
    opened = " open" if open_fold else ""
    return f'<details class="ff-fold"{opened}><summary>{esc(title)}</summary><div class="ff-fold-body">{body_html}</div></details>'


# ---------------------------------------------------------------------------
# Dashboard
# ---------------------------------------------------------------------------

_NETWORK_EDGES = [
    (60, 66, 176, 34), (60, 66, 176, 92), (60, 66, 176, 150),
    (60, 140, 176, 34), (60, 140, 176, 92), (60, 140, 176, 150), (60, 140, 176, 208),
    (60, 214, 176, 92), (60, 214, 176, 150), (60, 214, 176, 208),
    (176, 34, 292, 62), (176, 34, 292, 140),
    (176, 92, 292, 62), (176, 92, 292, 140), (176, 92, 292, 218),
    (176, 150, 292, 62), (176, 150, 292, 140), (176, 150, 292, 218),
    (176, 208, 292, 140), (176, 208, 292, 218),
    (292, 62, 368, 100), (292, 140, 368, 100), (292, 140, 368, 180), (292, 218, 368, 180),
]


def _network_svg() -> str:
    edges = "".join(
        f'<line class="ff-net-edge{" ff-net-edge--warm" if index % 7 == 3 else ""}" '
        f'x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"/>'
        for index, (x1, y1, x2, y2) in enumerate(_NETWORK_EDGES)
    )
    nodes = []
    for x, ys, cls in (
        (60, (66, 140, 214), ""),
        (176, (34, 92, 150, 208), ""),
        (292, (62, 140, 218), "--core"),
        (368, (100, 180), "--warm"),
    ):
        for y in ys:
            nodes.append(f'<circle class="ff-net-node{cls}" cx="{x}" cy="{y}" r="5.4"/>')
    pulses = (
        '<circle class="ff-net-pulse" cx="176" cy="92" r="2.6"><animate attributeName="opacity" values="0.3;1;0.3" dur="3.2s" repeatCount="indefinite"/></circle>'
        '<circle class="ff-net-pulse ff-net-pulse--emerald" cx="292" cy="140" r="2.6"><animate attributeName="opacity" values="1;0.35;1" dur="3.8s" repeatCount="indefinite"/></circle>'
        '<circle class="ff-net-pulse ff-net-pulse--orange" cx="368" cy="180" r="2.4"><animate attributeName="opacity" values="0.4;1;0.4" dur="4.2s" repeatCount="indefinite"/></circle>'
    )
    labels = (
        '<text class="ff-net-label" x="60" y="246" text-anchor="middle">IMAGE</text>'
        '<text class="ff-net-label" x="176" y="246" text-anchor="middle">FEATURES</text>'
        '<text class="ff-net-label" x="292" y="246" text-anchor="middle">MODEL</text>'
        '<text class="ff-net-label" x="368" y="246" text-anchor="middle">CLASS</text>'
    )
    return (
        '<svg viewBox="0 0 420 260" role="img" aria-label="Abstract neural network used to illustrate the computer-vision pipeline">'
        '<circle class="ff-net-ring" cx="210" cy="130" r="116"/>'
        + edges + "".join(nodes) + pulses + labels + "</svg>"
    )


def dashboard_hero(total_epochs=None, num_classes=None) -> str:
    epochs_value = safe_int(total_epochs)
    classes_value = safe_int(num_classes)
    epochs_chip = f'{epochs_value} training epochs' if epochs_value is not None else "verified training evidence"
    classes_chip = f'{classes_value} fruit classes' if classes_value is not None else "fixed class map"
    return f'''
<section class="ff-hero ff-reveal">
  <div class="ff-hero-copy">
    <div class="ff-eyebrow">{theme.icon("leaf", 13)} Agricultural computer vision</div>
    <h1>Fruit Intelligence,<br/>Powered by AI.</h1>
    <p>Advanced computer vision for fruit freshness classification and post-harvest quality assessment. Three verified models, one honest evidence trail.</p>
    <div class="ff-hero-actions">
      <button class="ff-btn ff-btn-primary" type="button" data-ff-nav="1">{theme.icon("scan", 17)} Start classification</button>
      <button class="ff-btn ff-btn-ghost" type="button" data-ff-nav="3">{theme.icon("analytics", 17)} Explore research results</button>
    </div>
    <div class="ff-hero-chips">
      <span class="ff-chip">{theme.icon("layers", 13)} 3 trained models</span>
      <span class="ff-chip">{theme.icon("target", 13)} {esc(classes_chip)}</span>
      <span class="ff-chip">{theme.icon("cpu", 13)} ONNX Runtime · CPU</span>
      <span class="ff-chip">{theme.icon("clock", 13)} {esc(epochs_chip)}</span>
    </div>
  </div>
  <div class="ff-hero-net" aria-hidden="true">{_network_svg()}</div>
</section>'''



def pipeline_steps_html() -> str:
    steps = [
        ("01", "Image intake", "One fruit · JPG / PNG / WebP"),
        ("02", "Feature extraction", "Histogram or MobileNetV2 backbone"),
        ("03", "Model inference", "Six-class prediction"),
        ("04", "Quality verdict", "Fresh or rotten, with model evidence"),
    ]
    cells = "".join(
        f'<div class="ff-step"><span class="ff-step-num">{num}</span><div><b>{esc(title)}</b><span>{esc(sub)}</span></div></div>'
        for num, title, sub in steps
    )
    return f'<div class="ff-steps">{cells}</div>'


def kpi_card(
    label: str,
    value: str,
    *,
    sub: str = "",
    icon_name: str = "target",
    tone: str = "",
    tip: str = "",
    accent: bool = False,
    count: float | None = None,
    decimals: int = 0,
    prefix: str = "",
    suffix: str = "",
    value_sm: bool = False,
) -> str:
    tip_html = f'<span class="ff-tip" tabindex="0" data-tip="{esc(tip)}">{theme.icon("info", 13)}</span>' if tip else ""
    icon_cls = f"ff-kpi-icon--{tone}" if tone else ""
    value_cls = "ff-kpi-value ff-kpi-value--sm" if value_sm else "ff-kpi-value"
    if count is not None:
        count_attrs = (
            f' data-ff-count="{count}" data-ff-decimals="{decimals}"'
            f' data-ff-prefix="{esc(prefix)}" data-ff-suffix="{esc(suffix)}"'
        )
        value_html = f'<div class="{value_cls}"{count_attrs}>{esc(value)}</div>'
    else:
        value_html = f'<div class="{value_cls}">{esc(value)}</div>'
    sub_html = f'<div class="ff-kpi-sub">{esc(sub)}</div>' if sub else ""
    accent_cls = " ff-kpi--accent" if accent else ""
    return f'''
<div class="ff-card ff-kpi ff-reveal{accent_cls}">
  <div class="ff-kpi-top"><span class="ff-kpi-label">{esc(label)}</span>{tip_html}</div>
  <div class="ff-kpi-top"><span class="ff-kpi-icon {icon_cls}">{theme.icon(icon_name, 16)}</span></div>
  {value_html}
  {sub_html}
</div>'''


def kpi_grid(cards: list) -> str:
    return '<div class="ff-grid ff-grid--kpi ff-kpi-grid">' + "".join(cards) + "</div>"


def model_health_html(models: list) -> str:
    cards = []
    for model in models:
        ok = bool(model.get("ok"))
        tone = "ff-status-pill--ok" if ok else "ff-status-pill--bad"
        status_text = "Ready" if ok else "Unavailable"
        title = "" if ok else f' title="{esc(model.get("error") or "Model failed to load")}"'
        error_html = "" if ok else f'<div class="ff-compare-error">Load error: {esc(model.get("error") or "unknown")}</div>'
        cards.append(f'''
<div class="ff-card ff-model-card">
  <div class="ff-model-head">
    <div>
      <div class="ff-model-name">{theme.icon("cpu", 15)} {esc(model.get("name"))}</div>
      <div class="ff-model-resource">{esc(MODEL_FAMILY.get(model.get("name"), "Model"))}</div>
    </div>
    <span class="ff-status-pill {tone}"{title}><i class="ff-dot ff-dot--{('ok' if ok else 'bad')}"></i>{status_text}</span>
  </div>
  <div class="ff-model-meta">
    <div class="ff-mini-stat"><span>Artifact</span><b>{esc(model.get("artifact_bytes_text", "—"))}</b></div>
    <div class="ff-mini-stat"><span>Test F1</span><b>{esc(model.get("f1_text", "—"))}</b></div>
  </div>
  <div class="ff-model-note">{esc(model.get("artifact") or "artifact not found")} · {esc(model.get("score_kind") or "prediction")}</div>
  {error_html}
</div>''')
    return '<div class="ff-grid ff-grid--3">' + "".join(cards) + "</div>"


def insight_cards_html(items: list) -> str:
    cards = []
    for item in items:
        tone_cls = " ff-insight--warn" if item.get("tone") == "warn" else ""
        cards.append(f'''
<div class="ff-card ff-insight{tone_cls}">
  <span class="ff-insight-icon">{theme.icon(item.get("icon", "zap"), 17)}</span>
  <h3>{esc(item.get("title"))}</h3>
  <p>{item.get("body", "")}</p>
</div>''')
    return '<div class="ff-grid ff-grid--3">' + "".join(cards) + "</div>"


def evidence_chips(summary: dict) -> str:
    missing = (summary or {}).get("missing_files") or []
    warnings = (summary or {}).get("warnings") or []
    if missing:
        chips = [
            f'<span class="ff-chip ff-chip--orange">{theme.icon("alert", 13)} {len(missing)} evidence file(s) missing</span>',
            '<span class="ff-chip">No synthetic numbers are substituted</span>',
        ]
        return '<div class="ff-inline">' + "".join(chips) + "</div>"
    chips = [
        f'<span class="ff-chip ff-chip--emerald">{theme.icon("check", 13)} Evidence bundle complete</span>',
        '<span class="ff-chip">results/reports · results/charts · results/predictions</span>',
    ]
    if warnings:
        chips.append(f'<span class="ff-chip ff-chip--orange">{theme.icon("alert", 13)} {len(warnings)} consistency warning(s)</span>')
    return '<div class="ff-inline">' + "".join(chips) + "</div>"


# ---------------------------------------------------------------------------
# Classification studio
# ---------------------------------------------------------------------------

def upload_meta_html(info: dict | None) -> str:
    if not info:
        return callout(
            "<b>One fruit per image.</b> JPG, PNG or WebP. This shared image is reused by Model Comparison "
            "and Testing &amp; History; the app never runs a model automatically.",
            tone="info",
            icon_name="upload",
        )
    if not info.get("ok"):
        return callout(
            f'<b>Unreadable image.</b> {esc(info.get("error") or "The file could not be opened.")} Choose a JPG, PNG or WebP image.',
            tone="danger",
            icon_name="alert",
        )
    chips = [
        f'<span class="ff-chip">{theme.icon("image", 13)} {esc(info.get("format") or "image")}</span>',
        f'<span class="ff-chip">{esc(info.get("width"))}×{esc(info.get("height"))} px</span>',
        f'<span class="ff-chip">{esc(info.get("size_text"))}</span>',
    ]
    return f'''
<div class="ff-inline" style="margin-top:2px">
  <span class="ff-upload-meta"><b>{esc(info.get("filename"))}</b></span>
</div>
<div class="ff-inline">{"".join(chips)}<span class="ff-chip ff-chip--emerald">{theme.icon("check", 12)} Ready to analyze</span></div>'''


def model_choice_cards(comparison_rows: list, artifacts=None) -> str:
    rows = {str(row.get("model")): row for row in comparison_rows or [] if isinstance(row, dict)}
    artifact_sizes = {
        item.get("filename"): item.get("bytes")
        for item in artifacts or []
        if isinstance(item, dict) and item.get("filename")
    }
    short_kind = {
        "MobileNetV2": "softmax score",
        "k-NN": "vote share",
        "Linear SVM": "signed margin",
    }
    cards = []
    for name, family in MODEL_FAMILY.items():
        row = rows.get(name) or {}
        f1 = row.get("test_f1_macro")
        accuracy = row.get("test_accuracy")
        artifact = artifact_sizes.get(MODEL_ARTIFACT.get(name))
        cards.append(f'''
<div class="ff-card ff-compare-card">
  <div class="ff-compare-name">{esc(name)}</div>
  <div class="ff-model-resource">{esc(family)}</div>
  <div class="ff-inline" style="margin-top:2px">
    <span class="ff-chip">Acc {esc(fmt_pct(accuracy))}</span>
    <span class="ff-chip">F1 {esc(fmt_pct(f1))}</span>
  </div>
  <div class="ff-model-note">{esc(short_kind.get(name, "model score"))} · artifact {esc(fmt_bytes(artifact))}</div>
</div>''')
    return '<div class="ff-grid ff-grid--3">' + "".join(cards) + "</div>"


def empty_analysis_html() -> str:
    return f'''
<div class="ff-analysis ff-analysis--empty">
  <div class="ff-empty" style="border:none;min-height:220px;border-radius:0">
    <span class="ff-empty-icon">{theme.icon("scan", 22)}</span>
    <h3>Analysis panel is waiting</h3>
    <p>Upload an image, choose a model and run a classification. Results here always come from a real inference on the shared image.</p>
    <div class="ff-inline" style="justify-content:center">
      <span class="ff-chip">Real inference</span>
      <span class="ff-chip">No mock predictions</span>
    </div>
  </div>
</div>'''


def analysis_error_html(model_name: str, message: str) -> str:
    return f'''
<div class="ff-analysis ff-analysis--empty">
  <div class="ff-card" style="border:none;box-shadow:none;background:transparent">
    <div class="ff-inline" style="color:var(--ff-coral)">{theme.icon("alert", 18)} <b>Analysis unavailable</b></div>
    <p class="ff-analysis-note" style="margin-top:8px">Model: <b>{esc(model_name or "—")}</b></p>
    <p class="ff-analysis-note" style="margin-top:4px;color:var(--ff-coral)">{esc(message)}</p>
    <p class="ff-analysis-note" style="margin-top:10px">Check the artifact files in <code>models/</code> and the System status panel. No label was assigned.</p>
  </div>
</div>'''


def scanning_panel_html(thumb_uri: str, model_name: str) -> str:
    media = (
        f'<img src="{thumb_uri}" alt="Uploaded fruit being analyzed"/>'
        if thumb_uri else ""
    )
    return f'''
<div class="ff-analysis ff-scanning">
  <div class="ff-analysis-media">
    {media}
    <div class="ff-scan-overlay"></div>
    <div class="ff-scanline"></div>
    <span class="ff-scan-corner ff-scan-corner--tl"></span>
    <span class="ff-scan-corner ff-scan-corner--tr"></span>
    <span class="ff-scan-corner ff-scan-corner--bl"></span>
    <span class="ff-scan-corner ff-scan-corner--br"></span>
    <span class="ff-media-tag">{theme.icon("scan", 12)} analyzing</span>
  </div>
  <div class="ff-analysis-body">
    <div class="ff-kicker">Computer vision pipeline</div>
    <div class="ff-verdict ff-verdict--unknown">Analyzing image…</div>
    <p class="ff-analysis-note">Running the real <b>{esc(model_name)}</b> inference on the shared image. No prediction is shown until the model returns.</p>
    <div class="ff-scan-steps">
      <div class="ff-scan-step"><span class="ff-spinner"></span> Preprocessing image</div>
      <div class="ff-scan-step">{theme.icon("cpu", 14)} Executing {esc(model_name)}</div>
      <div class="ff-scan-step">{theme.icon("target", 14)} Decoding class scores</div>
    </div>
    <div class="ff-skeleton ff-skeleton--wide"></div>
    <div class="ff-skeleton ff-skeleton--mid"></div>
  </div>
</div>'''


def distribution_html(class_names: list, result: dict) -> str:
    scores = result.get("class_scores")
    kind = result.get("score_type")
    if not isinstance(scores, (list, tuple)) or len(scores) != len(class_names) or not class_names:
        return ""
    values = [safe_float(value) for value in scores]
    if any(value is None for value in values):
        return ""
    top_label = str(result.get("label") or "")
    if kind in {"softmax", "vote_fraction"}:
        head = "Probability distribution" if kind == "softmax" else "Neighbour vote distribution"
        note = (
            "Softmax over the six logits — a model score, not a calibrated probability."
            if kind == "softmax"
            else "Distance-weighted share of the k=7 nearest neighbours — not a calibrated probability."
        )
        rows = []
        for label, value in zip(class_names, values):
            width = max(0.0, min(100.0, float(value) * 100.0))
            top_cls = " is-top" if label == top_label else ""
            rows.append(f'''
<div class="ff-dist-row{top_cls}">
  <span class="ff-dist-label">{esc(pretty_class(label))}</span>
  <span class="ff-dist-track"><span class="ff-dist-fill" style="width:{width:.2f}%"></span></span>
  <span class="ff-dist-value">{value * 100:.1f}%</span>
</div>''')
        return f'''
<div class="ff-dist">
  <div class="ff-dist-head"><span>{head}</span><span>6 classes</span></div>
  {"".join(rows)}
  <p class="ff-dist-note">{esc(note)}</p>
</div>'''
    if kind == "margin":
        magnitude = max(abs(float(value)) for value in values) or 1.0
        rows = []
        for label, value in zip(class_names, values):
            width = max(0.8, abs(float(value)) / magnitude * 50.0)
            if value >= 0:
                bar = f'left:50%;width:{width:.2f}%;background:linear-gradient(90deg, var(--ff-emerald-deep), var(--ff-emerald));'
            else:
                bar = f'left:{50 - width:.2f}%;width:{width:.2f}%;background:linear-gradient(90deg, var(--ff-coral), var(--ff-orange));'
            top_cls = " is-top" if label == top_label else ""
            rows.append(f'''
<div class="ff-dist-row{top_cls}">
  <span class="ff-dist-label">{esc(pretty_class(label))}</span>
  <span class="ff-dist-track"><span class="ff-dist-fill" style="{bar}"></span></span>
  <span class="ff-dist-value">{float(value):+.3f}</span>
</div>''')
        return f'''
<div class="ff-dist ff-dist--signed">
  <div class="ff-dist-head"><span>Linear SVM decision function</span><span>signed margin</span></div>
  {"".join(rows)}
  <p class="ff-dist-note">Raw one-vs-rest margins around the hyperplane. Not probabilities, not percentages — never converted to confidence.</p>
</div>'''
    return ""


def analysis_panel_html(result: dict, thumb_uri: str, class_names: list) -> str:
    if not isinstance(result, dict):
        return analysis_error_html("—", "The model returned no result.")
    if result.get("error") or not result.get("label"):
        return analysis_error_html(str(result.get("model") or "Model"), result.get("error") or "The model returned no predicted label.")
    label = str(result.get("label"))
    freshness = freshness_of(label)
    modifier = freshness_modifier(label)
    badge = f'<span class="ff-badge ff-badge--{modifier}">{theme.icon("check" if modifier == "fresh" else "alert", 12)} {freshness}</span>'
    distribute = distribution_html(class_names, result)
    media = f'<img src="{thumb_uri}" alt="Analyzed fruit"/>' if thumb_uri else ""
    latency = fmt_ms(result.get("latency_ms")) if result.get("latency_ms") is not None else "latency not measured"
    return f'''
<div class="ff-analysis">
  <div class="ff-analysis-media">
    {media}
    <span class="ff-media-tag">{theme.icon("cpu", 12)} {esc(result.get("model"))} · {esc(latency)}</span>
  </div>
  <div class="ff-analysis-body">
    <div class="ff-verdict-row">
      <span class="ff-verdict ff-verdict--{modifier}">{freshness}</span>
      {badge}
    </div>
    <div class="ff-analysis-fruit">{esc(fruit_of(label))}</div>
    <div class="ff-analysis-class">{esc(label)}</div>
    <div class="ff-analysis-score">
      <b>{esc(score_value_text(result.get("score"), result.get("score_type")))}</b>
      <span>{esc(score_label(result.get("score_type")))}</span>
    </div>
    {distribute}
    <p class="ff-analysis-note">Surface appearance only. Visual freshness classification is not food-safety certification and does not assess the inside of the fruit.</p>
  </div>
</div>'''


def technical_details_html(result: dict, class_names: list, file_info: dict | None) -> str:
    if not isinstance(result, dict) or result.get("error") or not result.get("label"):
        return fold("Technical details", '<p>No successful prediction to detail yet.</p>')
    rows = [
        ("Raw label", f'<code>{esc(result.get("label"))}</code>'),
        ("Class order (model_config.json)", ", ".join(f"<code>{esc(name)}</code>" for name in class_names)),
        ("Score type", esc(score_label(result.get("score_type")))),
        ("Score value", esc(score_value_text(result.get("score"), result.get("score_type")))),
        ("Latency", esc(fmt_ms(result.get("latency_ms"))) if result.get("latency_ms") is not None else "not measured"),
        ("Model", esc(result.get("model"))),
    ]
    if file_info and file_info.get("ok"):
        rows.extend([
            ("Image", esc(file_info.get("filename"))),
            ("Resolution", f'{esc(file_info.get("width"))}×{esc(file_info.get("height"))} px'),
            ("File size", esc(file_info.get("size_text"))),
        ])
    table = "".join(f"<tr><th>{esc(name)}</th><td>{value}</td></tr>" for name, value in rows)
    body = f'''
<div class="ff-table-wrap"><table class="ff-table ff-table--compact">{table}</table></div>
<p>{esc(score_note(result.get("score_type")))} Scores are never presented as accuracy.</p>'''
    return fold("Technical details", body)


def score_semantics_html() -> str:
    return callout(
        "<b>How to read model scores.</b> MobileNetV2 exposes a softmax model score (uncalibrated). "
        "k-NN exposes neighbour vote shares. Linear SVM exposes a signed decision margin that is never shown as a percentage. "
        "These scales are not comparable and do not replace the held-out test metrics.",
        tone="info",
        icon_name="info",
    )


# ---------------------------------------------------------------------------
# Benchmark laboratory (comparison page)
# ---------------------------------------------------------------------------

def benchmark_model_cards(comparison_rows: list) -> str:
    rows = [row for row in comparison_rows or [] if isinstance(row, dict) and row.get("model")]
    if not rows:
        return callout("Model comparison table was not found in <code>results/reports/model_comparison.csv</code>. No benchmark numbers are inferred.", tone="warn", icon_name="alert")
    order = {name: index for index, name in enumerate(("MobileNetV2", "k-NN", "Linear SVM"))}
    rows.sort(key=lambda row: order.get(str(row.get("model")), 99))
    f1_values = {row.get("model"): safe_float(row.get("test_f1_macro")) for row in rows}
    ranked = [(value, name) for name, value in f1_values.items() if value is not None]
    best = max(ranked, key=lambda item: item[0])[1] if ranked else None
    cards = []
    for row in rows:
        name = str(row.get("model"))
        is_best = name == best
        badge = '<span class="ff-badge ff-badge--best">Best macro F1</span>' if is_best else '<span class="ff-chip ff-chip--muted">Baseline</span>'
        metrics = "".join(
            f'<div class="ff-mini-stat"><span>{esc(label)}</span><b>{esc(fmt_pct(row.get(key)))}</b></div>'
            for key, label in _COMPARISON_METRICS
        )
        best_style = "border-color:color-mix(in srgb, var(--ff-orange) 38%, transparent)" if is_best else ""
        cards.append(f'''
<div class="ff-card ff-model-card" style="{best_style}">
  <div class="ff-model-head">
    <div>
      <div class="ff-model-name">{esc(name)}</div>
      <div class="ff-model-resource">{esc(MODEL_FAMILY.get(name, ""))}</div>
    </div>
    {badge}
  </div>
  <div class="ff-grid" style="grid-template-columns:repeat(2,minmax(0,1fr));gap:8px">{metrics}</div>
  <div class="ff-model-meta">
    <div class="ff-mini-stat"><span>Validation F1</span><b>{esc(fmt_pct(row.get("val_macro_f1")))}</b></div>
    <div class="ff-mini-stat"><span>Train images</span><b>{esc(fmt_int(row.get("n_train_used")))}</b></div>
  </div>
  <div class="ff-model-note">Selected config: {esc(row.get("selected_config") or "—")} · Test images: {esc(fmt_int(row.get("n_test_used")))}</div>
</div>''')
    mobile_train = safe_int((next((row for row in rows if row.get("model") == "MobileNetV2"), {})).get("n_train_used"))
    baseline_train = safe_int((next((row for row in rows if row.get("model") == "k-NN"), {})).get("n_train_used"))
    note = callout(
        f"All values are read from <code>model_comparison.csv</code>. MobileNetV2 used {esc(fmt_int(mobile_train))} training images while the baselines used "
        f"{esc(fmt_int(baseline_train))}, so training budgets differ even though the test split is identical.",
        tone="warn",
        icon_name="alert",
    )
    return '<div class="ff-grid ff-grid--3">' + "".join(cards) + "</div>" + note


def _metric_pct(row: dict, key: str) -> float:
    value = safe_float(row.get(key))
    if value is None:
        return 0.0
    return value * 100.0 if value <= 1.0 else value


def grouped_metrics_chart(comparison_rows: list) -> str:
    rows = [row for row in comparison_rows or [] if isinstance(row, dict) and row.get("model")]
    if not rows:
        return ""
    width, height = 700, 268
    left, right, top, bottom = 46, 14, 18, 52
    plot_w, plot_h = width - left - right, height - top - bottom
    group_w = plot_w / len(_COMPARISON_METRICS)
    bar_w = min(30.0, (group_w - 16) / len(rows))
    bars = []
    labels = []
    for group_index, (key, label) in enumerate(_COMPARISON_METRICS):
        group_center = left + group_w * (group_index + 0.5)
        labels.append(f'<text class="ff-chart-axis" x="{group_center:.1f}" y="{height - 18}" text-anchor="middle">{esc(label)}</text>')
        total_w = bar_w * len(rows)
        start = group_center - total_w / 2
        for bar_index, row in enumerate(rows):
            name = str(row.get("model"))
            value = _metric_pct(row, key)
            bar_h = max(0.0, min(1.0, value / 100.0)) * plot_h
            x = start + bar_index * bar_w
            y = top + plot_h - bar_h
            color = MODEL_COLOR.get(name, "var(--ff-emerald)")
            bars.append(
                f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w - 4:.1f}" height="{bar_h:.1f}" rx="4" fill="{color}" opacity=".9">'
                f"<title>{esc(name)} — {esc(label)}: {value:.2f}%</title></rect>"
            )
            bars.append(
                f'<text class="ff-chart-axis" x="{x + (bar_w - 4) / 2:.1f}" y="{y - 5:.1f}" text-anchor="middle" style="fill:var(--ff-text-2)">{value:.1f}</text>'
            )
    grid = []
    for tick in (0, 25, 50, 75, 100):
        y = top + plot_h - tick / 100.0 * plot_h
        grid.append(f'<line class="ff-chart-grid" x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}"/>')
        grid.append(f'<text class="ff-chart-axis" x="{left - 8}" y="{y + 3:.1f}" text-anchor="end">{tick}%</text>')
    legend = '<div class="ff-chart-legend">' + "".join(
        f'<span class="ff-legend-item"><span class="ff-legend-swatch" style="background:{MODEL_COLOR.get(str(row.get("model")), "var(--ff-emerald)")}"></span>{esc(row.get("model"))}</span>'
        for row in rows
    ) + '<span class="ff-legend-item">test split · 2,043 images</span></div>'
    svg = (
        f'<svg class="ff-chart-svg" viewBox="0 0 {width} {height}" role="img" aria-label="Grouped bar chart of test accuracy, precision, recall and F1 for three models">'
        + "".join(grid) + "".join(bars) + "".join(labels) + "</svg>"
    )
    test_counts = {safe_int(row.get("n_test_used")) for row in rows if safe_int(row.get("n_test_used")) is not None}
    test_text = fmt_int(next(iter(test_counts))) if len(test_counts) == 1 else "the shared"
    return f'''
<div class="ff-card ff-chart-card">
  <div class="ff-chart-head">
    <div><h3 class="ff-chart-title">Held-out test metrics</h3><p class="ff-chart-sub">Accuracy, macro precision, macro recall and macro F1 on the shared test split.</p></div>
    {legend}
  </div>
  {svg}
  <p class="ff-chart-note">Source: results/reports/model_comparison.csv. Test partition: {esc(test_text)} images. Values are shown as percentages on a 0–100 scale.</p>
</div>'''


def radar_chart(comparison_rows: list) -> str:
    rows = [row for row in comparison_rows or [] if isinstance(row, dict) and row.get("model")]
    if not rows:
        return ""
    cx, cy, radius = 190, 152, 104
    metrics = _COMPARISON_METRICS
    angles = [-math.pi / 2 + index * 2 * math.pi / len(metrics) for index in range(len(metrics))]

    def point(angle, ratio):
        return cx + math.cos(angle) * radius * ratio, cy + math.sin(angle) * radius * ratio

    web = []
    for ring in (0.25, 0.5, 0.75, 1.0):
        points = " ".join(f"{point(angle, ring)[0]:.1f},{point(angle, ring)[1]:.1f}" for angle in angles)
        web.append(f'<polygon points="{points}" fill="none" stroke="var(--ff-border-strong)" stroke-width=".8" opacity=".8"/>')
    axes = []
    for angle, (_key, label) in zip(angles, metrics):
        x, y = point(angle, 1.0)
        axes.append(f'<line x1="{cx}" y1="{cy}" x2="{x:.1f}" y2="{y:.1f}" stroke="var(--ff-border-strong)" stroke-width=".8"/>')
        lx, ly = point(angle, 1.16)
        anchor = "middle"
        if math.cos(angle) > 0.4:
            anchor = "start"
        elif math.cos(angle) < -0.4:
            anchor = "end"
        axes.append(f'<text class="ff-chart-axis" x="{lx:.1f}" y="{ly:.1f}" text-anchor="{anchor}" style="font-size:10px">{esc(label)}</text>')
    polygons = []
    for row in rows:
        ratios = []
        for key, _label in metrics:
            ratios.append(max(0.0, min(1.0, _metric_pct(row, key) / 100.0)))
        points = " ".join(f"{point(angle, ratio)[0]:.1f},{point(angle, ratio)[1]:.1f}" for angle, ratio in zip(angles, ratios))
        color = MODEL_COLOR.get(str(row.get("model")), "var(--ff-emerald)")
        detail = ", ".join(f"{label} {value * 100:.1f}%" for (_key, label), value in zip(metrics, ratios))
        polygons.append(
            f'<polygon points="{points}" fill="{color}" fill-opacity=".11" stroke="{color}" stroke-width="1.6">'
            f"<title>{esc(row.get('model'))}: {esc(detail)}</title></polygon>"
        )
    legend = '<div class="ff-chart-legend">' + "".join(
        f'<span class="ff-legend-item"><span class="ff-legend-swatch" style="background:{MODEL_COLOR.get(str(row.get("model")), "var(--ff-emerald)")}"></span>{esc(row.get("model"))}</span>'
        for row in rows
    ) + "</div>"
    svg = (
        f'<svg class="ff-chart-svg" viewBox="0 0 380 300" role="img" aria-label="Radar chart comparing four test metrics across three models">'
        + "".join(web) + "".join(axes) + "".join(polygons) + "</svg>"
    )
    return f'''
<div class="ff-card ff-chart-card">
  <div class="ff-chart-head">
    <div><h3 class="ff-chart-title">Metric shape</h3><p class="ff-chart-sub">Only the four real test metrics are plotted, all on the same 0–100 scale.</p></div>
    {legend}
  </div>
  {svg}
  <p class="ff-chart-note">No axes are padded with invented values. Radar shape is descriptive only; macro F1 remains the checkpoint-selection metric used during training.</p>
</div>'''


def confusion_matrix_html(confusion: dict | None) -> str:
    if not isinstance(confusion, dict):
        return callout("Test prediction log not available. The confusion matrix is only rendered from <code>results/reports/test_predictions.csv</code>.", tone="warn", icon_name="alert")
    labels = confusion.get("labels") or []
    matrix = confusion.get("matrix") or []
    total = safe_int(confusion.get("n")) or 0
    if not labels or len(matrix) != len(labels):
        return callout("The test prediction log is incomplete, so no confusion matrix is drawn.", tone="warn", icon_name="alert")
    maximum = max((max(row) for row in matrix), default=0) or 1
    header = "".join(f"<th>{esc(pretty_class(label))}</th>" for label in labels)
    body = []
    for row_index, row_label in enumerate(labels):
        cells = []
        for column_index, column_label in enumerate(labels):
            value = safe_int(matrix[row_index][column_index]) or 0
            if row_index == column_index:
                alpha = 0.08 + (value / maximum) * 0.55
                background = f"rgba(52, 211, 153, {alpha:.3f})"
            else:
                alpha = 0.0 if value == 0 else 0.10 + (value / maximum) * 0.5
                background = "transparent" if value == 0 else f"rgba(251, 113, 133, {alpha:.3f})"
            text_color = "var(--ff-text)" if value else "var(--ff-muted)"
            cells.append(
                f'<td class="ff-num" title="True {esc(pretty_class(row_label))} → predicted {esc(pretty_class(column_label))}: {value}" '
                f'style="background:{background};color:{text_color};text-align:center">{value}</td>'
            )
        body.append(f"<tr><th>{esc(pretty_class(row_label))}</th>{''.join(cells)}</tr>")
    accuracy = (sum(matrix[i][i] for i in range(len(labels))) / total) if total else None
    accuracy_note = f"Recomputed accuracy from this matrix: <b>{esc(fmt_pct(accuracy))}</b> on {fmt_int(total)} predictions."
    return f'''
<div class="ff-card ff-chart-card">
  <div class="ff-chart-head">
    <div><h3 class="ff-chart-title">MobileNetV2 confusion matrix</h3><p class="ff-chart-sub">Rows are ground truth, columns are predicted classes. Shading is scaled to the largest cell.</p></div>
    <span class="ff-chip">{fmt_int(total)} test predictions</span>
  </div>
  <div class="ff-table-wrap">
    <table class="ff-table ff-table--compact" style="min-width:640px">
      <thead><tr><th>True / predicted</th>{header}</tr></thead>
      <tbody>{''.join(body)}</tbody>
    </table>
  </div>
  <p class="ff-chart-note">{accuracy_note} The test split includes offline-augmented variants of source images.</p>
</div>'''


def per_class_html(report_rows: list, class_names: list) -> str:
    rows = [row for row in report_rows or [] if isinstance(row, dict) and str(row.get("class")) in (class_names or [])]
    if not rows:
        return callout("Per-class metrics were not found in <code>results/reports/classification_report.csv</code>.", tone="warn", icon_name="alert")
    blocks = []
    for row in rows:
        label = str(row.get("class"))
        support = safe_int(row.get("support"))
        tracks = []
        for key, title, color in (
            ("precision", "Precision", "var(--ff-cyan)"),
            ("recall", "Recall", "var(--ff-emerald)"),
            ("f1-score", "F1", "var(--ff-orange)"),
        ):
            value = safe_float(row.get(key)) or 0.0
            tracks.append(f'''
<div class="ff-bar-row">
  <span class="ff-bar-label">{title}</span>
  <span class="ff-bar-track"><span class="ff-bar-fill" style="width:{value * 100:.2f}%;background:linear-gradient(90deg, {color}, {color})"></span></span>
  <span class="ff-bar-value">{value * 100:.2f}%</span>
</div>''')
        blocks.append(f'''
<div class="ff-card" style="padding:14px 16px">
  <div class="ff-inline" style="justify-content:space-between;margin-bottom:8px">
    <b style="font-size:.82rem">{esc(pretty_class(label))}</b>
    <span class="ff-chip ff-chip--muted">support {esc(fmt_int(support))}</span>
  </div>
  <div class="ff-stack" style="gap:6px">{''.join(tracks)}</div>
</div>''')
    return '<div class="ff-grid ff-grid--2">' + "".join(blocks) + "</div>"


def artifact_size_chart(artifacts: list) -> str:
    items = [item for item in artifacts or [] if isinstance(item, dict) and safe_float(item.get("bytes")) is not None]
    if not items:
        return callout("Model artifacts were not found on disk, so artifact sizes are unavailable.", tone="warn", icon_name="alert")
    maximum = max(safe_float(item.get("bytes")) or 0 for item in items) or 1
    rows = []
    for item in items:
        size = safe_float(item.get("bytes")) or 0
        width = max(0.6, size / maximum * 100.0)
        rows.append(f'''
<div class="ff-bar-row">
  <span class="ff-bar-label">{esc(item.get("label"))}<br/><span style="font-size:.62rem;color:var(--ff-muted)">{esc(item.get("filename"))}</span></span>
  <span class="ff-bar-track"><span class="ff-bar-fill" style="width:{width:.2f}%"></span></span>
  <span class="ff-bar-value">{esc(fmt_bytes(size))}</span>
</div>''')
    return f'''
<div class="ff-card ff-chart-card">
  <div class="ff-chart-head"><div><h3 class="ff-chart-title">Deployment artifacts on disk</h3><p class="ff-chart-sub">Measured directly from the files in <code>models/</code>, not estimated.</p></div></div>
  <div class="ff-stack" style="gap:10px">{''.join(rows)}</div>
  <p class="ff-chart-note">ONNX is the deployed MobileNetV2 artifact. The PyTorch checkpoint is kept for provenance and is not loaded by the app.</p>
</div>'''


def original_only_html(metrics: dict | None) -> str:
    if not isinstance(metrics, dict) or metrics.get("accuracy") is None:
        return ""
    scope = str(metrics.get("scope") or "").strip()
    return f'''
<div class="ff-card ff-insight">
  <span class="ff-insight-icon">{theme.icon("shield", 17)}</span>
  <h3>Original-only sanity check</h3>
  <p><b>{esc(fmt_pct(metrics.get("accuracy")))}</b> accuracy and <b>{esc(fmt_pct(metrics.get("f1_macro")))}</b> macro F1 on
  <b>{esc(fmt_int(metrics.get("n_original_test_images")))}</b> original (non-augmented) test images, one per source group.</p>
  <p class="ff-chart-note">{esc(scope) or "Not an external field validation set."}</p>
</div>'''


def _ordered_results(results) -> dict:
    ordered = {}
    for item in results or []:
        if isinstance(item, dict):
            ordered[str(item.get("model"))] = item
    return ordered


def comparison_cards_html(results) -> str:
    ordered = _ordered_results(results)
    cards = []
    for name in ("MobileNetV2", "k-NN", "Linear SVM"):
        result = ordered.get(name) or {"model": name, "error": "The model returned no result."}
        if result.get("error") or not result.get("label"):
            cards.append(f'''
<div class="ff-card ff-compare-card">
  <div class="ff-compare-name">{esc(name)}<span class="ff-badge ff-badge--rotten">Error</span></div>
  <div class="ff-compare-error">{esc(result.get("error") or "No predicted label.")}</div>
  <div class="ff-compare-meta">No label assigned</div>
</div>''')
            continue
        label = str(result.get("label"))
        modifier = freshness_modifier(label)
        color = "emerald" if modifier == "fresh" else "coral"
        cards.append(f'''
<div class="ff-card ff-compare-card">
  <div class="ff-compare-name">{esc(name)}<span class="ff-badge ff-badge--{modifier}">{esc(freshness_of(label))}</span></div>
  <div class="ff-compare-verdict" style="color:var(--ff-{color})">{esc(freshness_of(label))} {esc(fruit_of(label))}</div>
  <div class="ff-compare-class ff-compare-meta">{esc(label)}</div>
  <div class="ff-compare-score">{esc(score_label(result.get("score_type")))}<br/><b>{esc(score_value_text(result.get("score"), result.get("score_type")))}</b></div>
  <div class="ff-compare-meta">{esc(fmt_ms(result.get("latency_ms")))}</div>
</div>''')
    return '<div class="ff-compare-grid">' + "".join(cards) + "</div>"


def comparison_summary_html(results) -> str:
    ordered = _ordered_results(results)
    successes = [item for item in ordered.values() if item and not item.get("error") and item.get("label")]
    if not successes:
        return callout("No model produced a prediction for this image. Check the System status panel and try again.", tone="danger", icon_name="alert")
    labels = {str(item.get("label")) for item in successes}
    if len(labels) == 1:
        label = successes[0].get("label")
        if len(successes) == 3:
            agreement = callout(f"<b>3/3 models agree:</b> {esc(pretty_class(label))}. Agreement between models is not evidence of correctness.", tone="ok", icon_name="check")
        else:
            agreement = callout(f"<b>{len(successes)}/3 models agree:</b> {esc(pretty_class(label))}; {3 - len(successes)} model(s) errored. Agreement is not correctness.", tone="warn", icon_name="alert")
    else:
        detail = ", ".join(f"{esc(name)}: <b>{esc(pretty_class(item.get('label')))}</b>" for name, item in ordered.items() if item and not item.get("error") and item.get("label"))
        agreement = callout(
            f"<b>Models disagree.</b> {detail}. Inspect each model's score type before drawing conclusions. "
            "Agreement or disagreement between models is not evidence of correctness.",
            tone="warn",
            icon_name="alert",
        )
    latencies = []
    for name, item in ordered.items():
        value = safe_float((item or {}).get("latency_ms"))
        if value is not None and item and not item.get("error") and item.get("label"):
            latencies.append((value, name))
    fastest = ""
    if latencies:
        value, name = min(latencies)
        fastest = callout(f"<b>Fastest this run:</b> {esc(name)} at {value:.1f} ms. A single-run measurement; not a general speed ranking.", tone="info", icon_name="clock")
    return agreement + fastest + callout(
        "Scores use three different scales (softmax, neighbour vote share, signed margin). They are not ranked or plotted against each other and never represent accuracy.",
        tone="info",
        icon_name="info",
    )


def comparison_placeholder_html() -> str:
    cards = "".join(f'''
<div class="ff-card ff-compare-card">
  <div class="ff-compare-name">{esc(name)}</div>
  <div class="ff-compare-meta">{esc(MODEL_FAMILY.get(name))}</div>
  <div class="ff-empty ff-empty--sm" style="min-height:90px">
    <p>Awaiting the shared image.</p>
  </div>
</div>''' for name in ("MobileNetV2", "k-NN", "Linear SVM"))
    return '<div class="ff-compare-grid">' + cards + "</div>"


def comparison_table_rows(results) -> list:
    ordered = _ordered_results(results)
    rows = []
    for name in ("MobileNetV2", "k-NN", "Linear SVM"):
        result = ordered.get(name) or {"model": name, "error": "No result"}
        if result.get("error") or not result.get("label"):
            rows.append([name, "—", "—", "—", "—", f"Error: {result.get('error') or 'no label'}"])
            continue
        rows.append([
            name,
            str(result.get("label")),
            score_label(result.get("score_type")),
            score_value_text(result.get("score"), result.get("score_type")),
            fmt_ms(result.get("latency_ms")),
            "Success",
        ])
    return rows


# ---------------------------------------------------------------------------
# Training analytics
# ---------------------------------------------------------------------------

def _axis_formatter(mode: str):
    if mode == "pct":
        return lambda value: f"{value * 100:.1f}%"
    if mode == "seconds":
        return lambda value: f"{value:.0f}s"
    return lambda value: f"{value:.3f}"


def _line_chart_svg(records, series, *, mode="pct", height=238, head_epochs=10) -> str:
    points = []
    for record in records or []:
        epoch = safe_int(record.get("global_epoch"))
        if epoch is None:
            continue
        for item in series:
            value = safe_float(record.get(item["key"]))
            if value is not None:
                points.append((epoch, value, item["key"]))
    if not points:
        return ""
    rounds = sorted({epoch for epoch, _value, _key in points})
    values = [value for _epoch, value, _key in points]
    if mode == "pct":
        low = max(0.0, min(values) - 0.012)
        high = min(1.0, max(values) + 0.006)
        if low >= high:
            low, high = 0.0, 1.0
    elif mode == "seconds":
        low, high = 0.0, max(values) * 1.12
    else:
        low, high = 0.0, max(values) * 1.08
    width, left, right, top, bottom = 680, 48, 14, 18, 30
    plot_w, plot_h = width - left - right, height - top - bottom

    def x_at(epoch):
        if len(rounds) == 1:
            return left + plot_w / 2
        return left + (epoch - rounds[0]) / (rounds[-1] - rounds[0]) * plot_w

    def y_at(value):
        return top + plot_h - (value - low) / (high - low) * plot_h

    parts = []
    first_finetune = None
    for round_number in rounds:
        if round_number > head_epochs:
            first_finetune = round_number
            break
    if first_finetune is not None:
        parts.append(f'<rect class="ff-chart-stage" x="{left}" y="{top}" width="{x_at(first_finetune) - left:.1f}" height="{plot_h}" rx="4"/>')
        parts.append(f'<rect class="ff-chart-stage ff-chart-stage--2" x="{x_at(first_finetune):.1f}" y="{top}" width="{width - right - x_at(first_finetune):.1f}" height="{plot_h}" rx="4"/>')
        parts.append(f'<text class="ff-chart-axis" x="{left + 6}" y="{top + 10}">head</text>')
        parts.append(f'<text class="ff-chart-axis" x="{x_at(first_finetune) + 6}" y="{top + 10}">fine-tune</text>')
    formatter = _axis_formatter(mode)
    for tick_index in range(4):
        value = low + (high - low) * tick_index / 3
        y = y_at(value)
        parts.append(f'<line class="ff-chart-grid" x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}"/>')
        parts.append(f'<text class="ff-chart-axis" x="{left - 8}" y="{y + 3:.1f}" text-anchor="end">{esc(formatter(value))}</text>')
    x_ticks = [value for value in (1, 10, 20, 30, 40, 50) if rounds and rounds[0] <= value <= rounds[-1]]
    for tick_epoch in x_ticks:
        parts.append(f'<text class="ff-chart-axis" x="{x_at(tick_epoch):.1f}" y="{height - 10}" text-anchor="middle">{tick_epoch}</text>')
    best_epoch = None
    if records:
        best_rows = [record for record in records if record.get("val_macro_f1") is not None]
        if best_rows:
            try:
                best = max(best_rows, key=lambda record: safe_float(record.get("val_macro_f1")) or -1)
                best_epoch = safe_int(best.get("global_epoch"))
            except ValueError:
                best_epoch = None
    if best_epoch is not None and rounds and rounds[0] <= best_epoch <= rounds[-1]:
        x = x_at(best_epoch)
        parts.append(f'<line class="ff-chart-best" x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top + plot_h}"/>')
        label_x = min(max(x + 4, left + 4), width - right - 104)
        label_y = top + plot_h - 8
        parts.append(
            f'<rect x="{label_x - 4:.1f}" y="{label_y - 11:.1f}" width="100" height="14" rx="3" '
            'fill="var(--ff-surface-solid)" opacity=".86"/>'
        )
        parts.append(f'<text class="ff-chart-best-label" x="{label_x:.1f}" y="{label_y}">best epoch {best_epoch}</text>')
    for item in series:
        series_points = [(epoch, value) for epoch, value, key in points if key == item["key"]]
        series_points.sort()
        if not series_points:
            continue
        line = " ".join(f"{x_at(epoch):.1f},{y_at(value):.1f}" for epoch, value in series_points)
        parts.append(
            f'<polyline points="{line}" fill="none" stroke="{item["color"]}" stroke-width="2" stroke-linejoin="round" stroke-linecap="round" opacity=".95"/>'
        )
        for epoch, value in series_points:
            parts.append(
                f'<circle cx="{x_at(epoch):.1f}" cy="{y_at(value):.1f}" r="2.1" fill="{item["color"]}" opacity=".85">'
                f"<title>Epoch {epoch} — {esc(item['label'])}: {esc(formatter(value))}</title></circle>"
            )
    return (
        f'<svg class="ff-chart-svg" viewBox="0 0 {width} {height}" role="img" aria-label="{esc(series[0]["label"])} across training epochs">'
        + "".join(parts) + "</svg>"
    )


def _chart_card(title: str, subtitle: str, svg: str, legend: str, note: str) -> str:
    return f'''
<div class="ff-card ff-chart-card">
  <div class="ff-chart-head">
    <div><h3 class="ff-chart-title">{esc(title)}</h3><p class="ff-chart-sub">{esc(subtitle)}</p></div>
    <div class="ff-chart-legend">{legend}</div>
  </div>
  {svg}
  <p class="ff-chart-note">{esc(note)}</p>
</div>'''


def epoch_runtime_chart(records) -> str:
    rows = []
    for record in records or []:
        epoch = safe_int(record.get("global_epoch"))
        seconds = safe_float(record.get("epoch_seconds"))
        stage = str(record.get("stage") or "")
        if epoch is None or seconds is None:
            continue
        rows.append((epoch, seconds, stage))
    if not rows:
        return ""
    rows.sort()
    width, height = 680, 208
    left, right, top, bottom = 48, 14, 16, 30
    plot_w, plot_h = width - left - right, height - top - bottom
    maximum = max(seconds for _epoch, seconds, _stage in rows) * 1.12
    bar_w = max(2.0, plot_w / len(rows) - 2.0)
    parts = []
    for tick in (0, maximum / 2, maximum):
        y = top + plot_h - tick / maximum * plot_h
        parts.append(f'<line class="ff-chart-grid" x1="{left}" y1="{y:.1f}" x2="{width - right}" y2="{y:.1f}"/>')
        parts.append(f'<text class="ff-chart-axis" x="{left - 8}" y="{y + 3:.1f}" text-anchor="end">{tick:.0f}s</text>')
    for index, (epoch, seconds, stage) in enumerate(rows):
        x = left + index * plot_w / len(rows) + 1
        bar_h = seconds / maximum * plot_h
        color = "var(--ff-orange)" if stage == "head" else "var(--ff-emerald)"
        parts.append(
            f'<rect x="{x:.1f}" y="{top + plot_h - bar_h:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="2" fill="{color}" opacity=".72">'
            f"<title>Epoch {epoch} — {seconds:.1f} s ({esc(stage or 'stage')})</title></rect>"
        )
    mean_seconds = sum(seconds for _epoch, seconds, _stage in rows) / len(rows)
    mean_y = top + plot_h - mean_seconds / maximum * plot_h
    parts.append(f'<line x1="{left}" y1="{mean_y:.1f}" x2="{width - right}" y2="{mean_y:.1f}" stroke="var(--ff-cyan)" stroke-width="1" stroke-dasharray="4 4"/>')
    parts.append(f'<text class="ff-chart-axis" x="{width - right}" y="{mean_y - 4:.1f}" text-anchor="end" style="fill:var(--ff-cyan)">mean {mean_seconds:.0f}s</text>')
    for epoch in (1, 10, 20, 30, 40, 50):
        if any(row[0] == epoch for row in rows):
            x = left + (epoch - rows[0][0]) / max(1, rows[-1][0] - rows[0][0]) * plot_w
            parts.append(f'<text class="ff-chart-axis" x="{x:.1f}" y="{height - 10}" text-anchor="middle">{epoch}</text>')
    svg = (
        f'<svg class="ff-chart-svg" viewBox="0 0 {width} {height}" role="img" aria-label="Per-epoch wall-clock runtime">'
        + "".join(parts) + "</svg>"
    )
    legend = (
        '<span class="ff-legend-item"><span class="ff-legend-swatch" style="background:var(--ff-orange)"></span>head stage</span>'
        '<span class="ff-legend-item"><span class="ff-legend-swatch" style="background:var(--ff-emerald)"></span>fine-tune</span>'
    )
    return _chart_card(
        "Per-epoch runtime",
        "Wall-clock seconds recorded for each of the 50 epochs.",
        svg,
        legend,
        "Source: results/reports/training_history.csv. Runtime varies with the training host; it is not a deployment latency benchmark.",
    )


def training_curves_html(records, head_epochs: int | None = None) -> str:
    head = safe_int(head_epochs) or 10
    if not records:
        return callout("Training history not found in <code>results/reports/training_history.csv</code>. No synthetic curves are drawn.", tone="warn", icon_name="alert")
    accuracy_svg = _line_chart_svg(
        records,
        [
            {"key": "train_acc", "label": "Train accuracy", "color": "var(--ff-cyan)"},
            {"key": "val_acc", "label": "Validation accuracy", "color": "var(--ff-emerald)"},
        ],
        mode="pct",
        head_epochs=head,
    )
    loss_svg = _line_chart_svg(
        records,
        [
            {"key": "train_loss", "label": "Train loss", "color": "var(--ff-orange)"},
            {"key": "val_loss", "label": "Validation loss", "color": "var(--ff-violet)"},
        ],
        mode="number",
        head_epochs=head,
    )
    f1_svg = _line_chart_svg(
        records,
        [{"key": "val_macro_f1", "label": "Validation macro F1", "color": "var(--ff-emerald)"}],
        mode="pct",
        head_epochs=head,
    )
    accuracy_legend = (
        '<span class="ff-legend-item"><span class="ff-legend-swatch" style="background:var(--ff-cyan)"></span>train</span>'
        '<span class="ff-legend-item"><span class="ff-legend-swatch" style="background:var(--ff-emerald)"></span>validation</span>'
    )
    loss_legend = (
        '<span class="ff-legend-item"><span class="ff-legend-swatch" style="background:var(--ff-orange)"></span>train</span>'
        '<span class="ff-legend-item"><span class="ff-legend-swatch" style="background:var(--ff-violet)"></span>validation</span>'
    )
    f1_legend = '<span class="ff-legend-item"><span class="ff-legend-swatch" style="background:var(--ff-emerald)"></span>validation macro F1</span>'
    accuracy_note = f"Accuracy axes start near the observed minimum so late-epoch changes stay readable. Head stage: epochs 1–{head}."
    return (
        '<div class="ff-grid ff-grid--2 ff-chart-grid">'
        + _chart_card("Accuracy by epoch", "Train vs validation top-1 accuracy.", accuracy_svg, accuracy_legend, accuracy_note)
        + _chart_card("Loss by epoch", "Weighted cross-entropy on train and validation splits.", loss_svg, loss_legend, "Loss uses a linear axis from zero. Stage boundary and best-checkpoint marker are overlaid.")
        + _chart_card("Validation macro F1", "The checkpoint-selection metric used during training.", f1_svg, f1_legend, "The vertical marker shows the best validation macro F1, which selected the deployed checkpoint.")
        + epoch_runtime_chart(records)
        + "</div>"
    )


def training_findings_html(records, head_epochs: int | None = None) -> str:
    if not records:
        return ""
    head = safe_int(head_epochs) or 10
    def _stage(record):
        return str(record.get("stage") or ("head" if (safe_int(record.get("global_epoch")) or 0) <= head else "finetune"))
    valid = [record for record in records if safe_float(record.get("val_macro_f1")) is not None]
    if not valid:
        return ""
    best = max(valid, key=lambda record: safe_float(record.get("val_macro_f1")) or -1)
    stage2 = [record for record in valid if _stage(record) != "head"]
    best2 = max(stage2, key=lambda record: safe_float(record.get("val_macro_f1")) or -1) if stage2 else None
    final = valid[-1]
    best_epoch = safe_int(best.get("global_epoch"))
    best_f1 = safe_float(best.get("val_macro_f1"))
    stage2_text = "No fine-tune stage was recorded."
    if best2:
        stage2_text = (
            f"Stage-2 best validation macro F1 was <b>{esc(fmt_pct(best2.get('val_macro_f1')))}</b> at epoch "
            f"<b>{esc(fmt_int(best2.get('global_epoch')))}</b>."
        )
    verdict = ""
    if best2 and best_f1 is not None and safe_float(best2.get("val_macro_f1")) is not None and safe_float(best2.get("val_macro_f1")) <= best_f1:
        verdict = callout(
            f"Fine-tuning did not beat the selected checkpoint in this run: stage-1 epoch {fmt_int(best_epoch)} remains the best validation macro F1. "
            "The deployed model is therefore the best checkpoint, not the final epoch.",
            tone="ok",
            icon_name="check",
        )
    return f'''
<div class="ff-grid ff-grid--2">
  <div class="ff-card ff-insight">
    <span class="ff-insight-icon">{theme.icon("target", 17)}</span>
    <h3>Best checkpoint · epoch {esc(fmt_int(best_epoch))}</h3>
    <p>Selected by validation macro F1 at <b>{esc(fmt_pct(best_f1))}</b> ({esc(_stage(best))} stage). The best checkpoint is exported to ONNX; the final epoch is not automatically used.</p>
    <p class="ff-chart-note">Final epoch {esc(fmt_int(final.get("global_epoch")))} recorded validation macro F1 {esc(fmt_pct(final.get("val_macro_f1")))}.</p>
  </div>
  <div class="ff-card ff-insight">
    <span class="ff-insight-icon">{theme.icon("analytics", 17)}</span>
    <h3>Stage 2 did not overtake stage 1</h3>
    <p>{stage2_text} Head-stage best was <b>{esc(fmt_pct(best_f1))}</b> at epoch {esc(fmt_int(best_epoch))}.</p>
    <p class="ff-chart-note">50 epochs = {esc(fmt_int(head))} classifier-head epochs + {esc(fmt_int(len(records) - head))} partial fine-tune epochs. Early stopping was disabled.</p>
  </div>
</div>
{verdict}'''


def dataset_composition_html(class_rows: list) -> str:
    rows = [row for row in class_rows or [] if isinstance(row, dict) and row.get("label")]
    if not rows:
        return callout("Class distribution not found in <code>results/reports/dataset_summary.json</code>.", tone="warn", icon_name="alert")
    table_rows = "".join(
        f"<tr><td>{esc(pretty_class(row.get('label')))}</td><td class='ff-num'>{esc(fmt_int(row.get('train')))}</td>"
        f"<td class='ff-num'>{esc(fmt_int(row.get('val')))}</td><td class='ff-num'>{esc(fmt_int(row.get('test')))}</td>"
        f"<td class='ff-num'>{esc(fmt_int(sum((safe_int(row.get(split)) or 0) for split in ('train', 'val', 'test'))))}</td></tr>"
        for row in rows
    )
    return f'''
<div class="ff-card ff-chart-card">
  <div class="ff-chart-head">
    <div><h3 class="ff-chart-title">Dataset class counts</h3><p class="ff-chart-sub">Exact per-class splits from dataset_summary.json. The visual distribution is the exported <code>class_distribution.png</code> above.</p></div>
  </div>
  <div class="ff-table-wrap">
    <table class="ff-table ff-table--compact">
      <thead><tr><th>Class</th><th>Train</th><th>Validation</th><th>Test</th><th>Total</th></tr></thead>
      <tbody>{table_rows}</tbody>
    </table>
  </div>
</div>'''


def evidence_status_html(summary: dict, charts: dict, comparison_df, report_df, examples: dict) -> str:
    summary = summary if isinstance(summary, dict) else {}
    warnings = [str(item) for item in summary.get("warnings") or []]
    missing_fields = [str(item) for item in summary.get("missing_fields") or []]
    missing_files = [str(item) for item in summary.get("missing_files") or []]
    file_status = summary.get("file_status") if isinstance(summary.get("file_status"), dict) else {}
    invalid = [
        path for key, path in (
            ("training_summary", "results/reports/training_summary.json"),
            ("test_metrics", "results/reports/test_metrics.json"),
            ("dataset_summary", "results/reports/dataset_summary.json"),
        )
        if str(file_status.get(key)) == "invalid"
    ]
    chart_labels = {
        "accuracy_curve": "Accuracy curve",
        "loss_curve": "Loss curve",
        "f1_curve": "Macro F1 curve",
        "confusion_matrix": "Confusion matrix figure",
        "class_distribution": "Class distribution figure",
        "per_class_metrics": "Per-class metrics figure",
        "model_comparison_chart": "Model comparison figure",
    }
    missing_charts = [label for key, label in chart_labels.items() if not (charts or {}).get(key)]
    blocks = []
    if missing_files:
        blocks.append(callout(
            "<b>Evidence bundle incomplete.</b> Missing: " + ", ".join(f"<code>{esc(path)}</code>" for path in missing_files)
            + ". The app does not substitute numbers or charts.",
            tone="danger", icon_name="alert",
        ))
    if invalid:
        blocks.append(callout(
            "Unreadable JSON evidence: " + ", ".join(f"<code>{esc(path)}</code>" for path in invalid)
            + ". Files exist but could not be parsed as JSON objects.",
            tone="warn", icon_name="alert",
        ))
    if missing_charts:
        blocks.append(callout("Charts not yet present: " + ", ".join(esc(label) for label in missing_charts) + ".", tone="warn", icon_name="image"))
    if missing_fields:
        blocks.append(callout(
            "Fields missing from readable files:<br/>" + "<br/>".join(f"• {esc(item)}" for item in missing_fields),
            tone="warn", icon_name="alert",
        ))
    if warnings:
        blocks.append(callout(
            "Consistency warnings:<br/>" + "<br/>".join(f"• {esc(item)}" for item in warnings),
            tone="warn", icon_name="alert",
        ))
    if not blocks:
        blocks.append(callout(
            "Evidence bundle complete: training summaries, test metrics, dataset summary, comparison CSV, classification report, all charts and prediction examples were found in <code>results/</code>.",
            tone="ok", icon_name="check",
        ))
    checks = [
        ("training_summary.json", True),
        ("test_metrics.json", True),
        ("dataset_summary.json", True),
        ("model_comparison.csv", comparison_df is not None),
        ("classification_report.csv", report_df is not None),
        ("prediction examples", bool((examples or {}).get("correct") and (examples or {}).get("incorrect"))),
        ("charts", len(missing_charts) == 0),
    ]
    rows = "".join(
        f'<div class="ff-meta-row"><span>{esc(name)}</span><b style="color:var(--ff-{"emerald" if ok else "coral"})">{"found" if ok else "missing"}</b></div>'
        for name, ok in checks
    )
    blocks.append(fold("Evidence checklist (read-only)", f'<div>{rows}</div>'))
    return "".join(blocks)


# ---------------------------------------------------------------------------
# Architecture & methodology
# ---------------------------------------------------------------------------

def pipeline_diagram_html(cfg: dict | None) -> str:
    cfg = cfg if isinstance(cfg, dict) else {}
    resize_short = cfg.get("resize_shorter_side", 232)
    crop = cfg.get("center_crop", 224)
    image_size = cfg.get("image_size", 224)
    mean = cfg.get("mean") or [0.485, 0.456, 0.406]
    std = cfg.get("std") or [0.229, 0.224, 0.225]

    def node(x, y, w, h, cls, lines):
        texts = "".join(
            f'<text class="{style}" x="{x + w / 2:.0f}" y="{ty}" text-anchor="middle">{esc(text)}</text>'
            for style, ty, text in lines
        )
        return (
            f'<g class="ff-flow-node {cls}">'
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14"/>'
            f"{texts}</g>"
        )

    nodes = [
        node(330, 16, 340, 76, "input", [
            ("ff-flow-title", 48, "FRUIT IMAGE"),
            ("ff-flow-sub", 74, "JPG / PNG / WebP · one dominant fruit"),
        ]),
        node(60, 150, 380, 112, "branch", [
            ("ff-flow-title", 186, "RGB Color Histogram"),
            ("ff-flow-sub", 214, "32 bins per channel · 96-D vector"),
            ("ff-flow-sub", 238, "Pillow resize to 128×128"),
        ]),
        node(560, 150, 380, 112, "branch", [
            ("ff-flow-title", 186, "Resize / Crop / Normalize"),
            ("ff-flow-sub", 214, f"short side {resize_short}px → center crop {crop}×{image_size}"),
            ("ff-flow-sub", 238, "ImageNet mean / std · bilinear"),
        ]),
        node(45, 312, 200, 96, "model", [
            ("ff-flow-title", 344, "k-NN"),
            ("ff-flow-sub", 370, "k = 7 · distance"),
            ("ff-flow-sub", 392, "score: vote share"),
        ]),
        node(265, 312, 200, 96, "model", [
            ("ff-flow-title", 344, "Linear SVM"),
            ("ff-flow-sub", 370, "C = 1 · balanced"),
            ("ff-flow-sub", 392, "score: signed margin"),
        ]),
        node(560, 304, 380, 104, "model", [
            ("ff-flow-title", 340, "MobileNetV2 · ONNX"),
            ("ff-flow-sub", 368, "ImageNet-pretrained backbone"),
            ("ff-flow-sub", 392, "6 logits → argmax · softmax score"),
        ]),
        node(270, 468, 460, 80, "output", [
            ("ff-flow-title", 500, "FRUIT TYPE + FRESHNESS"),
            ("ff-flow-sub", 526, "apple · banana · orange · fresh / rotten"),
        ]),
    ]

    def arrow(x, y):
        return f'<polygon class="ff-flow-arrow" points="{x},{y} {x - 7},{y - 12} {x + 7},{y - 12}"/>'

    edges = [
        '<path class="ff-flow-line" d="M500 92 V120 M250 120 H750 M250 120 V146 M750 120 V146"/>',
        arrow(250, 150), arrow(750, 150),
        '<path class="ff-flow-line" d="M250 262 V278 M145 278 H365 M145 278 V308 M365 278 V308"/>',
        arrow(145, 312), arrow(365, 312),
        '<path class="ff-flow-line" d="M750 262 V308"/>', arrow(750, 312),
        '<path class="ff-flow-line" d="M145 408 V438 M365 408 V438 M750 408 V438 M145 438 H750 M500 438 V464"/>',
        arrow(500, 468),
    ]
    legend = (
        '<span class="ff-legend-item"><span class="ff-legend-swatch" style="background:var(--ff-cyan)"></span>preprocessing branch</span>'
        '<span class="ff-legend-item"><span class="ff-legend-swatch" style="background:var(--ff-emerald)"></span>classifier</span>'
        '<span class="ff-legend-item"><span class="ff-legend-swatch" style="background:var(--ff-orange)"></span>final label</span>'
    )
    note = (
        f"Mean {esc(mean)} · Std {esc(std)} · ONNX input 1×3×{esc(image_size)}×{esc(image_size)} · "
        "Scores have three different meanings and are never compared across models."
    )
    return f'''
<div class="ff-diagram">
  <svg viewBox="0 0 1000 566" role="img" aria-label="Two-branch inference pipeline: RGB histogram baselines and MobileNetV2 ONNX">
    {''.join(edges)}{''.join(nodes)}
  </svg>
  <div class="ff-diagram-legend">{legend}</div>
  <p class="ff-chart-note" style="margin-top:8px">{note}</p>
</div>'''


def architecture_model_cards(comparison_rows: list) -> str:
    rows = {str(row.get("model")): row for row in comparison_rows or [] if isinstance(row, dict)}
    definitions = [
        {
            "name": "MobileNetV2",
            "input": "RGB image resized so the short side is 232px, center-cropped to 224×224 and normalized with ImageNet mean/std.",
            "how": "ImageNet-pretrained CNN adapted with transfer learning: classifier-head training followed by partial backbone fine-tuning.",
            "output": "Six logits → argmax label, plus a softmax model score (uncalibrated).",
            "pros": "Learns shape and texture; highest test accuracy and macro F1 in this run.",
            "cons": "Largest artifact; needs ONNX Runtime. Softmax score is not a calibrated probability.",
        },
        {
            "name": "k-NN",
            "input": "96-D RGB colour histogram computed on a 128×128 image.",
            "how": "Distance-weighted k=7 neighbours on standardized histogram features (scaler inside the joblib pipeline).",
            "output": "Six-class label plus neighbour vote share (not a calibrated probability).",
            "pros": "Simple, interpretable, fast to train; strong colour-based baseline.",
            "cons": "Sensitive to background and lighting; no shape understanding.",
        },
        {
            "name": "Linear SVM",
            "input": "96-D RGB colour histogram computed on a 128×128 image.",
            "how": "Linear support-vector classifier with C=1 and balanced class weights on standardized histogram features.",
            "output": "Six-class label plus a signed decision margin (never a percentage).",
            "pros": "Very small artifact and low inference cost.",
            "cons": "Linear boundary in colour space; margin is not probability.",
        },
    ]
    cards = []
    for definition in definitions:
        metric_row = rows.get(definition["name"]) or {}
        cards.append(f'''
<div class="ff-card ff-model-card">
  <div class="ff-model-head">
    <div>
      <div class="ff-model-name">{esc(definition["name"])}</div>
      <div class="ff-model-resource">{esc(MODEL_FAMILY.get(definition["name"], ""))}</div>
    </div>
    <span class="ff-chip">Acc {esc(fmt_pct(metric_row.get("test_accuracy")))}</span>
  </div>
  <div class="ff-stack" style="gap:7px">
    <div class="ff-model-note"><b style="color:var(--ff-text)">Input</b> · {esc(definition["input"])}</div>
    <div class="ff-model-note"><b style="color:var(--ff-text)">Method</b> · {esc(definition["how"])}</div>
    <div class="ff-model-note"><b style="color:var(--ff-text)">Output</b> · {esc(definition["output"])}</div>
    <div class="ff-model-note"><b style="color:var(--ff-emerald)">Strength</b> · {esc(definition["pros"])}</div>
    <div class="ff-model-note"><b style="color:var(--ff-orange)">Trade-off</b> · {esc(definition["cons"])}</div>
  </div>
</div>''')
    return '<div class="ff-grid ff-grid--3">' + "".join(cards) + "</div>"


def methodology_html(cfg: dict | None, training_config: dict | None, audit: dict | None, environment: dict | None, class_names: list, summary: dict | None) -> str:
    cfg = cfg if isinstance(cfg, dict) else {}
    training_config = training_config if isinstance(training_config, dict) else {}
    audit = audit if isinstance(audit, dict) else {}
    environment = environment if isinstance(environment, dict) else {}
    summary = summary if isinstance(summary, dict) else {}
    cards = summary.get("cards") if isinstance(summary.get("cards"), dict) else {}
    class_rows = "".join(
        f"<tr><td class='ff-num'>{index}</td><td><code>{esc(name)}</code></td><td>{esc(pretty_class(name))}</td></tr>"
        for index, name in enumerate(class_names)
    )
    class_map = f'''<div class="ff-table-wrap"><table class="ff-table ff-table--compact">
<thead><tr><th>Index</th><th>Raw label</th><th>Display</th></tr></thead><tbody>{class_rows}</tbody></table></div>'''

    resize_short = cfg.get("resize_shorter_side", "—")
    crop = cfg.get("center_crop", "—")
    mean = cfg.get("mean") or []
    std = cfg.get("std") or []
    preprocessing = f'''
<div class="ff-meta-grid">
  <div>
    <div class="ff-kicker" style="margin-bottom:6px">MobileNetV2 branch</div>
    <div class="ff-meta-row"><span>Short side</span><b>{esc(resize_short)} px</b></div>
    <div class="ff-meta-row"><span>Center crop</span><b>{esc(crop)}×{esc(crop)}</b></div>
    <div class="ff-meta-row"><span>Interpolation</span><b>{esc(cfg.get("resize_interpolation") or "bilinear")}</b></div>
    <div class="ff-meta-row"><span>Mean</span><b>{esc(mean)}</b></div>
    <div class="ff-meta-row"><span>Std</span><b>{esc(std)}</b></div>
    <div class="ff-meta-row"><span>Tensor</span><b>float32 · NCHW · batch 1</b></div>
  </div>
  <div>
    <div class="ff-kicker" style="margin-bottom:6px">Histogram branch</div>
    <div class="ff-meta-row"><span>Resize</span><b>128×128</b></div>
    <div class="ff-meta-row"><span>Bins</span><b>32 per channel · range [0, 256)</b></div>
    <div class="ff-meta-row"><span>Normalization</span><b>per-channel sum</b></div>
    <div class="ff-meta-row"><span>Feature vector</span><b>96-D float32</b></div>
    <div class="ff-meta-row"><span>Scaler</span><b>inside the joblib pipeline</b></div>
    <div class="ff-meta-row"><span>k / C</span><b>k=7 · C=1</b></div>
  </div>
</div>'''

    optimizer_name = training_config.get("optimizer") or "—"
    config_rows = [
        ("Optimizer", optimizer_name),
        ("Batch size", training_config.get("batch_size", "—")),
        ("Head epochs", training_config.get("head_epochs", "—")),
        ("Fine-tune epochs", training_config.get("fine_tune_epochs", "—")),
        ("Head LR", training_config.get("head_lr", "—")),
        ("Backbone LR (stage 2)", training_config.get("finetune_backbone_lr", "—")),
        ("Classifier LR (stage 2)", training_config.get("finetune_classifier_lr", "—")),
        ("Weight decay", training_config.get("weight_decay", "—")),
        ("Criterion", training_config.get("criterion", "—")),
        ("Selection metric", training_config.get("selection_metric", "—")),
        ("Early stopping", training_config.get("early_stopping", "—")),
        ("Random seed", training_config.get("seed", "—")),
    ]
    config_html = '<div class="ff-meta-grid">' + "".join(
        f'<div class="ff-meta-row"><span>{esc(label)}</span><b>{esc(value)}</b></div>'
        for label, value in config_rows
    ) + "</div>"
    config_html += f'<p class="ff-chart-note">Source: results/reports/training_config.json. Baseline train limit: {esc(training_config.get("baseline_train_limit", "—"))} images. Best checkpoint: epoch {esc(cards.get("best_epoch", "—"))}.</p>'

    audit_split = audit.get("split_group_counts") or {}
    dataset = f'''
<div class="ff-meta-grid">
  <div>
    <div class="ff-kicker" style="margin-bottom:6px">Dataset & splits</div>
    <div class="ff-meta-row"><span>Total images</span><b>{esc(fmt_int(audit.get("canonical_archive_files") or ((safe_int(cards.get("train_count")) or 0) + (safe_int(cards.get("val_count")) or 0) + (safe_int(cards.get("test_count")) or 0)) or None))}</b></div>
    <div class="ff-meta-row"><span>Train / validation / test</span><b>{esc(fmt_int(cards.get("train_count")))} / {esc(fmt_int(cards.get("val_count")))} / {esc(fmt_int(cards.get("test_count")))}</b></div>
    <div class="ff-meta-row"><span>Source groups</span><b>{esc(fmt_int(audit.get("inferred_base_image_groups")))}</b></div>
    <div class="ff-meta-row"><span>Group split (train/val/test)</span><b>{esc(fmt_int(audit_split.get("train")))} / {esc(fmt_int(audit_split.get("val")))} / {esc(fmt_int(audit_split.get("test")))}</b></div>
  </div>
  <div>
    <div class="ff-kicker" style="margin-bottom:6px">Leakage controls</div>
    <div class="ff-meta-row"><span>Content SHA-256 duplicates removed</span><b>{esc(fmt_int(audit.get("exact_sha_duplicates_removed")))}</b></div>
    <div class="ff-meta-row"><span>Zero shared base IDs across splits</span><b>{esc(str(audit.get("zero_shared_base_ids_across_splits")))}</b></div>
    <div class="ff-meta-row"><span>Zero shared SHA-256 across splits</span><b>{esc(str(audit.get("zero_shared_sha256_across_splits")))}</b></div>
    <div class="ff-meta-row"><span>Official Kaggle test partition preserved</span><b>{esc(str(audit.get("official_kaggle_test_partition_preserved")))}</b></div>
  </div>
</div>
<p class="ff-chart-note">{esc(audit.get("caution") or "Filename-inferred groups are not verified physical fruit specimens.")}</p>'''

    raw_test_metrics = (summary.get("raw") or {}).get("test_metrics") or {}
    mean_seconds = safe_float(raw_test_metrics.get("mean_inference_seconds_per_image"))
    mean_latency = fmt_ms(mean_seconds * 1000) if mean_seconds is not None else "—"
    export = f'''
<div class="ff-meta-grid">
  <div>
    <div class="ff-kicker" style="margin-bottom:6px">Deployment</div>
    <div class="ff-meta-row"><span>ONNX opset</span><b>{esc(cfg.get("onnx_opset", "—"))}</b></div>
    <div class="ff-meta-row"><span>Max abs error (ONNX vs PyTorch)</span><b>{esc(cfg.get("max_abs_error_onnx_vs_pytorch", "—"))}</b></div>
    <div class="ff-meta-row"><span>Runtime</span><b>ONNX Runtime · CPU</b></div>
    <div class="ff-meta-row"><span>Input name</span><b>1×3×224×224 float32</b></div>
  </div>
  <div>
    <div class="ff-kicker" style="margin-bottom:6px">Training host</div>
    <div class="ff-meta-row"><span>GPU</span><b>{esc(environment.get("GPU") or "—")}</b></div>
    <div class="ff-meta-row"><span>Python / torch</span><b>{esc(environment.get("python") or "—")} / {esc(environment.get("torch") or "—")}</b></div>
    <div class="ff-meta-row"><span>scikit-learn</span><b>{esc(environment.get("sklearn") or "—")}</b></div>
    <div class="ff-meta-row"><span>Mean test inference</span><b>{esc(mean_latency)}</b></div>
  </div>
</div>
<p class="ff-chart-note">The mean inference time is the per-image measurement recorded during test evaluation on the training host; local latency shown after a prediction is measured on this machine.</p>'''

    metrics = '''
<div class="ff-meta-grid">
  <div>
    <div class="ff-kicker" style="margin-bottom:6px">Metric definitions</div>
    <div class="ff-meta-row"><span>Accuracy</span><b>correct / support</b></div>
    <div class="ff-meta-row"><span>Macro precision</span><b>unweighted mean over 6 classes</b></div>
    <div class="ff-meta-row"><span>Macro recall</span><b>unweighted mean over 6 classes</b></div>
    <div class="ff-meta-row"><span>Macro F1</span><b>unweighted mean over 6 classes</b></div>
    <div class="ff-meta-row"><span>Weighted F1</span><b>support-weighted mean</b></div>
  </div>
  <div>
    <div class="ff-kicker" style="margin-bottom:6px">Score semantics</div>
    <div class="ff-meta-row"><span>MobileNetV2</span><b>softmax score · uncalibrated</b></div>
    <div class="ff-meta-row"><span>k-NN</span><b>neighbour vote share</b></div>
    <div class="ff-meta-row"><span>Linear SVM</span><b>signed decision margin</b></div>
    <div class="ff-meta-row"><span>Cross-model comparison</span><b>not permitted</b></div>
  </div>
</div>'''

    return (
        fold("Class map (fixed order from model_config.json)", class_map)
        + fold("Preprocessing (source of truth)", f'<p>{preprocessing}</p>')
        + fold("Dataset organization and group-disjoint split", f'<p>{dataset}</p>')
        + fold("Training configuration (50-epoch run)", f'<p>{config_html}</p>')
        + fold("Evaluation metrics and score semantics", f'<p>{metrics}</p>')
        + fold("Model export and runtime", f'<p>{export}</p>')
    )


def limitations_html(mobile_train=None, baseline_train=None) -> str:
    baseline_title = "Baselines trained on fewer images"
    if safe_int(mobile_train) is not None and safe_int(baseline_train) is not None:
        baseline_title = f"Baselines trained on {fmt_int(baseline_train)} images"
    cards = [
        ("shield", "Visual freshness ≠ food safety", "Predictions describe surface appearance in a photo. They do not certify food safety, ripeness inside the fruit, or suitability for consumption."),
        ("target", "Six known classes only", "The models know apple, banana and orange, fresh or rotten. Other fruit, multiple fruit or heavy occlusion can produce unreliable answers."),
        ("database", "Group-disjoint, not field-validated", "Splits are disjoint by inferred filename groups, not verified physical specimens. The test set includes offline-augmented variants."),
        ("analytics", baseline_title, (
            f"k-NN and Linear SVM used {fmt_int(baseline_train)} training images while MobileNetV2 used {fmt_int(mobile_train)}. "
            "The benchmark is honest but not budget-matched."
        ) if safe_int(mobile_train) is not None and safe_int(baseline_train) is not None else "The baselines used a smaller stratified training subset than MobileNetV2, so the benchmark is honest but not budget-matched."),
        ("scan", "No Grad-CAM in this build", "Explainability overlays are not implemented. The app does not simulate heatmaps or feature attributions."),
    ]
    html_cards = "".join(f'''
<div class="ff-card ff-insight ff-insight--warn">
  <span class="ff-insight-icon">{theme.icon(icon_name, 17)}</span>
  <h3>{esc(title)}</h3>
  <p>{esc(body)}</p>
</div>''' for icon_name, title, body in cards)
    return '<div class="ff-grid ff-grid--2">' + html_cards + "</div>"


# ---------------------------------------------------------------------------
# Testing & history
# ---------------------------------------------------------------------------

def history_stats_html(stats: dict | None) -> str:
    stats = stats if isinstance(stats, dict) else {}
    total = safe_int(stats.get("total")) or 0
    labeled = safe_int(stats.get("labeled")) or 0
    correct = safe_int(stats.get("correct")) or 0
    wrong = safe_int(stats.get("wrong")) or 0
    accuracy = stats.get("accuracy")
    chips = [
        ("Saved records", f"{total:,}"),
        ("Labeled", f"{labeled:,}"),
        ("Correct", f"{correct:,}"),
        ("Incorrect", f"{wrong:,}"),
        ("Labeled accuracy", fmt_pct(accuracy) if accuracy is not None else "—"),
    ]
    chip_html = "".join(f'<div class="ff-stat-chip"><span>{esc(label)}</span><b>{esc(value)}</b></div>' for label, value in chips)
    note = (
        "Labeled accuracy only counts records where a ground-truth label was provided during testing. "
        "It is not the held-out test accuracy from training."
    )
    return f'<div class="ff-stat-chips">{chip_html}</div><p class="ff-chart-note">{esc(note)}</p>'


def history_empty_html() -> str:
    return f'''
<div class="ff-empty ff-empty--sm">
  <span class="ff-empty-icon">{theme.icon("history", 20)}</span>
  <h3>No analysis history yet</h3>
  <p>Run <b>Test &amp; save</b> with the shared image. Each successful model prediction is appended to the local CSV.</p>
</div>'''


def record_details_html(record: dict | None) -> str:
    if not isinstance(record, dict) or not record:
        return fold("Selected record", '<p>Select a row in the history table to inspect the full record.</p>')
    rows = [
        ("Timestamp", record.get("timestamp")),
        ("File name", record.get("filename")),
        ("Model", record.get("model")),
        ("Predicted label", record.get("predicted")),
        ("Ground truth", record.get("ground_truth") or "not provided"),
        ("Outcome", record.get("correct") or "unlabeled"),
        ("Latency", record.get("latency_ms")),
    ]
    table = "".join(
        f"<tr><th>{esc(label)}</th><td>{esc(value if value is not None else '—')}</td></tr>"
        for label, value in rows
    )
    return fold(
        "Selected record",
        f'<div class="ff-table-wrap"><table class="ff-table ff-table--compact">{table}</table></div>'
        '<p class="ff-chart-note">Only the file name and prediction metadata are stored. The image itself is never written to disk by the app.</p>',
        open_fold=True,
    )
