"""Gradio views for the per-run manual review."""

import json
from pathlib import Path
from functools import partial
from uuid import uuid4
from urllib.parse import quote
from ..vlm import normalize_section_label
from html import escape

import gradio as gr

from .manual_review import MODULES
from .evidence import OUTLIER_FACTOR

CSS = """
#mr-overview, #mr-detail {gap:8px}
#mr-overview .row {gap:12px}
#mr-overview .html-container, #mr-detail .html-container {padding:3px 0}
.mr-title {background:#15375c;color:white;border-radius:9px;padding:11px 18px;font:600 20px Arial,sans-serif}
.mr-head,.mr-check {display:flex;justify-content:space-between;align-items:center;gap:12px}
.mr-card {width:100%;box-sizing:border-box;text-align:left;cursor:pointer;display:grid;gap:10px;
 padding:14px;border:1px solid #cedbe8;border-radius:12px;background:white;color:#132c47;font:15px/1.35 Arial,sans-serif}
.mr-card:hover,.mr-card:focus-visible {border-color:#2063a4;box-shadow:0 2px 8px #1636571a}
#mr-overview .mr-head {color:#185d9f;font-weight:700}
.mr-tag {background:#eef3f8;color:#465e78;border-radius:6px;padding:4px 9px;font-size:13px}
.mr-tag.Approved {background:#e3f6ee;color:#0c6a50}
.mr-tag.Flagged,.mr-tag.Check,.mr-tag.Incomplete {background:#fff1d8;color:#864705}
/* Gradio's dark theme sets its own color on strong, td and th. */
#mr-overview .mr-card strong, #mr-overview .mr-check,
.mr-table td, .mr-table th {color:#000 !important}
.mr-table td {background:#fff}
#mr-overview .mr-table .mr-ocr td, #mr-detail .mr-table .mr-ocr td {background:#fff1d8}
#mr-overview .mr-card strong {
 font:700 clamp(16px,1.55vw,21px)/1.22 Arial,sans-serif;
 max-width:23em;min-height:2.44em;text-wrap:balance
}
.mr-preview {display:flex;border:1px solid #dbe4ed;border-radius:7px;height:clamp(103px,15vh,142px);overflow:hidden;align-items:center}
.mr-preview img {width:100%;min-width:0;height:100%;object-fit:contain}
.mr-preview:has(table) img {width:38%;flex:none}
.mr-preview:has(img) table {min-width:0;flex:auto;width:62%}
@media (max-width:920px) {.mr-preview:has(table) img {display:none}.mr-preview:has(img) table {width:100%}}
.mr-check {color:#466078;font-size:14px;min-height:36px}
.mr-check b {color:#185d9f;background:#e8f1fc;border-radius:7px;padding:3px 8px;font-size:21px}
.mr-table {width:100%;border:0!important;border-collapse:collapse;font:14px/1.3 Arial,sans-serif;background:white;color:#183859}
.mr-table th,.mr-table td {padding:7px 4px;text-align:center;border:none;border-bottom:1px solid #dee7ef}
.mr-table th {background:#edf3f9;color:#24466a}
.mr-preview .mr-table {height:100%;font-size:13px}
.mr-preview .mr-table td,.mr-preview .mr-table th {padding:3px 4px}
.mr-alert {background:#fff1d8;color:#864705;border-radius:7px;padding:12px;margin:8px 0;overflow-wrap:anywhere}
.mr-data {overflow:auto;max-height:clamp(224px,36vh,390px)}
#mr-overview,#mr-detail {max-width:1180px;margin:auto;width:100%}
"""


HERE = Path(__file__).parent
CSS += (HERE / "editor.css").read_text(encoding="utf-8")


def review_ui(session, results_panel, pdf_file, results_table, generate_report, *, result_view=None, json_file=None, format_rows=None):
    """Use server-side session state for every decision, including final release."""
    with gr.Column(visible=False, elem_id="mr-overview") as overview:
        with gr.Row():
            heading = gr.HTML()
            close = gr.Button("← Results", scale=0)
        cards = []
        for pair in ("AB", "CD"):
            with gr.Row():
                for module in pair:
                    cards.append(gr.HTML(label=f"Module {module}", min_width=300))
        message = gr.Markdown()
    with gr.Column(visible=False, elem_id="mr-detail") as detail:
        editor = gr.HTML("", html_template='<div class="mr-editor"></div>',
                         apply_default_css=False, js_on_load=(HERE / "editor.js").read_text(encoding="utf-8"))

    views = [results_panel, overview, detail]
    outputs = [*views, heading, *cards, message, pdf_file, results_table, session]
    if format_rows is not None:
        outputs.extend([result_view, json_file])
    shared = dict(concurrency_id="assessment-review", concurrency_limit=1, show_progress="minimal")

    def show(review):
        if review is None:
            raise gr.Error("Run an assessment first.")
        review.module = ""
        review.editor_token = ""
        name = escape(review.summary["source_pdf"])
        header = f'<div class="mr-title">Manual review · {name} · {len(review.approved)} of 4 approved</div>'
        ready = review.status("D") == "Approved"
        status = ("All four modules approved. Return to assessment results to download the report."
                  if ready else review.blocker("D") or "Review Module D before releasing the PDF.")
        if review.history and review.history[-1]["action"] == "edit":
            status = f"Module {review.history[-1]['module']} saved. " + status
        table = format_rows(review.summary["records"]) if format_rows else review.table("D")
        extra = [str(review.visualization), str(review.current_json)] if format_rows else []
        return (gr.update(visible=False), gr.update(visible=True), gr.update(visible=False),
                header, *(review.card(m) for m in MODULES), status,
                str(review.report) if ready else None, table, review, *extra)

    def open_module(module, review):
        if not review:
            raise gr.Error("Run an assessment first.")
        if module == "D":
            review.prepare_draft(generate_report)
        review.module = module
        review.editor_token = uuid4().hex
        paths = {"C": review.sections, "D": review.pages}.get(module, [review.profile])
        labels = [normalize_section_label(i) for i in range(1, 21)]
        labels.extend(k[6:] for k in review.fields["C"] if k[6:] not in labels)
        data = dict(token=review.editor_token, pageSize=review.page_size, labels=labels, module=module, title=MODULES[module][0],
                    status=review.status(module), blocker=review.blocker(module),
                    issue=review.issues.get(module), approved=module in review.approved,
                    values=review.fields[module], original=review.original[module],
                    sources=["/gradio_api/file=" + quote(p.resolve().as_posix(), safe="/:") for p in paths],
                    links=review.links, candidates=review.candidates,
                    indicators=list(review.summary["indicator_scores"]), alerts=review.alerts, groundAlerts=review.ground_alerts,
                    factor=OUTLIER_FACTOR)
        return gr.update(visible=False), gr.update(visible=True), json.dumps(data), review

    def submit(review, evt: gr.EventData):
        event = evt._data
        if (not review or not review.module or review.module != event.get("module")
                or event.get("token") != review.editor_token):
            raise gr.Error("Reopen the module to continue.")
        action = event.get("action")
        try:
            if action == "save":
                review.apply_edits(event["values"])
            elif action != "back":
                review.decide(action, event.get("note", ""))
        except ValueError as exc:
            raise gr.Error(str(exc)) from exc
        return show(review)

    close.click(lambda: (gr.update(visible=True), gr.update(visible=False), gr.update(visible=False)),
                outputs=views, **shared)
    for module, card in zip(MODULES, cards):
        card.click(partial(open_module, module), session, [overview, detail, editor, session], **shared)
    editor.click(submit, session, outputs, **shared)
    return show, outputs, shared
