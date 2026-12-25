"""Per-run review decisions and evidence for the four manuscript modules."""

from __future__ import annotations

import base64
import json
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html import escape
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw
import pypdfium2 as pdfium

from .evidence import load_fields, outliers, recalculate, validate_edits
from ..visualization import draw_assessment_visualization


MODULES = {
    "A": ("Bridge profile arrangement drawing preprocessing",
          "Check pier ROIs, section numbers and viewing directions."),
    "B": ("Ground tie beam elevation and ground elevation extraction",
          "Verify the beam–level match for H₁ and the profile data cell for H₂."),
    "C": ("Section-symbol-guided VLM reasoning for cross-view drawings",
          "Check the VLM beam heights h against the section drawings."),
    "D": ("Automated report generation based on the engineering guideline",
          "Check the scoring inputs, possibility score P and reported risk level."),
}


@dataclass
class Review:
    directory: Path
    summary: dict
    candidates: list[dict]
    profile: Path
    sections: list[Path]
    visualization: Path
    artifacts: dict
    approved: set[str] = field(default_factory=set)
    issues: dict[str, str] = field(default_factory=dict)
    history: list[dict] = field(default_factory=list)
    module: str = ""
    draft: bytes = b""
    pages: list[Path] = field(default_factory=list)
    thumbnails: dict[str, str] = field(default_factory=dict)
    original: dict = field(default_factory=dict)
    fields: dict = field(default_factory=dict)
    links: list[dict] = field(default_factory=list)

    page_size: tuple[int, int] = (0, 0)
    editor_token: str = ""

    def initialize(self):
        with Image.open(self.profile) as image:
            self.page_size = image.size
        for index, row in enumerate(self.candidates, 1):
            row.setdefault("candidate_id", index)
        self.original, self.links = load_fields(self.summary, self.artifacts, self.candidates)
        self.fields = deepcopy(self.original)
        self.save()

    @property
    def current_json(self):
        return self.directory / "reviewed_assessment.json"

    def apply_edits(self, values):
        module = self.module
        validate_edits(self.original[module], values, self.page_size)
        if values == self.fields[module]:
            return
        updated = deepcopy(self.fields)
        updated[module] = values
        links = deepcopy(self.links)
        if module == "A":
            for key, label in values.items():
                if key.startswith("number") and label:
                    updated["C"].setdefault("height" + label, None)
        rows, summary = recalculate(self.summary, updated, links, self.candidates, module)
        self.original["C"].update({k: None for k in updated["C"] if k not in self.original["C"]})
        self.links = links
        self.invalidate(module)
        self.fields, self.candidates, self.summary = updated, rows, summary
        self.refresh_visualization()
        self.draft = b""
        self.pages.clear()
        self.thumbnails.clear()
        self.history.append({"time": datetime.now(timezone.utc).isoformat(),
                             "module": module, "action": "edit", "values": values})
        self.save()

    def invalidate(self, module):
        if "D" in self.approved and self.report.exists():
            self.report.rename(self.directory / f"superseded_{len(self.history)}.pdf")
        self.approved.difference_update(m for m in MODULES if m >= module)

    @property
    def alerts(self):
        return outliers(self.candidates, "h1_m")

    @property
    def ground_alerts(self):
        # One cell can be linked to several beams. Count it only once.
        unique = {r.get("pier_id"): r for r in self.candidates}
        peers = outliers(list(unique.values()), "h2_m")
        return {r["candidate_id"]: peers[unique[r["pier_id"]]["candidate_id"]]
                for r in self.candidates if unique[r["pier_id"]].get("candidate_id") in peers}

    @property
    def report(self) -> Path:
        return self.directory / "assessment_report.pdf"

    def blocker(self, module: str) -> str:
        rows = self.candidates
        if module == "A" and any(not r.get("section") or r.get("pier_id") is None or
                                 r.get("direction") not in ("left", "right") for r in rows):
            return "Verify the pier, section number and viewing direction on the profile."
        if module == "B":
            if not rows:
                return "No candidates were detected. Check the profile and rerun."
            if any(r.get("h1_m") is None or r.get("h2_m") is None for r in rows):
                return "An elevation is missing. Check the source drawing and enter it below."
        if module == "C" and any(not r.get("h_cm") or r["h_cm"] <= 0 or
                                 (r.get("excavation_type") != "excluded" and
                                  r.get("excavation_depth_m") is None) for r in rows):
            return "Check the section heights and the elevations in Module B before approval."
        if module == "D":
            pending = [m for m in "ABC" if m not in self.approved or m in self.issues or self.blocker(m)]
            if pending:
                return "Report on hold. Resolve and approve Modules " + ", ".join(pending) + " first."
            records = self.summary["records"]
            if not records or any(r.get("p_value") is None or r.get("likelihood_level") is None for r in records):
                return "No complete assessment. Check the beam records and scoring inputs, then rerun."
        return ""

    def status(self, module: str) -> str:
        if module in self.issues:
            return "Flagged"
        if self.blocker(module):
            return "On hold" if module == "D" else "Incomplete"
        if module in self.approved:
            return "Approved"
        if module == "B" and (self.alerts or self.ground_alerts):
            return "Check H₁" if self.alerts else "Check H₂"
        if self.fields.get(module) != self.original.get(module):
            return "Edited"
        return "Pending"

    def save(self) -> None:
        data = {"modules": {m: self.status(m) for m in MODULES},
                "issues": self.issues, "history": self.history}
        temp = self.directory / "review.json.tmp"
        temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(self.directory / "review.json")
        current = dict(self.summary, review=data["modules"], review_fields=self.fields,
                       reviewed_candidates=self.candidates,
                       original_section_heights_cm={k[6:]: v for k, v in self.original.get("C", {}).items()})
        current["initial_warnings"] = current.pop("warnings", [])
        temp = self.directory / "reviewed_assessment.json.tmp"
        temp.write_text(json.dumps(current, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(self.current_json)

    def decide(self, action: str, note: str = "") -> None:
        module = self.module
        if module not in MODULES or action not in ("approve", "flag", "reopen"):
            raise ValueError("Select a module to review.")
        note = note.strip()
        if action == "approve":
            reason = self.blocker(module)
            if reason:
                raise ValueError(reason)
            if module in self.issues and not note:
                raise ValueError("Describe how the flagged issue was resolved before approval.")
            if module == "B" and (self.alerts or self.ground_alerts) and not note:
                raise ValueError("Correct the highlighted value or explain why the original reading is valid.")
            if module == "D":
                if not self.draft or not self.pages:
                    raise ValueError("Inspect the report preview before approval.")
                temp = self.directory / "assessment_report.tmp"
                temp.write_bytes(self.draft)
                temp.replace(self.report)
            self.issues.pop(module, None)
            self.approved.add(module)
        else:
            if action == "flag" and not note:
                raise ValueError("Describe the issue before returning this module.")
            self.invalidate(module)
            if action == "flag":
                self.issues[module] = note
        self.history.append({"time": datetime.now(timezone.utc).isoformat(),
                             "module": module, "action": action, "note": note})
        self.save()
        self.module = ""

    def refresh_visualization(self):
        if self.artifacts.get("ocr_summary") and self.artifacts.get("ground_summary"):
            a, b = self.fields["A"], self.fields["B"]
            ocr = json.loads(self.artifacts["ocr_summary"].read_text(encoding="utf-8"))
            for entry in ocr["section_symbols"]:
                i = entry["id"]
                entry.update(bbox_in_full=a[f"symbol{i}"], symbol_text=a[f"number{i}"],
                             orientation=a[f"direction{i}"])
            ground = json.loads(self.artifacts["ground_summary"].read_text(encoding="utf-8"))
            for item in ground["candidate_beams"]:
                i, p = item["candidate_id"], item.get("source_pier_id") or item["pier_group_id"]
                item["candidate_bbox"] = b[f"beam{i}"]
                item["ground_level"].update(cell_bbox=b.get(f"ground{p}"), value=b[f"H2_{p}"])
            anchors, cells = self.directory / "anchors.json", self.directory / "cells.json"
            anchors.write_text(json.dumps(ocr))
            cells.write_text(json.dumps(ground))
            self.visualization = draw_assessment_visualization(
                self.profile, self.summary["records"], anchors, self.directory / f"reviewed_{len(self.history)}.png", cells)

    def prepare_draft(self, generate_report) -> None:
        """Render private draft pages. Only approval publishes the reviewed bytes."""
        if self.draft:
            return
        with TemporaryDirectory() as folder:
            path = generate_report(self.summary, Path(folder) / "draft.pdf",
                                   profile_image=self.profile, section_images=self.sections,
                                   result_image=self.visualization)
            data = path.read_bytes()
        pages = []
        document = pdfium.PdfDocument(data)
        try:
            for i in range(len(document)):
                page = document[i]
                try:
                    image = self.directory / f"review_{len(self.history)}_page_{i + 1}.png"
                    page.render(scale=2).to_pil().save(image)
                    pages.append(image)
                finally:
                    page.close()
        finally:
            document.close()
        self.pages, self.draft = pages, data

    def table(self, module: str, compact: bool = False) -> str:
        columns = {
            "A": [("ROI", "pier_id"), ("Section", "section"), ("Direction", "direction")],
            "B": [("ROI", "pier_id"), ("Beam ID", "candidate_id"), ("H₁ (m)", "h1_m"), ("H₂ (m)", "h2_m")],
            "C": [("ROI", "pier_id"), ("Section", "section"), ("h (cm)", "h_cm"),
                  ("d (m)", "excavation_depth_m"), ("Excavation", "excavation_type")],
            "D": [("ROI", "pier_id"), ("Section", "section"), ("d (m)", "excavation_depth_m"),
                  ("P", "p_value"), ("Risk level", "likelihood_level")],
        }[module]
        if compact and module == "C":
            columns = columns[:4]
        if not compact and module == "C":
            columns.insert(1, ("Beam ID", "candidate_id"))
        rows = self.summary["records"] if module == "D" or (compact and module == "C") else self.candidates
        if module == "B":
            flags = self.alerts.keys() | self.ground_alerts.keys()
            pier = {link["beam"]: link["pier"] for link in self.links}

            def original_level(row, key):
                beam = row["candidate_id"]
                name = f"H1_{beam}" if key == "h1_m" else f"H2_{pier.get(beam)}"
                return self.original["B"].get(name, row[key])

            rows = sorted(rows, key=lambda r: (r["candidate_id"] not in flags,
                          all(original_level(r, k) == r[k] for k in ("h1_m", "h2_m"))))
        if compact:
            rows = rows[:3]
        head = "".join(f"<th>{name}</th>" for name, _ in columns)
        body = []
        for row in rows:
            values = row
            cells = []
            for _, key in columns:
                v = values.get(key)
                if key == "p_value" and v is not None:
                    v = f"{v:.2f}"
                if isinstance(v, float):
                    v = f"{v:g}"
                if module == "B" and key in ("h1_m", "h2_m"):
                    raw = original_level(row, key)
                    if raw is not None and raw != row[key]:
                        v = f"{raw:g} → {v}"
                cells.append("<td>" + (escape(str(v)) if v is not None else "—") + "</td>")
            color = ' class="mr-ocr"' if module == "B" and row["candidate_id"] in flags else ""
            body.append(f"<tr{color}>" + "".join(cells) + "</tr>")
        return f'<table class="mr-table"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table>'

    def card(self, module: str) -> str:
        title, check = MODULES[module]
        status = self.status(module)
        if module in ("A", "C"):
            if module not in self.thumbnails:
                with Image.open(self.profile if module == "A" else self.sections[0]) as source:
                    im = source.convert("RGB")
                    if module == "A":
                        draw = ImageDraw.Draw(im)
                        boxes = []
                        for key, box in self.fields["A"].items():
                            if isinstance(box, list):
                                draw.rectangle(box, outline="#1a64bb" if key.startswith("pier") else "#8b48b5", width=10)
                                boxes.append(box)
                        if boxes:
                            im = im.crop((max(0, min(b[0] for b in boxes) - 35), max(0, min(b[1] for b in boxes) - 55),
                                          min(im.width, max(b[2] for b in boxes) + 35), min(im.height, max(b[3] for b in boxes) + 35)))
                    im.thumbnail((1200, 750))
                    buffer = BytesIO()
                    im.save(buffer, "JPEG", quality=90)
                    self.thumbnails[module] = base64.b64encode(buffer.getvalue()).decode("ascii")
            preview = f'<img alt="Drawing preview" src="data:image/jpeg;base64,{self.thumbnails.get(module, "")}">'
            if module == "C":
                preview += self.table(module, compact=True)
        else:
            preview = self.table(module, compact=True)
        return f"""<button type="button" class="mr-card" aria-label="Review Module {module}">
        <span class="mr-head">Module {module}<span class="mr-tag {status.split()[0]}">{status}</span></span>
        <strong>{title}</strong><span class="mr-preview">{preview}</span>
        <span class="mr-check">{check}<b>→</b></span></button>"""
