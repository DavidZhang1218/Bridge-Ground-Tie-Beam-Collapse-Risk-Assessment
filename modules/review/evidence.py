"""Map this run's detector, OCR and VLM outputs to editable review fields."""

import json
import math
from statistics import median

from ..cv_match import assign_section_symbol_by_x
from ..risk import assess_records, validate_scoring
from ..vlm import normalize_section_label

OUTLIER_FACTOR = 5


def outliers(rows, key):
    """Flag magnitude differences for review, without changing any reading."""
    result = {}
    for row in rows:
        other = [abs(r[key]) for r in rows if r is not row and r.get(key) is not None]
        if row.get(key) is None or len(other) < 3:
            continue
        ref = median(other)
        if ref and not ref / OUTLIER_FACTOR <= abs(row[key]) <= ref * OUTLIER_FACTOR:
            result[row["candidate_id"]] = ref
    return result


def load_fields(summary, artifacts, records):
    def read(name):
        path = artifacts.get(name)
        return json.loads(path.read_text(encoding="utf-8")) if path else {}

    def add_box(fields, name, coords):
        if coords and len(coords) == 4:
            fields[name] = [round(v, 2) for v in coords]

    a, b, c, d = {}, {}, {}, {}
    for item in read("stage1_summary").get("pier_detections", []):
        i = item["pier_id"]
        add_box(a, f"pier{i}", item["bbox_in_full"])
        a[f"id{i}"] = i
    for item in read("ocr_summary").get("section_symbols", []):
        i = item["id"]
        add_box(a, f"symbol{i}", item["bbox_in_full"])
        a[f"number{i}"] = normalize_section_label(item.get("symbol_text")) or ""
        a[f"direction{i}"] = item.get("orientation") or "unknown"
    levels = {r["candidate_id"]: r.get("matched_level_bbox") for r in read("match_summary").get("results", [])}
    ground = {r["candidate_id"]: r for r in read("ground_summary").get("candidate_beams", [])}
    links = []
    for index, row in enumerate(records, 1):
        i, p = row.get("candidate_id", index), row.get("pier_id")
        item = ground.get(i, {})
        symbol = (item.get("section_symbol") or {}).get("id")
        links.append(dict(beam=i, pier=p, symbol=symbol))
        add_box(b, f"level{i}", levels.get(i))
        add_box(b, f"beam{i}", row.get("candidate_bbox"))
        add_box(b, f"ground{p}", (item.get("ground_level") or {}).get("cell_bbox"))
        b[f"H1_{i}"] = row.get("h1_m")
        b[f"H2_{p}"] = row.get("h2_m")
    # Heights are keyed by the VLM's section label. A VLM result has no bounding box.
    c = {"height" + label: height for label, height in summary["section_heights_cm"].items()}
    for label in [r.get("section") for r in records] + [v for k, v in a.items() if k.startswith("number")]:
        if label:
            c.setdefault("height" + label, None)
    for prefix, values in [("score", summary["indicator_scores"].values()),
                           ("weight", summary["weights"] or [None] * 8),
                           ("depth", summary["depth_scores"])]:
        d.update({f"{prefix}{i}": v for i, v in enumerate(values)})
    d["factor"] = summary["lambda_value"]
    return dict(A=a, B=b, C=c, D=d), sorted(links, key=lambda r: r["beam"])


def validate_edits(original, fields, page_size):
    if not isinstance(fields, dict) or fields.keys() != original.keys():
        raise ValueError("This form is outdated. Reopen the module.")
    for key, default in original.items():
        val = fields[key]
        if val == default and type(val) is type(default):
            continue
        if isinstance(default, list):
            if not isinstance(val, list) or len(val) != 4 or not all(type(x) in (int, float) and math.isfinite(x) for x in val):
                raise ValueError("Invalid rectangle.")
            x, y, right, bottom = val
            if not (0 <= x < right <= page_size[0] and 0 <= y < bottom <= page_size[1]):
                raise ValueError("Keep each rectangle within the drawing.")
        elif key.startswith("direction"):
            if val not in ("left", "right"):
                raise ValueError("Choose a viewing direction.")
        elif key.startswith("number"):
            if not isinstance(val, str) or not val or normalize_section_label(val) != val:
                raise ValueError("Choose a valid section number.")
        elif val is None and key.startswith("height"):
            continue
        elif type(val) not in (float, int) or not math.isfinite(val):
            raise ValueError("Enter a valid number.")
        elif key.startswith("height") and val <= 0:
            raise ValueError("Enter a positive beam height in cm, or leave it blank if unavailable.")
        elif key.startswith("id") and (val < 1 or int(val) != val):
            raise ValueError("Enter a positive integer for the pier ID.")
    ids = [v for k, v in fields.items() if k.startswith("id")]
    if len(ids) != len(set(ids)):
        raise ValueError("Each pier ID must be unique.")


def recalculate(summary, fields, links, previous, edited_module):
    a, b, c, d = (fields[k] for k in "ABCD")
    settings = validate_scoring({
        "indicator_scores": [d[f"score{i}"] for i in range(7)],
        "weights": [d[f"weight{i}"] for i in range(8)],
        "depth_scores": [d[f"depth{i}"] for i in range(4)],
        "lambda_factor": d["factor"],
    })
    if edited_module == "D" and settings is None:
        raise ValueError("Complete the scoring inputs before saving Module D.")
    anchors = []
    for key, box in a.items():
        if key.startswith("symbol") and a["number" + key[6:]]:
            idx = key[6:]
            anchors.append(dict(id=int(idx), symbol_text=a["number"+idx], symbol_value=a["number"+idx],
                                orientation=a["direction"+idx], bbox_in_full=box,
                                center_in_full=[(box[0]+box[2])/2, (box[1]+box[3])/2]))
    originals = {r["candidate_id"]: r for r in previous}
    rows = []
    for link in links:
        i, p = link["beam"], link["pier"]
        box = b.get(f"beam{i}")
        if box and anchors and (edited_module == "A" or box != originals[i].get("candidate_bbox")):
            match = assign_section_symbol_by_x((box[0]+box[2])/2, anchors)
            link["symbol"] = match["selected_symbol_id"]
        symbol = link["symbol"]
        row = dict(originals[i])
        if edited_module in ("A", "B"):
            row.update(pier_id=a.get(f"id{p}", p), section=a.get(f"number{symbol}", row.get("section")) or None,
                       direction=a.get(f"direction{symbol}", row.get("direction")),
                       h1_m=b[f"H1_{i}"], h2_m=b[f"H2_{p}"], candidate_bbox=box)
            row["status"] = "ready" if row["h1_m"] is not None and row["h2_m"] is not None else "elevation_unavailable"
        rows.append(row)
    heights = {key[6:]: value for key, value in c.items()}
    rows = assess_records(rows, heights, settings)
    active = [r for r in rows if r["excavation_type"] != "excluded"]
    result = dict(summary, records=active, section_heights_cm=heights,
                  excluded_candidate_count=len(rows) - len(active))
    if edited_module == "D":
        result.update(indicator_scores=dict(zip(summary["indicator_scores"], settings["indicator_scores"])),
                      weights=settings["weights"], depth_scores=settings["depth_scores"],
                      lambda_value=settings["lambda_factor"], scoring_note="",
                      weight_note="Reviewer-selected weights. Equal defaults are illustrative.")
    return rows, result
