<div align="center">

<h1>From multi-view bridge drawing to construction collapse risk quantification: a computer vision-driven framework development and validation on bridge ground tie beams</h1>

<p><strong>Boyong Huang</strong> &nbsp;·&nbsp; <strong>Haoyang Zhang</strong> &nbsp;·&nbsp; <strong>Xiao Pan</strong> &nbsp;·&nbsp; <strong>Yiming Zhang</strong></p>

<p>
  <a href="#quick-start"><img src="https://img.shields.io/badge/Quick_Start-Run_locally-176B54?style=flat-square&logo=python&logoColor=white&labelColor=263D54" height="24" alt="Quick start"></a>
  &nbsp;
  <a href="sample_image/test1.pdf"><img src="https://img.shields.io/badge/Sample_Drawing-PDF-B43A35?style=flat-square&logo=googledocs&logoColor=white&labelColor=263D54" height="24" alt="Sample drawing PDF"></a>
  &nbsp;
  <a href="weights/"><img src="https://img.shields.io/badge/Model_Weights-YOLO-175E9F?style=flat-square&logo=pytorch&logoColor=white&labelColor=263D54" height="24" alt="Detector weights"></a>
  &nbsp;
  <a href="sample_image/ICLprompt.png"><img src="https://img.shields.io/badge/ICL_Reference-PNG-865B14?style=flat-square&logo=googlegemini&logoColor=white&labelColor=263D54" height="24" alt="In-context learning reference image"></a>
</p>

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white&labelColor=263D54" height="20" alt="Python 3.11"></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-DE492B?style=flat-square&logo=pytorch&logoColor=white" height="20" alt="PyTorch"></a>
  <a href="https://docs.ultralytics.com/"><img src="https://img.shields.io/badge/Ultralytics-YOLO-3655CE?style=flat-square&logo=ultralytics&logoColor=white&labelColor=263D54" height="20" alt="Ultralytics YOLO"></a>
  <a href="https://github.com/opencv/opencv"><img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=flat-square&logo=opencv&logoColor=white" height="20" alt="OpenCV"></a>
  <a href="https://github.com/PaddlePaddle/PaddleOCR"><img src="https://img.shields.io/badge/PaddleOCR-1468B8?style=flat-square&logo=paddlepaddle&logoColor=white" height="20" alt="PaddleOCR"></a>
  <a href="https://ai.google.dev/gemini-api/docs"><img src="https://img.shields.io/badge/Gemini_API-4769CE?style=flat-square&logo=googlegemini&logoColor=white" height="20" alt="Gemini API"></a>
  <a href="https://www.gradio.app/"><img src="https://img.shields.io/badge/Gradio-E86212?style=flat-square&logo=gradio&logoColor=white" height="20" alt="Gradio"></a>
</p>

</div>

This application reads a bridge profile and its section drawings, matches ground tie beams to elevation marks, and calculates excavation depth and collapse likelihood for each applicable beam. Reviewers can trace a result back to its drawing, correct the measurements, and inspect the recalculated report before releasing it.

<p align="center">
  <a href="#interfaces">Interfaces</a> &nbsp;·&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;·&nbsp;
  <a href="#manual-review">Manual review</a> &nbsp;·&nbsp;
  <a href="#calculation">Worked example</a> &nbsp;·&nbsp;
  <a href="#outputs">Outputs</a> &nbsp;·&nbsp;
  <a href="#reproducibility">Reproducibility</a>
</p>

<a name="interfaces"></a>

## <img src="https://api.iconify.design/lucide/panels-top-left.svg?color=%23175E9F" width="21" height="21" align="absmiddle" alt=""> Assessment and review interfaces

<table>
  <tr>
    <th width="50%">1 &nbsp;·&nbsp; Configure the assessment</th>
    <th width="50%">2 &nbsp;·&nbsp; Review the four modules</th>
  </tr>
  <tr>
    <td valign="top"><a href="docs/images/assessment.png"><img src="docs/images/assessment.png" width="100%" alt="Assessment form with the sample PDF, reference drawing, Gemini selector and indicator scores"></a></td>
    <td valign="top"><a href="docs/images/review.png"><img src="docs/images/review.png" width="100%" alt="Manual review overview with drawings, elevation readings, section heights and report status for Modules A to D"></a></td>
  </tr>
  <tr>
    <td valign="top">Choose a PDF, select how to obtain section heights, set the project scores, and click <strong>Run Safety Assessment</strong>.</td>
    <td valign="top">Open <strong>Manual review</strong> from the results. Each card shows the evidence, what to check, and the current approval status.</td>
  </tr>
</table>

[![Reviewed results for five beams, the source drawings, annotated profile and downloadable JSON and PDF](docs/images/results.png)](docs/images/results.png)

<p align="center"><sub>Results for <a href="sample_image/test1.pdf">test1.pdf</a> after all four approvals. The screenshots use local detection and OCR with saved VLM readings from the same drawing. Select any screenshot to enlarge it.</sub></p>

<a name="quick-start"></a>

## <img src="https://api.iconify.design/lucide/terminal.svg?color=%23175E9F" width="21" height="21" align="absmiddle" alt=""> Quick start

Use Python 3.11 in a fresh environment. The repository includes both [detector weights](weights/), a [two-page sample PDF](sample_image/test1.pdf), and an [annotated reference image](sample_image/ICLprompt.png).

```bash
git clone https://github.com/DavidZhang1218/Bridge-Ground-Tie-Beam-Collapse-Risk-Assessment.git
cd Bridge-Ground-Tie-Beam-Collapse-Risk-Assessment
python -m venv .venv
```

Activate the environment with `source .venv/bin/activate` on Linux or macOS, or `.venv\Scripts\Activate.ps1` in Windows PowerShell. For a CPU installation, run the following commands.

```bash
python -m pip install torch paddlepaddle
python -m pip install -r requirements.txt
python app.py
```

Open the local URL printed in the terminal, usually [127.0.0.1:7860](http://127.0.0.1:7860). PaddleOCR downloads its recognition model on first use if it is absent from the local cache. For GPU inference, install compatible [PyTorch](https://pytorch.org/get-started/locally/) and [PaddlePaddle](https://www.paddlepaddle.org.cn/install/quick) builds before selecting `cuda:0` under **Compute device**.

### Try the sample without an API key

1. Keep **test1.pdf** selected. Under **Select VLM**, choose **Manual heights in Module C (skip Gemini)**.
2. Keep the demonstration scores for this walkthrough and click **Run Safety Assessment**. Detection and OCR run locally.
3. Open **Manual review**. Check the profile and elevations in A and B. In C, find sections **II–II** and **III–III** on page 2. The ground tie beams in both sections are **150 cm** high.
4. Enter those heights and click **Save changes**. Reopen C to check the depths. Approve A, B and C when satisfied, then inspect D and select **Approve & release PDF**.
5. Return to **Results** for the reviewed JSON and PDF. Compare the row for pier ROI 3 with the [worked example](#calculation).

> [!NOTE]
> **Using Gemini** · Choose a model available to your account and enter a [Gemini API key](https://aistudio.google.com/apikey) or set `GEMINI_API_KEY`. The application sends the reference image and all section pages to Gemini in PDF order. Manual mode skips that request. The API key is omitted from saved results.

### Use your own drawings

| PDF content | What the application reads |
| --- | --- |
| **Page 1** · Profile arrangement | Pier regions, section symbols and directions, beam candidates, beam elevations and the ground elevation row |
| **Pages 2 onward** · Section views | Beam height for each section label, read by the vision-language model (VLM) or entered by a reviewer |

An uploaded PDF takes precedence over the sample selector. To add a reusable sample, place it directly in [`sample_image/`](sample_image/) and click **Refresh samples**. **Replace ICL reference image** changes the example used for in-context learning.

<a name="manual-review"></a>

## <img src="https://api.iconify.design/lucide/clipboard-check.svg?color=%23175E9F" width="21" height="21" align="absmiddle" alt=""> Manual review

<table>
  <tr>
    <th width="50%" valign="top">A &nbsp;·&nbsp; Bridge profile arrangement drawing preprocessing</th>
    <th width="50%" valign="top">B &nbsp;·&nbsp; Ground tie beam elevation and ground elevation extraction</th>
  </tr>
  <tr>
    <td width="50%" valign="top"><a href="docs/images/module-a.png"><img src="docs/images/module-a.png" width="100%" alt="Editable pier region with resize handles and linked beam IDs"></a></td>
    <td width="50%" valign="top"><a href="docs/images/module-b.png"><img src="docs/images/module-b.png" width="100%" alt="Beam 02 with its elevation mark and the ground elevation cell for ROI 3"></a></td>
  </tr>
  <tr>
    <td width="50%" valign="top">Check each pier region of interest (ROI), section number and viewing direction. Moving a section symbol can change which beams use that section.</td>
    <td width="50%" valign="top">Compare H₁ with the beam elevation mark and H₂ with the profile data cell. Correcting H₂ updates every beam linked to that pier.</td>
  </tr>
  <tr>
    <th width="50%" valign="top">C &nbsp;·&nbsp; Section-symbol-guided VLM reasoning for cross-view drawings</th>
    <th width="50%" valign="top">D &nbsp;·&nbsp; Automated report generation based on the engineering guideline</th>
  </tr>
  <tr>
    <td width="50%" valign="top"><a href="docs/images/module-c.png"><img src="docs/images/module-c.png" width="100%" alt="Original section sheet alongside VLM readings and editable beam heights in centimetres"></a></td>
    <td width="50%" valign="top"><a href="docs/images/module-d.png"><img src="docs/images/module-d.png" width="100%" alt="Draft assessment report with the score and weight editor"></a></td>
  </tr>
  <tr>
    <td width="50%" valign="top">Zoom or pan the original section sheet and compare the VLM reading with the dimension on the drawing. Only the height is editable. There are no detection boxes in C.</td>
    <td width="50%" valign="top">Check the indicator scores, weights, safety management factor, and calculated likelihood levels. After an edit, reopen the draft to inspect the updated pages.</td>
  </tr>
</table>

**Editing boxes in A and B.** Drag inside a box to move it, or drag a handle to resize it. Hold **Shift** while dragging a corner or select **Lock ratio** to preserve proportions. Moving a box updates the stored coordinates. It does not rerun detection or OCR, so enter any corrected readings separately.

**Saving and approving.** Save edits, reopen the module, and verify the recalculated values before approval. A change reopens that module and all later approvals. For example, changing a height in C preserves approvals for A and B, recalculates all candidates in the section, and puts D on hold.

| If you encounter… | What to do |
| --- | --- |
| An unusual elevation such as `1123` among readings near `110` | Check the decimal point on the drawing. B preserves the raw OCR value. Correct it, or explain in the review note why it is valid. |
| A missing section height or failed Gemini request | Read the height from the original section page and enter it in C. Blank fields remain unavailable until the relevant height is supplied. |
| An unresolved match or unclear drawing | Select **Flag issue** and describe the problem. A resolution note is required before approval. If detection found no candidates, check the input and rerun. |
| A report on hold | Check missing readings, outstanding flags, A–C approvals, and scoring inputs. Open the revised draft in D before approving it. |

<details>
<summary><strong>How elevation warnings work</strong></summary>

For H₁, the pipeline compares OCR alternatives with nearby elevation marks and retains any proposed decimal correction in `h1_ocr_correction`. For H₂, it reads the ground elevation cell immediately left of the nearest relevant divider, then retries at the beam position if needed.

The review interface compares each magnitude with the median magnitude of at least three other readings of the same type. When the median is positive, it flags values above five times or below one fifth of that median. Each shared H₂ cell counts once. This check is a prompt for inspection and can miss smaller errors.

</details>

<a name="calculation"></a>

## <img src="https://api.iconify.design/lucide/calculator.svg?color=%23175E9F" width="21" height="21" align="absmiddle" alt=""> Worked example

Follow **beam 02 at pier ROI 3** in [Module B](docs/images/module-b.png) to section **II–II** in [Module C](docs/images/module-c.png). The profile supplies elevations in metres. The section drawing supplies height in centimetres.

| Beam elevation H₁ | Ground elevation H₂ | Beam height h | Excavation depth d |
| ---: | ---: | ---: | ---: |
| 109.900 m | 110.193 m | 150 cm | **1.793 m** |

```text
d = h / 100 − H₁ + H₂
  = 150 / 100 − 109.900 + 110.193
  = 1.793 m
```

With the demonstration settings, this depth selects the first depth band. The resulting possibility score is **P = 39.0625**, displayed as **39.06** in the report, and the likelihood level is **3**. This run retained five of nine candidates. The other four met the exclusion criterion.

> [!IMPORTANT]
> The site scores and equal weights are demonstration inputs. They are not inferred from the drawing. Reviewers should supply project-specific values before interpreting the result. P is a weighted score. A value of 39.06 does not imply a 39.06% probability of collapse.

<details>
<summary><strong>Excavation classes, scoring inputs and likelihood thresholds</strong></summary>

The [scoring code](modules/risk.py) compares the elevation difference Δ = H₁ − H₂ with the beam height in metres.

| Condition | Classification |
| --- | --- |
| Δ ≤ 0 | Full excavation |
| 0 < Δ < h / 100 | Partial excavation |
| Δ ≥ h / 100 | Excluded from the final assessment table, figure and report |

The application computes **P = λ × Σ(Rᵢ × γᵢ)** across eight indicators. The first seven scores range from 0 to 100. Their initial values are groundwater 55, surroundings 45, rainfall 80, geology 40, excavation method 25, monitoring 35, and technical applicability 20. Excavation depth selects the eighth score.

| Depth d | Permitted depth score | Initial score |
| --- | ---: | ---: |
| 0 < d < 3 m | 0–25 | 12.5 |
| 3 ≤ d < 5 m | 25–50 | 37.5 |
| 5 ≤ d ≤ 10 m | 50–75 | 62.5 |
| d > 10 m | 75–100 | 87.5 |

Each weight γᵢ must be in [0, 1] and all eight must sum to 1. The default is 0.125 each. **Advanced P calculation** lets you edit the weights, depth scores, and λ. Available λ values are 0.9, 0.95, 1.0, 1.05, and 1.1, with 1.0 selected initially.

| Likelihood level | 1 | 2 | 3 | 4 | 5 |
| --- | --- | --- | --- | --- | --- |
| Score P | 0–15 | 15 < P ≤ 30 | 30 < P ≤ 45 | 45 < P ≤ 60 | P > 60 |

These thresholds are implemented in [`likelihood_level`](modules/risk.py) and printed in the [report](modules/report.py) with the reference to JT/T 1375.2-2025.

</details>

<a name="outputs"></a>

## <img src="https://api.iconify.design/lucide/folder-open.svg?color=%23175E9F" width="21" height="21" align="absmiddle" alt=""> Outputs and review history

Each assessment creates a separate directory under `outputs/`. Finish the review in the same browser session. **Clear Outputs** and a new run both reset the active editor while preserving files on disk.

| File or folder | Contents |
| --- | --- |
| `input/` · `cv/` | Pages rendered at 300 dpi, detector outputs, OCR evidence and matches |
| `assessment.json` · `final_visualization.png` | Initial assessment, stage timings and annotated profile |
| `reviewed_assessment.json` · `reviewed_*.png` | Current readings, original section heights, candidate records, review status and updated visualizations |
| `review.json` | Timestamped edits, approvals, flags and resolution notes |
| `assessment_report.pdf` | Approved tables, annotated profile and section sheets. Reopening an approval archives the old report as `superseded_*.pdf`. |

<a name="reproducibility"></a>

## <img src="https://api.iconify.design/lucide/flask-conical.svg?color=%23175E9F" width="21" height="21" align="absmiddle" alt=""> Reproducibility

| Component | Source |
| --- | --- |
| Interface and orchestration | [Gradio app](app.py) · [Manual review](modules/review/) |
| Drawing analysis | [PDF rendering](modules/pdf_input.py) · [CV pipeline](modules/cv_pipeline.py) · [Beam matching](modules/cv_match.py) · [Ground elevations](modules/cv_ground.py) |
| Section heights and assessment | [VLM prompts and parser](modules/vlm.py) · [Scoring](modules/risk.py) · [Visualization](modules/visualization.py) · [Report generation](modules/report.py) |

Run the [test suite](tests/) locally without a Gemini key.

```bash
python -m unittest discover -s tests -v
```

<details>
<summary><strong>Render the sample PDF separately and verify the supplied weights</strong></summary>

```bash
python -m modules.pdf_input sample_image/test1.pdf outputs/converted_test
```

The renderer creates `test1.jpg` for the profile and `test1_sectionview.jpg` for the first section page. Further pages use their PDF page number as a suffix.

| File | SHA-256 |
| --- | --- |
| [stage1.pt](weights/stage1.pt) | `e39f3d979d64b73cfc7c5d4640e252b8c68f0bec9d08e0dc7bd62fde6e2c4d66` |
| [stage2.pt](weights/stage2.pt) | `788aa9ab426ce6a9af2ab9567a8e4a58edaa6cadc50c62a2a96246b77dd43090` |

</details>
