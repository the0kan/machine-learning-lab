"""Generate the professional HearSafe final report as a DOCX document."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from docx import Document  # type: ignore[import-not-found]
from docx.enum.table import (  # type: ignore[import-not-found]
    WD_CELL_VERTICAL_ALIGNMENT,
    WD_TABLE_ALIGNMENT,
)
from docx.enum.text import WD_ALIGN_PARAGRAPH  # type: ignore[import-not-found]
from docx.oxml import OxmlElement  # type: ignore[import-not-found]
from docx.oxml.ns import qn  # type: ignore[import-not-found]
from docx.shared import Inches, Pt, RGBColor  # type: ignore[import-not-found]

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "project" / "results"
OUTPUT = ROOT / "output" / "doc"

NAVY = "0B1F33"
CYAN = "0E9FC4"
PALE = "EAF6F8"
SLATE = "4B6573"
WHITE = "FFFFFF"


def _json(name: str) -> dict[str, Any]:
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def _shade(cell: Any, color: str) -> None:
    properties = cell._tc.get_or_add_tcPr()
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), color)
    properties.append(shading)


def _set_cell_text(
    cell: Any, text: str, *, bold: bool = False, white: bool = False
) -> None:
    cell.text = ""
    paragraph = cell.paragraphs[0]
    run = paragraph.add_run(text)
    run.bold = bold
    run.font.size = Pt(9)
    run.font.color.rgb = RGBColor.from_string(WHITE if white else NAVY)
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER


def _table(document: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = document.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.style = "Table Grid"
    for cell, header in zip(table.rows[0].cells, headers, strict=True):
        _shade(cell, NAVY)
        _set_cell_text(cell, header, bold=True, white=True)
    for index, row in enumerate(rows):
        cells = table.add_row().cells
        for cell, value in zip(cells, row, strict=True):
            if index % 2 == 0:
                _shade(cell, PALE)
            _set_cell_text(cell, value)
    document.add_paragraph()


def _page_number(paragraph: Any) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    run = paragraph.add_run("PAGE ")
    run.font.name = "Aptos"
    run.font.size = Pt(8)
    field = OxmlElement("w:fldSimple")
    field.set(qn("w:instr"), "PAGE")
    run._r.addnext(field)


def _heading(document: Document, text: str, level: int = 1) -> None:
    document.add_heading(text, level=level)


def _body(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(text)
    paragraph.paragraph_format.space_after = Pt(7)
    paragraph.paragraph_format.line_spacing = 1.12


def _bullet(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(style="List Bullet")
    paragraph.add_run(text)


def _caption(document: Document, text: str) -> None:
    paragraph = document.add_paragraph(text)
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.style = document.styles["Caption"]


def _configure(document: Document) -> None:
    section = document.sections[0]
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.65)
    section.left_margin = Inches(0.78)
    section.right_margin = Inches(0.78)
    section.different_first_page_header_footer = True

    normal = document.styles["Normal"]
    normal.font.name = "Aptos"
    normal.font.size = Pt(10.2)
    normal.font.color.rgb = RGBColor.from_string(NAVY)
    for style_name, size, color in (
        ("Title", 35, NAVY),
        ("Subtitle", 15, SLATE),
        ("Heading 1", 22, NAVY),
        ("Heading 2", 14, CYAN),
    ):
        style = document.styles[style_name]
        style.font.name = "Aptos Display"
        style.font.size = Pt(size)
        style.font.color.rgb = RGBColor.from_string(color)
        style.font.bold = style_name != "Subtitle"

    header = section.header.paragraphs[0]
    header.text = "HEARSAFE  /  FINAL PROJECT REPORT"
    header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    header.runs[0].font.name = "Aptos"
    header.runs[0].font.size = Pt(8)
    header.runs[0].font.color.rgb = RGBColor.from_string(SLATE)
    _page_number(section.footer.paragraphs[0])


def _title_page(document: Document) -> None:
    document.add_paragraph("MACHINE LEARNING  /  CYI5SE039CY", style="Subtitle")
    document.add_paragraph()
    title = document.add_paragraph(style="Title")
    title.add_run("HearSafe\n").font.color.rgb = RGBColor.from_string(CYAN)
    title.add_run("Compact 50-Class\nSound Classification")
    subtitle = document.add_paragraph(
        "Individual project report - reproducible evaluation, deployment optimization, and robustness analysis",
        style="Subtitle",
    )
    subtitle.paragraph_format.space_before = Pt(12)
    subtitle.paragraph_format.space_after = Pt(34)

    table = document.add_table(rows=4, cols=2)
    table.alignment = WD_TABLE_ALIGNMENT.LEFT
    details = [
        ("Student", "Okan Ozkan"),
        ("Student ID", "79841"),
        ("Course", "Machine Learning [CYI5SE039CY]"),
        ("Project", "50-class everyday sound classifier"),
    ]
    for row, (label, value) in zip(table.rows, details, strict=True):
        _shade(row.cells[0], NAVY)
        _set_cell_text(row.cells[0], label.upper(), bold=True, white=True)
        _shade(row.cells[1], PALE)
        _set_cell_text(row.cells[1], value, bold=True)

    document.add_paragraph()
    callout = document.add_table(rows=1, cols=3)
    callout.alignment = WD_TABLE_ALIGNMENT.CENTER
    for cell, value, label in zip(
        callout.rows[0].cells,
        ("0.6149", "397 KiB", "1.99 ms"),
        ("Five-fold macro-F1", "Final FP32 artifact", "CPU pipeline median"),
        strict=True,
    ):
        _shade(cell, CYAN)
        cell.text = ""
        paragraph = cell.paragraphs[0]
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        value_run = paragraph.add_run(value + "\n")
        value_run.bold = True
        value_run.font.size = Pt(20)
        value_run.font.color.rgb = RGBColor.from_string(WHITE)
        label_run = paragraph.add_run(label)
        label_run.font.size = Pt(8)
        label_run.font.color.rgb = RGBColor.from_string(WHITE)

    document.add_paragraph()
    note = document.add_paragraph(
        "Educational prototype. Not a certified alarm, emergency, medical, or safety system."
    )
    note.paragraph_format.space_before = Pt(28)
    note.runs[0].italic = True
    note.runs[0].font.color.rgb = RGBColor.from_string(SLATE)
    document.add_page_break()


def generate() -> Path:
    cnn = _json("cnn_summary.json")
    deployment = _json("deployment_summary.json")
    final = _json("final_model_summary.json")
    robustness = _json("robustness_summary.json")
    ood = _json("ood_summary.json")
    distillation = _json("distillation_summary.json")
    transfer = _json("transfer_learning_summary.json")
    hybrid = _json("hybrid_summary.json")

    document = Document()
    _configure(document)
    _title_page(document)

    _heading(document, "Executive summary")
    _body(
        document,
        "HearSafe classifies 50 everyday sounds from five-second recordings. The 2,360-clip task combines 49 ESC-50 categories with a broader, 400-recording speech class constructed from Mini Speech Commands. A most-frequent classifier and balanced log-Mel logistic regression are measured before a compact 2D CNN is accepted. Evaluation uses five held-out folds with speaker-separated speech data.",
    )
    _body(
        document,
        "The compact CNN reaches 0.6149 mean macro-F1 and 0.6826 accuracy, 25.02 macro-F1 percentage points above logistic regression. Speech recall is 0.9775. FP32 is recommended because INT8 is slightly slower and both variants miss the original 0.75 quality target; both remain far below the fixed size and CPU latency limits.",
    )
    _heading(document, "Project objective", 2)
    _bullet(
        document,
        "Recognize 50 human, animal, domestic, natural, and mechanical sound categories, including general human speech.",
    )
    _bullet(
        document,
        "Return label, confidence, confidence-rejection decision, and processing time for a WAV clip.",
    )
    _bullet(
        document,
        "Remain compact enough for CPU-oriented local demonstration while reporting limitations honestly.",
    )
    _heading(document, "Fixed acceptance gates", 2)
    _table(
        document,
        ["Gate", "Target", "Measured result", "Status"],
        [
            [
                "Primary quality",
                "Macro-F1 >= 0.75",
                "0.6149 FP32 / 0.6058 INT8",
                "Not met",
            ],
            ["Optimization loss", "Drop <= 0.03", "0.0092", "Pass"],
            ["Artifact size", "<= 5 MiB", "406,308 bytes FP32", "Pass"],
            ["CPU pipeline", "Median <= 50 ms", "1.99 ms FP32", "Pass"],
        ],
    )

    _heading(document, "1. Data and experimental protocol")
    _body(
        document,
        "HearSafe uses 1,960 recordings from 49 ESC-50 categories and 400 speech recordings sampled evenly from eight Mini Speech Commands groups. The combined task contains 2,360 records: 40 per environmental class and 400 speech recordings. Each fold holds eight examples per environmental class and 80 speech examples. Raw audio remains outside version control under the original datasets' license and attribution records.",
    )
    _heading(document, "Leakage controls", 2)
    _bullet(
        document,
        "Each cross-validation run trains on four official folds and validates on the fifth.",
    )
    _bullet(
        document,
        "Filename overlap between training and validation is explicitly rejected.",
    )
    _bullet(document, "Augmentation is applied only to training data.")
    _bullet(
        document,
        "A stable speaker hash keeps every parsed Mini Speech Commands speaker in one fold, and inverse-frequency sampling prevents the larger speech class from dominating optimization.",
    )
    _bullet(
        document,
        "The confidence setting comes from out-of-fold development predictions, never from a final test result.",
    )
    _heading(document, "Signal representation", 2)
    _body(
        document,
        "Audio is converted to mono float32, resampled to 22,050 Hz, and padded or cropped to five seconds. A 1,024-point STFT with 512-sample hop produces power spectra, followed by a 64-bin Mel filter bank and logarithmic compression. Each spectrogram is standardized using its own mean and standard deviation.",
    )
    _heading(document, "Dataset limitations", 2)
    _body(
        document,
        "The data is small and curated. It does not represent every microphone, language, speaker, room, distance, reverberation pattern, overlapping event, or background environment. The speech class contains short English commands and is not transcription. Its larger sample count also makes raw accuracy less informative than macro-F1. Confidence rejection does not create a learned unknown-sound class.",
    )

    _heading(document, "2. Baselines and model selection")
    _body(
        document,
        "Three levels of complexity were evaluated. The dummy model exposes the floor of the imbalanced 50-class task; its high raw accuracy comes entirely from always choosing speech, while its macro-F1 remains near zero. Balanced logistic regression uses summary statistics of log-Mel features. The compact CNN consumes the complete time-frequency representation and is retained because the measured lift justifies the added complexity.",
    )
    _table(
        document,
        ["Model", "Mean accuracy", "Mean macro-F1", "Macro-F1 SD"],
        [
            ["Most frequent", "0.1695", "0.0058", "0.0000"],
            ["Balanced log-Mel logistic", "0.4780", "0.3647", "0.0311"],
            ["Compact CNN", "0.6826", "0.6149", "0.0435"],
        ],
    )
    document.add_picture(str(RESULTS / "model_comparison.png"), width=Inches(6.6))
    _caption(document, "Figure 1. Official five-fold macro-F1 comparison.")
    _heading(document, "Compact CNN architecture", 2)
    _body(
        document,
        f"The CNN uses three convolution, batch-normalization, ReLU, and pooling stages, followed by adaptive pooling and a two-layer classifier. It contains {cnn['parameter_count']:,} trainable parameters. SpecAugment-style time and frequency masks plus small feature noise are used during training. AdamW optimization uses cosine learning-rate decay and validation macro-F1 checkpointing.",
    )

    _heading(document, "3. Error analysis")
    _body(
        document,
        "Speech is one of the strongest categories at 0.9775 recall. Coughing reaches 0.500, sneezing 0.800, and laughing 0.250. Helicopter (0.100) and door creaks (0.225) are among the weakest categories, reflecting severe acoustic overlap in the expanded 50-class task.",
    )
    document.add_picture(str(RESULTS / "cnn_confusion_matrix.png"), width=Inches(5.85))
    _caption(document, "Figure 2. Aggregated out-of-fold CNN confusion matrix.")
    _body(
        document,
        "The aggregate confusion matrix combines only held-out predictions from the five folds. It is not a training-set confusion matrix. Fold macro-F1 ranges from 0.5622 to 0.6758, with population standard deviation 0.0435.",
    )

    _heading(document, "4. Deployment optimization")
    _body(
        document,
        "Post-training static INT8 quantization uses QNNPACK calibration on training-fold spectrograms. Quality is re-evaluated on every held-out fold. The quantized variant changes mean macro-F1 from 0.6149 to 0.6058.",
    )
    _table(
        document,
        ["Variant", "Macro-F1", "TorchScript size", "Model median", "Pipeline median"],
        [
            ["FP32", "0.6149", "406,308 B", "1.30 ms", "1.99 ms"],
            ["Static INT8", "0.6058", "134,368 B", "1.40 ms", "2.28 ms"],
        ],
    )
    document.add_picture(str(RESULTS / "deployment_tradeoffs.png"), width=Inches(6.65))
    _caption(document, "Figure 3. Quality, size, and CPU latency trade-offs.")
    _body(
        document,
        "FP32 is recommended. INT8 is smaller but slightly slower on the measured Apple CPU and misses the original optimized-quality gate. Both remain well below the 50 ms and 5 MiB deployment limits.",
    )

    _heading(document, "5. Confidence rejection and robustness")
    recommended = deployment["recommended_model"]
    threshold = deployment["confidence_thresholds"][recommended]
    _body(
        document,
        f"The {recommended.upper()} threshold is {threshold['threshold']:.4f}. On the same aggregated out-of-fold predictions used to select it, coverage is {threshold['coverage'] * 100:.1f}% and selective accuracy is {threshold['selective_accuracy'] * 100:.1f}%. The requested 90% selective-accuracy target was not reached. Low confidence produces unknown_sound, but the model has not learned an unknown class.",
    )
    _body(
        document,
        f"A separate open-set evaluation uses {ood['unknown_examples']} clips from the excluded ESC-50 insects category. It achieves {ood['auroc']:.3f} AUROC. The interactive demo uses its balanced {ood['threshold']:.4f} threshold, retaining {ood['known_coverage'] * 100:.1f}% of known examples and rejecting {ood['unknown_rejection_rate'] * 100:.1f}% of held-out unknowns. Below threshold the interface still shows the raw best guess with a low-confidence warning. One held-out category cannot guarantee rejection of every unseen sound.",
    )
    conditions = robustness["conditions"]
    _table(
        document,
        ["Condition", "Accuracy", "Macro-F1", "Coverage", "Selective accuracy"],
        [
            [
                label,
                f"{conditions[key]['accuracy']:.3f}",
                f"{conditions[key]['macro_f1']:.3f}",
                f"{conditions[key]['coverage']:.3f}",
                f"{conditions[key]['selective_accuracy']:.3f}",
            ]
            for key, label in (
                ("clean", "Clean"),
                ("quiet_25_percent", "25% amplitude"),
                ("time_shift_500ms", "500 ms shift"),
                ("noise_20db", "White noise, 20 dB"),
                ("noise_10db", "White noise, 10 dB"),
            )
        ],
    )
    document.add_picture(
        str(RESULTS / "robustness_stress_test.png"), width=Inches(6.65)
    )
    _caption(document, "Figure 4. Deterministic perturbation stress test.")
    _body(
        document,
        "Amplitude scaling has negligible effect because per-spectrogram standardization removes much of the level change. A 500 ms shift and white noise cause substantial degradation, and confidence rejection does not fully remove noisy mistakes. Synthetic perturbations expose sensitivity but do not replace real deployment recordings.",
    )

    _heading(document, "6. Final artifact and demonstration")
    _body(
        document,
        f"The final deployment model is trained on all 2,360 selected clips for {final['selected_epochs']} epochs. The budget is the median of cross-validation best epochs {final['fold_best_epochs']}; it is not chosen from final-training accuracy. The recommended FP32 TorchScript artifact is {final['fp32_torchscript_size_bytes']:,} bytes. Because all clips participate in final training, the artifact has no independent score and must be described using the five-fold evidence.",
    )
    _body(
        document,
        "A local FastAPI demonstration accepts a WAV upload or browser microphone recording, draws a live waveform and level meter, and presents the top three matches, unknown score, confidence threshold, model variant, and processing time. A log-Mel spectrogram exposes the model input and recordings up to 60 seconds receive a windowed sound timeline. The interface and model run locally; recordings are not transmitted to an external service.",
    )
    _heading(document, "Knowledge-distillation ablation", 2)
    _body(
        document,
        f"On fold {distillation['validation_fold']}, a {distillation['teacher_parameters']:,}-parameter teacher reaches {distillation['teacher_macro_f1']:.4f} macro-F1. The {distillation['student_parameters']:,}-parameter distilled student reaches {distillation['distilled_student_macro_f1']:.4f}, compared with {distillation['standard_student_macro_f1']:.4f} for the standard compact model. This positive one-fold ablation is not substituted for the five-fold deployment evidence.",
    )
    _heading(document, "Transfer-learning ablation", 2)
    _body(
        document,
        f"A frozen {transfer['backbone']} backbone converts log-Mel spectrograms into {transfer['embedding_dimension']}-dimensional embeddings. A balanced linear classifier reaches {transfer['macro_f1']:.4f} macro-F1 and {transfer['accuracy']:.4f} accuracy on fold {transfer['validation_fold']}. This promising one-fold feasibility result must be repeated on all five folds before it can replace the compact deployment model.",
    )
    _heading(document, "Optional AudioSet microphone hybrid", 2)
    _body(
        document,
        f"The interactive demo can add frozen YAMNet AudioSet evidence to the compact decision. Across all {hybrid['examples']:,} held-out records, the hybrid reaches {hybrid['macro_f1']:.4f} macro-F1 and {hybrid['accuracy']:.4f} accuracy; coughing recall improves from 0.500 to {hybrid['per_class_recall']['coughing']:.3f}. YAMNet adds {hybrid['yamnet_median_ms']:.1f} ms median inference. Its 16.1 MB file exceeds the official 5 MiB artifact gate, so this is a microphone-demo enhancement rather than a replacement for the 406 KB compact deliverable.",
    )
    _heading(document, "Reproducibility", 2)
    _bullet(
        document,
        "One YAML file fixes classes, audio features, model widths, training settings, paths, and seed.",
    )
    _bullet(
        document,
        "Generated CSV, JSON, and PNG evidence records every major experiment.",
    )
    _bullet(
        document,
        "Automated tests cover data integrity, features, training, quantization, robustness perturbations, and demo endpoints.",
    )
    _bullet(
        document,
        "Raw audio, caches, and model artifacts remain ignored by Git; reproducible scripts regenerate them.",
    )
    _heading(document, "Ethical and operational limits", 2)
    _bullet(
        document, "Not a certified accessibility, emergency, medical, or safety system."
    )
    _bullet(
        document,
        "May fail under noise, overlapping events, microphone shift, or unrepresented categories.",
    )
    _bullet(
        document,
        "ESC-50's non-commercial license and source attribution must be respected.",
    )
    _bullet(
        document,
        "A prediction must not replace a smoke alarm, emergency notification, or human judgement.",
    )

    _heading(document, "Conclusion")
    _body(
        document,
        "HearSafe's expanded 50-class CNN substantially exceeds both baselines and strongly recognizes the broader speech class. It meets model-size and CPU-latency targets but not the original 0.75 macro-F1 goal, which is reported rather than hidden. Real open-set evidence plus positive transfer-learning and distillation ablations strengthen the study without overstating deployment readiness. Noise, weak fine-grained classes, and unknown sounds remain the main unresolved risks.",
    )
    _heading(document, "Recommended next work", 2)
    _bullet(
        document,
        "Collect independently recorded, device-diverse audio for a true external test set.",
    )
    _bullet(
        document,
        "Evaluate noise-aware waveform augmentation in a pre-registered five-fold ablation.",
    )
    _bullet(
        document,
        "Train with explicit background and unknown examples, then calibrate confidence on a dedicated partition.",
    )
    _heading(document, "References", 2)
    _body(
        document,
        '1. K. J. Piczak, "ESC: Dataset for Environmental Sound Classification," ACM Multimedia, 2015.',
    )
    _body(
        document, "2. ESC-50 dataset repository: https://github.com/karolpiczak/ESC-50"
    )
    _body(
        document,
        '3. P. Warden, "Speech Commands: A Dataset for Limited-Vocabulary Speech Recognition," 2018.',
    )
    _body(
        document, "4. PyTorch documentation: https://pytorch.org/docs/stable/index.html"
    )
    _body(document, "5. Project evidence: project/results/ and project/model_card.md")

    OUTPUT.mkdir(parents=True, exist_ok=True)
    output = OUTPUT / "OkanOzkan_79841_HearSafe_FinalReport.docx"
    document.save(output)
    return output


if __name__ == "__main__":
    print(generate())
