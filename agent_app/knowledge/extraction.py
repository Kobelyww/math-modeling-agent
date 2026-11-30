from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Protocol, TextIO
from uuid import uuid4

import fitz

from agent_app.domain.serialization import to_json_dict
from agent_app.infra.paths import ensure_within
from agent_app.knowledge.contracts import (
    SCHEMA_VERSION,
    ExtractedSegment,
    ExtractionReport,
    ExtractionStatus,
    ExtractionWarning,
    SourceMetadata,
    VisionReconstruction,
    content_sha256,
)
from agent_app.knowledge.pilot_contracts import PageExtractionAudit
from agent_app.knowledge.vision import (
    VisionReconstructionError,
    VisionTransientError,
    parse_figure_evidence,
    validate_markdown_table,
)

try:
    import fcntl
except ImportError:  # pragma: no cover - unavailable on some POSIX variants
    fcntl = None


_FORMULA_OPERATOR_RE = re.compile(r"[=+*/^<>]|[−×÷∑∫√≤≥≠≈±]")
_SCRIPT_CHARACTER_RE = re.compile(r"[⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎]")
_MATH_FONT_MARKERS = (
    "math",
    "symbol",
    "cambria",
    "stix",
    "cmmi",
    "cmsy",
    "latinmodernmath",
)
_TABLE_REASONS = frozenset({"empty_table_cells", "inconsistent_table_columns"})
_WARNING_MESSAGES = {
    "native_extraction_failed": "native PDF text extraction failed",
    "native_table_detection_failed": "native PDF table detection failed",
}
_MAX_REPORT_WARNINGS = 255
_MAX_CLEANUP_ENTRIES = 128
_SOURCE_LOCKS: dict[Path, threading.RLock] = {}
_SOURCE_LOCKS_GUARD = threading.Lock()


class KnowledgeExtractionError(RuntimeError):
    pass


class _BoundedWarningCollector:
    def __init__(self, limit: int = _MAX_REPORT_WARNINGS) -> None:
        self._limit = limit
        self._warnings: list[ExtractionWarning] = []
        self._seen: set[tuple[str, int | None]] = set()
        self._omitted = 0

    def append(self, warning: ExtractionWarning) -> None:
        key = (warning.code, warning.page)
        if key in self._seen:
            return
        if len(self._warnings) >= self._limit:
            self._omitted += 1
            return
        self._seen.add(key)
        self._warnings.append(warning)

    def report_warnings(self) -> list[ExtractionWarning]:
        result = list(self._warnings)
        if self._omitted:
            result.append(
                ExtractionWarning(
                    code="warnings_truncated",
                    message=f"{self._omitted} additional extraction warnings omitted",
                    page=None,
                )
            )
        return result


class PageVisionClient(Protocol):
    def reconstruct(
        self,
        image_png: bytes,
        *,
        page_number: int,
        source_id: str,
    ) -> VisionReconstruction:
        raise NotImplementedError


@dataclass(frozen=True)
class _PageAnalysis:
    text: str
    image_png: bytes
    page_image_sha256: str
    native_text_chars: int
    image_count: int
    image_area_ratio: float
    vector_drawing_count: int
    table_count: int
    empty_table_cell_ratio: float
    table_columns_consistent: bool
    formula_signal_count: int
    structural_fallback_required: bool
    warnings: list[str]


class PaperExtractionService:
    EXTRACTOR_VERSION = "pymupdf-page-quality-v2"

    def __init__(
        self,
        knowledge_root: Path | str,
        *,
        min_text_chars_per_page: int = 20,
        chunk_size: int = 1600,
        chunk_overlap: int = 120,
        vision_client: PageVisionClient | None = None,
        empty_table_cell_ratio_threshold: float = 0.15,
        image_area_ratio_threshold: float = 0.35,
        formula_signal_threshold: int = 8,
        vector_drawing_threshold: int = 40,
        visual_confidence_threshold: float = 0.8,
        render_scale: float = 2.0,
    ) -> None:
        self._require_integer_config(
            min_text_chars_per_page,
            "min_text_chars_per_page",
            minimum=1,
        )
        self._require_integer_config(chunk_size, "chunk_size", minimum=100)
        self._require_integer_config(chunk_overlap, "chunk_overlap", minimum=0)
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        self._require_ratio_config(
            empty_table_cell_ratio_threshold,
            "empty_table_cell_ratio_threshold",
        )
        self._require_ratio_config(
            image_area_ratio_threshold,
            "image_area_ratio_threshold",
        )
        self._require_integer_config(
            formula_signal_threshold,
            "formula_signal_threshold",
            minimum=1,
        )
        self._require_integer_config(
            vector_drawing_threshold,
            "vector_drawing_threshold",
            minimum=1,
        )
        self._require_ratio_config(
            visual_confidence_threshold,
            "visual_confidence_threshold",
        )
        self._require_positive_number_config(render_scale, "render_scale")

        self.knowledge_root = Path(knowledge_root).resolve()
        self.extracted_root = self.knowledge_root / "extracted"
        self.min_text_chars_per_page = min_text_chars_per_page
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.vision_client = vision_client
        self.empty_table_cell_ratio_threshold = float(
            empty_table_cell_ratio_threshold
        )
        self.image_area_ratio_threshold = float(image_area_ratio_threshold)
        self.formula_signal_threshold = formula_signal_threshold
        self.vector_drawing_threshold = vector_drawing_threshold
        self.visual_confidence_threshold = float(visual_confidence_threshold)
        self.render_scale = float(render_scale)

    def extract_pdf(self, source: SourceMetadata, pdf_path: Path | str) -> ExtractionReport:
        input_path = Path(pdf_path)
        if not input_path.is_file():
            raise KnowledgeExtractionError(f"PDF does not exist: {input_path}")
        if source.mime_type != "application/pdf":
            raise KnowledgeExtractionError(
                f"source {source.source_id} is not registered as application/pdf"
            )
        self.output_dir(source.source_id)
        self._require_atomic_publication_support()
        actual_digest = self._file_sha256(input_path)
        if actual_digest != source.sha256:
            raise KnowledgeExtractionError(
                f"PDF SHA-256 does not match registered source {source.source_id}"
            )

        canonical = self.extracted_root / source.source_id
        with self._source_publication_lock(source.source_id):
            generation_root = self._prepare_source_storage(canonical, source.source_id)
            self._recover_interrupted_legacy_migration(canonical, generation_root)
            self._cleanup_retry_artifacts(canonical, generation_root, source.source_id)
            staging_dir = generation_root / f".staging-{uuid4().hex}"
            generation_dir: Path | None = None
            published = False
            try:
                staging_dir.mkdir()
                self._fsync_directory(generation_root)
                try:
                    document = fitz.open(str(input_path))
                except Exception as exc:
                    raise KnowledgeExtractionError(
                        f"unable to read PDF: {type(exc).__name__}"
                    ) from exc

                try:
                    page_count = document.page_count
                    if page_count < 1:
                        raise KnowledgeExtractionError("PDF contains no pages")
                    warnings, resolved_pages, segment_count = self._extract_pages(
                        document,
                        source,
                        staging_dir,
                    )
                finally:
                    document.close()

                status = (
                    ExtractionStatus.VERIFIED
                    if resolved_pages == page_count
                    else ExtractionStatus.VISUAL_REVIEW_REQUIRED
                )
                report = ExtractionReport(
                    source_id=source.source_id,
                    extractor_version=self.EXTRACTOR_VERSION,
                    page_count=page_count,
                    segment_count=segment_count,
                    text_coverage=resolved_pages / page_count,
                    status=status,
                    warnings=warnings.report_warnings(),
                )
                self._write_fsynced_text(
                    staging_dir / "extraction_report.json",
                    json.dumps(
                        to_json_dict(report),
                        ensure_ascii=False,
                        indent=2,
                        sort_keys=True,
                    )
                    + "\n",
                )
                self._fsync_directory(staging_dir)

                generation_dir = generation_root / (
                    f"gen-{time.time_ns()}-{uuid4().hex}"
                )
                os.replace(staging_dir, generation_dir)
                self._fsync_directory(generation_root)
                previous_generation = self._publish_generation(
                    canonical,
                    generation_dir,
                )
                published = True
                self._prune_generations(
                    generation_root,
                    current=generation_dir,
                    previous=previous_generation,
                )
                return report
            finally:
                if not published:
                    self._remove_source_directory(staging_dir, generation_root)
                    if generation_dir is not None:
                        self._remove_source_directory(generation_dir, generation_root)

    def _extract_pages(
        self,
        document: fitz.Document,
        source: SourceMetadata,
        staging_dir: Path,
    ) -> tuple[_BoundedWarningCollector, int, int]:
        warnings = _BoundedWarningCollector()
        resolved_pages = 0
        segment_count = 0
        document_path = staging_dir / "document.md"
        segments_path = staging_dir / "segments.jsonl"
        audits_path = staging_dir / "page_quality.jsonl"

        with (
            document_path.open("w", encoding="utf-8", newline="\n") as document_file,
            segments_path.open("w", encoding="utf-8", newline="\n") as segments_file,
            audits_path.open("w", encoding="utf-8", newline="\n") as audits_file,
        ):
            for page_number in range(1, document.page_count + 1):
                page = document.load_page(page_number - 1)
                try:
                    analysis = self._analyze_page(page)
                except Exception as exc:
                    raise KnowledgeExtractionError(
                        f"unable to analyze PDF page {page_number}: {type(exc).__name__}"
                    ) from exc

                audit_warning_codes = list(analysis.warnings)
                for warning_code in analysis.warnings:
                    warnings.append(
                        ExtractionWarning(
                            code=warning_code,
                            message=_WARNING_MESSAGES.get(
                                warning_code,
                                "native PDF page analysis warning",
                            ),
                            page=page_number,
                        )
                    )

                fallback_reasons = self._visual_fallback_reasons(analysis)
                requires_visual = bool(fallback_reasons) or bool(
                    analysis.structural_fallback_required
                )
                reconstruction: VisionReconstruction | None = None
                visual_candidate: VisionReconstruction | None = None
                reconstruction_applied = False
                confidence = 1.0 if not requires_visual else 0.0

                if requires_visual:
                    reconstruction, visual_candidate, confidence = (
                        self._request_visual_reconstruction(
                            source=source,
                            page_number=page_number,
                            analysis=analysis,
                            fallback_reasons=fallback_reasons,
                            warnings=warnings,
                            audit_warning_codes=audit_warning_codes,
                        )
                    )
                if visual_candidate is not None:
                    self._write_visual_artifact(
                        staging_dir,
                        page_number,
                        analysis.image_png,
                        visual_candidate,
                    )

                if reconstruction is not None:
                    reconstruction_applied = True
                    resolved_pages += 1
                    page_markdown = (
                        f"## Page {page_number}\n\n{reconstruction.markdown}"
                    )
                    segment = ExtractedSegment(
                        source_id=source.source_id,
                        segment_id=f"seg_p{page_number:04d}_visual_001",
                        page=page_number,
                        section="visual_reconstruction",
                        region="full_page",
                        content=reconstruction.markdown,
                        content_sha256=content_sha256(reconstruction.markdown),
                    )
                    self._append_segment(segments_file, segment)
                    segment_count += 1
                    warnings.append(
                        ExtractionWarning(
                            code="visual_reconstruction_applied",
                            message=(
                                "a validated visual reconstruction was used for a risky page"
                            ),
                            page=page_number,
                        )
                    )
                elif requires_visual:
                    page_markdown = (
                        f"## Page {page_number}\n\n"
                        "[visual reconstruction pending review]"
                    )
                else:
                    resolved_pages += 1
                    page_markdown = f"## Page {page_number}\n\n{analysis.text}"
                    section = self._section_hint(analysis.text)
                    for chunk_number, chunk in enumerate(
                        self._chunk_text(analysis.text),
                        start=1,
                    ):
                        segment = ExtractedSegment(
                            source_id=source.source_id,
                            segment_id=f"seg_p{page_number:04d}_{chunk_number:03d}",
                            page=page_number,
                            section=section,
                            content=chunk,
                            content_sha256=content_sha256(chunk),
                        )
                        self._append_segment(segments_file, segment)
                        segment_count += 1

                if page_number > 1:
                    document_file.write("\n\n")
                document_file.write(page_markdown.rstrip())
                document_file.write("\n")
                audit = PageExtractionAudit(
                    source_id=source.source_id,
                    page=page_number,
                    page_image_sha256=analysis.page_image_sha256,
                    native_text_chars=analysis.native_text_chars,
                    image_count=analysis.image_count,
                    image_area_ratio=analysis.image_area_ratio,
                    table_count=analysis.table_count,
                    empty_table_cell_ratio=analysis.empty_table_cell_ratio,
                    table_columns_consistent=analysis.table_columns_consistent,
                    formula_signal_count=analysis.formula_signal_count,
                    visual_fallback_reasons=fallback_reasons,
                    visual_reconstruction_applied=reconstruction_applied,
                    confidence=confidence,
                    warnings=audit_warning_codes,
                )
                audits_file.write(
                    json.dumps(
                        to_json_dict(audit),
                        ensure_ascii=False,
                        separators=(",", ":"),
                        sort_keys=True,
                    )
                    + "\n"
                )

            for stream in (document_file, segments_file, audits_file):
                self._fsync_stream(stream)

        return warnings, resolved_pages, segment_count

    def _request_visual_reconstruction(
        self,
        *,
        source: SourceMetadata,
        page_number: int,
        analysis: _PageAnalysis,
        fallback_reasons: list[str],
        warnings: _BoundedWarningCollector,
        audit_warning_codes: list[str],
    ) -> tuple[
        VisionReconstruction | None,
        VisionReconstruction | None,
        float,
    ]:
        if self.vision_client is None:
            self._record_visual_warning(
                warnings,
                audit_warning_codes,
                code="visual_fallback_required",
                message="page quality risks require visual reconstruction",
                page_number=page_number,
            )
            return None, None, 0.0

        confidence = 0.0
        try:
            candidate = self.vision_client.reconstruct(
                analysis.image_png,
                page_number=page_number,
                source_id=source.source_id,
            )
            self._validate_reconstruction(
                candidate,
                source_id=source.source_id,
                page_number=page_number,
                image_sha256=analysis.page_image_sha256,
                require_table=(
                    bool(_TABLE_REASONS.intersection(fallback_reasons))
                    or analysis.structural_fallback_required
                ),
                require_formula="formula_dense" in fallback_reasons,
                require_figure="vector_structure" in fallback_reasons,
            )
            confidence = float(candidate.confidence)
        except Exception as exc:
            if isinstance(exc, VisionTransientError):
                raise
            self._record_visual_warning(
                warnings,
                audit_warning_codes,
                code="visual_reconstruction_failed",
                message=f"visual reconstruction failed: {type(exc).__name__}",
                page_number=page_number,
            )
            return None, None, confidence

        if candidate.confidence < self.visual_confidence_threshold:
            self._record_visual_warning(
                warnings,
                audit_warning_codes,
                code="visual_reconstruction_low_confidence",
                message="visual reconstruction confidence is below the acceptance threshold",
                page_number=page_number,
            )
            return None, candidate, candidate.confidence
        return candidate, candidate, candidate.confidence

    @staticmethod
    def _validate_reconstruction(
        reconstruction: object,
        *,
        source_id: str,
        page_number: int,
        image_sha256: str,
        require_table: bool,
        require_formula: bool,
        require_figure: bool,
    ) -> None:
        if not isinstance(reconstruction, VisionReconstruction):
            raise VisionReconstructionError(
                "visual reconstruction does not match the required schema"
            )
        confidence = reconstruction.confidence
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence)
            or not 0.0 <= confidence <= 1.0
        ):
            raise VisionReconstructionError(
                "visual reconstruction confidence is invalid"
            )
        if type(reconstruction.schema_version) is not int or reconstruction.schema_version != SCHEMA_VERSION:
            raise VisionReconstructionError("visual reconstruction schema version is invalid")
        if reconstruction.source_id != source_id or reconstruction.page != page_number:
            raise VisionReconstructionError(
                "visual reconstruction source or page does not match request"
            )
        if reconstruction.image_sha256 != image_sha256:
            raise VisionReconstructionError(
                "visual reconstruction image hash does not match rendered page"
            )
        if not isinstance(reconstruction.model, str) or not reconstruction.model.strip():
            raise VisionReconstructionError("visual reconstruction model is invalid")
        if not isinstance(reconstruction.markdown, str) or not reconstruction.markdown.strip():
            raise VisionReconstructionError("visual reconstruction Markdown is empty")
        for field_name in ("tables", "formulas", "figures", "warnings"):
            value = getattr(reconstruction, field_name)
            if not isinstance(value, list) or any(
                not isinstance(item, str) or not item.strip() for item in value
            ):
                raise VisionReconstructionError(
                    f"visual reconstruction {field_name} is invalid"
                )
        if any(not validate_markdown_table(table) for table in reconstruction.tables):
            raise VisionReconstructionError(
                "visual reconstruction contains an invalid Markdown table"
            )
        if require_table and not reconstruction.tables:
            raise VisionReconstructionError(
                "visual reconstruction omitted the requested table output"
            )
        if require_formula and not reconstruction.formulas:
            raise VisionReconstructionError(
                "visual reconstruction omitted the requested formula output"
            )
        if require_figure and not reconstruction.figures:
            raise VisionReconstructionError(
                "visual reconstruction omitted the requested figure output"
            )
        if require_figure:
            for raw_figure in reconstruction.figures:
                parse_figure_evidence(raw_figure, source_page=page_number)

    @staticmethod
    def _record_visual_warning(
        warnings: _BoundedWarningCollector,
        audit_warning_codes: list[str],
        *,
        code: str,
        message: str,
        page_number: int,
    ) -> None:
        warnings.append(
            ExtractionWarning(
                code=code,
                message=message,
                page=page_number,
            )
        )
        if code not in audit_warning_codes:
            audit_warning_codes.append(code)

    def _analyze_page(self, page: fitz.Page) -> _PageAnalysis:
        warnings: list[str] = []
        try:
            raw_text = page.get_text("text") or ""
        except Exception:
            raw_text = ""
            warnings.append("native_extraction_failed")
        text = self._normalize_page_text(raw_text)

        pixmap = page.get_pixmap(
            matrix=fitz.Matrix(self.render_scale, self.render_scale),
            alpha=False,
        )
        image_png = pixmap.tobytes("png")
        image_count, image_area_ratio = self._image_metrics(page)
        try:
            vector_drawing_count = len(page.get_drawings())
        except Exception:
            vector_drawing_count = 0

        table_matrices: list[list[list[str]]] = []
        table_detection_failed = False
        finder = getattr(page, "find_tables", None)
        if callable(finder):
            try:
                table_matrices = self._extract_native_tables(finder())
            except Exception:
                table_detection_failed = True
                warnings.append("native_table_detection_failed")
        table_count, empty_cell_ratio, columns_consistent = self._table_metrics(
            table_matrices
        )
        aligned_text_blocks = (
            self._has_aligned_text_blocks(page) if table_detection_failed else False
        )
        structural_fallback_required = table_detection_failed and (
            aligned_text_blocks
            or image_area_ratio >= self.image_area_ratio_threshold
        )

        return _PageAnalysis(
            text=text,
            image_png=image_png,
            page_image_sha256=hashlib.sha256(image_png).hexdigest(),
            native_text_chars=len("".join(text.split())),
            image_count=image_count,
            image_area_ratio=image_area_ratio,
            vector_drawing_count=vector_drawing_count,
            table_count=table_count,
            empty_table_cell_ratio=empty_cell_ratio,
            table_columns_consistent=columns_consistent,
            formula_signal_count=self._formula_signal_count(page, text),
            structural_fallback_required=structural_fallback_required,
            warnings=warnings,
        )

    def _visual_fallback_reasons(self, analysis: _PageAnalysis) -> list[str]:
        reasons: list[str] = []
        if analysis.native_text_chars < self.min_text_chars_per_page:
            reasons.append("native_text_low")
        if (
            analysis.table_count
            and analysis.empty_table_cell_ratio
            > self.empty_table_cell_ratio_threshold
        ):
            reasons.append("empty_table_cells")
        if analysis.table_count and not analysis.table_columns_consistent:
            reasons.append("inconsistent_table_columns")
        if analysis.image_area_ratio >= self.image_area_ratio_threshold:
            reasons.append("image_heavy")
        if analysis.formula_signal_count >= self.formula_signal_threshold:
            reasons.append("formula_dense")
        if analysis.vector_drawing_count >= self.vector_drawing_threshold:
            reasons.append("vector_structure")
        return reasons

    @staticmethod
    def _extract_native_tables(found_tables: object) -> list[list[list[str]]]:
        result: list[list[list[str]]] = []
        for table in getattr(found_tables, "tables", []):
            matrix = table.extract()
            normalized_rows: list[list[str]] = []
            for row in matrix or []:
                normalized_rows.append(
                    ["" if cell is None else str(cell).strip() for cell in (row or [])]
                )
            result.append(normalized_rows)
        return result

    @staticmethod
    def _table_metrics(
        tables: list[list[list[str]]],
    ) -> tuple[int, float, bool]:
        if not tables:
            return 0, 0.0, True
        empty_cells = 0
        total_cells = 0
        columns_consistent = True
        for table in tables:
            widths = [len(row) for row in table]
            if not widths or min(widths) < 1 or len(set(widths)) != 1:
                columns_consistent = False
            width = max(widths, default=0)
            for row in table:
                total_cells += width
                empty_cells += sum(not cell.strip() for cell in row)
                empty_cells += width - len(row)
        ratio = empty_cells / total_cells if total_cells else 0.0
        return len(tables), min(max(ratio, 0.0), 1.0), columns_consistent

    @classmethod
    def _image_metrics(cls, page: fitz.Page) -> tuple[int, float]:
        rectangles: list[fitz.Rect] = []
        seen: set[tuple[float, float, float, float]] = set()
        for image in page.get_images(full=True):
            xref = image[0]
            for raw_rect in page.get_image_rects(xref):
                rect = fitz.Rect(raw_rect)
                key = (rect.x0, rect.y0, rect.x1, rect.y1)
                if key not in seen:
                    seen.add(key)
                    rectangles.append(rect)
        if not rectangles:
            for image_info in page.get_image_info(xrefs=True):
                raw_rect = image_info.get("bbox")
                if raw_rect is None:
                    continue
                rect = fitz.Rect(raw_rect)
                key = (rect.x0, rect.y0, rect.x1, rect.y1)
                if key not in seen:
                    seen.add(key)
                    rectangles.append(rect)

        page_rect = fitz.Rect(page.rect)
        clipped: list[fitz.Rect] = []
        for rect in rectangles:
            intersection = rect & page_rect
            if not intersection.is_empty and not intersection.is_infinite:
                clipped.append(intersection)
        page_area = max(page_rect.width * page_rect.height, 0.0)
        covered_area = cls._rectangle_union_area(clipped)
        ratio = covered_area / page_area if page_area else 0.0
        return len(rectangles), min(max(ratio, 0.0), 1.0)

    @staticmethod
    def _rectangle_union_area(rectangles: list[fitz.Rect]) -> float:
        if not rectangles:
            return 0.0
        x_coordinates = sorted({value for rect in rectangles for value in (rect.x0, rect.x1)})
        area = 0.0
        for left, right in zip(x_coordinates, x_coordinates[1:]):
            if right <= left:
                continue
            y_intervals = sorted(
                (rect.y0, rect.y1)
                for rect in rectangles
                if rect.x0 < right and rect.x1 > left
            )
            if not y_intervals:
                continue
            covered_y = 0.0
            current_start, current_end = y_intervals[0]
            for start, end in y_intervals[1:]:
                if start > current_end:
                    covered_y += current_end - current_start
                    current_start, current_end = start, end
                else:
                    current_end = max(current_end, end)
            covered_y += current_end - current_start
            area += (right - left) * covered_y
        return max(area, 0.0)

    @staticmethod
    def _has_aligned_text_blocks(page: fitz.Page) -> bool:
        try:
            blocks = [
                block
                for block in page.get_text("blocks")
                if len(block) >= 7
                and block[6] == 0
                and isinstance(block[4], str)
                and block[4].strip()
            ]
        except Exception:
            return False
        if len(blocks) < 4:
            return False
        x_groups: list[list[float]] = []
        for x0 in sorted(float(block[0]) for block in blocks):
            if not x_groups or abs(x0 - x_groups[-1][-1]) > 3.0:
                x_groups.append([x0])
            else:
                x_groups[-1].append(x0)
        return sum(len(group) >= 2 for group in x_groups) >= 2

    @staticmethod
    def _formula_signal_count(page: fitz.Page, text: str) -> int:
        signals = len(_FORMULA_OPERATOR_RE.findall(text))
        signals += len(_SCRIPT_CHARACTER_RE.findall(text))
        try:
            text_dict = page.get_text("dict")
        except Exception:
            return signals
        if not isinstance(text_dict, dict):
            return signals
        superscript_flag = getattr(fitz, "TEXT_FONT_SUPERSCRIPT", 1)
        blocks = text_dict.get("blocks", [])
        if not isinstance(blocks, (list, tuple)):
            return signals
        for block in blocks:
            if not isinstance(block, dict):
                continue
            lines = block.get("lines", [])
            if not isinstance(lines, (list, tuple)):
                continue
            for line in lines:
                if not isinstance(line, dict):
                    continue
                spans = line.get("spans", [])
                if not isinstance(spans, (list, tuple)):
                    continue
                positioned_spans: list[tuple[str, float, float, bool]] = []
                for span in spans:
                    if not isinstance(span, dict):
                        continue
                    try:
                        span_text = span.get("text", "")
                        if not isinstance(span_text, str) or not span_text.strip():
                            continue
                        flags = span.get("flags", 0)
                        explicit_script = (
                            type(flags) is int and flags & superscript_flag
                        )
                        if explicit_script:
                            signals += 1
                        font = span.get("font", "")
                        if isinstance(font, str) and any(
                            marker in font.lower() for marker in _MATH_FONT_MARKERS
                        ):
                            signals += 1
                        size = PaperExtractionService._finite_span_number(
                            span.get("size")
                        )
                        baseline = PaperExtractionService._span_baseline(span)
                        if size is not None and size > 0 and baseline is not None:
                            positioned_spans.append(
                                (span_text, size, baseline, explicit_script)
                            )
                    except Exception:
                        continue
                signals += PaperExtractionService._positioned_script_signals(
                    positioned_spans
                )
        return signals

    @staticmethod
    def _finite_span_number(value: object) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        value = float(value)
        return value if math.isfinite(value) else None

    @classmethod
    def _span_baseline(cls, span: dict[object, object]) -> float | None:
        try:
            origin = span.get("origin")
            if isinstance(origin, (list, tuple)) and len(origin) >= 2:
                baseline = cls._finite_span_number(origin[1])
                if baseline is not None:
                    return baseline
            bbox = span.get("bbox")
            if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
                return cls._finite_span_number(bbox[3])
        except Exception:
            return None
        return None

    @classmethod
    def _positioned_script_signals(
        cls,
        spans: list[tuple[str, float, float, bool]],
    ) -> int:
        normal_spans = [span for span in spans if not span[3]]
        if not normal_spans:
            return 0

        reference_size = max(span[1] for span in normal_spans)
        reference_spans = [
            span
            for span in normal_spans
            if math.isclose(span[1], reference_size, rel_tol=0.05, abs_tol=0.5)
        ]
        if not reference_spans:
            reference_spans = normal_spans
        reference_baseline = cls._weighted_median(
            [(span[2], len(span[0].strip())) for span in reference_spans]
        )
        displacement = max(1.0, reference_size * 0.18)
        smaller_size = reference_size * 0.85
        return sum(
            1
            for _span_text, size, baseline, explicit_script in spans
            if not explicit_script
            and size < smaller_size
            and abs(baseline - reference_baseline) > displacement
        )

    @staticmethod
    def _weighted_median(values: list[tuple[float, int]]) -> float:
        ordered = sorted(values, key=lambda item: item[0])
        total_weight = sum(weight for _value, weight in ordered)
        midpoint = total_weight / 2
        accumulated = 0
        for value, weight in ordered:
            accumulated += weight
            if accumulated >= midpoint:
                return value
        return ordered[-1][0]

    def output_dir(self, source_id: str) -> Path:
        return ensure_within(self.extracted_root / source_id, self.knowledge_root)

    def segments_path(self, source_id: str) -> Path:
        return self.output_dir(source_id) / "segments.jsonl"

    def report_path(self, source_id: str) -> Path:
        return self.output_dir(source_id) / "extraction_report.json"

    def page_audits_path(self, source_id: str) -> Path:
        return self.output_dir(source_id) / "page_quality.jsonl"

    @staticmethod
    def _require_atomic_publication_support() -> None:
        if os.name != "posix" or not hasattr(os, "symlink"):
            raise KnowledgeExtractionError(
                "atomic extraction publication requires POSIX symlink support"
            )

    @staticmethod
    def _file_sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @contextmanager
    def _source_publication_lock(self, source_id: str) -> Iterator[None]:
        lock_key = self.extracted_root / source_id
        with _SOURCE_LOCKS_GUARD:
            thread_lock = _SOURCE_LOCKS.setdefault(lock_key, threading.RLock())

        with thread_lock:
            ensure_within(self.extracted_root, self.knowledge_root)
            self.knowledge_root.mkdir(parents=True, exist_ok=True)
            self.extracted_root.mkdir(parents=True, exist_ok=True)
            lock_root = self.extracted_root / ".locks"
            lock_root.mkdir(exist_ok=True)
            lock_name = hashlib.sha256(source_id.encode("utf-8")).hexdigest()
            lock_path = lock_root / f"{lock_name}.lock"
            with lock_path.open("a+b") as lock_file:
                if fcntl is not None:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    if fcntl is not None:
                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _prepare_source_storage(self, canonical: Path, source_id: str) -> Path:
        ensure_within(canonical, self.knowledge_root)
        generation_root = self.extracted_root / ".generations" / source_id
        ensure_within(generation_root, self.knowledge_root)
        canonical.parent.mkdir(parents=True, exist_ok=True)
        generation_root.mkdir(parents=True, exist_ok=True)
        self._fsync_directory(generation_root.parent)
        self._fsync_directory(generation_root)
        return generation_root

    def _recover_interrupted_legacy_migration(
        self,
        canonical: Path,
        generation_root: Path,
    ) -> None:
        if os.path.lexists(canonical):
            return
        candidates: list[Path] = []
        for index, path in enumerate(generation_root.iterdir()):
            if index >= _MAX_CLEANUP_ENTRIES:
                break
            if path.name.startswith("legacy-") and path.is_dir():
                candidates.append(path)
        if not candidates:
            return
        backup = max(candidates, key=lambda path: path.stat().st_mtime_ns)
        os.replace(backup, canonical)
        self._fsync_directory(generation_root)
        self._fsync_directory(canonical.parent)

    def _cleanup_retry_artifacts(
        self,
        canonical: Path,
        generation_root: Path,
        source_id: str,
    ) -> None:
        for index, path in enumerate(generation_root.iterdir()):
            if index >= _MAX_CLEANUP_ENTRIES:
                break
            if path.name.startswith(".staging-"):
                self._remove_source_directory(path, generation_root)

        link_prefix = self._temporary_link_prefix(source_id)
        for index, path in enumerate(self.extracted_root.iterdir()):
            if index >= _MAX_CLEANUP_ENTRIES:
                break
            if path.name.startswith(link_prefix) and path.is_symlink():
                path.unlink()

        current = self._generation_target(canonical, generation_root)
        if current is not None:
            self._prune_generations(
                generation_root,
                current=current,
                previous=None,
            )

    def _publish_generation(
        self,
        canonical: Path,
        generation: Path,
    ) -> Path | None:
        generation_root = generation.parent
        ensure_within(generation, generation_root)
        previous = self._generation_target(canonical, generation_root)
        prior_link_target: str | None = None
        legacy_backup: Path | None = None
        temp_link: Path | None = None
        pointer_swapped = False
        try:
            if canonical.is_symlink():
                ensure_within(canonical, self.knowledge_root)
                prior_link_target = os.readlink(canonical)
            elif canonical.exists():
                if not canonical.is_dir():
                    raise KnowledgeExtractionError(
                        f"legacy extraction output is not a directory: {canonical}"
                    )
                legacy_backup = generation_root / (
                    f"legacy-{time.time_ns()}-{uuid4().hex}"
                )
                os.replace(canonical, legacy_backup)
                self._fsync_directory(canonical.parent)
                self._fsync_directory(generation_root)
                previous = legacy_backup

            relative_target = os.path.relpath(generation, start=canonical.parent)
            temp_link = self.extracted_root / (
                f"{self._temporary_link_prefix(canonical.name)}{uuid4().hex}.tmp"
            )
            os.symlink(relative_target, temp_link, target_is_directory=True)
            self._fsync_directory(temp_link.parent)
            os.replace(temp_link, canonical)
            temp_link = None
            pointer_swapped = True
            self._fsync_directory(canonical.parent)
        except Exception as publish_error:
            try:
                if pointer_swapped:
                    self._rollback_pointer_swap(
                        canonical,
                        prior_link_target=prior_link_target,
                        legacy_backup=legacy_backup,
                    )
                else:
                    temp_link_removed = False
                    if temp_link is not None and os.path.lexists(temp_link):
                        temp_link.unlink()
                        temp_link_removed = True
                    if legacy_backup is not None and os.path.lexists(legacy_backup):
                        os.replace(legacy_backup, canonical)
                        self._fsync_directory(generation_root)
                        self._fsync_directory(canonical.parent)
                    elif temp_link_removed:
                        self._fsync_directory(temp_link.parent)
            except Exception as rollback_error:
                publish_error.add_note(
                    f"publication rollback failed: {rollback_error!r}"
                )
            raise
        return previous

    def _rollback_pointer_swap(
        self,
        canonical: Path,
        *,
        prior_link_target: str | None,
        legacy_backup: Path | None,
    ) -> None:
        if prior_link_target is not None:
            rollback_link = self.extracted_root / (
                f"{self._temporary_link_prefix(canonical.name)}rollback-{uuid4().hex}.tmp"
            )
            os.symlink(prior_link_target, rollback_link, target_is_directory=True)
            os.replace(rollback_link, canonical)
        elif legacy_backup is not None:
            canonical.unlink()
            os.replace(legacy_backup, canonical)
            self._fsync_directory(legacy_backup.parent)
        else:
            canonical.unlink()
        self._fsync_directory(canonical.parent)

    @staticmethod
    def _temporary_link_prefix(source_id: str) -> str:
        source_hash = hashlib.sha256(source_id.encode("utf-8")).hexdigest()[:20]
        return f".publish-{source_hash}-"

    @staticmethod
    def _generation_target(
        canonical: Path,
        generation_root: Path,
    ) -> Path | None:
        if not canonical.is_symlink():
            return None
        try:
            target = canonical.resolve(strict=True)
            target.relative_to(generation_root.resolve(strict=True))
        except (OSError, ValueError):
            return None
        return target if target.parent == generation_root.resolve(strict=True) else None

    def _prune_generations(
        self,
        generation_root: Path,
        *,
        current: Path,
        previous: Path | None,
    ) -> None:
        candidates: list[Path] = []
        for index, path in enumerate(generation_root.iterdir()):
            if index >= _MAX_CLEANUP_ENTRIES:
                break
            if (
                not path.name.startswith(".")
                and not path.is_symlink()
                and path.is_dir()
            ):
                candidates.append(path)

        retained = {current}
        if previous is not None and previous.parent == generation_root:
            retained.add(previous)
        elif len(candidates) > 1:
            older = [path for path in candidates if path != current]
            if older:
                retained.add(max(older, key=lambda path: path.stat().st_mtime_ns))

        removed = False
        for path in candidates:
            if path not in retained:
                self._remove_source_directory(path, generation_root)
                removed = True
        if removed:
            self._fsync_directory(generation_root)

    @staticmethod
    def _remove_source_directory(path: Path, generation_root: Path) -> None:
        if path.parent != generation_root:
            raise KnowledgeExtractionError(
                f"refusing to clean extraction artifact outside source: {path}"
            )
        if path.is_symlink():
            path.unlink()
        elif path.is_dir():
            shutil.rmtree(path)

    @staticmethod
    def _append_segment(stream: TextIO, segment: ExtractedSegment) -> None:
        stream.write(
            json.dumps(to_json_dict(segment), ensure_ascii=False, sort_keys=True)
            + "\n"
        )

    @staticmethod
    def _fsync_stream(stream: TextIO) -> None:
        stream.flush()
        os.fsync(stream.fileno())

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
        descriptor = os.open(path, flags)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    @classmethod
    def _write_fsynced_text(cls, path: Path, content: str) -> None:
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
            cls._fsync_stream(stream)

    @classmethod
    def _write_fsynced_bytes(cls, path: Path, content: bytes) -> None:
        with path.open("wb") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())

    @classmethod
    def _write_visual_artifact(
        cls,
        staging_dir: Path,
        page_number: int,
        image_png: bytes,
        reconstruction: VisionReconstruction,
    ) -> None:
        visual_dir = staging_dir / "visual"
        visual_dir.mkdir(exist_ok=True)
        stem = f"page_{page_number:04d}"
        cls._write_fsynced_bytes(visual_dir / f"{stem}.png", image_png)
        cls._write_fsynced_text(
            visual_dir / f"{stem}.json",
            json.dumps(
                to_json_dict(reconstruction),
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
            + "\n",
        )
        cls._write_fsynced_text(
            visual_dir / f"{stem}.md",
            reconstruction.markdown.rstrip() + "\n",
        )
        cls._fsync_directory(visual_dir)

    @staticmethod
    def _normalize_page_text(text: str) -> str:
        lines = [line.strip() for line in text.replace("\r\n", "\n").split("\n")]
        return "\n".join(line for line in lines if line).strip()

    @staticmethod
    def _section_hint(text: str) -> str:
        first_line = text.splitlines()[0].strip() if text else ""
        return first_line[:120]

    def _chunk_text(self, text: str) -> list[str]:
        if len(text) <= self.chunk_size:
            return [text]
        chunks: list[str] = []
        start = 0
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            chunks.append(text[start:end].strip())
            if end >= len(text):
                break
            start = end - self.chunk_overlap
        return [chunk for chunk in chunks if chunk]

    @staticmethod
    def _require_integer_config(value: object, field_name: str, *, minimum: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{field_name} must be an integer at least {minimum}")

    @staticmethod
    def _require_ratio_config(value: object, field_name: str) -> None:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or not 0.0 <= value <= 1.0
        ):
            raise ValueError(f"{field_name} must be finite and between 0 and 1")

    @staticmethod
    def _require_positive_number_config(value: object, field_name: str) -> None:
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{field_name} must be a finite positive number")
