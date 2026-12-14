"""Text-position based table detection for PDFs without relying on drawn lines.

The detector looks for repeated column alignment across closely spaced text
blocks. Horizontal rules and other vector drawings are deliberately ignored.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from statistics import median
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class _TextLine:
    """One text line belonging to a PyMuPDF text block."""

    block_no: int
    line_no: int
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    is_bold: bool = False
    font_size: float = 0.0

    @property
    def center_x(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def height(self) -> float:
        return max(0.1, self.y1 - self.y0)

    @property
    def key(self) -> Tuple[int, int]:
        return self.block_no, self.line_no


@dataclass
class _VisualLine:
    """Text-block lines sharing approximately the same vertical position."""

    spans: List[_TextLine]
    y0: float
    y1: float

    @property
    def center_y(self) -> float:
        return (self.y0 + self.y1) / 2.0


@dataclass
class _TextBlock:
    """A complete PyMuPDF text block, retaining its original line grouping."""

    block_no: int
    lines: List[_TextLine]

    @property
    def x0(self) -> float:
        return min(line.x0 for line in self.lines)

    @property
    def y0(self) -> float:
        return min(line.y0 for line in self.lines)

    @property
    def x1(self) -> float:
        return max(line.x1 for line in self.lines)

    @property
    def y1(self) -> float:
        return max(line.y1 for line in self.lines)

    @property
    def center_x(self) -> float:
        return (self.x0 + self.x1) / 2.0

    @property
    def text(self) -> str:
        return "\n".join(line.text for line in sorted(self.lines, key=lambda item: item.y0))


@dataclass
class _TableCandidate:
    """Internal spatial candidate before raw-table serialization."""

    raw_table: Dict[str, Any]
    bbox: Tuple[float, float, float, float]
    row_count: int
    column_count: int
    score: float


class TextPositionTableDetector:
    """Detect tables from repeated text-block positions and their relationships.

    This detector never calls ``Page.find_tables`` and never inspects vector
    drawing lines. It uses repeated left/right alignment, text-block grouping,
    and row-position patterns to infer the logical grid.
    """

    # Text blocks on the same printed row can differ slightly in their y origin.
    VISUAL_LINE_TOLERANCE = 2.8
    # A stable column may be left-aligned or right-aligned, depending on content.
    COLUMN_EDGE_TOLERANCE = 5.5
    COLUMN_OVERLAP_RATIO = 0.62
    # Tables with regular line spacing may contain wrapped labels between rows.
    MAX_ROW_GAP = 45.0
    HEADER_LOOKBACK = 120.0

    _DATE_RE = re.compile(
        r"^\d{1,2}\.\s*\d{1,2}(?:\.\d{2,4})?$|^\d{1,2}\.\d{4}$"
    )
    _NUMBER_RE = re.compile(
        r"^[+-]?(?:\d+|\d{1,3}(?:[ .]\d{3})+)(?:[,\.]\d+)?$"
    )

    def detect(self, page: Any) -> List[Dict[str, Any]]:
        """Return inferred raw tables in the same shape as ``make_raw_table``."""
        words = page.get_text("words")
        if not words:
            return []

        raw_dict = page.get_text("rawdict")
        line_styles = self._extract_line_styles(raw_dict)
        text_lines = self._build_text_lines(words, line_styles)
        if len(text_lines) < 3:
            return []

        visual_lines = self._group_visual_lines(text_lines)
        text_blocks = self._build_text_blocks(text_lines)
        if not visual_lines or not text_blocks:
            return []

        candidates: List[_TableCandidate] = []

        # A token-level pass is especially useful for dense numeric tables. PDFs
        # frequently store several visually separate cells in one text span
        # (for example "15 24 10 17" or "FG FGA 3P"). The character boxes in
        # rawdict preserve the x positions needed to split those spans safely.
        position_lines = self._build_position_tokens(page, rawdict=raw_dict)
        position_visual_lines = self._group_visual_lines(position_lines)
        structured_candidates = self._build_structured_numeric_candidates(
            page, position_visual_lines
        )
        candidates.extend(structured_candidates)

        # Preserve the existing generic detector for documents that do not
        # have a dense, repeated numeric grid. This remains a separate method
        # inside the text-position option; it does not call the line detector.
        numeric_runs = self._group_numeric_rows(visual_lines)
        for run in numeric_runs:
            candidate = self._build_numeric_candidate(
                page, run, visual_lines, text_lines, text_blocks
            )
            if candidate is not None and not any(
                self._overlap_ratio(candidate.bbox, item.bbox) >= 0.80
                for item in candidates
            ):
                candidates.append(candidate)

        # Non-numeric tables are still detectable from repeated spatial column
        # relationships. Only attempt this when an earlier text-position path
        # did not already cover the same region.
        generic_runs = self._group_multi_column_rows(visual_lines)
        for run in generic_runs:
            candidate = self._build_generic_candidate(
                page, run, visual_lines, text_lines, text_blocks
            )
            if candidate is None:
                continue
            if any(self._overlap_ratio(candidate.bbox, item.bbox) >= 0.80 for item in candidates):
                continue
            candidates.append(candidate)

        candidates.sort(key=lambda item: (item.bbox[1], item.bbox[0]))
        return [candidate.raw_table for candidate in candidates]

    def _build_position_tokens(
        self,
        page: Any,
        rawdict: Optional[Dict[str, Any]] = None,
    ) -> List[_TextLine]:
        """Split raw PDF text spans into positioned tokens.

        ``get_text("words")`` can still return a single item for several
        visually separate cells when the PDF stores spacing as positioned
        glyphs instead of ordinary whitespace. ``rawdict`` exposes each
        character box, so splitting at actual whitespace characters retains
        reliable token coordinates without OCR or image analysis.
        """
        result: List[_TextLine] = []
        raw = rawdict if rawdict is not None else page.get_text("rawdict")

        for block_no, block in enumerate(raw.get("blocks", [])):
            for line_no, line in enumerate(block.get("lines", [])):
                for span in line.get("spans", []):
                    chars = span.get("chars", [])
                    current: List[Dict[str, Any]] = []

                    def flush_token() -> None:
                        if not current:
                            return
                        text = "".join(str(char.get("c", "")) for char in current)
                        if not text.strip():
                            current.clear()
                            return
                        boxes = [char["bbox"] for char in current if char.get("bbox")]
                        if not boxes:
                            current.clear()
                            return
                        result.append(
                            _TextLine(
                                block_no=block_no,
                                line_no=line_no,
                                x0=min(float(box[0]) for box in boxes),
                                y0=min(float(box[1]) for box in boxes),
                                x1=max(float(box[2]) for box in boxes),
                                y1=max(float(box[3]) for box in boxes),
                                text=text,
                            )
                        )
                        current.clear()

                    for char in chars:
                        value = str(char.get("c", ""))
                        if not value or value.isspace() or value in {"\u200b", "\u2060", "\ufeff"}:
                            flush_token()
                        else:
                            current.append(char)
                    flush_token()

        return sorted(result, key=lambda item: (item.y0, item.x0, item.block_no, item.line_no))

    @classmethod
    def _is_time_cell(cls, value: str) -> bool:
        """Recognize common time-like table values such as 34:40."""
        return bool(re.fullmatch(r"\d{1,3}:\d{2}(?:\.\d+)?", str(value).strip()))

    @classmethod
    def _numeric_token_count(cls, line: _VisualLine) -> int:
        return sum(cls._is_numeric_cell(span.text) for span in line.spans)

    @staticmethod
    def _is_status_row(line: _VisualLine) -> bool:
        text = " ".join(span.text for span in line.spans)
        return bool(re.search(r"\bDNP\b", text, flags=re.IGNORECASE))

    @staticmethod
    def _looks_like_numeric_header(line: _VisualLine) -> bool:
        """Identify mixed text/number headers such as SCORE BY PERIOD 1 2 3 4."""
        words = [span.text.strip() for span in line.spans if span.text.strip()]
        numeric_count = sum(bool(re.fullmatch(r"\d+", word)) for word in words)
        alpha_words = [word for word in words if re.search(r"[A-Za-z]", word)]
        uppercase_count = sum(word.isupper() for word in alpha_words)
        return numeric_count >= 3 and uppercase_count >= 3

    def _group_structured_numeric_rows(
        self,
        visual_lines: Sequence[_VisualLine],
    ) -> List[List[_VisualLine]]:
        """Group dense numeric rows and aligned status rows into table regions."""
        selected = [
            line for line in visual_lines
            if (
                self._numeric_token_count(line) >= 5
                and not self._looks_like_numeric_header(line)
            ) or self._is_status_row(line)
        ]
        if not selected:
            return []

        ordered = sorted(selected, key=lambda item: item.center_y)
        groups: List[List[_VisualLine]] = [[ordered[0]]]
        # A blank lineup separator is common in sports score sheets. Keep a
        # moderate vertical allowance; larger gaps indicate a new table.
        max_gap = 35.0
        for current in ordered[1:]:
            if current.center_y - groups[-1][-1].center_y <= max_gap:
                groups[-1].append(current)
            else:
                groups.append([current])

        return [
            group for group in groups
            if sum(self._numeric_token_count(line) >= 5 for line in group) >= 2
        ]

    def _find_structured_header(
        self,
        visual_lines: Sequence[_VisualLine],
        body_top: float,
    ) -> List[_VisualLine]:
        """Find the nearest compact heading immediately above a numeric grid."""
        possible = [
            line for line in visual_lines
            if body_top - 28.0 <= line.center_y < body_top - 0.5
            and len(line.spans) >= 3
        ]
        if not possible:
            return []
        nearest = max(possible, key=lambda item: item.center_y)
        if body_top - nearest.center_y > 24.0:
            return []
        return [nearest]

    def _find_structured_footer(
        self,
        visual_lines: Sequence[_VisualLine],
        last_row: _VisualLine,
        table_rows: Sequence[_VisualLine],
    ) -> Optional[_VisualLine]:
        """Find a compact summary line immediately below a numeric table.

        The candidate must be close to the final data row and must contain
        percentage information or recognizable aggregate-stat labels. This
        prevents unrelated text farther down the page from being attached.
        """
        table_keys = {line.center_y for line in table_rows}
        possible: List[_VisualLine] = []
        for line in visual_lines:
            if line.center_y <= last_row.center_y + 1.0:
                continue
            if line.center_y - last_row.center_y > 20.0:
                continue
            if any(abs(line.center_y - value) <= 0.5 for value in table_keys):
                continue

            text = " ".join(span.text.strip() for span in line.spans).upper()
            has_percentage = "%" in text
            has_aggregate_label = bool(
                re.search(r"\b(?:TM\s+REB|TOT\s+TO|TM\s+FGA|TEAM\s+REB|TEAM\s+TO)\b", text)
            )
            if has_percentage or has_aggregate_label:
                possible.append(line)

        return min(possible, key=lambda item: item.center_y) if possible else None

    def _infer_structured_columns(
        self,
        numeric_rows: Sequence[_VisualLine],
    ) -> List[float]:
        """Infer columns from repeated row anchors, without spanning headers.

        The first item on each row anchors the row-label column. Remaining
        numeric/time values align by their right edge; short text values such
        as positions align by their left edge. Other words inside a long row
        label are deliberately ignored so player names cannot become columns.
        """
        anchors: List[Tuple[str, float, float, int]] = []
        for row_index, line in enumerate(numeric_rows):
            spans = sorted(line.spans, key=lambda item: item.x0)
            if not spans:
                continue

            first = spans[0]
            anchors.append(("left", first.x0, first.center_x, row_index))

            for span in spans[1:]:
                if self._is_numeric_cell(span.text) or self._is_time_cell(span.text):
                    # A numeric value may legitimately be the first data
                    # column of a compact table (e.g. period scores at x=117).
                    anchors.append(("right", span.x1, span.center_x, row_index))
                elif span.x0 >= 130.0:
                    anchors.append(("left", span.x0, span.center_x, row_index))
                # Other short words in the first label cell are ignored; they
                # must not become separate inferred columns.

        clusters: List[Dict[str, Any]] = []
        for mode in ("left", "right"):
            mode_anchors = sorted(
                (item for item in anchors if item[0] == mode),
                key=lambda item: item[1],
            )
            mode_clusters: List[List[Tuple[str, float, float, int]]] = []
            for anchor in mode_anchors:
                best: Optional[List[Tuple[str, float, float, int]]] = None
                for cluster in mode_clusters:
                    center = float(median(item[1] for item in cluster))
                    if abs(anchor[1] - center) <= self.COLUMN_EDGE_TOLERANCE:
                        if best is None or abs(anchor[1] - center) < abs(
                            anchor[1] - float(median(item[1] for item in best))
                        ):
                            best = cluster
                if best is None:
                    mode_clusters.append([anchor])
                else:
                    best.append(anchor)

            for cluster in mode_clusters:
                row_count = len({item[3] for item in cluster})
                if row_count < 2:
                    continue
                clusters.append({
                    "center": float(median(item[2] for item in cluster)),
                    "rows": row_count,
                    "mode": mode,
                })

        centers = sorted(item["center"] for item in clusters)
        deduplicated: List[float] = []
        for center in centers:
            if not deduplicated or center - deduplicated[-1] > 9.0:
                deduplicated.append(center)
            else:
                deduplicated[-1] = (deduplicated[-1] + center) / 2.0
        return deduplicated if len(deduplicated) <= 24 else []

    @staticmethod
    def _nearest_column_index(x: float, columns: Sequence[float]) -> int:
        return min(range(len(columns)), key=lambda index: abs(columns[index] - x))

    def _structured_cell_column(
        self,
        span: _TextLine,
        columns: Sequence[float],
        x_edges: Sequence[float],
        *,
        status_text: bool = False,
    ) -> int:
        """Map a token to a logical column using its text type and position."""
        if status_text:
            return self._nearest_column_index(span.x0, columns)

        # Words within the leftmost label cell (player/team names) may start at
        # different x positions; the first column is a broad text region.
        if span.x0 < x_edges[1]:
            return 0

        return self._nearest_column_index(span.center_x, columns)

    def _build_structured_numeric_candidate(
        self,
        page: Any,
        row_run: Sequence[_VisualLine],
        all_visual_lines: Sequence[_VisualLine],
    ) -> Optional[_TableCandidate]:
        """Build a dense numeric table from token coordinates and row patterns."""
        row_lines = sorted(row_run, key=lambda item: item.center_y)
        numeric_rows = [line for line in row_lines if self._numeric_token_count(line) >= 5]
        if len(numeric_rows) < 2:
            return None

        body_top = min(line.y0 for line in numeric_rows)
        header_lines = self._find_structured_header(all_visual_lines, body_top)
        if not header_lines:
            return None

        numeric_counts = [self._numeric_token_count(line) for line in numeric_rows]
        columns = self._infer_structured_columns(numeric_rows)
        if len(columns) < 3:
            return None

        dense_grid = (
            len(numeric_rows) >= 3
            and float(median(numeric_counts)) >= 8.0
            and len(columns) >= 12
        )
        compact_labeled_grid = (
            len(numeric_rows) >= 2
            and self._looks_like_numeric_header(header_lines[-1])
            and float(median(numeric_counts)) >= 4.0
        )
        # The tuned path is for genuinely wide numeric layouts (and compact
        # score-like grids with an explicit mixed text/number header). Smaller
        # numeric tables continue through the existing general text-position
        # logic, avoiding changes to previously working 5- or 6-column tables.
        if not (dense_grid or compact_labeled_grid):
            return None

        table_spans = [span for line in row_lines for span in line.spans]
        table_spans.extend(span for line in header_lines for span in line.spans)
        table_x0 = min(span.x0 for span in table_spans)
        table_x1 = max(span.x1 for span in table_spans)
        if table_x1 <= table_x0:
            return None

        x_edges = [table_x0]
        x_edges.extend((columns[index] + columns[index + 1]) / 2.0 for index in range(len(columns) - 1))
        x_edges.append(table_x1)
        if any(x_edges[index + 1] <= x_edges[index] + 0.5 for index in range(len(x_edges) - 1)):
            return None

        header_cells: List[List[str]] = [[] for _ in columns]
        for header_line in header_lines:
            for span in sorted(header_line.spans, key=lambda item: item.x0):
                column = self._structured_cell_column(span, columns, x_edges)
                header_cells[column].append(span.text.strip())
        header_row: List[Optional[str]] = [
            " ".join(value for value in values if value) or None
            for values in header_cells
        ]
        if header_row and header_row[0] is None:
            header_row[0] = "Player"

        # Build every row from its own visual line. This is important for PDFs
        # whose whole table is one PyMuPDF text block: repeated x alignment
        # represents columns, not vertically merged cells.
        matrix: List[List[Any]] = [header_row]
        for row in row_lines:
            cells: List[List[Tuple[float, str]]] = [[] for _ in columns]
            is_status = self._is_status_row(row)
            if is_status:
                left_tokens = [span for span in row.spans if span.x0 < x_edges[1]]
                right_tokens = [span for span in row.spans if span.x0 >= x_edges[1]]
                if left_tokens:
                    cells[0].append((min(span.x0 for span in left_tokens), " ".join(
                        span.text.strip() for span in sorted(left_tokens, key=lambda item: item.x0)
                    )))
                if right_tokens:
                    status_span = min(right_tokens, key=lambda item: item.x0)
                    status_column = self._nearest_column_index(
                        status_span.center_x, columns
                    )
                    cells[status_column].append((status_span.x0, " ".join(
                        span.text.strip() for span in sorted(right_tokens, key=lambda item: item.x0)
                    )))
            else:
                for span in sorted(row.spans, key=lambda item: item.x0):
                    column = self._structured_cell_column(span, columns, x_edges)
                    cells[column].append((span.x0, span.text.strip()))

            matrix.append([
                " ".join(value for _, value in sorted(items, key=lambda item: item[0]) if value)
                or None
                for items in cells
            ])

        # Some score sheets put team shooting percentages and team-level notes
        # immediately below the numeric totals. PyMuPDF can keep these notes in
        # the same source text block as the table rows. Preserve that line as a
        # merged description row instead of suppressing it with the table bbox
        # and silently losing it from both table JSON and normal page text.
        footer_line = self._find_structured_footer(
            all_visual_lines,
            row_lines[-1],
            row_lines,
        )
        if footer_line is not None:
            footer_text = " ".join(
                span.text.strip()
                for span in sorted(footer_line.spans, key=lambda item: item.x0)
                if span.text.strip()
            )
            if footer_text:
                matrix.append([footer_text] + [None] * (len(columns) - 1))

        row_centers = [line.center_y for line in row_lines]
        header_top = min(line.y0 for line in header_lines)
        header_bottom = max(line.y1 for line in header_lines)
        first_row_top = min(span.y0 for span in row_lines[0].spans)
        first_data_edge = (header_bottom + first_row_top) / 2.0
        y_edges = [header_top, first_data_edge]
        for first, second in zip(row_centers, row_centers[1:]):
            y_edges.append((first + second) / 2.0)

        last_data_bottom = max(span.y1 for span in row_lines[-1].spans)
        if footer_line is not None and len(matrix) > len(row_lines) + 1:
            footer_top = (row_lines[-1].center_y + footer_line.center_y) / 2.0
            footer_bottom = max(span.y1 for span in footer_line.spans)
            y_edges.extend((footer_top, footer_bottom))
        else:
            y_edges.append(last_data_bottom)

        if len(y_edges) != len(matrix) + 1 or any(
            y_edges[index + 1] <= y_edges[index] + 0.1
            for index in range(len(y_edges) - 1)
        ):
            return None

        if footer_line is not None and len(matrix) > len(row_lines) + 1:
            # Normal rectangular cells for header and data rows. The footer is
            # represented by one full-width merged cell; TableProcessor will
            # recognize it as the optional description row.
            raw_cells = [
                [x_edges[column], y_edges[row], x_edges[column + 1], y_edges[row + 1]]
                for row in range(len(matrix) - 1)
                for column in range(len(columns))
            ]
            raw_cells.append([
                x_edges[0], y_edges[-2], x_edges[-1], y_edges[-1]
            ])
        else:
            raw_cells = [
                [x_edges[column], y_edges[row], x_edges[column + 1], y_edges[row + 1]]
                for row in range(len(matrix))
                for column in range(len(columns))
            ]
        # A PDF may store the final statistics row and its percentage/summary
        # notes in one source text block. Expand only the table exclusion bbox
        # to cover complete source blocks touched by table row anchors. The
        # actual cell grid still ends at the final data row, so the notes do not
        # become table values, but they are not emitted again as plain text.
        source_blocks: List[Sequence[Any]] = []
        row_centers = [line.center_y for line in row_lines]
        for block in page.get_text("blocks"):
            if (
                len(block) < 5
                or not isinstance(block[4], str)
                or not block[4].strip()
            ):
                continue
            block_y0 = float(block[1])
            block_y1 = float(block[3])
            if any(block_y0 - 2.0 <= center <= block_y1 + 2.0 for center in row_centers):
                source_blocks.append(block)

        bbox = (
            min([x_edges[0], *[float(block[0]) for block in source_blocks]]),
            y_edges[0],
            max([x_edges[-1], *[float(block[2]) for block in source_blocks]]),
            max([y_edges[-1], *[float(block[3]) for block in source_blocks]]),
        )
        nonempty_cells = sum(
            1 for row in matrix for value in row
            if value is not None and str(value).strip()
        )
        raw_table = {
            "table_number": None,
            "page_number": None,
            "bbox": list(bbox),
            "row_count": len(matrix),
            "column_count": len(columns),
            "cells": raw_cells,
            "extracted_data": matrix,
            "detection_method": "text_position_numeric_grid",
        }
        score = float(len(row_lines) * len(columns) + nonempty_cells)
        return _TableCandidate(
            raw_table=raw_table,
            bbox=bbox,
            row_count=len(matrix),
            column_count=len(columns),
            score=score,
        )

    def _build_structured_numeric_candidates(
        self,
        page: Any,
        visual_lines: Sequence[_VisualLine],
    ) -> List[_TableCandidate]:
        candidates: List[_TableCandidate] = []
        for row_run in self._group_structured_numeric_rows(visual_lines):
            candidate = self._build_structured_numeric_candidate(
                page, row_run, visual_lines
            )
            if candidate is None:
                continue
            if any(self._overlap_ratio(candidate.bbox, item.bbox) >= 0.80 for item in candidates):
                continue
            candidates.append(candidate)
        return candidates

    @staticmethod
    def _extract_line_styles(raw_dict: Dict[str, Any]) -> Dict[Tuple[int, int], Tuple[bool, float]]:
        """Return bold/font-size metadata keyed like PyMuPDF word tuples."""
        styles: Dict[Tuple[int, int], Tuple[bool, float]] = {}
        for block_no, block in enumerate(raw_dict.get("blocks", [])):
            for line_no, line in enumerate(block.get("lines", [])):
                spans = [span for span in line.get("spans", []) if span.get("text") or span.get("chars")]
                if not spans:
                    continue
                char_total = 0
                bold_chars = 0
                sizes: List[float] = []
                for span in spans:
                    text = span.get("text") or "".join(
                        str(char.get("c", "")) for char in span.get("chars", [])
                    )
                    char_count = max(1, len(str(text).strip()))
                    char_total += char_count
                    font_name = str(span.get("font", "")).lower()
                    flags = int(span.get("flags", 0) or 0)
                    if "bold" in font_name or "semibold" in font_name or flags & 16:
                        bold_chars += char_count
                    size = float(span.get("size", 0.0) or 0.0)
                    if size > 0:
                        sizes.extend([size] * char_count)
                styles[(block_no, line_no)] = (
                    bool(char_total and bold_chars / char_total >= 0.50),
                    float(median(sizes)) if sizes else 0.0,
                )
        return styles

    def _build_text_lines(
        self,
        words: Sequence[Sequence[Any]],
        line_styles: Optional[Dict[Tuple[int, int], Tuple[bool, float]]] = None,
    ) -> List[_TextLine]:
        grouped: Dict[Tuple[int, int], List[Sequence[Any]]] = {}
        for word in words:
            if len(word) < 8:
                continue
            block_no = int(word[5])
            line_no = int(word[6])
            grouped.setdefault((block_no, line_no), []).append(word)

        result: List[_TextLine] = []
        for (block_no, line_no), items in grouped.items():
            items.sort(key=lambda item: (float(item[0]), int(item[7])))
            parts: List[str] = []
            previous = None
            for item in items:
                if previous is not None:
                    gap = float(item[0]) - float(previous[2])
                    average_height = (
                        (float(previous[3]) - float(previous[1]))
                        + (float(item[3]) - float(item[1]))
                    ) / 2.0
                    if gap > max(1.0, average_height * 0.10):
                        parts.append(" ")
                parts.append(str(item[4]))
                previous = item

            result.append(
                _TextLine(
                    block_no=block_no,
                    line_no=line_no,
                    x0=min(float(item[0]) for item in items),
                    y0=min(float(item[1]) for item in items),
                    x1=max(float(item[2]) for item in items),
                    y1=max(float(item[3]) for item in items),
                    text="".join(parts).strip(),
                    is_bold=(line_styles or {}).get((block_no, line_no), (False, 0.0))[0],
                    font_size=(line_styles or {}).get((block_no, line_no), (False, 0.0))[1],
                )
            )

        return sorted(result, key=lambda item: (item.y0, item.x0, item.block_no, item.line_no))

    def _group_visual_lines(self, lines: Sequence[_TextLine]) -> List[_VisualLine]:
        groups: List[List[_TextLine]] = []
        centers: List[float] = []

        for line in lines:
            match_index: Optional[int] = None
            # Search only recent groups because lines are already y-sorted.
            for index in range(len(groups) - 1, max(-1, len(groups) - 8), -1):
                if abs(line.center_y - centers[index]) <= self.VISUAL_LINE_TOLERANCE:
                    match_index = index
                    break
            if match_index is None:
                groups.append([line])
                centers.append(line.center_y)
            else:
                groups[match_index].append(line)
                centers[match_index] = sum(item.center_y for item in groups[match_index]) / len(groups[match_index])

        visual: List[_VisualLine] = []
        for group in groups:
            group.sort(key=lambda item: item.x0)
            visual.append(
                _VisualLine(
                    spans=group,
                    y0=min(item.y0 for item in group),
                    y1=max(item.y1 for item in group),
                )
            )
        return sorted(visual, key=lambda item: item.center_y)

    def _build_text_blocks(self, lines: Sequence[_TextLine]) -> List[_TextBlock]:
        """Split PyMuPDF text blocks into spatial cell-like groups.

        PyMuPDF may place an entire table row in one text block while storing
        every visual column as a separate line. Therefore block number alone
        is not a cell boundary. Lines are kept together only when their x
        positions repeat, which preserves wrapped / vertically merged cells
        without combining neighbouring columns.
        """
        grouped: Dict[int, List[_TextLine]] = {}
        for line in lines:
            grouped.setdefault(line.block_no, []).append(line)

        result: List[_TextBlock] = []
        for block_no, block_lines in sorted(grouped.items()):
            cell_groups: List[List[_TextLine]] = []
            for line in sorted(block_lines, key=lambda item: (item.y0, item.x0)):
                matching_group: Optional[List[_TextLine]] = None
                for cell_group in cell_groups:
                    previous = cell_group[-1]
                    if self._same_spatial_column(line, previous):
                        matching_group = cell_group
                        break
                if matching_group is None:
                    cell_groups.append([line])
                else:
                    matching_group.append(line)

            result.extend(
                _TextBlock(
                    block_no=block_no,
                    lines=sorted(cell_group, key=lambda item: (item.y0, item.x0)),
                )
                for cell_group in cell_groups
            )
        return result

    def _same_spatial_column(self, first: _TextLine, second: _TextLine) -> bool:
        if abs(first.x0 - second.x0) <= self.COLUMN_EDGE_TOLERANCE:
            return True
        if abs(first.x1 - second.x1) <= self.COLUMN_EDGE_TOLERANCE:
            return True
        overlap = max(0.0, min(first.x1, second.x1) - max(first.x0, second.x0))
        min_width = max(1.0, min(first.x1 - first.x0, second.x1 - second.x0))
        return overlap / min_width >= self.COLUMN_OVERLAP_RATIO

    def _group_numeric_rows(self, visual_lines: Sequence[_VisualLine]) -> List[List[_VisualLine]]:
        rows = [
            line
            for line in visual_lines
            if sum(self._is_numeric_cell(span.text) for span in line.spans) >= 2
        ]
        return self._group_rows(rows)

    def _group_multi_column_rows(self, visual_lines: Sequence[_VisualLine]) -> List[List[_VisualLine]]:
        # Two-column tables are valid as well; repeated alignment across at
        # least three rows distinguishes them from ordinary one-off text lines.
        rows = [line for line in visual_lines if len(line.spans) >= 2]
        return self._group_rows(rows)

    def _group_rows(self, rows: Sequence[_VisualLine]) -> List[List[_VisualLine]]:
        if not rows:
            return []
        ordered = sorted(rows, key=lambda item: item.center_y)
        groups: List[List[_VisualLine]] = [[ordered[0]]]
        for current in ordered[1:]:
            previous = groups[-1][-1]
            if current.center_y - previous.center_y <= self.MAX_ROW_GAP:
                groups[-1].append(current)
            else:
                groups.append([current])
        return [group for group in groups if len(group) >= 3]

    def _build_numeric_candidate(
        self,
        page: Any,
        body_rows: List[_VisualLine],
        all_visual_lines: Sequence[_VisualLine],
        all_text_lines: Sequence[_TextLine],
        text_blocks: Sequence[_TextBlock],
    ) -> Optional[_TableCandidate]:
        """Build a numeric table only when it has a nearby, aligned header.

        Numeric values in ordinary prose, lists, and multi-column page layouts
        are not sufficient evidence of a table. Require at least four aligned
        data rows (five for a two-column layout) and a compact header directly
        above the data region.
        """
        body_rows = sorted(body_rows, key=lambda item: item.center_y)
        body_top = min(line.y0 for line in body_rows)
        body_bottom = max(line.y1 for line in body_rows)

        possible_headers = [
            line
            for line in all_visual_lines
            if body_top - 28.0 <= line.center_y < body_top - 0.5
            and len(line.spans) >= 2
        ]
        if not possible_headers:
            return None

        nearest_header = max(possible_headers, key=lambda item: item.center_y)
        if body_top - nearest_header.center_y > 24.0:
            return None
        header_lines = [nearest_header]

        included_visual_lines = [*header_lines, *body_rows]
        columns = self._infer_columns(included_visual_lines, body_top, body_bottom)
        if len(columns) < 2:
            return None
        minimum_rows = 5 if len(columns) == 2 else 4
        if len(body_rows) < minimum_rows:
            return None

        mapped_data_rows: List[Tuple[_VisualLine, List[int]]] = []
        column_hits = [0] * len(columns)
        for line in body_rows:
            occupied = {
                self._nearest_column(span.center_x, columns)
                for span in line.spans
                if self._is_numeric_cell(span.text)
            }
            if len(occupied) >= 2:
                mapped_data_rows.append((line, sorted(occupied)))
                for column_index in occupied:
                    column_hits[column_index] += 1

        if len(mapped_data_rows) < minimum_rows:
            return None
        if any(hit / len(mapped_data_rows) < 0.50 for hit in column_hits):
            return None

        return self._assemble_candidate(
            page=page,
            row_lines=[item[0] for item in mapped_data_rows],
            columns=columns,
            header_lines=header_lines,
            body_top=body_top,
            body_bottom=body_bottom,
            all_text_lines=all_text_lines,
            text_blocks=text_blocks,
            numeric_mode=True,
        )

    @staticmethod
    def _looks_like_compact_header(line: _VisualLine) -> bool:
        """Return True for a short, label-like row spanning multiple columns."""
        values = [span.text.strip() for span in line.spans if span.text.strip()]
        if len(values) < 2:
            return False
        alpha_values = [value for value in values if re.search(r"[A-Za-zÄÖÜäöüß]", value)]
        if len(alpha_values) < 2:
            return False
        return all(
            len(value.split()) <= 4
            and len(value) <= 42
            and not re.search(r"\d", value)
            and not re.search(r"[.!?;:]\s*$", value)
            for value in alpha_values
        )

    @staticmethod
    def _has_styled_header(
        header_lines: Sequence[_VisualLine],
        body_rows: Sequence[_VisualLine],
    ) -> bool:
        """Require visual emphasis distinguishing a header from ordinary rows."""
        header_spans = [span for line in header_lines for span in line.spans]
        body_spans = [span for line in body_rows for span in line.spans]
        if not header_spans or not body_spans:
            return False

        bold_ratio = sum(span.is_bold for span in header_spans) / len(header_spans)
        header_sizes = [span.font_size for span in header_spans if span.font_size > 0]
        body_sizes = [span.font_size for span in body_spans if span.font_size > 0]
        size_emphasis = bool(
            header_sizes
            and body_sizes
            and median(header_sizes) >= median(body_sizes) * 1.08
        )
        return bold_ratio >= 0.50 or size_emphasis

    @staticmethod
    def _generic_matrix_has_table_structure(
        matrix: Sequence[Sequence[Any]],
        column_count: int,
        minimum_rows: int,
    ) -> bool:
        """Reject prose-like grids while retaining compact text tables.

        A line-free table needs evidence beyond repeated page-column alignment.
        The first row is treated as the header. At least one column must contain
        compact repeated values, and the overall body must be predominantly
        cell-like rather than sentence-like.
        """
        if len(matrix) < minimum_rows + 1 or column_count < 2:
            return False

        body_rows = matrix[1:]
        column_values: List[List[str]] = [[] for _ in range(column_count)]
        all_values: List[str] = []
        sentence_like = 0

        for row in body_rows:
            for column_index in range(min(column_count, len(row))):
                value = str(row[column_index] or "").strip()
                if not value:
                    continue
                column_values[column_index].append(value)
                all_values.append(value)
                if re.search(r"[.!?;:]\s*$", value):
                    sentence_like += 1

        if not all_values:
            return False

        compact_by_column = []
        for values in column_values:
            if len(values) < max(2, int(minimum_rows * 0.60)):
                compact_by_column.append(False)
                continue
            compact_count = sum(
                len(value.split()) <= 4 and len(value) <= 48
                for value in values
            )
            compact_by_column.append(compact_count / len(values) >= 0.75)

        compact_count = sum(
            len(value.split()) <= 4 and len(value) <= 48
            for value in all_values
        )
        compact_ratio = compact_count / len(all_values)
        sentence_ratio = sentence_like / len(all_values)

        return (
            any(compact_by_column)
            and compact_ratio >= 0.50
            and sentence_ratio <= 0.40
        )

    def _build_generic_candidate(
        self,
        page: Any,
        row_run: List[_VisualLine],
        all_visual_lines: Sequence[_VisualLine],
        all_text_lines: Sequence[_TextLine],
        text_blocks: Sequence[_TextBlock],
    ) -> Optional[_TableCandidate]:
        """Build a conservative non-numeric table candidate.

        Repeated alignment alone is common in ordinary multi-column documents.
        This path therefore requires a compact header, at least four aligned
        body rows (five for two columns), consistent column occupancy, and
        cell-like rather than paragraph-like values.
        """
        ordered = sorted(row_run, key=lambda item: item.center_y)
        if len(ordered) < 5:
            return None

        # Most tables place their header in the same visual run as the first
        # data rows. Separate that first row only when it looks like a compact
        # multi-column label row.
        header_lines: List[_VisualLine] = []
        body_rows = ordered
        if self._looks_like_compact_header(ordered[0]):
            header_lines = [ordered[0]]
            body_rows = ordered[1:]
        else:
            body_top_probe = min(line.y0 for line in ordered)
            possible_headers = [
                line
                for line in all_visual_lines
                if body_top_probe - 28.0 <= line.center_y < body_top_probe - 0.5
                and self._looks_like_compact_header(line)
            ]
            if possible_headers:
                header_lines = [max(possible_headers, key=lambda item: item.center_y)]

        if not header_lines:
            return None

        # A compact first row by itself is not enough: ordinary short labels
        # arranged in columns are common in indexes and navigation layouts.
        # Prefer bold/larger headers; allow a very broad, deep grid as a strong
        # geometric exception even when the PDF uses unstyled text.
        broad_grid_evidence = len(body_rows) >= 8 and len(ordered[0].spans) >= 4
        if not self._has_styled_header(header_lines, body_rows) and not broad_grid_evidence:
            return None

        body_top = min(line.y0 for line in body_rows)
        body_bottom = max(line.y1 for line in body_rows)
        columns = self._infer_columns(
            [*header_lines, *body_rows], body_top, body_bottom
        )
        if len(columns) < 2:
            return None

        minimum_rows = 5 if len(columns) == 2 else 4
        if len(body_rows) < minimum_rows:
            return None

        populated_rows: List[_VisualLine] = []
        column_hits = [0] * len(columns)
        for line in body_rows:
            occupied = {
                self._nearest_column(span.center_x, columns)
                for span in line.spans
            }
            if len(occupied) >= 2:
                populated_rows.append(line)
                for column_index in occupied:
                    column_hits[column_index] += 1

        if len(populated_rows) < minimum_rows:
            return None
        if any(hit / len(populated_rows) < 0.50 for hit in column_hits):
            return None

        # Unusually irregular vertical spacing is more characteristic of
        # independent text blocks than a table's repeated row structure.
        centers = [line.center_y for line in populated_rows]
        gaps = [second - first for first, second in zip(centers, centers[1:])]
        if gaps:
            typical_gap = float(median(gaps))
            if typical_gap <= 0 or max(gaps) > typical_gap * 2.25:
                return None

        candidate = self._assemble_candidate(
            page=page,
            row_lines=populated_rows,
            columns=columns,
            header_lines=header_lines,
            body_top=body_top,
            body_bottom=body_bottom,
            all_text_lines=all_text_lines,
            text_blocks=text_blocks,
            numeric_mode=False,
        )
        if candidate is None:
            return None
        if not self._generic_matrix_has_table_structure(
            candidate.raw_table.get("extracted_data", []),
            len(columns),
            minimum_rows,
        ):
            return None
        return candidate

    def _infer_columns(
        self,
        visual_lines: Sequence[_VisualLine],
        body_top: float,
        body_bottom: float,
    ) -> List[float]:
        spans = [span for line in visual_lines for span in line.spans]
        if len(spans) < 6:
            return []

        parent = list(range(len(spans)))

        def find(index: int) -> int:
            while parent[index] != index:
                parent[index] = parent[parent[index]]
                index = parent[index]
            return index

        def union(first: int, second: int) -> None:
            root_a = find(first)
            root_b = find(second)
            if root_a != root_b:
                parent[root_b] = root_a

        for first_index, first in enumerate(spans):
            for second_index in range(first_index + 1, len(spans)):
                second = spans[second_index]
                if first.key == second.key or abs(first.center_y - second.center_y) <= self.VISUAL_LINE_TOLERANCE:
                    continue

                left_aligned = abs(first.x0 - second.x0) <= self.COLUMN_EDGE_TOLERANCE
                right_aligned = abs(first.x1 - second.x1) <= self.COLUMN_EDGE_TOLERANCE
                overlap = max(0.0, min(first.x1, second.x1) - max(first.x0, second.x0))
                min_width = max(1.0, min(first.x1 - first.x0, second.x1 - second.x0))
                overlap_aligned = overlap / min_width >= self.COLUMN_OVERLAP_RATIO

                if left_aligned or right_aligned or overlap_aligned:
                    union(first_index, second_index)

        components: Dict[int, List[_TextLine]] = {}
        for index, span in enumerate(spans):
            components.setdefault(find(index), []).append(span)

        column_centers: List[float] = []
        for component in components.values():
            body_items = [
                item for item in component
                if body_top - 1.0 <= item.center_y <= body_bottom + 2.0
            ]
            unique_rows = self._unique_vertical_positions(item.center_y for item in body_items)
            if len(unique_rows) < 3:
                continue
            column_centers.append(float(median(item.center_x for item in body_items)))

        column_centers.sort()
        deduplicated: List[float] = []
        for center in column_centers:
            if not deduplicated or center - deduplicated[-1] > 15.0:
                deduplicated.append(center)
            else:
                deduplicated[-1] = (deduplicated[-1] + center) / 2.0

        # A practical upper bound prevents dense paragraph layouts from being
        # misinterpreted as extremely wide tables.
        if len(deduplicated) > 16:
            return []
        return deduplicated

    @staticmethod
    def _unique_vertical_positions(values: Iterable[float], tolerance: float = 2.8) -> List[float]:
        result: List[float] = []
        for value in sorted(values):
            if not result or abs(value - result[-1]) > tolerance:
                result.append(value)
            else:
                result[-1] = (result[-1] + value) / 2.0
        return result

    @staticmethod
    def _nearest_column(x: float, columns: Sequence[float]) -> int:
        return min(range(len(columns)), key=lambda index: abs(columns[index] - x))

    @staticmethod
    def _column_for_span(x0: float, x1: float, edges: Sequence[float]) -> int:
        """Assign a text span to the grid column it occupies most."""
        overlaps = [
            max(0.0, min(x1, edges[index + 1]) - max(x0, edges[index]))
            for index in range(len(edges) - 1)
        ]
        if not overlaps or max(overlaps) <= 0.0:
            center = (x0 + x1) / 2.0
            return min(
                range(len(edges) - 1),
                key=lambda index: abs(center - (edges[index] + edges[index + 1]) / 2.0),
            )
        best_index = max(range(len(overlaps)), key=lambda index: overlaps[index])
        # Text headings can be centered over two neighbouring columns. When
        # the overlap is almost equal, keep the heading in its leftmost cell.
        for index in range(best_index):
            if overlaps[index] >= overlaps[best_index] - 4.0:
                return index
        return best_index

    def _assemble_candidate(
        self,
        page: Any,
        row_lines: Sequence[_VisualLine],
        columns: Sequence[float],
        header_lines: Sequence[_VisualLine],
        body_top: float,
        body_bottom: float,
        all_text_lines: Sequence[_TextLine],
        text_blocks: Sequence[_TextBlock],
        numeric_mode: bool,
    ) -> Optional[_TableCandidate]:
        row_lines = sorted(row_lines, key=lambda item: item.center_y)
        row_starts = [min(span.y0 for span in line.spans if numeric_mode and self._is_numeric_cell(span.text))
                      if numeric_mode else line.y0 for line in row_lines]
        row_centers = [line.center_y for line in row_lines]
        if len(row_lines) < 3 or len(columns) < 2:
            return None

        header_keys = {
            span.key for line in header_lines for span in line.spans
        }
        header_lines = sorted(header_lines, key=lambda item: item.center_y)
        has_header = bool(header_lines)

        included_lines = [
            line for line in all_text_lines
            if body_top - self.HEADER_LOOKBACK <= line.center_y <= body_bottom + 25.0
            and (line.center_y >= body_top - 0.1 or line.key in header_keys)
        ]
        if not included_lines:
            return None

        # Expand the inferred text area to complete PyMuPDF text-block bounds.
        # A PDF may store all cells in one visual row as a single text block;
        # that block rectangle can be wider/taller than its individual word
        # spans. Include its full bounds so PageProcessor can suppress it from
        # ordinary text output after the table has been extracted.
        source_body_blocks: List[Sequence[Any]] = []
        for block in page.get_text("blocks"):
            if (
                len(block) < 5
                or not isinstance(block[4], str)
                or not block[4].strip()
            ):
                continue
            block_y0 = float(block[1])
            block_y1 = float(block[3])
            overlaps_row_anchor = any(
                block_y0 - 2.0 <= center <= block_y1 + 2.0
                for center in row_centers
            )
            is_row_group_prefix = any(
                0.0 <= row_top - block_y1 <= 12.0
                for row_top in row_starts
            )
            if overlaps_row_anchor or is_row_group_prefix:
                source_body_blocks.append(block)

        table_x0 = min(line.x0 for line in included_lines)
        table_x1 = max(line.x1 for line in included_lines)
        if source_body_blocks:
            table_x0 = min(table_x0, min(float(block[0]) for block in source_body_blocks))
            table_x1 = max(table_x1, max(float(block[2]) for block in source_body_blocks))
        if table_x1 <= table_x0:
            return None

        x_edges = [table_x0]
        x_edges.extend((columns[index] + columns[index + 1]) / 2.0 for index in range(len(columns) - 1))
        x_edges.append(table_x1)
        for index in range(1, len(x_edges)):
            if x_edges[index] <= x_edges[index - 1] + 1.0:
                return None

        header_text: List[List[str]] = [[] for _ in columns]
        for visual_line in header_lines:
            for span in visual_line.spans:
                col = self._column_for_span(span.x0, span.x1, x_edges)
                header_text[col].append(span.text.strip())

        # Keep source reading order while avoiding empty fragments.
        header_row = [" ".join(part for part in cell if part) or None for cell in header_text]
        if has_header and header_row and header_row[0] is not None:
            for col_index, header in enumerate(header_row):
                if header:
                    continue
                body_texts = [
                    line.text.strip()
                    for line in included_lines
                    if line.center_y >= body_top - 0.1
                    and self._column_for_span(line.x0, line.x1, x_edges) == col_index
                ]
                if any(self._looks_like_date_or_period(text) for text in body_texts):
                    header_row[col_index] = "Zeitraum"
                else:
                    header_row[col_index] = f"Spalte {col_index + 1}"

        data_top = min(row_starts)
        data_bottom = max(max(span.y1 for span in line.spans) for line in row_lines)
        if source_body_blocks:
            data_bottom = max(data_bottom, max(float(block[3]) for block in source_body_blocks))
        if has_header:
            table_top = min(span.y0 for line in header_lines for span in line.spans)
            y_edges = [table_top, data_top]
        else:
            table_top = data_top
            y_edges = [data_top]

        for first, second in zip(row_centers, row_centers[1:]):
            y_edges.append((first + second) / 2.0)
        y_edges.append(data_bottom)
        if len(y_edges) != len(row_lines) + (2 if has_header else 1):
            return None
        if any(y_edges[index + 1] <= y_edges[index] + 0.2 for index in range(len(y_edges) - 1)):
            return None

        header_row_count = 1 if has_header else 0
        matrix: List[List[Any]] = []
        if has_header:
            matrix.append(header_row)
        matrix.extend([[None] * len(columns) for _ in row_lines])

        merged_cells: List[Tuple[int, int, int]] = []
        prefix_cells: List[Tuple[int, str]] = []
        data_row_starts = row_starts

        # Assign whole PyMuPDF text blocks so wrapped lines remain one cell and
        # blocks spanning several data rows become vertical merged cells.
        for block in text_blocks:
            body_block_lines = [
                line for line in block.lines
                if line.center_y >= body_top - 2.0
                and line.center_y <= body_bottom + 25.0
                and line.key not in header_keys
            ]
            if not body_block_lines:
                continue

            block_top = min(line.y0 for line in body_block_lines)
            block_bottom = max(line.y1 for line in body_block_lines)
            if block_bottom < body_top - 3.0 or block_top > body_bottom + 25.0:
                continue

            col = self._column_for_span(block.x0, block.x1, x_edges)
            text_value = "\n".join(line.text.strip() for line in body_block_lines if line.text.strip())
            if not text_value:
                continue

            # A block belongs to every data row whose start lies inside its
            # vertical extent. This handles genuine vertically merged cells.
            target_rows = [
                index for index, row_top in enumerate(data_row_starts)
                if block_top - 1.0 <= row_top < block_bottom - 0.5
            ]
            if target_rows:
                first_row = target_rows[0]
                last_row = target_rows[-1]
                matrix_row = header_row_count + first_row
                existing = matrix[matrix_row][col]
                matrix[matrix_row][col] = self._combine_cell_text(existing, text_value)
                if last_row > first_row:
                    merged_cells.append((first_row, last_row, col))
                continue

            # A standalone label immediately before a data row is a row-group
            # label. Associate it with the next row rather than dropping it.
            next_rows = [index for index, row_top in enumerate(data_row_starts) if row_top >= block_bottom]
            if next_rows:
                next_row = next_rows[0]
                gap = data_row_starts[next_row] - block_bottom
                if gap <= 4.0 and col == 0:
                    prefix_cells.append((next_row, text_value))
                    continue

            # A line fragment that does not overlap a row start may still be a
            # continuation in the nearest data row. Only attach when vertically
            # close enough to avoid absorbing neighbouring paragraphs.
            nearest_row = min(
                range(len(data_row_starts)),
                key=lambda index: abs(row_centers[index] - (block_top + block_bottom) / 2.0),
            )
            if abs(row_centers[nearest_row] - (block_top + block_bottom) / 2.0) <= 7.0:
                matrix[header_row_count + nearest_row][col] = self._combine_cell_text(
                    matrix[header_row_count + nearest_row][col], text_value
                )

        # Group labels such as "die erste und zweite Halbwaise" apply to the
        # immediately following alternatives. Continue the prefix only while
        # the following rows share the same first word (e.g. "wenn ...").
        for target_row, prefix in prefix_cells:
            target_col = 0
            first_value = matrix[header_row_count + target_row][target_col]
            first_token = self._first_token(first_value)
            stop_at = target_row + 1
            while stop_at < len(row_lines):
                next_value = matrix[header_row_count + stop_at][target_col]
                if first_token and self._first_token(next_value) == first_token:
                    stop_at += 1
                else:
                    break
            for row_index in range(target_row, stop_at):
                data_index = header_row_count + row_index
                current = matrix[data_index][target_col]
                matrix[data_index][target_col] = self._combine_cell_text(prefix, current)

        # Count populated cells for candidate ranking only. Acceptance is left
        # entirely to the shared TableProcessor validation used by both methods.
        nonempty_cells = sum(
            1 for row in matrix for value in row
            if value is not None and str(value).strip()
        )

        # Build a regular logical grid. Vertically merged blocks get one bbox
        # spanning their covered rows; TableProcessor expands them in the same
        # way as merged cells detected by the line-based parser.
        merged_lookup: Dict[Tuple[int, int], int] = {}
        for first_row, last_row, col in merged_cells:
            matrix_first = header_row_count + first_row
            matrix_last = header_row_count + last_row
            merged_lookup[(matrix_first, col)] = matrix_last

        raw_cells: List[List[float]] = []
        for row_index in range(len(matrix)):
            for col_index in range(len(columns)):
                if any(
                    header_row_count + first_row <= row_index <= header_row_count + last_row
                    and merged_col == col_index
                    and row_index != header_row_count + first_row
                    for first_row, last_row, merged_col in merged_cells
                ):
                    continue

                if row_index in range(header_row_count, len(matrix)) and (row_index, col_index) in merged_lookup:
                    last_matrix_row = merged_lookup[(row_index, col_index)]
                    y0 = y_edges[row_index]
                    y1 = y_edges[last_matrix_row + 1]
                else:
                    y0 = y_edges[row_index]
                    y1 = y_edges[row_index + 1]

                raw_cells.append([x_edges[col_index], y0, x_edges[col_index + 1], y1])

        bbox = (x_edges[0], y_edges[0], x_edges[-1], y_edges[-1])
        raw_table = {
            "table_number": None,
            "page_number": None,
            "bbox": list(bbox),
            "row_count": len(matrix),
            "column_count": len(columns),
            "cells": raw_cells,
            "extracted_data": matrix,
            "detection_method": "text_position",
        }

        score = float(len(row_lines) * len(columns) + nonempty_cells)
        return _TableCandidate(
            raw_table=raw_table,
            bbox=bbox,
            row_count=len(matrix),
            column_count=len(columns),
            score=score,
        )

    @classmethod
    def _is_numeric_cell(cls, value: str) -> bool:
        cleaned = re.sub(r"\s+", " ", str(value).strip())
        if not cleaned or cls._DATE_RE.fullmatch(cleaned):
            return False
        return bool(cls._NUMBER_RE.fullmatch(cleaned))

    @classmethod
    def _looks_like_date_or_period(cls, value: str) -> bool:
        text = str(value).strip().lower()
        return bool(
            cls._DATE_RE.search(text)
            or text.startswith(("bis ", "vom ", "ab ", "from ", "until "))
        )

    @staticmethod
    def _combine_cell_text(existing: Any, value: str) -> str:
        if existing is None or not str(existing).strip():
            return value
        if value in str(existing).split("\n"):
            return str(existing)
        return f"{existing}\n{value}"

    @staticmethod
    def _first_token(value: Any) -> str:
        if value is None:
            return ""
        match = re.search(r"[\wÄÖÜäöüß]+", str(value).strip(), flags=re.UNICODE)
        return match.group(0).lower() if match else ""

    @staticmethod
    def _overlap_ratio(
        first: Tuple[float, float, float, float],
        second: Tuple[float, float, float, float],
    ) -> float:
        x0 = max(first[0], second[0])
        y0 = max(first[1], second[1])
        x1 = min(first[2], second[2])
        y1 = min(first[3], second[3])
        if x1 <= x0 or y1 <= y0:
            return 0.0
        intersection = (x1 - x0) * (y1 - y0)
        area_first = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
        area_second = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
        smaller = min(area_first, area_second)
        return intersection / smaller if smaller > 0 else 0.0
