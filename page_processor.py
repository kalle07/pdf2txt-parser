"""Per-page PDF content extraction and layout assembly."""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

import pymupdf

from converter import ConversionConfig, ConversionStats
from drawings import DrawingExtractor, DrawingInfo
from formula import FormulaExtractor, FormulaInfo
from images import ImageExtractor, ImageInfo
from layout import BoundingBox, passes_size_filter
from overlap import calculate_bbox_overlap, check_margin_violation
from post_process import count_characters, count_words, fix_hyphenated_lines, remove_nonprintable_chars
from tables import TableData, TableProcessor
from table_layout import TextPositionTableDetector

class PageProcessor:
    """Process a single PDF page and extract text, tables, images, and drawings."""

    def __init__(
        self,
        config: ConversionConfig,
        pdf_filename: str,
        media_dir: str,
        stats: ConversionStats,
        doc: Optional[pymupdf.Document] = None,
    ):
        self.config = config
        self.pdf_filename = pdf_filename
        self.media_dir = media_dir
        self.stats = stats
        self.doc = doc

    def process(
        self,
        page: pymupdf.Page,
        page_num: int,
        total_pages: int,
        formula_start_num: int = 1,
    ) -> str:
        """Extract and format all content from a single page.

        The method orchestrates extraction of tables, text blocks, images,
        and drawings, then assembles them into a single string that is written
        to the final ``.txt`` output.
        """
        page_content: List[str] = []
        page_content.append(f"\n\nPage Number: {page_num} of {total_pages}\n\n\n")

        # Containers for bounding boxes that help avoid duplicate extractions
        reference_bboxes: Dict[str, List[Tuple[float, float, float, float]]] = {
            "tables": [],  # Line-based table bboxes; these retain existing text exclusion.
            "accepted_tables": [],  # All accepted tables, including inferred text-position tables.
            "text_blocks": [],
            "formula_blocks": [],
            "images": [],
            "attached_text_blocks": [],
            "drawing_blocks": [],
        }

        # Reconstruct the original text blocks from PyMuPDF's word geometry.
        # The original block bboxes and block grouping remain unchanged.
        page_text_blocks = self._get_text_blocks_with_word_spacing(page)

        # ------------------------------------------------------------------
        # 1️⃣ Extract tables
        # ------------------------------------------------------------------
        page_content.extend(
            self._process_tables(
                page, page_num, reference_bboxes, page_text_blocks
            )
        )

        # ------------------------------------------------------------------
        # 2️⃣ Extract Cambria Math-heavy formula blocks before normal text
        #    Formula blocks are treated as visual media and are therefore
        #    excluded from normal text extraction.
        # ------------------------------------------------------------------
        formula_extractor = None
        formula_list: List[FormulaInfo] = []
        if self.config.save_formulas:
            formula_extractor = FormulaExtractor(
                self.config,
                self.pdf_filename,
                self.media_dir,
            )
            formula_list = formula_extractor.extract_formulas(page, page_num)
            
            reference_bboxes["formula_blocks"] = [
                formula.bbox for formula in formula_list
                if formula.bbox is not None and isinstance(formula.bbox, (list, tuple)) and len(formula.bbox) == 4
            ]

        # ------------------------------------------------------------------
        # 3️⃣ Collect plain text blocks (excluding tables and formula blocks).
        #    Output is deliberately deferred until drawings are known, so any
        #    plain block covered by a drawing can be removed before emission.
        # ------------------------------------------------------------------
        plain_text_blocks = self._process_text_blocks(
            page, page_num, reference_bboxes, page_text_blocks
        )

        # ------------------------------------------------------------------
        # 4️⃣ Extract images (if enabled)
        # ------------------------------------------------------------------
        image_extractor = None
        images_on_page: List[ImageInfo] = []
        if self.config.save_images:
            image_extractor = ImageExtractor(
                self.config, self.pdf_filename, self.media_dir
            )
            images_on_page, image_bboxes = image_extractor.extract_images(
                page,
                page_num,
                reference_bboxes.get("text_blocks"),
            )
            reference_bboxes["images"] = image_bboxes

        # ------------------------------------------------------------------
        # 5️⃣ Extract drawings
        # ------------------------------------------------------------------
        drawing_extractor = DrawingExtractor(
            self.config, self.pdf_filename, self.media_dir
        )
        drawing_list, _, _ = drawing_extractor.extract_drawings(
            page,
            page_num,
            reference_bboxes,
            0,
            self.stats,
        )

        # ------------------------------------------------------------------
        # 6️⃣ Resolve conflicts between images and drawings that heavily overlap
        # ------------------------------------------------------------------
        self._resolve_image_drawing_conflicts(images_on_page, drawing_list)

        # ------------------------------------------------------------------
        # 6b️⃣ When drawings are not saved, treat each saved drawing as ONE
        #     independent text block.  Reserve its full drawing area first,
        #     remove overlapping plain-text blocks, then emit drawing text
        #     after all remaining plain text.
        # ------------------------------------------------------------------
        drawing_text_blocks: List[Tuple[Tuple[float, float, float, float], str, int]] = []
        
        # Only process drawings that are marked as saved (valid)
        valid_drawing_bboxes = [
            drawing_info.bbox.to_tuple()
            for drawing_info in drawing_list
            if drawing_info.saved and drawing_info.bbox is not None
        ]

        if valid_drawing_bboxes:
            reference_bboxes["drawing_blocks"] = valid_drawing_bboxes

            # Extract text from each valid drawing area
            drawing_text_blocks = self._extract_drawing_text_blocks(
                page, drawing_list
            )

            # Remove any plain text block that overlaps with a drawing area
            plain_text_blocks = [
                block
                for block in plain_text_blocks
                if not self._text_block_overlaps_drawing(
                    block[0], valid_drawing_bboxes
                )
            ]

        # ------------------------------------------------------------------
        # 7️⃣ Emit text in the required order:
        #     1) remaining plain text blocks
        #     2) drawing-contained text blocks
        # ------------------------------------------------------------------
        for _, fixed_text, fix_count in plain_text_blocks:
            self.stats.hyphens_fixed += fix_count
            self._record_text_counts(fixed_text)
            page_content.append(fixed_text + "\n\n")

        for _, fixed_text, fix_count in drawing_text_blocks:
            self.stats.hyphens_fixed += fix_count
            self._record_text_counts(fixed_text)
            # Optionally add a marker to indicate this text came from a drawing
            page_content.append("\n\n[Text from Drawing]\n")
            page_content.append(fixed_text + "\n\n")

        # ------------------------------------------------------------------
        # 8️⃣ Save extracted media to disk (only when enabled)
        # ------------------------------------------------------------------
        if image_extractor:
            image_extractor.save_all(images_on_page, self.doc)
        if drawing_extractor and self.config.save_drawings:
            drawing_extractor.save_all(drawing_list, page)

        # ------------------------------------------------------------------
        # 8️⃣ Append JSON metadata for formulas, images and drawings
        # ------------------------------------------------------------------
        page_content.extend(self._write_formula_info(formula_list, page_num))
        page_content.extend(self._write_image_info(images_on_page, page_num))
        page_content.extend(self._write_drawing_info(drawing_list, page_num))

        # Update global counter of processed pages
        self.stats.pages_processed += 1
        return "".join(page_content)

    # ----------------------------------------------------------------------
    # Helper methods used by ``process`` – each is documented inline
    # ----------------------------------------------------------------------


    @property
    def _effective_hyphen_fix_enabled(self) -> bool:
        """Return whether hyphen fixing should actually run.

        ``preserve_layout`` takes priority over ``hyphen_fix_enabled`` because
        preserving line breaks means we must not join hyphenated lines.
        """
        return self.config.hyphen_fix_enabled and not self.config.preserve_layout


    def _resolve_image_drawing_conflicts(
        self,
        images_on_page: List[ImageInfo],
        drawing_list: List[DrawingInfo],
    ) -> None:
        """When an image and a drawing overlap heavily, keep only the larger one.

        Overlap ratio is computed as ``intersection_area / min(area_image, area_drawing)``.
        If the ratio exceeds 80 % the smaller item is marked as ``saved=False``.
        This prevents duplicate visual artefacts in the output.
        """
        if not (self.config.save_images and self.config.save_drawings):
            return

        for drawing_info in drawing_list:
            if not drawing_info.saved:
                continue
            for image_info in images_on_page:
                if not image_info.saved:
                    continue

                i_bbox = image_info.bbox
                d_box = drawing_info.bbox
                if i_bbox is None or d_box is None:
                    continue

                _, inter_area, has_overlap = calculate_bbox_overlap(d_box, i_bbox)
                if not has_overlap:
                    continue

                min_area = min(i_bbox.area, d_box.area)
                overlap_pct = inter_area / min_area if min_area > 0 else 0
                if overlap_pct <= 0.8:
                    continue

                # Keep the larger object, mark the smaller as skipped
                if i_bbox.area < d_box.area:
                    image_info.saved = False
                    image_info.skipped_reason = (
                        f"Overlap with larger drawing ({overlap_pct:.1%} coverage)"
                    )
                elif i_bbox.area > d_box.area:
                    drawing_info.saved = False
                    drawing_info.skipped_reason = (
                        f"Overlap with larger image ({overlap_pct:.1%} coverage)"
                    )

    def _get_text_blocks_with_word_spacing(
        self, page: pymupdf.Page
    ) -> List[Tuple]:
        """Rebuild text inside the original blocks using word bounding boxes.

        Block boundaries and bounding boxes come from ``get_text("blocks")``.
        ``get_text("words")`` supplies the word positions used to decide where
        spaces belong. Line detection is restricted to each original block.
        # bad idea to add  | pymupdf.TEXT_INHIBIT_SPACES, do not use!!!
        """
        blocks = page.get_text("blocks")
        words = page.get_text(
            "words",
            flags=pymupdf.TEXTFLAGS_WORDS
        )        
        if not blocks or not words:
            return blocks

        words_by_block: Dict[int, List[Tuple]] = {}
        for word in words:
            if len(word) >= 8:
                words_by_block.setdefault(int(word[5]), []).append(word)

        gap_ratio = max(0.0, float(self.config.word_space_gap_ratio))
        rebuilt_blocks: List[Tuple] = []

        for block_index, block in enumerate(blocks):
            if len(block) < 5:
                rebuilt_blocks.append(block)
                continue

            block_no = int(block[5]) if len(block) > 5 else block_index
            block_words = words_by_block.get(block_no)
            if not block_words:
                rebuilt_blocks.append(block)
                continue

            # Group words on the same visual line, even when PyMuPDF gives
            # fragments on one baseline different line_no values.
            visual_lines: List[Dict[str, Any]] = []
            for word in sorted(
                block_words,
                key=lambda item: ((float(item[1]) + float(item[3])) / 2, float(item[0])),
            ):
                height = max(0.1, float(word[3]) - float(word[1]))
                center_y = (float(word[1]) + float(word[3])) / 2
                matches = [
                    line for line in visual_lines
                    if abs(center_y - line["center_y"])
                    <= 0.40 * (height + line["height"]) / 2
                ]

                if matches:
                    line = min(matches, key=lambda item: abs(center_y - item["center_y"]))
                    line["words"].append(word)
                    line["center_sum"] += center_y
                    line["center_y"] = line["center_sum"] / len(line["words"])
                    line["height_sum"] += height
                    line["height"] = line["height_sum"] / len(line["words"])
                else:
                    visual_lines.append({
                        "words": [word],
                        "center_y": center_y,
                        "center_sum": center_y,
                        "height": height,
                        "height_sum": height,
                    })

            text_lines: List[str] = []
            for line in sorted(visual_lines, key=lambda item: item["center_y"]):
                line_words = sorted(line["words"], key=lambda item: float(item[0]))
                parts = [str(line_words[0][4])]

                for previous, current in zip(line_words, line_words[1:]):
                    gap = float(current[0]) - float(previous[2])
                    previous_height = max(0.0, float(previous[3]) - float(previous[1]))
                    current_height = max(0.0, float(current[3]) - float(current[1]))
                    allowed_gap = ((previous_height + current_height) / 2) * gap_ratio

                    if gap > allowed_gap:
                        parts.append(" ")
                    parts.append(str(current[4]))

                text_lines.append("".join(parts))

            text = "\n".join(text_lines)
            original_text = str(block[4])
            trailing_newlines = len(original_text) - len(original_text.rstrip("\n"))
            text += "\n" * trailing_newlines

            rebuilt_blocks.append(tuple(block[:4]) + (text,) + tuple(block[5:]))

        return rebuilt_blocks

    def _process_tables(
        self,
        page: pymupdf.Page,
        page_num: int,
        reference_bboxes: Dict[str, List[Tuple[float, float, float, float]]],
        page_text_blocks: List[Tuple],
    ) -> List[str]:
        """Run the independently selected table detectors and serialize tables.

        Line-based detection always runs first when enabled. Text-position
        detection is a separate method, not a fallback, and runs only when its
        own option is enabled. Accepted line-table regions take precedence when
        both methods are selected.
        """
        content: List[str] = []
        accepted_line_bboxes: List[Tuple[float, float, float, float]] = []
        table_num = 0

        # Method 1: existing PyMuPDF vector-line table detection.
        if self.config.detect_tables_with_lines and self._page_has_table_lines(page):
            tables_obj = page.find_tables()
            if tables_obj and tables_obj.tables:
                for table in tables_obj.tables:
                    table_num += 1
                    raw_data = table.extract()
                    raw_table = TableProcessor.make_raw_table(
                        table,
                        raw_data,
                        page_num,
                        table_num,
                    )
                    accepted = self._process_table_candidate(
                        page=page,
                        raw_table=raw_table,
                        page_num=page_num,
                        table_num=table_num,
                        reference_bboxes=reference_bboxes,
                        page_text_blocks=page_text_blocks,
                        content=content,
                    )
                    if accepted:
                        accepted_line_bboxes.append(
                            tuple(float(value) for value in raw_table["bbox"])
                        )

        # Method 2: text-block positioning. This detector does not inspect
        # vector lines and is independently selectable in the GUI/config.
        if self.config.detect_tables_without_lines:
            detector = TextPositionTableDetector()
            for raw_table in detector.detect(page):
                candidate_bbox = tuple(float(value) for value in raw_table["bbox"])

                # If both methods are enabled, accepted line tables win. Only
                # suppress a text candidate when it describes the same region;
                # a rejected line candidate does not block text detection.
                if self.config.detect_tables_with_lines and any(
                    self._table_bbox_overlap_ratio(candidate_bbox, line_bbox) >= 0.80
                    for line_bbox in accepted_line_bboxes
                ):
                    continue

                table_num += 1
                raw_table["table_number"] = table_num
                raw_table["page_number"] = page_num
                self._process_table_candidate(
                    page=page,
                    raw_table=raw_table,
                    page_num=page_num,
                    table_num=table_num,
                    reference_bboxes=reference_bboxes,
                    page_text_blocks=page_text_blocks,
                    content=content,
                    preserve_source_text=True,
                )

        return content

    def _process_table_candidate(
        self,
        page: pymupdf.Page,
        raw_table: Dict[str, Any],
        page_num: int,
        table_num: int,
        reference_bboxes: Dict[str, List[Tuple[float, float, float, float]]],
        page_text_blocks: List[Tuple],
        content: List[str],
        preserve_source_text: bool = False,
    ) -> bool:
        """Apply table processing, optionally retaining all source text blocks.

        Text-position tables are inferred from text geometry rather than
        detected from explicit PDF table boundaries. Their bounding boxes must
        therefore never suppress the original text extraction.
        """
        raw_table["table_number"] = table_num
        raw_table["page_number"] = page_num
        table_bbox = BoundingBox.from_tuple(raw_table["bbox"]).to_tuple()

        cleaned_data, table_fix_count = TableProcessor.prepare_table_data(
            raw_table,
            hyphen_fix_enabled=self._effective_hyphen_fix_enabled,
            return_fix_count=True,
        )

        # The same rules apply to both detection methods.
        if check_margin_violation(
            BoundingBox.from_tuple(table_bbox),
            page.rect.width,
            page.rect.height,
            self.config,
        ):
            self.stats.tables_skipped_margin += 1
            return False

        if (
            self.config.max_items_per_page > 0
            and len(reference_bboxes.get("accepted_tables", reference_bboxes["tables"]))
            >= self.config.max_items_per_page
        ):
            self.stats.tables_skipped_limit += 1
            return False

        if not TableProcessor.is_useful_table(cleaned_data):
            self.stats.tables_skipped += 1
            return False

        table_data = TableProcessor.process_table(
            cleaned_data,
            page_num,
            table_num,
        )
        if table_data.data_rows_count == 0:
            self.stats.tables_skipped += 1
            return False

        self.stats.table_hyphens_fixed += table_fix_count

        attached_bboxes = set(reference_bboxes.get("attached_text_blocks", []))
        accepted_table_bboxes = reference_bboxes.setdefault("accepted_tables", [])

        # Do not let a text block already covered by an earlier accepted table
        # be reused as the headline/description of a neighbouring table. This
        # occurs in dense score sheets where the team-total/percentage block
        # sits directly above the separate score-by-period table.
        for block in page_text_blocks:
            if not block or len(block) < 5:
                continue
            block_bbox = tuple(float(value) for value in block[:4])
            if any(
                self._table_bbox_overlap_ratio(block_bbox, existing_bbox) >= 0.95
                for existing_bbox in accepted_table_bboxes
            ):
                attached_bboxes.add(block_bbox)

        attachment_bboxes = set(attached_bboxes) if preserve_source_text else attached_bboxes
        table_data = TableProcessor.attach_nearby_text_blocks(
            table_data,
            BoundingBox.from_tuple(table_bbox),
            page_text_blocks,
            attachment_bboxes,
            max_lines=2,
            max_chars=250,
            max_distance_px=10.0,
            max_overlap_px=2.0,
            attach_below=(
                table_data.description is None
                or raw_table.get("detection_method") != "text_position_numeric_grid"
            ),
        )
        if not preserve_source_text:
            reference_bboxes["attached_text_blocks"] = list(attached_bboxes)

        self._record_table_counts(table_data)
        accepted_table_bboxes.append(table_bbox)
        if not preserve_source_text:
            # Only explicit line-based table bounds may suppress original text.
            reference_bboxes["tables"].append(table_bbox)
        content.extend(self._format_table_output(table_data, page_num, table_num))
        return True

    @staticmethod
    def _table_bbox_overlap_ratio(
        first: Tuple[float, float, float, float],
        second: Tuple[float, float, float, float],
    ) -> float:
        """Intersection divided by the smaller bbox area (duplicate test)."""
        x0 = max(first[0], second[0])
        y0 = max(first[1], second[1])
        x1 = min(first[2], second[2])
        y1 = min(first[3], second[3])
        if x1 <= x0 or y1 <= y0:
            return 0.0

        intersection = (x1 - x0) * (y1 - y0)
        first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
        second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
        smaller_area = min(first_area, second_area)
        return intersection / smaller_area if smaller_area > 0 else 0.0

    @staticmethod
    def _page_has_table_lines(page: pymupdf.Page) -> bool:
        """Return True if the page contains any vector line or rectangle.

        The default ``find_tables`` strategy ("lines") derives table cells
        exclusively from vector lines and rectangle edges. A page with none
        cannot yield a table, so skipping ``find_tables`` there changes no
        output while avoiding its costly character-quad extraction.
        """
        for drawing in page.get_drawings():
            for item in drawing.get("items", []):
                if item and item[0] in ("l", "re"):
                    return True
        return False

    def _format_table_output(
        self, table_data: TableData, page_num: int, table_num: int
    ) -> List[str]:
        """Create a human‑readable section for a single table.

        The output includes a brief summary, the headline (if any), and the full
        table data serialized as pretty‑printed JSON within a fenced code block.
        """
        content = []
        content.append(f"\n\nTABLE {table_num} ON PAGE {page_num}\n\n")
        content.append(f"Type: {table_data.type}\n")
        content.append(f"Has Header: {table_data.has_header_row}\n")
        content.append(f"Data Rows: {table_data.data_rows_count}\n")

        table_json = {
            "table_number": table_num,
            "page_number": page_num,
            "headline": table_data.headline,
            "description": table_data.description,
            "data_rows": table_data.data_rows,
        }
        content.append("```json\n")
        content.append(json.dumps(table_json, indent=2, ensure_ascii=False))
        content.append("\n```\n\n")
        return content

    def _process_text_blocks(
        self,
        page: pymupdf.Page,
        page_num: int,
        reference_bboxes: Dict[str, List[Tuple[float, float, float, float]]],
        blocks: List[Tuple],
    ) -> List[Tuple[Tuple[float, float, float, float], str, int]]:
        """Collect normal text blocks without emitting them yet.

        The returned records contain ``(bbox, normalized_text, hyphen_fix_count)``.
        Emission is deferred until drawings have been resolved so drawing-area
        overlap can suppress duplicate plain-text output.
        """
        content: List[Tuple[Tuple[float, float, float, float], str, int]] = []
        sorted_blocks = self._sort_blocks_by_layout(blocks, page)

        for block in sorted_blocks:
            if not block or len(block) < 5:
                continue

            x0, y0, x1, y1, text = block[:5]
            block_bbox = BoundingBox.from_tuple((x0, y0, x1, y1))
            block_bbox_tuple = (x0, y0, x1, y1)

            # Skip text blocks already attached to a table as headline/description.
            attached_bboxes = set(reference_bboxes.get("attached_text_blocks", []))
            if block_bbox_tuple in attached_bboxes:
                continue

            # ---- Margin filter ------------------------------------------------
            if check_margin_violation(
                block_bbox, page.rect.width, page.rect.height, self.config
            ):
                continue
            if not text.strip():
                continue

            # TABLE PRIORITY CHECKS (Tables take precedence over text blocks)
            should_skip = False

            for tx0, ty0, tx1, ty1 in reference_bboxes["tables"]:
                table_bbox = BoundingBox.from_tuple((tx0, ty0, tx1, ty1))

                # CHECK 1: Text block completely contained within table area
                if (
                    block_bbox.x0 >= table_bbox.x0
                    and block_bbox.y0 >= table_bbox.y0
                    and block_bbox.x1 <= table_bbox.x1
                    and block_bbox.y1 <= table_bbox.y1
                ):
                    should_skip = True
                    break

                # CHECK 2: High overlap with similar size
                overlap_pct, _, has_overlap = calculate_bbox_overlap(
                    block_bbox, table_bbox
                )

                if has_overlap and overlap_pct > 0.9:
                    if max(table_bbox.area, block_bbox.area) > 0:
                        size_diff = abs(
                            block_bbox.area - table_bbox.area
                        ) / max(table_bbox.area, block_bbox.area)
                        if size_diff <= 0.2:
                            should_skip = True
                            break

            if should_skip:
                continue

            # FORMULA PRIORITY CHECK
            # Cambria Math-heavy blocks have already been rendered as images.
            # Skip the corresponding text block so the formula is not emitted twice.
            for formula_bbox_tuple in reference_bboxes.get("formula_blocks", []):
                if (
                    not isinstance(formula_bbox_tuple, (list, tuple))
                    or len(formula_bbox_tuple) != 4
                ):
                    continue

                fx0, fy0, fx1, fy1 = formula_bbox_tuple
                formula_bbox = BoundingBox.from_tuple((fx0, fy0, fx1, fy1))

                contained = (
                    block_bbox.x0 >= formula_bbox.x0
                    and block_bbox.y0 >= formula_bbox.y0
                    and block_bbox.x1 <= formula_bbox.x1
                    and block_bbox.y1 <= formula_bbox.y1
                )
                overlap_pct, _, has_overlap = calculate_bbox_overlap(
                    block_bbox, formula_bbox
                )

                if contained or (has_overlap and overlap_pct > 0.9):
                    should_skip = True
                    break

            if should_skip:
                continue

 
            if self._effective_hyphen_fix_enabled:
                fixed_text, fix_count = fix_hyphenated_lines(text)
            else:
                fixed_text, fix_count = text, 0

            fixed_text = remove_nonprintable_chars(
                fixed_text,
                preserve_line_breaks=self.config.preserve_layout,
            )


            if not fixed_text:
                continue

            reference_bboxes["text_blocks"].append(block_bbox_tuple)
            content.append((block_bbox_tuple, fixed_text, fix_count))

        return content

    def _extract_drawing_text_blocks(
        self,
        page: pymupdf.Page,
        drawing_list: List[DrawingInfo],
    ) -> List[Tuple[Tuple[float, float, float, float], str, int]]:
        """Extract each saved drawing's text as one independent text block.

        Text is clipped to the complete drawing bbox, normalized using the same
        rules as normal text, and returned in drawing layout order.  Nothing is
        emitted here; the caller emits these blocks after all plain text.
        """
        content: List[Tuple[Tuple[float, float, float, float], str, int]] = []

        for drawing_info in drawing_list:
            if not drawing_info.saved or drawing_info.bbox is None:
                continue

            drawing_bbox = drawing_info.bbox.to_tuple()
            clip = pymupdf.Rect(drawing_bbox)
            raw_text = page.get_text("text", clip=clip)


            if self._effective_hyphen_fix_enabled:
                fixed_text, fix_count = fix_hyphenated_lines(raw_text)
            else:
                fixed_text, fix_count = raw_text, 0

            fixed_text = remove_nonprintable_chars(
                fixed_text,
                preserve_line_breaks=self.config.preserve_layout,
            )


            if fixed_text:
                content.append((drawing_bbox, fixed_text, fix_count))


        # Drawings are emitted as whole blocks, ordered by page position.
        content.sort(key=lambda item: (item[0][1], item[0][0]))
        return content

    @staticmethod
    def _text_block_overlaps_drawing(
        block_bbox_tuple: Tuple[float, float, float, float],
        drawing_bboxes: List[Tuple[float, float, float, float]],
    ) -> bool:
        """Return True when any part of a plain text block overlaps a drawing area."""
        block_bbox = BoundingBox.from_tuple(block_bbox_tuple)

        for drawing_bbox_tuple in drawing_bboxes:
            drawing_bbox = BoundingBox.from_tuple(drawing_bbox_tuple)
            _, _, has_overlap = calculate_bbox_overlap(block_bbox, drawing_bbox)
            if has_overlap:
                return True

        return False
    def _record_text_counts(self, text: str) -> None:
        """Record word and character counts for extracted text."""
        self.stats.word_count += count_words(text)
        self.stats.char_count += count_characters(text)

    def _record_table_counts(self, table_data: TableData) -> None:
        """Record counts for useful table content without counting JSON syntax."""
        parts: List[str] = []
        for value in (
            table_data.headline,
            table_data.description,
            table_data.column_headers,
            table_data.data_rows,
        ):
            self._collect_text_values(value, parts)
        self._record_text_counts(" ".join(parts))

    def _collect_text_values(self, value: Any, parts: List[str]) -> None:
        """Flatten nested table values into countable text fragments."""
        if value is None:
            return
        if isinstance(value, str):
            parts.append(value)
            return
        if isinstance(value, dict):
            for key, nested_value in value.items():
                self._collect_text_values(key, parts)
                self._collect_text_values(nested_value, parts)
            return
        if isinstance(value, (list, tuple, set)):
            for item in value:
                self._collect_text_values(item, parts)
            return
        parts.append(str(value))

    # ----------------------------------------------------------------------
    # Layout‑sorting utilities
    # ----------------------------------------------------------------------
    def _sort_blocks_by_layout(
        self,
        blocks: List[Tuple],
        page: Optional[pymupdf.Page] = None,
    ) -> List[Tuple]:
        """Sort text blocks into a robust reading order.

        The new strategy is hierarchical:

        1. Filter tiny blocks.
        2. Split the remaining blocks into vertical layout groups.
        3. Inside each group:
           - emit leading heading-like blocks first,
           - then split the remaining body text into columns,
           - order columns left-to-right by X position,
           - read each column top-to-bottom.

        This handles layouts such as:

            Heading A
            [Left Column]   [Right Column]

            Heading B
            [Left Column]   [Right Column]
        """
        if not blocks:
            return []

        page_width = (
            page.rect.width
            if page is not None
            else max((block[2] - block[0]) for block in blocks)
        )
        page_height = (
            page.rect.height
            if page is not None
            else max((block[3] - block[1]) for block in blocks)
        )

        filtered_blocks = [
            block
            for block in blocks
            if passes_size_filter(
                BoundingBox.from_tuple(block[:4]),
                self.config.min_block_size_px,
            )
        ]

        if not filtered_blocks:
            return []

        layout_groups = self._split_into_layout_groups(filtered_blocks, page_width, page_height)

        ordered_blocks: List[Tuple] = []

        for group in layout_groups:
            heading_blocks, body_blocks = self._separate_headings_in_group(
                group,
                page_width,
                page_height,
            )

            # Headings first inside this vertical group.
            ordered_blocks.extend(self._sort_reading_stream(heading_blocks, page_height))

            if not body_blocks:
                continue

            # Body text is processed as one or more columns.
            column_groups = self._group_columns_by_x(body_blocks, page_width)
            column_groups.sort(key=lambda col: min(block[0] for block in col))

            for column in column_groups:
                ordered_blocks.extend(self._sort_reading_stream(column, page_height))

        return ordered_blocks


    def _split_into_layout_groups(
        self,
        blocks: List[Tuple],
        page_width: float,
        page_height: float,
    ) -> List[List[Tuple]]:
        """Split blocks into vertical layout groups.

        A new group starts when either:
          - there is a large vertical gap between content blocks, or
          - a heading-like block appears after the current group already contains body text.

        This allows repeated structures like:
            Heading 1 -> columns
            Heading 2 -> columns
        """
        if not blocks:
            return []

        sorted_blocks = sorted(blocks, key=lambda b: (b[1], b[0]))

        min_section_gap = max(8.0, page_height * 0.02)
        heading_gap = max(6.0, self.config.min_block_size_px)

        groups: List[List[Tuple]] = []
        current_group: List[Tuple] = [sorted_blocks[0]]
        current_bottom = sorted_blocks[0][3]
        has_body_content_in_current_group = False

        for block in sorted_blocks[1:]:
            y0, y1 = block[1], block[3]

            gap_before_block = y0 - current_bottom

            is_large_gap = gap_before_block >= min_section_gap

            # A heading-like block should start a new group only if the current
            # group already contains some body content below/after it.
            starts_new_group_after_body = (
                has_body_content_in_current_group
                and self._is_heading_like(block, page_width)
                and gap_before_block >= heading_gap
            )

            if is_large_gap or starts_new_group_after_body:
                groups.append(current_group)
                current_group = [block]
                current_bottom = y1
                has_body_content_in_current_group = False
            else:
                current_group.append(block)
                current_bottom = max(current_bottom, y1)

                # If this block looks like body text rather than a heading,
                # mark the group as containing body content.
                if not self._is_heading_like(block, page_width):
                    has_body_content_in_current_group = True

        groups.append(current_group)
        return groups


    def _separate_headings_in_group(
        self,
        group_blocks: List[Tuple],
        page_width: float,
        page_height: float,
    ) -> Tuple[List[Tuple], List[Tuple]]:
        """Separate leading heading-like blocks from body text inside one group."""
        if not group_blocks:
            return [], []

        sorted_by_y = sorted(group_blocks, key=lambda b: (b[1], b[0]))

        headings: List[Tuple] = []
        body: List[Tuple] = []

        # Only the first few blocks at the top of a group are allowed to be headings.
        # This avoids misclassifying ordinary paragraph text later in the column.
        candidate_limit = min(3, len(sorted_by_y))
        max_heading_height = max(30.0, self.config.min_block_size_px * 4)

        for block in sorted_by_y[:candidate_limit]:
            x0, y0, x1, y1 = block[:4]
            width = x1 - x0
            height = max(1e-6, y1 - y0)

            is_wide_enough = width >= 0.5 * page_width
            is_short_enough = height <= max_heading_height

            if is_wide_enough and is_short_enough:
                headings.append(block)
            else:
                body.append(block)

        # Everything after the candidate heading zone belongs to the body.
        rest = sorted_by_y[candidate_limit:]
        return headings, body + rest

    def _group_columns_by_x(
        self,
        blocks: List[Tuple],
        page_width: float,
    ) -> List[List[Tuple]]:
        """Group body text blocks into columns using horizontal position.

        This is intentionally per-group, not whole-page, so repeated sections
        such as two stacked heading+column pairs are handled correctly.
        """
        if not blocks:
            return []

        if len(blocks) == 1:
            return [blocks]

        centers = [(block[0] + block[2]) / 2.0 for block in blocks]
        order = sorted(range(len(blocks)), key=lambda i: centers[i])

        columns: List[List[Tuple]] = []
        used = set()

        x_tolerance = max(8.0, page_width * self.config.col_tolerance)

        for start_index in order:
            if start_index in used:
                continue

            current_column = [blocks[start_index]]
            used.add(start_index)
            center_i = centers[start_index]

            for other_index in order:
                if other_index == start_index or other_index in used:
                    continue

                center_j = centers[other_index]

                # Criterion 1: similar horizontal position.
                same_center_x = abs(center_i - center_j) <= x_tolerance

                # Criterion 2: significant horizontal overlap.
                i_x0, _, i_x1, _ = blocks[start_index][:4]
                j_x0, _, j_x1, _ = blocks[other_index][:4]

                min_width = max(1e-6, min(i_x1 - i_x0, j_x1 - j_x0))
                overlap_start = max(i_x0, j_x0)
                overlap_end = min(i_x1, j_x1)
                overlap_width = max(0.0, overlap_end - overlap_start)
                overlap_ratio = overlap_width / min_width

                if same_center_x or overlap_ratio > 0.5:
                    current_column.append(blocks[other_index])
                    used.add(other_index)

            columns.append(current_column)

        return columns


    def _sort_reading_stream(
        self,
        blocks: List[Tuple],
        page_height: float,
    ) -> List[Tuple]:
        """Sort one reading stream top-to-bottom with left-to-right row tie-breaking."""
        if len(blocks) <= 1:
            return list(blocks)

        sorted_blocks = sorted(blocks, key=lambda b: (b[1], b[0]))

        result: List[Tuple] = []
        i = 0
        n = len(sorted_blocks)

        row_threshold = max(4.0, self.config.row_tolerance * page_height)

        while i < n:
            current_row = [sorted_blocks[i]]
            i += 1

            # Group vertically close blocks into the same visual line/row.
            while i < n and abs(sorted_blocks[i][1] - current_row[-1][1]) <= row_threshold:
                current_row.append(sorted_blocks[i])
                i += 1

            # Inside one visual row, read left-to-right.
            result.extend(sorted(current_row, key=lambda b: (b[0], b[1])))

        return result


    def _is_heading_like(self, block: Tuple, page_width: float) -> bool:
        """Return True if a block looks like a heading or section title."""
        x0, y0, x1, y1 = block[:4]
        width = max(0.0, x1 - x0)
        height = max(0.0, y1 - y0)

        # Heading-like blocks are usually:
        # - horizontally wide compared with the page, and
        # - vertically short compared with normal paragraph blocks.
        if width < 0.45 * page_width:
            return False

        max_heading_height = max(30.0, self.config.min_block_size_px * 4)
        return height <= max_heading_height


    # ----------------------------------------------------------------------
    # Media metadata generation
    # ----------------------------------------------------------------------
    def _write_formula_info(
        self,
        formula_list: List[FormulaInfo],
        page_num: int,
    ) -> List[str]:
        """Create a JSON block describing Cambria Math formula images."""
        content: List[str] = []

        if formula_list:
            saved_count = sum(1 for formula in formula_list if formula.saved)
            self.stats.formulas_saved += saved_count

            formula_data = {
                "formula_count": len(formula_list),
                "formulas_saved": saved_count,
                "font_name": self.config.formula_font_name,
                #"font_threshold": self.config.formula_font_threshold,
                "media_folder": f"{self.pdf_filename}_media",
                "formulas_on_page": [
                    {
                        "number": formula.formula_num,
                        "page_number": formula.page_num,
                        #"bbox": formula.bbox, # optional
                        #"char_count": formula.char_count, # optional
                        #"cambria_math_char_count": formula.cambria_math_char_count, # optional
                        #"cambria_math_ratio": formula.cambria_math_ratio, # optional
                        "saved": formula.saved,
                        "filename": formula.filename if formula.saved else None,
                        "skipped_reason": formula.skipped_reason,
                    }
                    for formula in formula_list
                ],
            }

            content.append(
                f"\n\nFORMULAS FOUND ON PAGE {page_num}: {len(formula_list)}\n\n"
            )
            content.append("```json\n")
            content.append(json.dumps(formula_data, indent=2, ensure_ascii=False))
            content.append("\n```\n\n")

        return content

    def _write_image_info(self, images_on_page: List[ImageInfo], page_num: int) -> List[str]:
        """Create a JSON block that lists all images found on the page.

        If images are saved, counters are updated in ``self.stats``.  The JSON
        output contains resolution, saved flag, filename, and any skip reason.
        """
        content = []
        if images_on_page:
            saved_count = sum(1 for img in images_on_page if img.saved)
            skipped_count = len(images_on_page) - saved_count
            self.stats.images_saved += saved_count
            self.stats.images_skipped += skipped_count

            image_data = {
                "image_count": len(images_on_page),
                "images_saved": saved_count,
                "images_skipped_small": skipped_count,
                "min_size_threshold": self.config.min_size_px,
                "media_folder": f"{self.pdf_filename}_media",
                "images_with_resolution": [
                    {
                        "index": img.img_idx,
                        "width": img.width,
                        "height": img.height,
                        "saved": img.saved,
                        "filename": img.filename,
                        "skipped_reason": img.skipped_reason,
                    }
                    for img in images_on_page
                    if img.saved
                ],
            }

            content.append(f"\n\nIMAGES FOUND ON PAGE {page_num}: {len(images_on_page)}\n\n")
            content.append("```json\n")
            content.append(json.dumps(image_data, indent=2, ensure_ascii=False))
            content.append("\n```\n\n")

        return content

    def _write_drawing_info(self, drawing_list: List[DrawingInfo], page_num: int) -> List[str]:
        """Create drawing JSON only when drawing-image saving is enabled."""
        content = []

        # Drawings are always detected internally, but drawing JSON is an output
        # feature controlled strictly by the save_drawings flag. When disabled,
        # no drawing JSON is emitted even if drawings were detected.
        if not self.config.save_drawings:
            return content

        # A drawing may be detected but later fail to save (or be removed by
        # image/drawing conflict resolution). Only successfully saved images
        # should produce drawing JSON metadata.
        saved_drawings = [
            drawing
            for drawing in drawing_list
            if drawing.saved and drawing.filename
        ]

        if not saved_drawings:
            return content

        drawings_saved = len(saved_drawings)
        self.stats.drawings_saved += drawings_saved

        drawing_data = {
            "drawing_count": drawings_saved,
            "drawings_saved": drawings_saved,
            "minimum_size_threshold_px": self.config.min_size_px,
            "media_folder": f"{self.pdf_filename}_media",
            "drawings_with_resolution": [
                {
                    "index": drawing.index,
                    "resolution": drawing.resolution,
                    "saved": True,
                    "filename": drawing.filename,
                    "skipped_reason": None,
                }
                for drawing in saved_drawings
            ],
        }

        content.append(f"\n\nDRAWINGS SAVED ON PAGE {page_num}: {drawings_saved}\n\n")
        content.append("```json\n")
        content.append(json.dumps(drawing_data, indent=2, ensure_ascii=False))
        content.append("\n```\n\n")

        return content

