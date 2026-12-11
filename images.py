"""Image extraction and persistence for PDF pages."""

import os
from dataclasses import dataclass
from typing import List, Optional, Tuple

import pymupdf

from layout import BoundingBox
from overlap import check_margin_violation


@dataclass
class ImageInfo:
    """Information about an extracted image."""

    img_idx: int
    xref: int
    page_num: int
    saved: bool
    filename: Optional[str]
    filepath: Optional[str]
    skipped_reason: Optional[str]
    width: int = 0
    height: int = 0
    original_format: str = "unknown"
    bbox: Optional[BoundingBox] = None


class ImageExtractor:
    """Extract and save images from PDF pages."""

    # Images that are at least this large in both dimensions are considered
    # near-full-page images and are never saved.
    NEAR_FULL_PAGE_RATIO = 0.90

    # Large images that almost exactly match a text block are usually
    # background fills rather than useful foreground illustrations.
    BACKGROUND_IMAGE_MIN_PAGE_AREA_RATIO = 0.50
    BACKGROUND_IMAGE_TEXT_OVERLAP_RATIO = 0.90
    BACKGROUND_IMAGE_AREA_TOLERANCE = 0.10

    def __init__(self, config, pdf_filename: str, image_dir: str):
        """Initialize extractor with configuration and output directory."""
        self.config = config
        self.pdf_filename = pdf_filename
        self.image_dir = image_dir

    def extract_images(
        self,
        page: pymupdf.Page,
        page_num: int,
        text_blocks_bboxes: Optional[List[Tuple[float, float, float, float]]] = None,
    ) -> Tuple[List[ImageInfo], List[Tuple[float, float, float, float]]]:
        """Extract images from a page.

        Returns:
            A tuple of:
                - ``image_list``: list of :class:`ImageInfo` objects for all images found.
                - ``image_bboxes``: list of bounding boxes that were actually saved.
        """
        image_list: List[ImageInfo] = []
        image_bboxes: List[Tuple[float, float, float, float]] = []
        page_image_count = 0

        # Retrieve raw image metadata from PyMuPDF.
        image_info_list = page.get_image_info(xrefs=True)
        if not image_info_list:
            return image_list, image_bboxes

        for img_idx, img_info in enumerate(image_info_list):
            xref = img_info.get("xref")
            img_bbox = img_info.get("bbox")
            img_width = img_info.get("width", 0)
            img_height = img_info.get("height", 0)

            if not img_bbox or len(img_bbox) != 4:
                image_list.append(
                    ImageInfo(
                        img_idx=img_idx + 1,
                        xref=xref,
                        page_num=page_num,
                        saved=False,
                        filename=None,
                        filepath=None,
                        skipped_reason="missing or invalid image bbox",
                        width=img_width,
                        height=img_height,
                    )
                )
                continue

            # Process each image through validation, conflict resolution and optional saving.
            image_info = self._process_image(
                img_idx,
                xref,
                page_num,
                img_bbox,
                img_width,
                img_height,
                text_blocks_bboxes,
                page_image_count,
                page,
            )
            image_list.append(image_info)

            # If the image passed all checks and is to be saved, remember its bbox.
            if image_info.saved:
                image_bboxes.append(img_bbox)
                page_image_count += 1

        return image_list, image_bboxes

    def _process_image(
        self,
        img_idx: int,
        xref: int,
        page_num: int,
        img_bbox: Tuple[float, float, float, float],
        img_width: int,
        img_height: int,
        text_blocks_bboxes: Optional[List[Tuple[float, float, float, float]]],
        page_image_count: int,
        page: pymupdf.Page,
    ) -> ImageInfo:
        """Validate and possibly save a single image.

        Rules applied:

        1. Near-full-page images are never saved.
           An image is considered near-full-page when its width is at least
           ``NEAR_FULL_PAGE_RATIO`` of the page width and its height is at least
           ``NEAR_FULL_PAGE_RATIO`` of the page height.

        2. Very small images are skipped using ``config.min_size_px``.

        3. Images violating margin rules are skipped.

        4. A large image is skipped as a probable background when it covers
           more than 50% of the page and either one or several text blocks
           together occupy approximately the same area (within +/- 10%) while
           covering more than 90% of the smaller combined region.

        5. The per-page maximum item limit is applied.

        6. Saving happens only when ``config.save_images`` is enabled.
        """
        bbox = BoundingBox.from_tuple(img_bbox)
        page_width = page.rect.width
        page_height = page.rect.height

        # ------------------------------------------------------------------
        # Rule 1: near-full-page images are never saved.
        # Text extraction is independent and remains available in the output.
        # ------------------------------------------------------------------
        if self._is_near_full_page(bbox, page_width, page_height):
            return ImageInfo(
                img_idx=img_idx + 1,
                xref=xref,
                page_num=page_num,
                saved=False,
                filename=None,
                filepath=None,
                skipped_reason=(
                    f"near-full-page image "
                    f"({bbox.width:.0f}x{bbox.height:.0f}pts "
                    f"vs page {page_width:.0f}x{page_height:.0f}pts)"
                ),
                width=img_width,
                height=img_height,
                bbox=bbox,
            )

        # ------------------------------------------------------------------
        # Rule 2: skip tiny images.
        # ------------------------------------------------------------------
        min_dimension = min(img_width, img_height)
        if min_dimension < self.config.min_size_px:
            return ImageInfo(
                img_idx=img_idx + 1,
                xref=xref,
                page_num=page_num,
                saved=False,
                filename=None,
                filepath=None,
                skipped_reason=f"below {self.config.min_size_px}px threshold",
                width=img_width,
                height=img_height,
                bbox=bbox,
            )

        # ------------------------------------------------------------------
        # Rule 3: margin violation.
        # ------------------------------------------------------------------
        if check_margin_violation(bbox, page_width, page_height, self.config):
            return ImageInfo(
                img_idx=img_idx + 1,
                xref=xref,
                page_num=page_num,
                saved=False,
                filename=None,
                filepath=None,
                skipped_reason="Content lies on outer margin",
                width=img_width,
                height=img_height,
                bbox=bbox,
            )

        # ------------------------------------------------------------------
        # Rule 4: skip large background-like images that closely match either
        # one text block or the combined area of multiple text blocks.
        # ------------------------------------------------------------------
        if self._is_large_text_background(
            bbox,
            BoundingBox.from_tuple(page.rect),
            text_blocks_bboxes,
        ):
            return ImageInfo(
                img_idx=img_idx + 1,
                xref=xref,
                page_num=page_num,
                saved=False,
                filename=None,
                filepath=None,
                skipped_reason=(
                    "large background-like image matches combined text-block area "
                    "(page area >50%, smaller-region overlap >90%, "
                    "area difference <=10%)"
                ),
                width=img_width,
                height=img_height,
                bbox=bbox,
            )

        # ------------------------------------------------------------------
        # Rule 5: max items per page.
        # ------------------------------------------------------------------
        if (
            self.config.max_items_per_page > 0
            and page_image_count >= self.config.max_items_per_page
        ):
            return ImageInfo(
                img_idx=img_idx + 1,
                xref=xref,
                page_num=page_num,
                saved=False,
                filename=None,
                filepath=None,
                skipped_reason="max limit reached",
                width=img_width,
                height=img_height,
                bbox=bbox,
            )

        # ------------------------------------------------------------------
        # Rule 6: final save decision.
        # ------------------------------------------------------------------
        if self.config.save_images:
            return ImageInfo(
                img_idx=img_idx + 1,
                xref=xref,
                page_num=page_num,
                saved=True,
                filename=f"{self.pdf_filename}_page_{page_num:04d}_img_{img_idx + 1:02d}.png",
                filepath=None,
                skipped_reason=None,
                width=img_width,
                height=img_height,
                original_format="png",
                bbox=bbox,
            )

        return ImageInfo(
            img_idx=img_idx + 1,
            xref=xref,
            page_num=page_num,
            saved=False,
            filename=None,
            filepath=None,
            skipped_reason="save_images=False",
            width=img_width,
            height=img_height,
            bbox=bbox,
        )

    def save_all(self, images: List[ImageInfo], doc: pymupdf.Document) -> None:
        """Write all successfully validated images to disk."""
        if any(img.saved for img in images):
            os.makedirs(self.image_dir, exist_ok=True)

        for img in images:
            if img.saved and img.filename is not None:
                img.filepath = os.path.join(self.image_dir, img.filename)
                self._save_image_to_disk(img, doc)

    def _save_image_to_disk(self, img: ImageInfo, doc: pymupdf.Document) -> None:
        """Perform the actual file I/O for a saved image."""
        try:
            pix = pymupdf.Pixmap(doc, img.xref)
            png_data = pix.tobytes("png")

            if img.filepath is None:
                return

            with open(img.filepath, "wb") as f:
                f.write(png_data)

            print(f"Saved image: {img.filename} ({img.width}x{img.height}px)")
        except Exception as exc:
            img.saved = False
            img.skipped_reason = f"Save failed: {str(exc)}"

    def _is_near_full_page(
        self,
        bbox: BoundingBox,
        page_width: float,
        page_height: float,
    ) -> bool:
        """Return True when the image occupies at least 90% of both page dimensions."""
        if page_width <= 0 or page_height <= 0:
            return False

        width_ratio = bbox.width / page_width
        height_ratio = bbox.height / page_height

        return (
            width_ratio >= self.NEAR_FULL_PAGE_RATIO
            and height_ratio >= self.NEAR_FULL_PAGE_RATIO
        )

    @classmethod
    def _is_large_text_background(
        cls,
        image_bbox: BoundingBox,
        page_bbox: BoundingBox,
        text_blocks_bboxes: Optional[List[Tuple[float, float, float, float]]],
    ) -> bool:
        """Detect a large image whose area is occupied by one or more text blocks.

        The image is considered a background candidate only when all of these
        conditions hold:

        * the visible image occupies more than 50% of the page area;
        * the union area of the overlapping text blocks is within +/- 10% of
          the visible image area;
        * the union of their intersections with the image covers more than 90%
          of the smaller of the image area and combined text-block area.

        Using rectangle unions rather than simply adding areas avoids counting
        overlapping text-block bounding boxes twice. This supports both one
        large text block and several adjacent or multiline text blocks whose
        combined occupied area matches the image.
        """
        visible_image_bbox = cls._intersection_bbox(image_bbox, page_bbox)
        if visible_image_bbox is None:
            return False

        page_area = page_bbox.area
        image_area = visible_image_bbox.area
        if page_area <= 0 or image_area <= 0:
            return False

        image_page_ratio = image_area / page_area
        if image_page_ratio <= cls.BACKGROUND_IMAGE_MIN_PAGE_AREA_RATIO:
            return False

        if not text_blocks_bboxes:
            return False

        visible_text_rectangles: List[Tuple[float, float, float, float]] = []
        overlapping_text_rectangles: List[Tuple[float, float, float, float]] = []

        for text_bbox_tuple in text_blocks_bboxes:
            if not text_bbox_tuple or len(text_bbox_tuple) != 4:
                continue

            try:
                text_bbox = BoundingBox.from_tuple(text_bbox_tuple)
            except (TypeError, ValueError):
                continue

            visible_text_bbox = cls._intersection_bbox(text_bbox, page_bbox)
            if visible_text_bbox is None:
                continue

            overlap_bbox = cls._intersection_bbox(
                visible_image_bbox,
                visible_text_bbox,
            )
            if overlap_bbox is not None:
                # Only blocks that actually intersect this image belong to
                # its candidate text region. Their full page-visible bounds
                # contribute to the combined area; the intersection bounds
                # determine how much of that region is covered by the image.
                visible_text_rectangles.append(visible_text_bbox.to_tuple())
                overlapping_text_rectangles.append(overlap_bbox.to_tuple())

        if not overlapping_text_rectangles:
            return False

        # Calculate the actual occupied areas. Rectangle unions prevent
        # overlapping block bboxes from inflating the combined text area.
        combined_text_area = cls._rectangle_union_area(visible_text_rectangles)
        combined_overlap_area = cls._rectangle_union_area(
            overlapping_text_rectangles
        )
        if combined_text_area <= 0 or combined_overlap_area <= 0:
            return False

        # +/-10% is measured relative to the visible image area.
        area_difference = abs(combined_text_area - image_area) / image_area
        if area_difference > cls.BACKGROUND_IMAGE_AREA_TOLERANCE:
            return False

        smaller_area = min(image_area, combined_text_area)
        overlap_coverage = combined_overlap_area / smaller_area
        return overlap_coverage > cls.BACKGROUND_IMAGE_TEXT_OVERLAP_RATIO

    @staticmethod
    def _rectangle_union_area(
        rectangles: List[Tuple[float, float, float, float]],
    ) -> float:
        """Calculate the exact union area of axis-aligned rectangles.

        A vertical-slab sweep is sufficient here because PDF pages generally
        contain relatively few text blocks. It also correctly handles
        overlapping text-block bounds without double-counting their area.
        """
        valid_rectangles = [
            (float(x0), float(y0), float(x1), float(y1))
            for x0, y0, x1, y1 in rectangles
            if x1 > x0 and y1 > y0
        ]
        if not valid_rectangles:
            return 0.0

        x_coordinates = sorted(
            {coordinate for rect in valid_rectangles for coordinate in (rect[0], rect[2])}
        )
        total_area = 0.0

        for x_left, x_right in zip(x_coordinates, x_coordinates[1:]):
            slab_width = x_right - x_left
            if slab_width <= 0:
                continue

            y_intervals = sorted(
                (y0, y1)
                for x0, y0, x1, y1 in valid_rectangles
                if x0 < x_right and x1 > x_left
            )
            if not y_intervals:
                continue

            covered_y = 0.0
            merged_y_start, merged_y_end = y_intervals[0]

            for y_start, y_end in y_intervals[1:]:
                if y_start <= merged_y_end:
                    merged_y_end = max(merged_y_end, y_end)
                else:
                    covered_y += merged_y_end - merged_y_start
                    merged_y_start, merged_y_end = y_start, y_end

            covered_y += merged_y_end - merged_y_start
            total_area += slab_width * covered_y

        return total_area

    @staticmethod
    def _intersection_bbox(
        bbox1: BoundingBox,
        bbox2: BoundingBox,
    ) -> Optional[BoundingBox]:
        """Return the intersection of two bounding boxes, if non-empty."""
        x0 = max(bbox1.x0, bbox2.x0)
        y0 = max(bbox1.y0, bbox2.y0)
        x1 = min(bbox1.x1, bbox2.x1)
        y1 = min(bbox1.y1, bbox2.y1)

        if x1 <= x0 or y1 <= y0:
            return None

        return BoundingBox(x0, y0, x1, y1)

