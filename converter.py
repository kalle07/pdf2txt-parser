"""Main PDF conversion pipeline and multiprocessing orchestration."""

# ------------------------------------------------------------
# Standard‑library imports
# ------------------------------------------------------------
import json                # JSON encoder/decoder – used for table JSON output
import os                  # OS‑level utilities (path handling, file I/O)
import time                # Time‑stamping / elapsed‑time calculations
import logging
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
#   – ProcessPoolExecutor runs the worker pool; wait() bounds in-flight futures.
from dataclasses import dataclass   # Makes ConversionConfig & ConversionStats dataclasses
from enum import Enum               # Defines ConversionMode enum
from pathlib import Path            # Path objects for filesystem paths
from typing import Any, Callable, Dict, List, Optional, Tuple



# ------------------------------------------------------------
# Third‑party imports (the only external dependencies)
# ------------------------------------------------------------
import psutil                 # Provides cpu_count(logical=False) → physical cores
import pymupdf                # PyMuPDF – PDF parsing, page access, drawing/image extraction

# for knowledge RAG project  _>  ..resource_limits import worker_limits
from resource_limits import worker_limits

# ----------------------------------------------------------------------
# Enumerations and configuration dataclasses
# ----------------------------------------------------------------------
class ConversionMode(Enum):
    """Supported conversion modes (currently only `full_conversion` is used)."""
    FULL_CONVERSION = "full_conversion"
    POST_PROCESS_ONLY = "post_process_only"


@dataclass
class ConversionConfig:
    """Centralized configuration for PDF conversion.

    All conversion‑related thresholds and flags are gathered here so they can be
    easily shared between processes via a plain ``dict``.
    """

    save_images: bool = True
    save_drawings: bool = True
    detect_tables_with_lines: bool = True
    detect_tables_without_lines: bool = False
    min_size_px: int = 100
    max_items_per_page: int = 10

    row_tolerance: float = 0.0195   # fraction of page height (1.95 %)
    col_tolerance: float = 0.016    # fraction of page width  (1.6 %)
    cluster_merge_tolerance: float = 20.0
    bbox_padding: float = 20.0
    min_block_size_px: int = 5

    # Insert spaces between extracted words only when their horizontal gap
    # exceeds this fraction of their average word-box height.
    word_space_gap_ratio: float = 0.10

    min_items_per_cluster: int = 8
    include_small_text_blocks: bool = True

    enable_margin_check: bool = True
    margin_left: float = 0.05
    margin_right: float = 0.95
    margin_top: float = 0.06
    margin_bottom: float = 0.94

    small_text_max_chars: int = 50
    hyphen_fix_enabled: bool = True
    include_metadata: bool = True
    save_formulas: bool = True
    formula_font_name: str = "Cambria Math"
    formula_font_threshold: float = 0.50
    formula_render_scale: float = 2.0
    formula_padding: float = 5.0
    formula_cluster_merge_tolerance: float = 5.0
    
    preserve_layout: bool = False


@dataclass
class ConversionStats:
    """Accumulated statistics for a single page conversion.

    The ``to_dict()`` method filters out zero‑valued counters, making it easy
    to serialize only the meaningful metrics.
    """

    pages_processed: int = 0
    images_saved: int = 0
    images_skipped: int = 0
    drawings_saved: int = 0
    drawings_skipped_size: int = 0
    drawings_skipped_overlap: int = 0
    drawings_skipped_min_items: int = 0
    drawings_skipped_margin: int = 0
    drawings_skipped_limit: int = 0
    drawings_error: int = 0
    tables_skipped: int = 0
    tables_skipped_margin: int = 0
    tables_skipped_limit: int = 0
    hyphens_fixed: int = 0
    table_hyphens_fixed: int = 0
    word_count: int = 0
    char_count: int = 0
    formulas_saved: int = 0

    def to_dict(self) -> Dict[str, int]:
        """Return only the counters that are greater than zero."""
        return {k: v for k, v in self.__dict__.items() if v > 0}


# ----------------------------------------------------------------------
# Helper utilities
# ----------------------------------------------------------------------
def get_physical_cores() -> int:
    """Return the number of **physical** CPU cores (ignoring logical hyper‑threads).

    ``psutil.cpu_count(logical=False)`` may return ``None`` on some platforms,
    so we default to ``1`` to avoid division‑by‑zero later.
    """
    count = psutil.cpu_count(logical=False)
    return max(1, count if count else 1)


def _clean_pdf_metadata(metadata: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return JSON-friendly PDF metadata with empty values removed."""
    if not metadata:
        return {}
    return {
        str(key): value
        for key, value in metadata.items()
        if value not in (None, "")
    }


def _process_pages_worker(
    pdf_path: str,
    page_range: Tuple[int, int],
    total_pages: int,
    config_dict: Dict[str, Any],
    media_dir: str,
    pdf_filename: str,
) -> List[Tuple[int, str, Dict[str, int]]]:
    """Worker function executed in a separate process for a chunk of pages.

    It loads the PDF once, processes all pages in the chunk, then closes it.
    Returns a list of (page_num, content, stats) tuples — one per page in the chunk.
    Exceptions are handled per-page to ensure a single bad page doesn't kill the whole chunk.
    """
    from page_processor import PageProcessor

    config = ConversionConfig(**config_dict)
    results: List[Tuple[int, str, Dict[str, int]]] = []

    doc = None
    try:
        doc = pymupdf.Document(pdf_path)
        for page_num in range(page_range[0], page_range[1] + 1):
            page_stats = ConversionStats()
            
            try:
                page = doc[page_num - 1]
                processor = PageProcessor(
                    config=config,
                    pdf_filename=pdf_filename,
                    media_dir=media_dir,
                    stats=page_stats,
                    doc=doc,
                )
                page_content = processor.process(page, page_num, total_pages)
                results.append((page_num, page_content, page_stats.to_dict()))
            except Exception as page_exc:
                # Log the error for this specific page and continue to the next

                logging.error(f"Error processing page {page_num} of {pdf_filename}: {page_exc}")
                
                # Add an error entry for this specific page
                error_content = f"\n\nERROR ON PAGE {page_num}: {str(page_exc)}\n\n"
                error_stats = {
                    "pages_processed": 0,
                    "pages_failed": 1,
                    "error": str(page_exc),
                }
                results.append((page_num, error_content, error_stats))
        
        return results
    except Exception as exc:
        # This block only catches errors that happen before the loop starts
        # (e.g., file open failure) or if the loop itself crashes unexpectedly.
        # In that case, we return an error for the first page as a fallback.
        chunk_size = page_range[1] - page_range[0] + 1
        return [
            (
                page_range[0],
                f"\n\nERROR ON PAGE {page_range[0]}: {str(exc)}\n\n",
                {
                    "pages_processed": 0,
                    "pages_attempted": chunk_size,
                    "pages_failed": chunk_size,
                    "error": str(exc),
                },
            )
        ]
    finally:
        if doc is not None:
            try:
                doc.close()
            except Exception:
                logging.debug("Could not close PDF document %s cleanly.", pdf_path, exc_info=True)



def create_processing_tasks(
    pdf_files: List[Dict[str, Any]], num_cores: int
) -> List[Dict[str, Any]]:
    """Create a list of processing tasks based on file size and core count.

    * Small files (< 32 pages) get a single core each.
    * Large files are split into roughly equal chunks, each processed by a
      separate core to maximise parallelism.
    The returned ``tasks`` list is later fed to ``ProcessPoolExecutor``.
    """
    tasks: List[Dict[str, Any]] = []

    for file_info in pdf_files:
        page_count = file_info["page_count"]

        if page_count < 32:
            # Small file — process all pages in a single task.
            tasks.append(
                {
                    "type": "single_file",
                    "pdf_path": file_info["path"],
                    "pdf_key": file_info.get("result_key", file_info["filename"]),
                    "page_count": page_count,
                    "pdf_filename": file_info["filename"],
                    "cores_used": 1,
                    "page_range": (1, page_count),
                }
            )
        else:
            # Large file — split into 8-page chunks so workers stay
            # responsive and the executor can interleave files.
            chunk_size = 10
            current_page = 1
            while current_page <= page_count:
                pages_in_chunk = min(chunk_size, page_count - current_page + 1)
                tasks.append(
                    {
                        "type": "split_file",
                        "pdf_path": file_info["path"],
                        "pdf_key": file_info.get("result_key", file_info["filename"]),
                        "total_page_count": page_count,
                        "pdf_filename": file_info["filename"],
                        "cores_used": 1,
                        "page_range": (current_page, current_page + pages_in_chunk - 1),
                    }
                )
                current_page += pages_in_chunk

    return tasks


def assemble_results(
    results: List[Tuple[int, str, Dict[str, int]]],
    pdf_filename: str,
    output_file: str,
    media_dir: str,
    metadata: Optional[Dict[str, Any]] = None,
    config: Optional[ConversionConfig] = None,
) -> Dict[str, Any]:
    sorted_results = sorted(results, key=lambda x: x[0])

    total_stats = {
        "pages_processed": 0,
        "images_saved": 0,
        "drawings_saved": 0,
        "hyphens_fixed": 0,
        "table_hyphens_fixed": 0,
        "tables_skipped": 0,
        "word_count": 0,
        "char_count": 0,
        "formulas_saved": 0,
        "errors": 0,
        "pages_failed": 0,
    }

    for _, _, page_stats in sorted_results:
        if "error" in page_stats:
            failed_pages = int(page_stats.get("pages_failed", 1))
            total_stats["errors"] += failed_pages
            total_stats["pages_failed"] += failed_pages
        else:
            total_stats["pages_processed"] += page_stats.get("pages_processed", 1)
            total_stats["images_saved"] += page_stats.get("images_saved", 0)
            total_stats["drawings_saved"] += page_stats.get("drawings_saved", 0)
            total_stats["hyphens_fixed"] += page_stats.get("hyphens_fixed", 0)
            total_stats["table_hyphens_fixed"] += page_stats.get("table_hyphens_fixed", 0)
            total_stats["tables_skipped"] += page_stats.get("tables_skipped", 0)
            total_stats["word_count"] += page_stats.get("word_count", 0)
            total_stats["char_count"] += page_stats.get("char_count", 0)
            total_stats["formulas_saved"] += page_stats.get("formulas_saved", 0)

    with open(output_file, "w", encoding="utf-8") as output:
        output.write(f"PDF: {pdf_filename}\n")
        output.write(f"Media Directory: {os.path.basename(media_dir)}\n")

        # --- Configuration Status ---
        if config is not None:
            output.write(f"Hyphen Fix: {'enabled' if config.hyphen_fix_enabled else 'disabled'}\n")
            output.write(f"Image Extraction: {'enabled' if config.save_images else 'disabled'}\n")
            output.write(f"Drawing Extraction: {'enabled' if config.save_drawings else 'disabled'}\n")
            output.write(f"Formula Extraction: {'enabled' if config.save_formulas else 'disabled'}\n")
            output.write(f"Tables with lines: {'enabled' if config.detect_tables_with_lines else 'disabled'}\n")
            output.write(f"Tables without lines (text positions): {'enabled' if config.detect_tables_without_lines else 'disabled'}\n")
        # ---------------------------------------

        output.write(f"Word Count: {total_stats['word_count']}\n")
        output.write(f"Character Count: {total_stats['char_count']}\n")
        output.write(f"Failed Pages: {total_stats['pages_failed']}\n")

        # --- Conditional counts: only shown when the feature is enabled ---
        if config is None or config.save_formulas:
            output.write(f"Formulas Saved: {total_stats['formulas_saved']}\n")
        if config is None or config.save_images:
            output.write(f"Images Saved: {total_stats['images_saved']}\n")
        if config is None or config.save_drawings:
            output.write(f"Drawings Saved: {total_stats['drawings_saved']}\n")
        if config is None or config.hyphen_fix_enabled:
            output.write(f"Text Hyphens Fixed: {total_stats['hyphens_fixed']}\n")
            output.write(f"Table Hyphens Fixed: {total_stats['table_hyphens_fixed']}\n")
        # ------------------------------------------------------------------

        output.write("=" * 60 + "\n\n")

        cleaned_metadata = _clean_pdf_metadata(metadata)
        if config is None or config.include_metadata:
            if cleaned_metadata:
                output.write("PDF METADATA\n\n")
                output.write("```json\n")
                output.write(json.dumps(cleaned_metadata, indent=2, ensure_ascii=False))
                output.write("\n```\n\n")

        for _, content, _ in sorted_results:
            output.write(content)

    return total_stats




# ----------------------------------------------------------------------
# PDF Convertibility / validation Check
# ----------------------------------------------------------------------


# ----------------------------------------------------------------------
# PDF validation (single open per file)
# ----------------------------------------------------------------------

class PDFValidator:
    """Validate PDF files before they are processed.

    Each call to ``validate_file`` opens the document **once** and performs
    every check (encryption, repair, convertibility) on that single handle.
    """

    @staticmethod
    def _check_convertibility(
        doc: pymupdf.Document, max_pages: int = 10
    ) -> tuple[bool, bool, bool]:
        """Analyze the first *max_pages* pages of an already-open document."""
        total_printable_ratio = 0.0
        total_replacement = 0
        total_strange = 0
        pages_checked = 0

        for i in range(min(max_pages, doc.page_count)):
            try:
                text = doc[i].get_text("text")
            except Exception:
                text = ""

            if not text:
                printable_ratio = 0.0
            else:
                printable_chars = sum(
                    1 for ch in text if ch.isprintable() or ch in "\n\r\t"
                )
                printable_ratio = printable_chars / len(text)

            total_printable_ratio += printable_ratio
            total_replacement += text.count("\ufffd")
            total_strange += sum(
                1 for ch in text if ord(ch) < 32 and ch not in "\n\r\t"
            )
            pages_checked += 1

        if pages_checked == 0:
            return True, False, False

        avg_printable = total_printable_ratio / pages_checked
        avg_replacement = total_replacement / pages_checked
        avg_strange = total_strange / pages_checked

        return (
            avg_printable < 0.05,
            avg_replacement > 20,
            avg_strange > 200,
        )

    @staticmethod
    def _count_document_words(doc: pymupdf.Document) -> int | None:
        """Count extracted words across every page of an open PDF document.

        Return ``None`` rather than a misleading partial count if any page
        cannot be read.
        """
        from post_process import count_words

        total_words = 0
        failed_pages: list[int] = []
        for page_number in range(len(doc)):
            try:
                total_words += count_words(doc[page_number].get_text("text"))
            except Exception:
                failed_pages.append(page_number + 1)
                logging.warning(
                    "Could not count words on PDF page %s.", page_number + 1,
                    exc_info=True,
                )
        return None if failed_pages else total_words


    @staticmethod
    def validate_file(pdf_path: str) -> Dict[str, Any]:
        """Inspect a single PDF for validity, corruption, protection, and convertibility.

        The document is opened exactly once.  The returned dict contains:

        * ``filename`` – original file name
        * ``path`` – absolute path
        * ``valid`` – ``True`` if the file can be opened and is convertible
        * ``page_count`` – number of pages (``None`` if invalid)
        * ``reason`` – human-readable explanation when ``valid`` is ``False``
        * ``is_repaired`` – ``True`` if PyMuPDF repaired the file
        * ``is_protected`` – ``True`` if the file is encrypted
        * ``word_count`` – extracted word count across all pages when available
        * ``metadata`` – cleaned PDF metadata dict
        """
        filename = Path(pdf_path).name
        result: Dict[str, Any] = {
            "filename": filename,
            "path": str(pdf_path),
            "valid": False,
            "page_count": None,
            "reason": None,
            "is_repaired": False,
            "is_protected": False,
            "word_count": None,
            "metadata": {},
        }

        doc = None
        try:
            pymupdf.TOOLS.reset_mupdf_warnings()
            doc = pymupdf.open(pdf_path)

            if doc.is_encrypted:
                result["is_protected"] = True
                result["reason"] = "File is encrypted/protected"
                return result

            if doc.is_repaired:
                result["is_repaired"] = True

            pymupdf.TOOLS.mupdf_warnings(reset=True)
            result["page_count"] = len(doc)
            result["metadata"] = _clean_pdf_metadata(doc.metadata)
            # result["metadata"]["page_count"] = len(doc)

            # Convertibility check on the already-open document
            low_print, high_repl, high_ctrl = PDFValidator._check_convertibility(doc)
            if low_print or high_repl or high_ctrl:
                result["valid"] = False
                reasons = []
                if low_print:
                    reasons.append("Low printable character ratio")
                if high_repl:
                    reasons.append("High number of replacement characters (U+FFFD)")
                if high_ctrl:
                    reasons.append("High number of strange control characters")
                result["reason"] = "Likely non-convertible to text: " + ", ".join(reasons)
            else:
                result["valid"] = True

            # The parser queue displays an initial per-PDF word count. Count
            # every page, not only the first ten pages used for convertibility.
            result["word_count"] = PDFValidator._count_document_words(doc)

        except pymupdf.FileDataError as exc:
            result["reason"] = f"Corrupted file or invalid PDF structure: {exc}"
        except Exception as exc:
            result["reason"] = f"Open failed: {type(exc).__name__}: {exc}"
        finally:
            if doc is not None:
                try:
                    doc.close()
                except Exception:
                    logging.debug("Could not close validated PDF %s cleanly.", pdf_path, exc_info=True)

        return result


def validate_pdfs_parallel(
    pdf_paths: List[str],
    max_workers: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Validate multiple PDFs concurrently.

    Each file is handled by a separate worker process; the document is opened
    exactly once per file.  Results are returned in the same order as *pdf_paths*.

    Args:
        pdf_paths: Absolute paths to the PDF files.
        max_workers: Maximum concurrent processes (defaults to physical cores - 1).

    Returns:
        A list of result dicts (one per input path, same order).
    """
    if not pdf_paths:
        return []

    limits = worker_limits(
        len(pdf_paths), max_workers, memory_per_worker_mb=256, hard_max_workers=12
    )
    max_workers = max(1, int(limits["workers"]))
    max_in_flight = max(max_workers, int(limits["max_in_flight"]))

    if len(pdf_paths) <= 1 or max_workers == 1:
        return [PDFValidator.validate_file(path) for path in pdf_paths]

    results: Dict[str, Dict[str, Any]] = {}
    path_iterator = iter(pdf_paths)
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        pending: dict[Any, str] = {}
        for _ in range(max_in_flight):
            try:
                path = next(path_iterator)
            except StopIteration:
                break
            pending[executor.submit(PDFValidator.validate_file, path)] = path

        while pending:
            completed, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in completed:
                path = pending.pop(future)
                try:
                    results[path] = future.result()
                except Exception as exc:
                    results[path] = {
                        "filename": Path(path).name, "path": path, "valid": False,
                        "page_count": None,
                        "reason": f"Validation worker error: {exc}",
                        "is_repaired": False, "is_protected": False, "metadata": {},
                    }
                try:
                    next_path = next(path_iterator)
                except StopIteration:
                    continue
                pending[executor.submit(PDFValidator.validate_file, next_path)] = next_path

    return [results[path] for path in pdf_paths]



'''
class PDFCheckResult(NamedTuple):
    """Results of the PDF convertibility check."""
    low_printable_ratio: bool      # True if avg printable ratio < 80%
    high_replacement_chars: bool   # True if avg replacement chars > 20
    high_strange_control_chars: bool  # True if avg strange control chars > 200

    @property
    def is_convertible(self) -> bool:
        """True if the PDF is likely convertible to plain text."""
        return not (
            self.low_printable_ratio
            or self.high_replacement_chars
            or self.high_strange_control_chars
        )
'''

'''
def check_pdf_convertibility(
    pdf_path: str,
    max_pages: int = 10,
) -> PDFCheckResult:
    """
    Check whether a PDF is likely convertible to plain text.

    Analyzes the first `max_pages` pages and flags the PDF as non-convertible
    if any of these conditions are met:
      - Average printable character ratio < 5%
      - Average replacement characters (U+FFFD) > 20 per page
      - Average strange control characters > 200 per page

    Args:
        pdf_path: Path to the PDF file.
        max_pages: Maximum number of pages to analyze.

    Returns:
        PDFCheckResult with three boolean flags and an `is_convertible` property.
    """
    try:
        doc = pymupdf.open(pdf_path)
    except Exception:
        # If we can't even open it, it's definitely not convertible
        return PDFCheckResult(True, True, True)

    total_printable_ratio = 0.0
    total_replacement_chars = 0
    total_strange_control_chars = 0
    pages_checked = 0

    for page_number, page in enumerate(doc, start=1):
        if page_number > max_pages:
            break

        try:
            text = page.get_text("text")
        except Exception:
            # If a specific page fails to extract text, treat it as non-printable
            text = ""

        if not text:
            printable_ratio = 0.0
        else:
            printable_chars = sum(
                1 for char in text if char.isprintable() or char in "\n\r\t"
            )
            printable_ratio = printable_chars / len(text)

        replacement_chars = text.count("\ufffd")

        strange_control_chars = sum(
            1
            for char in text
            if ord(char) < 32 and char not in "\n\r\t"
        )

        total_printable_ratio += printable_ratio
        total_replacement_chars += replacement_chars
        total_strange_control_chars += strange_control_chars
        pages_checked += 1

    doc.close()

    if pages_checked == 0:
        # No pages to analyze; treat as non-convertible
        return PDFCheckResult(
            low_printable_ratio=True,
            high_replacement_chars=False,
            high_strange_control_chars=False,
        )

    average_printable_ratio = total_printable_ratio / pages_checked
    average_replacement_chars = total_replacement_chars / pages_checked
    average_strange_control_chars = total_strange_control_chars / pages_checked

    return PDFCheckResult(
        low_printable_ratio=average_printable_ratio < 0.05,
        high_replacement_chars=average_replacement_chars > 20,
        high_strange_control_chars=average_strange_control_chars > 200,
    )

'''



# ----------------------------------------------------------------------
# Page processing
# ----------------------------------------------------------------------


# ----------------------------------------------------------------------
# High‑level PDF converter (orchestrates multiprocessing)
# ----------------------------------------------------------------------
class PDFConverter:
    """Main entry point that converts a list of PDFs to plain-text files."""

    def __init__(
        self,
        config: Optional[ConversionConfig] = None,
        progress_callback: Optional[Callable] = None,
        stop_flag: Optional[Any] = None,
    ):
        self.config = config or ConversionConfig()
        self.progress_callback = progress_callback
        self.stop_flag = stop_flag

    def convert_parallel(
        self,
        pdf_files: List[str],
        output_dir: str,
        cores: int = None,
        output_in_source_dir: bool = True,
        pre_validated: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Convert many PDFs in parallel and return aggregated statistics.

        Args:
            pdf_files: Paths to the PDF files to convert.
            output_dir: Fallback output directory (unused when
                *output_in_source_dir* is True).
            cores: Number of worker processes (defaults to physical cores).
            output_in_source_dir: Write .txt and _media next to the PDF.
            pre_validated: Optional list of validation result dicts (one per
                file in *pdf_files*, same order).  When provided, the
                converter skips re-validation entirely.
        """
        if cores is None:
            cores = get_physical_cores()

        # Build the file-info list from pre-validated results (no re-open).
        if pre_validated is not None:
            valid_files = self._build_file_info_from_validation(
                pdf_files, pre_validated
            )
        else:
            # Fallback: validate sequentially (backward-compatible path)
            valid_files = self._collect_valid_files(pdf_files)


        if not valid_files:
            print("No valid PDFs found")
            return {}

        # Keep the historical stem key for ordinary collections, but use an
        # absolute-path key when distinct folders contain the same PDF stem.
        stem_counts: Dict[str, int] = {}
        for file_info in valid_files:
            stem_counts[file_info["filename"]] = stem_counts.get(file_info["filename"], 0) + 1
        for file_info in valid_files:
            file_info["result_key"] = (
                file_info["filename"] if stem_counts[file_info["filename"]] == 1
                else f"{file_info['filename']}::{Path(file_info['path']).resolve()}"
            )

        tasks = create_processing_tasks(valid_files, cores)

        limits = worker_limits( 
            len(tasks), cores, memory_per_worker_mb=512, hard_max_workers=12
        )
        effective_workers = max(1, int(limits["workers"]))
        self._max_in_flight_tasks = int(limits["max_in_flight"])
        global_stats = self._create_global_stats()
        results_by_file = self._run_tasks(tasks, output_dir, effective_workers, global_stats)

        file_info_by_key = {fi["result_key"]: fi for fi in valid_files}
        per_file_stats: Dict[str, Dict[str, int]] = {}
        for result_key, results in results_by_file.items():
            fi = file_info_by_key[result_key]
            pdf_filename = fi["filename"]
            target_dir = (
                os.path.dirname(os.path.abspath(fi["path"]))
                if output_in_source_dir else output_dir
            )
            output_file = os.path.join(target_dir, f"{pdf_filename}.txt")
            media_dir = os.path.join(target_dir, f"{pdf_filename}_media")
            file_stats = assemble_results(
                results,
                pdf_filename,
                output_file,
                media_dir,
                metadata=fi.get("metadata", {}),
                config=self.config,
            )
            file_stats["pages_expected"] = int(fi.get("page_count") or 0)
            per_file_stats[result_key] = file_stats
            self._merge_file_stats(global_stats, file_stats)

        global_stats["per_file"] = per_file_stats
        return global_stats

    def _build_file_info_from_validation(
        self,
        pdf_files: List[str],
        validation_results: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Assemble the internal file-info list from pre-computed validation
        results without re-opening any document."""
        valid_files: List[Dict[str, Any]] = []
        for path, result in zip(pdf_files, validation_results):
            if not result.get("valid"):
                continue
            valid_files.append(
                {
                    "path": path,
                    "page_count": result["page_count"],
                    "filename": Path(path).stem,
                    "metadata": result.get("metadata", {}),
                }
            )
        return valid_files


    # _collect_valid_files kept as-is for backward compatibility
    # (called only when pre_validated is None)

    def _collect_valid_files(self, pdf_files: List[str]) -> List[Dict[str, Any]]:
        """Return only those PDFs that can be opened and are not encrypted.

        Each entry contains the absolute path, page count, and a stem‑based
        filename used for output naming.
        """
        valid_files = []
        for pdf_path in pdf_files:
            result = PDFValidator.validate_file(pdf_path)
            if not result["valid"]:
                print(f"Skipping invalid file {Path(pdf_path).name}: {result['reason']}")
                continue

            valid_files.append(
                {
                    "path": pdf_path,
                    "page_count": result["page_count"],
                    "filename": Path(pdf_path).stem,
                    "metadata": result.get("metadata", {}),
                }
            )
        return valid_files


    def _create_global_stats(self) -> Dict[str, int]:
        """Initialize a dict that will collect aggregates across all files."""
        return {
            "files_processed": 0,
            "total_pages": 0,
            "images_saved": 0,
            "drawings_saved": 0,
            "hyphens_fixed": 0,
            "table_hyphens_fixed": 0,
            "word_count": 0,
            "char_count": 0,
            "formulas_saved": 0,
            "errors": 0,
            "pages_failed": 0,
        }

    def _run_tasks(
        self,
        tasks: List[Dict[str, Any]],
        output_dir: str,
        cores: int,
        global_stats: Dict[str, int],
    ) -> Dict[str, List[Tuple[int, str, Dict]]]:
        """Run page chunks with a bounded submission window and cooperative stop."""
        config_dict = {k: v for k, v in self.config.__dict__.items()}
        future_to_task: Dict[Any, Dict[str, Any]] = {}
        results_by_file: Dict[str, List[Tuple[int, str, Dict]]] = {}
        total_pages = sum(
            task["page_range"][1] - task["page_range"][0] + 1 for task in tasks
        )
        task_iterator = iter(tasks)
        max_in_flight = min(
            len(tasks), max(cores, int(getattr(self, "_max_in_flight_tasks", cores * 2)))
        )

        def submit_next(executor: ProcessPoolExecutor) -> bool:
            if self.stop_flag is not None and self.stop_flag.is_set():
                return False
            try:
                task = next(task_iterator)
            except StopIteration:
                return False
            pdf_path = task["pdf_path"]
            pdf_filename = task["pdf_filename"]
            page_range = task["page_range"]
            total_pages_this = task.get("total_page_count", page_range[1])
            media_dir = os.path.join(
                os.path.dirname(os.path.abspath(pdf_path)), f"{pdf_filename}_media"
            )
            future = executor.submit(
                _process_pages_worker, pdf_path, page_range, total_pages_this,
                config_dict, media_dir, pdf_filename,
            )
            future_to_task[future] = {
                "pdf_filename": pdf_filename,
                "pdf_key": task.get("pdf_key", pdf_filename),
                "pdf_path": pdf_path,
                "page_range": page_range,
                "expected_pages": page_range[1] - page_range[0] + 1,
                "file_total_pages": int(
                    task.get("total_page_count", task.get("page_count", page_range[1]))
                ),
            }
            return True

        pages_done_by_file: Dict[str, int] = {}
        imgs_by_file: Dict[str, int] = {}
        dws_by_file: Dict[str, int] = {}
        formulas_by_file: Dict[str, int] = {}
        cancelled = False

        with ProcessPoolExecutor(max_workers=cores) as executor:
            for _ in range(max_in_flight):
                if not submit_next(executor):
                    break

            while future_to_task:
                if not cancelled and self.stop_flag is not None and self.stop_flag.is_set():
                    cancelled = True
                    for pending in future_to_task:
                        pending.cancel()
                completed, _ = wait(future_to_task, return_when=FIRST_COMPLETED)
                for future in completed:
                    task_info = future_to_task.pop(future)
                    if future.cancelled():
                        continue
                    try:
                        chunk_results = future.result()
                        filename = task_info["pdf_filename"]
                        result_key = task_info["pdf_key"]
                        file_results = results_by_file.setdefault(result_key, [])
                        for page_num, content, stats in chunk_results:
                            file_results.append((page_num, content, stats))
                            try:
                                result_pages = max(1, int(stats.get("pages_attempted", 1)))
                            except (TypeError, ValueError):
                                result_pages = 1
                            pages_done_by_file[result_key] = (
                                pages_done_by_file.get(result_key, 0) + result_pages
                            )
                            imgs_by_file[result_key] = (
                                imgs_by_file.get(result_key, 0) + stats.get("images_saved", 0)
                            )
                            dws_by_file[result_key] = (
                                dws_by_file.get(result_key, 0) + stats.get("drawings_saved", 0)
                            )
                            formulas_by_file[result_key] = (
                                formulas_by_file.get(result_key, 0) + stats.get("formulas_saved", 0)
                            )
                            if self.progress_callback:
                                self.progress_callback(
                                    pdf_filename=filename,
                                    pdf_path=task_info["pdf_path"],
                                    pages_done=pages_done_by_file[result_key],
                                    total_pages=task_info["file_total_pages"],
                                    images_saved=imgs_by_file[result_key],
                                    drawings_saved=dws_by_file[result_key],
                                    formulas_saved=formulas_by_file[result_key],
                                )
                    except Exception as exc:
                        failed_pages = int(task_info.get("expected_pages", 1))
                        page_start = int(task_info["page_range"][0])
                        result_key = task_info["pdf_key"]
                        logging.error(
                            "Error processing PDF pages %s: %s", task_info["page_range"], exc
                        )
                        results_by_file.setdefault(result_key, []).append((
                            page_start,
                            f"\n\nERROR PROCESSING PAGES {task_info['page_range']}: {exc}\n\n",
                            {"error": str(exc), "pages_failed": failed_pages},
                        ))

                if not cancelled:
                    while len(future_to_task) < max_in_flight and submit_next(executor):
                        pass

        return results_by_file

    def _merge_file_stats(self, global_stats: Dict[str, int], file_stats: Dict[str, int]) -> None:
        """Update the aggregated stats with per‑file counters."""
        global_stats["files_processed"] += 1
        global_stats["total_pages"] += file_stats["pages_processed"]
        global_stats["images_saved"] += file_stats["images_saved"]
        global_stats["drawings_saved"] += file_stats["drawings_saved"]
        global_stats["hyphens_fixed"] += file_stats["hyphens_fixed"]
        global_stats["table_hyphens_fixed"] += file_stats["table_hyphens_fixed"]
        global_stats["word_count"] += file_stats["word_count"]
        global_stats["char_count"] += file_stats["char_count"]
        global_stats["formulas_saved"] += file_stats["formulas_saved"]
        global_stats["errors"] += file_stats["errors"]
        global_stats["pages_failed"] += file_stats.get("pages_failed", 0)

    def _clear_media_folders(
        self,
        valid_files: List[Dict[str, Any]],
        output_in_source_dir: bool,
        output_dir: str,
    ) -> None:
        """Previously this cleared stale media-folder contents before a new
        conversion. That behaviour was removed: old images and drawings must
        never be deleted. New assets are written into the existing media
        folder and naturally overwrite files with the same name; files that
        are not regenerated are left untouched.

        Kept as an empty stub so the call site in ``convert_parallel`` does
        not need to change.
        """
        pass


# ----------------------------------------------------------------------
# Configuration factory and CLI entry point
# ----------------------------------------------------------------------
def build_default_config(
    no_images: bool = False,
    no_drawings: bool = False,
    no_hyphen_fix: bool = True,
    include_metadata: bool = True,
    no_formulas: bool = False,
    preserve_layout: bool = False,
    tables_with_lines: bool = True,
    tables_without_lines: bool = False,
) -> ConversionConfig:

    """Create a sensible default ``ConversionConfig`` for command‑line use.

    Parameters
    ----------
    no_images, no_drawings, no_hyphen_fix, no_formulas : bool
        When ``True`` the corresponding extraction/cleanup step is disabled.
    include_metadata : bool
        When ``True`` PDF document metadata is written once at the top of
        each output file.
    tables_with_lines : bool
        Independently enable the existing vector-line table detector.
    tables_without_lines : bool
        Independently enable text-position table detection.
    """
    return ConversionConfig(
        save_images=not no_images,
        save_drawings=not no_drawings,
        detect_tables_with_lines=tables_with_lines,
        detect_tables_without_lines=tables_without_lines,
        min_size_px=100,
        bbox_padding=20.0,
        row_tolerance=0.0195,
        col_tolerance=0.016,
        cluster_merge_tolerance=25.0,
        max_items_per_page=10,
        min_items_per_cluster=10,
        include_small_text_blocks=True,
        small_text_max_chars=50,
        enable_margin_check=True,
        hyphen_fix_enabled=not no_hyphen_fix,
        include_metadata=include_metadata,
        preserve_layout=preserve_layout,
    )



def run_full_conversion(
    pdf_files: List[str],
    output_folder: str,
    cores: int,
    config: ConversionConfig,
) -> Dict[str, Any]:
    """Run the conversion pipeline and print a timing summary.

    This function is typically used by a CLI wrapper; it measures elapsed time,
    pages processed, and pages‑per‑second, then returns the global stats dict.
    """
    start_time = time.time()
    converter = PDFConverter(config)
    global_stats = converter.convert_parallel(pdf_files, output_folder, cores)
    elapsed_time = time.time() - start_time

    pages = global_stats.get("total_pages", 0)
    pages_per_second = pages / elapsed_time if elapsed_time > 0 else 0
    print(f"Total Elapsed Time: {elapsed_time:.2f} seconds")
    print(f"Pages Processed: {pages}")
    print(f"Pages per Second: {pages_per_second:.2f}")
    return global_stats


def __getattr__(name: str) -> Any:
    """Preserve the former ``converter.PageProcessor`` import path lazily."""
    if name == "PageProcessor":
        from page_processor import PageProcessor

        return PageProcessor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
