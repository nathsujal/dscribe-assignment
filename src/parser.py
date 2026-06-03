from __future__ import annotations
 
import json
import logging
import time
from pathlib import Path
 
import cv2
import fitz
import numpy as np
 
from openai import APIStatusError, APIConnectionError
from src.nvidia_client import ExtractionError, NvidiaClient
from src.models import PageModel
 
logger = logging.getLogger(__name__)


# NVIDIA NIM free tier: 40 requests/min
_MIN_SECONDS_BETWEEN_CALLS: float = 1.6

def parse(pdf_path: Path, nvidia_client: NvidiaClient, cache_dir: Path | None = None) -> list[PageModel]:
    pdf_path = pdf_path.resolve()
    cache_dir = (cache_dir or pdf_path.parent / ".cache").resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
 
    cache_path = cache_dir / f"{pdf_path.stem}.json"
    cache = _load_cache(cache_path)
 
    doc = fitz.open(pdf_path)
    total_pages = len(doc)
    results: list[PageModel] = []
    last_api_call_at: float = 0.0
 
    logger.info("PDF has %d pages — cache has %d entries", total_pages, len(cache))
 
    for page_index, fitz_page in enumerate(doc, start=1):
        logger.info(f"Parsing {page_index}")
        cache_key = str(page_index)
 
        # Resume: page already in cache
        if cache_key in cache:
            cached = PageModel(**cache[cache_key])
            if cached.extraction_error:
                logger.info(f"page {page_index} - cached with extraction_error, re-trying")
            else:
                logger.info("page %d — loaded from cache", page_index)
                results.append(PageModel(**cache[cache_key]))
                continue
 
        # Render
        pix = _render_pix(fitz_page)
 
        if _is_blank(pix):
            logger.info("page %d — blank, skipping", page_index)
            continue
 
        image_bytes = pix.tobytes("jpg")
 
        # Rate-limit guard
        elapsed = time.monotonic() - last_api_call_at
        gap_needed = _MIN_SECONDS_BETWEEN_CALLS - elapsed
        if gap_needed > 0:
            logger.info("page %d — sleeping %.2fs for rate limit", page_index, gap_needed)
            time.sleep(gap_needed)
 
        # Extract
        logger.info("page %d / %d — sending to VLM", page_index, total_pages)
        page_model: PageModel

        try:
            page_model = nvidia_client.extract_page(image_bytes, page_number=page_index)
        except (ExtractionError, APIStatusError, APIConnectionError) as exc:
            logger.error("page %d — extraction failed: %s", page_index, exc)
            page_model = PageModel(
                page_number=page_index,
                extraction_error=str(exc),
            )
            # Write raw output to sidecar debug file
            err_text = str(exc)
            if "Raw (" in err_text:
                debug_path = cache_dir / f"{pdf_path.stem}-page{page_index:03d}-raw.txt"
                try:
                    with debug_path.open("w", encoding="utf-8") as fh:
                        fh.write(err_text)
                except OSError:
                    pass
        finally:
            last_api_call_at = time.monotonic()
 
        # Persist to cache immediately
        cache[cache_key] = page_model.model_dump()
        _save_cache(cache_path, cache)
        logger.info("page %d — cached", page_index)
 
        results.append(page_model)
 
    doc.close()
    results.sort(key=lambda p: p.page_number)
    logger.info("Parsing complete — %d pages returned", len(results))
    return results


def _load_cache(path: Path) -> dict[str, dict]:
    """Return existing cache dict, or empty dict if none exists."""
    if path.exists():
        try:
            with path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)
            logger.info("Loaded cache from %s (%d entries)", path, len(data))
            return data
        except (json.JSONDecodeError, OSError) as exc:
            logger.warning("Cache at %s is corrupt, starting fresh: %s", path, exc)
    return {}
 
 
def _save_cache(path: Path, cache: dict[str, dict]) -> None:
    """Atomically write cache to disk (write tmp → rename)."""
    tmp = path.with_suffix(".tmp")
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(cache, fh, ensure_ascii=False, indent=2)
        tmp.replace(path)
    except OSError as exc:
        logger.error("Failed to write cache to %s: %s", path, exc)


def _render_pix(page: fitz.Page, dpi: int = 100) -> fitz.Pixmap:
    zoom = dpi / 72
    pix = page.get_pixmap(
        matrix=fitz.Matrix(zoom, zoom),
        alpha=False
    )
    return pix

def _is_blank(pix: fitz.Pixmap, threshold: float = 0.99) -> bool:
    image = np.frombuffer(
        pix.samples,
        dtype=np.uint8,
    ).reshape(
        pix.height,
        pix.width,
        pix.n,
    )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_RGB2GRAY,
    )

    white_ratio = np.mean(gray > 245)

    return white_ratio > threshold