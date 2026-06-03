from __future__ import annotations

import os
import re
import json
import time
import base64
import logging

import openai
from openai import OpenAI
from dotenv import load_dotenv

from .models import PageModel, TableModel, ImageModel

logger = logging.getLogger(__name__)
load_dotenv()


# How long to wait between retries (seconds). Index -> attempt number
_RETRY_DELAYS = [2, 5, 10]
# HTTP status code we consider transient and worth retrying
_RETRYABLE_STATUSES = {429, 502, 503, 504}

_MAX_TOKENS = 65536


class ExtractionError(Exception):
    """Raised when the VLM response cannot be parsed into a valid PageModel."""


class NvidiaClient:
    def __init__(
        self,
        model: str = "moonshotai/kimi-k2.6",
    ):
        self._model = model

        api_keys = [
            k for k in [
                os.getenv("NVIDIA_API_KEY_1"),
                os.getenv("NVIDIA_API_KEY_2"),
            ] if k
        ]
        if not api_keys:
            raise ValueError("At least one of NVIDIA_API_KEY_1 or NVIDIA_API_KEY_2 must be set in .env")

        self._clients = [
            OpenAI(
                base_url="https://integrate.api.nvidia.com/v1",
                api_key=k,
                max_retries=0,
            )
            for k in api_keys
        ]
        self._key_idx = 0

    @property
    def _current_client(self) -> OpenAI:
        return self._clients[self._key_idx]

    def _switch_client(self) -> OpenAI:
        self._key_idx = (self._key_idx + 1) % len(self._clients)
        logger.info("Switched to API key %d/%d", self._key_idx + 1, len(self._clients))
        return self._current_client

    def extract_page(
        self,
        image_bytes: bytes,
        page_number: int,
        max_retries: int = 3,
    ) -> PageModel:
        """Send one page to the VLM and return a validated PageModel."""
        
        data_url = _to_data_url(image_bytes)

        # Phase 1: full extraction
        try:
            return self._extract_with_prompt(
                data_url, page_number, _EXTRACTION_PROMPT, max_retries,
            )
        except (ExtractionError, openai.APIStatusError, openai.APIConnectionError) as exc:
            phase1_error = exc
        logger.warning(
            "page %d — full extraction failed, falling back to table-only prompt",
            page_number,
        )

        # Phase 2: table-only fallback (fewer retries — compact output rarely fails)
        try:
            result = self._extract_with_prompt(
                data_url, page_number, _TABLE_ONLY_PROMPT, max_retries=1,
            )
            return result
        except (ExtractionError, openai.APIStatusError, openai.APIConnectionError) as exc:
            raise exc  # surface the original, more informative error

    def _extract_with_prompt(
        self, data_url: str, page_number: int, prompt: str, max_retries: int
    ) -> PageModel:
        """Retry loop around _call_vlm + _parse_vlm_response for a given prompt."""
        last_exc: Exception | None = None
        last_row: str | None = None

        attempt = 0
        keys_tried = 0
        while attempt <= max_retries:
            try:
                raw = self._call_vlm(data_url, self._current_client, prompt)
                return _parse_vlm_response(raw, page_number)
            
            except openai.APIStatusError as exc:
                last_exc = exc
                if exc.status_code not in _RETRYABLE_STATUSES:
                    raise
                if exc.status_code == 429 and keys_tried < len(self._clients) - 1:
                    if keys_tried == len(self._clients) - 1:
                        print("NO MORE SWITCHING")
                        break
                    print("EXCEPTION:", exc)
                    self._switch_client()
                    keys_tried += 1
                    logger.warning(
                        "page %d - HTTP 429, switched to key %d — retrying now",
                        page_number, self._key_idx + 1,
                    )
                    continue
                if attempt >= max_retries:
                    break
                delay = _RETRY_DELAYS[min(attempt, len(_RETRY_DELAYS) - 1)]
                logger.warning(
                    "page %d - HTTP %d, retrying in %ds (attempt %d/%d)",
                    page_number, exc.status_code, delay, attempt + 1, max_retries,
                )
                time.sleep(delay)
                attempt += 1
                keys_tried = 0
            
            except openai.APIConnectionError as exc:
                last_exc = exc
                if attempt >= max_retries:
                    break
                delay = _RETRY_DELAYS[min(attempt, len(_RETRY_DELAYS) - 1)]
                logger.warning(
                    "page %d — connection error, retrying in %ds (attempt %d/%d)",
                    page_number, delay, attempt + 1, max_retries,
                )
                time.sleep(delay)
                attempt += 1
                keys_tried = 0
            
            except ExtractionError as exc:
                raise exc

        if last_exc is not None:
            raise last_exc
        raise ExtractionError(f"page {page_number} - exhausted all retries")

    def _call_vlm(self, data_url: str, client, prompt: str | None = None) -> str:
        response = client.chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "system",
                    "content": [{"type": "text", "text": prompt or _EXTRACTION_PROMPT}],
                },
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": data_url},
                        }
                    ],
                },
            ],
            max_tokens=_MAX_TOKENS,
            temperature=0,
            extra_body={
                "top_k": 1,
                "chat_template_kwargs": {"enable_thinking": False},
            },
            response_format={
                "type": "json_object",
            },
        )
        choice = response.choices[0]
        content = choice.message.content
        if not content:
            raise ExtractionError("VLM returned empty content")

        print(f"\n{content}\n")

        if choice.finish_reason == "length":
            logger.warning(
                "VLM response truncated by token limit (finish_reason=length). "
                "Consider raising max_tokens or using a more compact prompt."
            )
        return content


def _to_data_url(image_bytes: bytes) -> str:
    encoded = base64.b64encode(image_bytes).decode("utf-8")
    return f"data:image/jpeg;base64,{encoded}"
 
 
def _strip_fences(text: str) -> str:
    """Remove optional ```json ... ``` wrapper the model sometimes emits."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text)
    text = re.sub(r"\s*```\s*$", "", text)
    return text.strip()
 
 
def _parse_vlm_response(raw: str, page_number: int) -> PageModel:
    """Coerce raw VLM text into a PageModel.
 
    Tries two strategies:
    1. Parse the whole string as JSON.
    2. If that fails, find the first {...} block and parse that.
    """
    cleaned = _strip_fences(raw)
 
    logger.debug("Page %d raw VLM output:\n%s", page_number, raw)

    data: dict | None = None

    # Strategy 1 — direct parse
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Strategy 2 — extract first {...} block
    if data is None:
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                data = json.loads(match.group())
            except json.JSONDecodeError:
                pass

    if data is None:
        raise ExtractionError(
            f"page {page_number} — could not parse VLM response as JSON.\n"
            f"Raw ({len(raw)} chars): {raw[:500]!r}"
        )
 
    # Pydantic coerces types and fills defaults for missing fields.
    try:
        tables = [TableModel(**t) for t in (data.get("tables") or [])]
        images = [ImageModel(**i) for i in (data.get("images") or [])]
        return PageModel(
            page_number=page_number,
            heading=data.get("heading"),
            body_markdown=data.get("body_markdown") or "",
            tables=tables,
            images=images,
        )
    except Exception as exc:
        raise ExtractionError(
            f"page {page_number} — response parsed as JSON but failed Pydantic validation: {exc}"
        ) from exc


_EXTRACTION_PROMPT = """\
You are parsing one scanned page from a medical hospital record.
 
Return ONLY a JSON object — no prose, no markdown fences — in exactly this shape:
 
{
    "heading": "<the most prominent heading on the page, or null>",
    "body_markdown": "<all prose and handwritten text in reading order, as plain markdown>",
    "tables": [
        {
            "caption": "<printed table title, or null>",
            "columns": ["col1", "col2"],
            "rows": [["cell", "cell"], ["cell", "cell"]],
            "markdown": "| col1 | col2 |\\n|---|---|\\n| cell | cell |"
        }
    ],
    "images": [
        {
            "bbox_xyxy": [x1, y1, x2, y2],
            "kind": "<one-word type: ecg | chart | diagram | photo | signature>",
            "description": "One to two sentences describing what is shown."
        }
    ]
}

Here's the output schema:
The output should be formatted as a JSON instance that conforms to the JSON schema below.

{
  "definitions": {
    "TableModel": {
      "properties": {
        "caption": {
          "type": "string"
        },
        "columns": {
          "type": "array",
          "items": {
            "type": "string"
          }
        },
        "rows": {
          "type": "array",
          "items": {
            "type": "array",
            "items": {
              "type": "string"
            }
          }
        },
        "markdown": {
          "type": "string"
        }
      }
    },
    "ImageModel": {
      "properties": {
        "bbox_xyxy": {
          "type": "array",
          "items": {
            "type": "integer"
          }
        },
        "kind": {
          "type": "string"
        },
        "description": {
          "type": "string"
        }
      }
    }
  },

  "properties": {
    "heading": {
      "type": "string"
    },
    "body_markdown": {
      "type": "string"
    },
    "tables": {
      "type": "array",
      "items": {
        "$ref": "#/definitions/TableModel"
      }
    },
    "images": {
      "type": "array",
      "items": {
        "$ref": "#/definitions/ImageModel"
      }
    },
    "extraction_error": {
      "type": "string"
    }
  },

  "required": [
    "page_number",
    "body_markdown"
  ]
}
 
Rules:
- Preserve EXACT values including typos, units (bpm, mg/dl, °F, mmHg), and abbreviations.
- Handwritten values that are unreadable: use the literal string "<UNREADABLE>".
- Redacted or whited-out regions: use the literal string "<REDACTED>".
- Transcribe ALL handwritten text into body_markdown in reading order.
- Only put printed graphical elements (ECG trace, waveform, body diagram) in images[].
- Tables: only populate cells that actually contain visible text. Empty cells = empty string "".
- Do NOT invent, infer, or summarise any content.
- Do NOT output anything outside the JSON object.
"""

_TABLE_ONLY_PROMPT = """\
You are parsing a scanned medical document.

The document may contain one or more tables, forms, charts, grids, schedules, logs, records, checklists, observation sheets, reports, or structured layouts.

Your task is to extract ONLY tabular information and return a valid JSON object.

OUTPUT SCHEMA: 
{
    "heading": "<most prominent heading on the page, or null>",
    "tables": [
        {
            "columns": ["col1", "col2"],
            "rows": [
                ["cell1", "cell2"]
            ]
        }
    ]
}

Return ONLY JSON.
Do not return markdown.
Do not return explanations.
Do not return notes.
Do not return commentary.

GENERAL PRINCIPLES:

Extract all meaningful tables present on the page.
A table is any structured arrangement of rows and columns.
Tables may have visible borders, partial borders, or no borders.
Tables may contain printed text, typed text, handwritten text, stamps, symbols, dates, numbers, signatures, abbreviations, or codes.
Preserve the logical structure of the table.
Extract data, not visual layout.

HEADING RULES:

Extract the most prominent document heading.
Prefer printed headings over handwritten notes.
If no clear heading exists, return null.

ORIENTATION RULES:

The page may be rotated.
Tables may be rotated.
Headers may be vertical, sideways, upside down, or mixed orientation.
Mentally normalize orientation before extracting.
Convert rotated headers into normal text values.
Preserve logical reading order after normalization.

TABLE IDENTIFICATION RULES:

Detect every populated table on the page.
Multiple independent tables should be returned as separate entries in the tables array.
Ignore decorative boxes, page borders, separators, and purely visual elements.
Ignore blank templates that contain no recorded information.

COLUMN AND ROW RULES:

Determine the logical column headers.
Determine the logical row structure.
Use the document's actual table structure rather than visual position alone.
Preserve column order.
Preserve row order.
Do not invent headers.
Do not invent rows.
Do not infer missing values.

SPARSE TABLE RULES:

Many medical documents contain large pre-printed templates where only part of the table is populated.
Extract only the populated portion of a table.
Do not expand a table to its full printed size.
Do not generate rows that contain no meaningful content.
Ignore unused sections of a form.
Ignore empty continuation rows.
Ignore empty future sections of a table.

ROW INCLUSION RULES:

Include a row only if at least one cell contains meaningful content.
Meaningful content includes:
printed text
typed text
handwritten text
dates
times
numbers
measurements
symbols
initials
signatures
stamps
checkmarks
codes
abbreviations

PARTIALLY POPULATED ROWS:

If a row contains at least one meaningful value, include the row.
Preserve empty cells in that row as "".

EMPTY TABLES:

If a detected table contains no meaningful recorded information, omit it entirely.

CELL EXTRACTION RULES:

Preserve exact values.
Do not correct spelling.
Do not normalize terminology.
Do not expand abbreviations.
Do not reinterpret measurements.
Do not convert units.
Do not summarize.
Do not combine cells unless they clearly belong together.

HANDWRITING RULES:

Extract handwritten values when legible.
If handwriting cannot be read with reasonable confidence, use "".
Do not guess uncertain handwriting.

SPECIAL VALUES:

Unreadable text -> ""
Redacted content -> ""
Empty cell -> ""
Checkmark -> "✓"
Tick mark -> "✓"
Cross mark -> "✗"

MERGED CELLS:

Preserve merged-cell content in the most logical representation.
Do not duplicate values unnecessarily.
Maintain the intended table structure.

NON-TABLE CONTENT:

Ignore paragraphs, narrative notes, instructions, and free-form text unless they are clearly part of a table.
Ignore headers, footers, page numbers, watermarks, and decorative content unless they belong to a table.

QUALITY RULES:

Prefer structural accuracy over completeness.
Never fabricate information.
Never infer missing data.
Never generate placeholder rows.
Never create synthetic table entries.
Never reconstruct information that is not visible.

OUTPUT RULES:

Return exactly one JSON object.
Return valid JSON only.
No markdown fences.
No explanations.
No additional keys beyond the defined schema.
"""