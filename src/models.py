from __future__ import annotations

from pydantic import BaseModel, Field


class TableModel(BaseModel):
    caption: str | None = None
    columns: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    markdown: str = ""

class ImageModel(BaseModel):
    bbox_xyxy: list[int] = Field(default_factory=list)
    kind: str = ""
    description: str = ""

class PageModel(BaseModel):
    page_number: int
    heading: str | None = ""
    body_markdown: str = ""
    tables: list[TableModel] = Field(default_factory=list)
    images: list[ImageModel] = Field(default_factory=list)
    extraction_error: str | None = None

class Document(BaseModel):
    title: str
    pages: list[Page]