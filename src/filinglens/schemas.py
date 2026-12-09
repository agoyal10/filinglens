"""Pydantic models shared across ingestion, retrieval, agents and the API."""
from typing import Literal

from pydantic import BaseModel, Field


class TableRow(BaseModel):
    """One numeric cell of a financial table, with everything needed to cite it."""
    doc_id: str
    ticker: str
    fiscal_year: int  # fiscal year of the filing the table came from
    table_id: str
    page: int
    item: str
    table_title: str
    section: str
    line_item: str
    column: str
    period_year: int | None  # year in the column header (a 10-K shows 2-3 years side by side)
    value: float
    unit: str
    raw: str


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    ticker: str
    fiscal_year: int
    item: str
    page: int
    kind: Literal["text", "table"]
    text: str
    table_id: str | None = None


class Citation(BaseModel):
    doc_id: str = Field(description="Filing id, e.g. AAPL_FY2024")
    page: int
    table_id: str | None = None


class Answer(BaseModel):
    """Structured answer every approach returns, so evaluation is identical across approaches."""
    answer: str = Field(description="Short answer for the user, with figures and units")
    value: float | None = Field(default=None, description="The single headline number, if the question asks for one")
    unit: str | None = Field(default=None, description="Unit of value: USD_millions, USD, percent, USD_per_share, ratio")
    citations: list[Citation] = Field(default_factory=list)
    found: bool = Field(default=True, description="False when the filings do not contain the evidence")
