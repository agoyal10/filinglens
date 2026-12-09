"""Parse 10-K HTML into ordered blocks (text paragraphs and tables) with page and Item labels,
and turn every financial table into typed rows.

Why this matters: a fixed-size text splitter separates a number from its row label and its
year column. Here each table value is stored with its label, period, unit, page and table id.

Run:  uv run python -m filinglens.ingest.parse
"""
import json
import re
from dataclasses import asdict, dataclass, field

from lxml import html as lxml_html

from filinglens.config import PROCESSED, RAW
from filinglens.schemas import TableRow

ITEM_RE = re.compile(r"^item\s*(\d{1,2}[a-c]?)\s*[.:—-]", re.I)
YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
NUM_RE = re.compile(r"^\(?-?\$?\s*\(?\d[\d,]*(\.\d+)?\)?%?$")
DASH = {"—", "–", "-", "‒", "―"}
UNIT_RE = re.compile(r"in (millions|thousands|billions)", re.I)
BLOCK_TAGS = {"div", "p", "li", "h1", "h2", "h3", "h4", "h5", "h6"}

ITEM_NAMES = {
    "1": "Business", "1A": "Risk Factors", "1B": "Unresolved Staff Comments", "1C": "Cybersecurity",
    "2": "Properties", "3": "Legal Proceedings", "4": "Mine Safety Disclosures",
    "5": "Market for Common Equity", "6": "Reserved", "7": "MD&A",
    "7A": "Market Risk", "8": "Financial Statements", "9": "Changes in Accountants",
    "9A": "Controls and Procedures", "9B": "Other Information", "9C": "Foreign Jurisdictions",
    "10": "Directors and Officers", "11": "Executive Compensation", "12": "Security Ownership",
    "13": "Relationships", "14": "Accountant Fees", "15": "Exhibits", "16": "Form 10-K Summary",
}


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


@dataclass
class Block:
    doc_id: str
    ticker: str
    fiscal_year: int
    page: int
    item: str
    kind: str  # "text" | "table"
    text: str
    table_id: str | None = None
    title: str | None = None
    rows: list[list[str]] = field(default_factory=list)


def _is_hidden(el) -> bool:
    style = (el.get("style") or "").replace(" ", "").lower()
    return "display:none" in style


def _page_break(el) -> bool:
    style = (el.get("style") or "").replace(" ", "").lower()
    return "page-break-after:always" in style or "page-break-before:always" in style or "break-before:page" in style


def _row_tokens(tr) -> list[str]:
    """Cell texts of one table row, with '$', ')' and '%' fragments merged into their numbers."""
    raw = [clean(td.text_content()) for td in tr.xpath("./td|./th")]
    raw = [t for t in raw if t]
    out: list[str] = []
    for tok in raw:
        if out and tok in {")", "%", "%)", ")%"}:
            out[-1] += tok
        elif out and out[-1] in {"$", "($", "(", "$("}:
            out[-1] = (out[-1] + tok).replace("$", "").replace(" ", "")
            if out[-1].startswith("(") and not out[-1].endswith(")") and tok.endswith(")") is False:
                pass
        else:
            out.append(tok)
    return [t.replace("$", "").strip() if NUM_RE.match(t.replace("$", "").replace(" ", "")) else t for t in out]


def parse_number(tok: str) -> float | None:
    t = tok.replace("$", "").replace(",", "").replace(" ", "")
    if t in DASH or t == "":
        return 0.0 if t in DASH else None
    neg = t.startswith("(") or t.endswith(")") or t.startswith("-")
    t = t.strip("()-%")
    try:
        v = float(t)
    except ValueError:
        return None
    return -v if neg else v


def _is_numeric(tok: str) -> bool:
    t = tok.replace(" ", "")
    return t in DASH or bool(NUM_RE.match(t))


def iter_blocks(path, ticker: str, fiscal_year: int):
    doc = lxml_html.parse(str(path)).getroot()
    body = doc.find("body") if doc.find("body") is not None else doc
    state = {"page": 1, "item": "COVER", "tables": 0, "last_text": []}
    doc_id = f"{ticker}_FY{fiscal_year}"

    def walk(el):
        tag = el.tag if isinstance(el.tag, str) else ""
        tag = tag.split("}")[-1].lower()
        if tag in {"script", "style"} or _is_hidden(el) or tag == "header":
            return
        if tag == "hr" or _page_break(el):
            if tag == "hr":
                state["page"] += 1
                return
        if tag == "table":
            rows = [_row_tokens(tr) for tr in el.xpath(".//tr")]
            rows = [r for r in rows if r]
            if not rows:
                return
            flat = " ".join(" ".join(r) for r in rows)
            # Tables used purely for layout (one text cell) are treated as text.
            if len(rows) <= 1 and not any(_is_numeric(t) for t in rows[0]):
                emit_text(flat)
                return
            state["tables"] += 1
            # Statement names ("CONSOLIDATED STATEMENTS OF OPERATIONS") usually sit two or three short
            # lines above the table, above a "(In millions...)" line, so keep the recent short lines.
            title = " | ".join(t for t in state["last_text"] if len(t) < 250) or None
            yield_list.append(Block(doc_id, ticker, fiscal_year, state["page"], state["item"], "table",
                                    flat, f"{doc_id}_T{state['tables']:03d}", title, rows))
            if _page_break(el):
                state["page"] += 1
            return
        children = [c for c in el if isinstance(c.tag, str)]
        has_block_child = any((c.tag.split("}")[-1].lower() in BLOCK_TAGS | {"table"}) for c in children)
        if tag in BLOCK_TAGS and not has_block_child:
            emit_text(clean(el.text_content()))
        else:
            for c in children:
                walk(c)
        if _page_break(el):
            state["page"] += 1

    def emit_text(text: str):
        if not text:
            return
        m = ITEM_RE.match(text)
        if m and len(text) < 300:
            state["item"] = m.group(1).upper()
        state["last_text"] = (state["last_text"] + [text])[-3:]
        yield_list.append(Block(doc_id, ticker, fiscal_year, state["page"], state["item"], "text", text))

    yield_list: list[Block] = []
    walk(body)
    return yield_list


def _unit_for(block: Block, context: list[str]) -> str:
    hay = " ".join([block.text[:400], block.title or ""] + context)
    m = UNIT_RE.search(hay)
    return {"millions": "USD_millions", "thousands": "USD_thousands", "billions": "USD_billions"}[m.group(1).lower()] if m else "unknown"


def table_rows(block: Block, context: list[str]) -> list[TableRow]:
    """Turn a table block into typed rows: (line item, column label, period year, value)."""
    unit = _unit_for(block, context)
    headers: list[list[str]] = []
    out: list[TableRow] = []
    section = ""
    seen_data = False
    for r in block.rows:
        nums = [t for t in r if _is_numeric(t)]
        # A row whose only numbers are bare years ("2024 2023 2022") is a header, even when it
        # starts with a text cell like "(In millions, except per share amounts)".
        if nums and all(YEAR_RE.fullmatch(t.strip()) for t in nums):
            headers = headers + [r] if not seen_data else [r]
            seen_data = False
            continue
        if _is_numeric(r[0]) or len(r) < 2:
            if not nums:
                if seen_data:
                    section = r[0]
                else:
                    headers.append(r)
            continue
        label, values = r[0], [t for t in r[1:] if _is_numeric(t)]
        if not values:
            if seen_data:
                section = label
            else:
                headers.append(r)
            continue
        seen_data = True
        cols = _column_labels(headers, len(values))
        for col, tok in zip(cols, values):
            v = parse_number(tok)
            if v is None:
                continue
            yr = YEAR_RE.search(col or "")
            row_unit = "percent" if "%" in tok else ("USD_per_share" if "per share" in label.lower() else unit)
            out.append(TableRow(
                doc_id=block.doc_id, ticker=block.ticker, fiscal_year=block.fiscal_year,
                table_id=block.table_id, page=block.page, item=block.item, table_title=block.title or "",
                section=section, line_item=label, column=col or "", period_year=int(yr.group(0)) if yr else None,
                value=v, unit=row_unit, raw=tok))
    return out


def _column_labels(headers: list[list[str]], n: int) -> list[str | None]:
    """Find the header row whose cells line up with the n value columns (prefer rows with years)."""
    for h in reversed(headers):
        cells = [c for c in h if c]
        years = [c for c in cells if YEAR_RE.search(c)]
        if len(years) == n:
            return years
    for h in reversed(headers):
        cells = [c for c in h if c]
        if len(cells) == n:
            return cells
    # Headers often split into one row of dates and one of years; fall back to positional years
    all_years = [c for h in headers for c in h if YEAR_RE.fullmatch(c.strip())]
    if len(all_years) == n:
        return all_years
    return [None] * n


def table_markdown(block: Block, max_rows: int | None = None) -> str:
    """Header-preserving markdown rendering used for table-aware chunks."""
    rows = block.rows if max_rows is None else block.rows[:max_rows]
    width = max(len(r) for r in rows)
    lines = []
    for i, r in enumerate(rows):
        cells = r + [""] * (width - len(r))
        lines.append("| " + " | ".join(c.replace("|", "/") for c in cells) + " |")
        if i == 0:
            lines.append("|" + " --- |" * width)
    return "\n".join(lines)


def main() -> None:
    manifest = json.loads((RAW / "manifest.json").read_text())
    all_blocks, all_rows = [], []
    for f in manifest:
        blocks = iter_blocks(RAW / f["file"], f["ticker"], f["fiscal_year"])
        context: list[str] = []
        n_rows = 0
        for b in blocks:
            if b.kind == "text":
                context = (context + [b.text])[-3:]
            else:
                rows = table_rows(b, context)
                n_rows += len(rows)
                all_rows.extend(rows)
            all_blocks.append(b)
        n_tables = sum(b.kind == "table" for b in blocks)
        pages = max(b.page for b in blocks)
        print(f"{f['file']}: {len(blocks)} blocks, {n_tables} tables, {n_rows} rows, {pages} pages")
    with open(PROCESSED / "blocks.jsonl", "w") as fh:
        for b in all_blocks:
            fh.write(json.dumps(asdict(b)) + "\n")
    with open(PROCESSED / "table_rows.jsonl", "w") as fh:
        for r in all_rows:
            fh.write(r.model_dump_json() + "\n")
    print(f"total: {len(all_blocks)} blocks, {len(all_rows)} table rows")


if __name__ == "__main__":
    main()
