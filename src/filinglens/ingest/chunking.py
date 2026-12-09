"""Two chunking strategies, one per approach.

A (vanilla): the whole filing as flat text, cut into fixed 512-token windows with 64 overlap.
             Tables become run-on text, so numbers drift away from their labels.
B (table-aware): text is split inside one 10-K Item at a time, and every chunk carries a
             header (company, year, Item, page). Each table is its own chunk rendered as
             markdown, with header rows repeated when a long table is split.
"""
import tiktoken

from filinglens.config import COMPANIES
from filinglens.ingest.parse import ITEM_NAMES, Block, table_markdown
from filinglens.schemas import Chunk

ENC = tiktoken.get_encoding("cl100k_base")


def ntok(text: str) -> int:
    return len(ENC.encode(text, disallowed_special=()))


def vanilla_chunks(blocks: list[Block], size: int = 512, overlap: int = 64) -> list[Chunk]:
    if not blocks:
        return []
    tokens: list[int] = []
    starts: list[tuple[int, Block]] = []  # token offset where each block begins
    for b in blocks:
        starts.append((len(tokens), b))
        tokens.extend(ENC.encode(b.text + "\n", disallowed_special=()))
    chunks, i, n = [], 0, 0
    first = blocks[0]
    while i < len(tokens):
        window = tokens[i:i + size]
        at = max((s for s in starts if s[0] <= i), key=lambda s: s[0])[1]
        chunks.append(Chunk(chunk_id=f"{first.doc_id}_A{n:04d}", doc_id=first.doc_id, ticker=first.ticker,
                            fiscal_year=first.fiscal_year, item=at.item, page=at.page, kind="text",
                            text=ENC.decode(window)))
        n += 1
        i += size - overlap
    return chunks


def _header(b: Block) -> str:
    name = COMPANIES[b.ticker]["name"]
    item = f"Item {b.item} {ITEM_NAMES.get(b.item, '')}".strip() if b.item != "COVER" else "Cover page"
    return f"[{name} ({b.ticker}) 10-K fiscal {b.fiscal_year} | {item} | page {b.page}]"


def table_aware_chunks(blocks: list[Block], max_tokens: int = 380) -> list[Chunk]:
    chunks: list[Chunk] = []
    buf: list[Block] = []

    def flush():
        if not buf:
            return
        b0 = buf[0]
        text = _header(b0) + "\n" + "\n".join(b.text for b in buf)
        chunks.append(Chunk(chunk_id=f"{b0.doc_id}_B{len(chunks):04d}", doc_id=b0.doc_id, ticker=b0.ticker,
                            fiscal_year=b0.fiscal_year, item=b0.item, page=b0.page, kind="text", text=text))
        buf.clear()

    for b in blocks:
        if b.kind == "table":
            flush()
            title = f"Table: {b.title}\n" if b.title else ""
            header_rows = _leading_header_rows(b)
            body = b.rows[len(header_rows):] or b.rows
            group: list[list[str]] = []
            for row in body + [None]:  # sentinel flushes the last group
                candidate = group + ([row] if row else [])
                rendered = table_markdown(Block(**{**b.__dict__, "rows": header_rows + candidate}))
                if row is not None and ntok(rendered) < 600:
                    group = candidate
                    continue
                if group:
                    md = table_markdown(Block(**{**b.__dict__, "rows": header_rows + group}))
                    chunks.append(Chunk(chunk_id=f"{b.doc_id}_B{len(chunks):04d}", doc_id=b.doc_id, ticker=b.ticker,
                                        fiscal_year=b.fiscal_year, item=b.item, page=b.page, kind="table",
                                        text=f"{_header(b)}\n{title}{md}", table_id=b.table_id))
                group = [row] if row else []
            continue
        if buf and (b.item != buf[0].item or sum(ntok(x.text) for x in buf) + ntok(b.text) > max_tokens):
            flush()
        buf.append(b)
    flush()
    return chunks


def _leading_header_rows(b: Block) -> list[list[str]]:
    from filinglens.ingest.parse import _is_numeric, YEAR_RE
    out = []
    for r in b.rows:
        nums = [t for t in r if _is_numeric(t)]
        if not nums or all(YEAR_RE.fullmatch(t.strip()) for t in nums):
            out.append(r)
        else:
            break
    return out[:4]
