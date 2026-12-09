"""Build the gold answer key from SEC XBRL company facts.

These values come from the SEC's machine-readable data, NOT from our own parser, so the
evaluation never grades the system against its own extraction.

Run:  uv run python -m filinglens.ingest.xbrl
"""
import json
from datetime import date, timedelta

from filinglens.config import COMPANIES, PROCESSED, RAW

# metric -> XBRL tags to try, in order. Companies tag the same idea differently.
METRICS = {
    "revenue": ["Revenues", "RevenueFromContractWithCustomerExcludingAssessedTax", "SalesRevenueNet"],
    "cost_of_revenue": ["CostOfRevenue", "CostOfGoodsAndServicesSold"],
    "gross_profit": ["GrossProfit"],
    "research_and_development": ["ResearchAndDevelopmentExpense"],
    "operating_income": ["OperatingIncomeLoss"],
    "net_income": ["NetIncomeLoss"],
    "income_tax": ["IncomeTaxExpenseBenefit"],
    "diluted_eps": ["EarningsPerShareDiluted"],
    "total_assets": ["Assets"],
    "total_liabilities": ["Liabilities"],
    "stockholders_equity": ["StockholdersEquity"],
    "cash_and_equivalents": ["CashAndCashEquivalentsAtCarryingValue"],
    "operating_cash_flow": ["NetCashProvidedByUsedInOperatingActivities"],
    "capital_expenditures": ["PaymentsToAcquirePropertyPlantAndEquipment", "PaymentsToAcquireProductiveAssets"],
}
INSTANT = {"total_assets", "total_liabilities", "stockholders_equity", "cash_and_equivalents"}
LABELS = {
    "revenue": "total revenue", "cost_of_revenue": "cost of revenue", "gross_profit": "gross profit",
    "research_and_development": "research and development expense", "operating_income": "operating income",
    "net_income": "net income", "income_tax": "provision for income taxes", "diluted_eps": "diluted earnings per share",
    "total_assets": "total assets", "total_liabilities": "total liabilities",
    "stockholders_equity": "total shareholders' equity", "cash_and_equivalents": "cash and cash equivalents",
    "operating_cash_flow": "net cash provided by operating activities",
    "capital_expenditures": "capital expenditures (purchases of property and equipment)",
}


def _d(s: str) -> date:
    return date.fromisoformat(s)


def _values(facts: dict, tags: list[str], end: date, instant: bool, own: str) -> tuple[dict[str, float], str] | None:
    """Annual (or year-end instant) values whose period ends within 7 days of `end`,
    keyed by the accession number of the filing that reported them. A later filing can
    restate a number (e.g. NVIDIA's EPS after its 2024 stock split), so one period can
    have several reported values."""
    gaap = facts["facts"].get("us-gaap", {})
    for tag in tags:
        if tag not in gaap:
            continue
        found: dict[str, float] = {}
        for _unit, items in gaap[tag]["units"].items():
            for it in items:
                if it.get("form") not in ("10-K", "10-K/A"):
                    continue
                if abs((_d(it["end"]) - end).days) > 7:
                    continue
                if instant and "start" in it:
                    continue
                if not instant:
                    if "start" not in it or not 350 <= (_d(it["end"]) - _d(it["start"])).days <= 380:
                        continue
                found[it["accn"]] = float(it["val"])
        if own in found:  # companies switch tags between years; use the tag their own filing used
            return found, tag
    return None


def build() -> dict:
    """gold[ticker][fy][metric] = {value, tag, reported_in: {doc_id: value}}.

    `value` is the figure as reported in that fiscal year's own 10-K (for FY2022, as reported in
    the FY2023 10-K). `reported_in` lists the figure as shown in every corpus filing that reports
    that period, so year-on-year questions can take both years from the same filing."""
    manifest = json.loads((RAW / "manifest.json").read_text())
    ends = {(m["ticker"], m["fiscal_year"]): _d(m["report_date"]) for m in manifest}
    accn = {(m["ticker"], m["fiscal_year"]): m["accession"] for m in manifest}
    gold: dict = {}
    for ticker in COMPANIES:
        facts = json.loads((RAW / f"{ticker}_facts.json").read_text())
        corpus = {accn[(ticker, fy)]: f"{ticker}_FY{fy}" for fy in (2023, 2024, 2025)}
        gold[ticker] = {}
        # FY2022 is included because the FY2023 filing reports it, so year-on-year questions
        # about FY2023 are answerable from the corpus.
        fy_ends = {fy: ends[(ticker, fy)] for fy in (2023, 2024, 2025)}
        fy_ends[2022] = fy_ends[2023] - timedelta(days=364)
        for fy, end in sorted(fy_ends.items()):
            row = {"period_end": end.isoformat()}
            own = accn.get((ticker, fy)) or accn[(ticker, 2023)]
            for metric, tags in METRICS.items():
                hit = _values(facts, tags, end, metric in INSTANT, own)
                if not hit:
                    continue
                vals, tag = hit
                reported_in = {corpus[a]: v for a, v in vals.items() if a in corpus}
                if own not in vals:
                    continue  # not reported by the filing we would cite; skip rather than guess
                row[metric] = {"value": vals[own], "tag": tag, "reported_in": reported_in}
            gold[ticker][str(fy)] = row
    return gold


def main() -> None:
    gold = build()
    (PROCESSED / "gold_facts.json").write_text(json.dumps(gold, indent=2))
    for t, years in gold.items():
        print(t, {fy: len(v) - 1 for fy, v in years.items()})


if __name__ == "__main__":
    main()
