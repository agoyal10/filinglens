"""Download FY2023-FY2025 10-K filings and XBRL company facts from SEC EDGAR.

SEC fair-access rules: send a User-Agent with a real contact, stay under 10 requests/second.
Run:  uv run python -m filinglens.ingest.download
"""
import json
import time
from pathlib import Path

import httpx

from filinglens.config import COMPANIES, FISCAL_YEARS, RAW, SEC_USER_AGENT


def _client() -> httpx.Client:
    if not SEC_USER_AGENT:
        raise SystemExit("Set SEC_USER_AGENT in .env, e.g. 'Your Name you@example.com'")
    return httpx.Client(headers={"User-Agent": SEC_USER_AGENT}, timeout=60, follow_redirects=True)


def _get(client: httpx.Client, url: str) -> httpx.Response:
    resp = client.get(url)
    resp.raise_for_status()
    time.sleep(0.15)  # stays well under 10 req/s
    return resp


def list_10ks(client: httpx.Client, cik: int) -> list[dict]:
    """Return 10-K filings with their fiscal year (= year of the period end date)."""
    data = _get(client, f"https://data.sec.gov/submissions/CIK{cik:010d}.json").json()
    # "recent" holds only the latest ~1000 filings. Companies with many insider-trading
    # forms (e.g. Meta) push older 10-Ks into extra pages listed under "files".
    pages = [data["filings"]["recent"]]
    for extra in data["filings"].get("files", []):
        pages.append(_get(client, f"https://data.sec.gov/submissions/{extra['name']}").json())
    rows = []
    for page in pages:
        rows += zip(page["form"], page["accessionNumber"], page["primaryDocument"],
                    page["reportDate"], page["filingDate"])
    out = []
    for form, acc, doc, report_date, filing_date in rows:
        if form == "10-K":
            # All six companies name a fiscal year after the calendar year in which it ends
            # (e.g. NVIDIA FY2025 ends 2025-01-26), so the period-end year is the FY label.
            out.append({"accession": acc, "primary_doc": doc, "report_date": report_date,
                        "filing_date": filing_date, "fiscal_year": int(report_date[:4])})
    return out


def download_filing(client: httpx.Client, cik: int, accession: str, primary_doc: str, out: Path) -> None:
    if out.exists():
        return
    url = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession.replace('-', '')}/{primary_doc}"
    out.write_bytes(_get(client, url).content)


def download_company_facts(client: httpx.Client, cik: int, out: Path) -> None:
    if out.exists():
        return
    out.write_bytes(_get(client, f"https://data.sec.gov/api/xbrl/companyfacts/CIK{cik:010d}.json").content)


def main() -> None:
    manifest = []
    with _client() as client:
        for ticker, info in COMPANIES.items():
            cik = info["cik"]
            filings = [f for f in list_10ks(client, cik) if f["fiscal_year"] in FISCAL_YEARS]
            for f in filings:
                path = RAW / f"{ticker}_FY{f['fiscal_year']}.htm"
                download_filing(client, cik, f["accession"], f["primary_doc"], path)
                manifest.append({"ticker": ticker, "cik": cik, "file": path.name, **f})
                print(f"{ticker} FY{f['fiscal_year']}: {path.name} ({path.stat().st_size // 1024} KB)")
            download_company_facts(client, cik, RAW / f"{ticker}_facts.json")
    (RAW / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"{len(manifest)} filings downloaded")


if __name__ == "__main__":
    main()
