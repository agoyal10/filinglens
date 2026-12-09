.PHONY: setup data index questions api ui mcp test lint eval eval-ablations eval-heldout injection gate label label-report

setup:            ## install dependencies
	uv sync

data:             ## download the 18 10-K filings + XBRL facts from SEC EDGAR, parse, build the answer key
	uv run python -m filinglens.ingest.download
	uv run python -m filinglens.ingest.parse
	uv run python -m filinglens.ingest.xbrl

index:            ## chunk, embed and index every filing (about $0.30 of embeddings, cached)
	uv run python -m filinglens.index.store

questions:        ## (re)generate the 150-question eval set; keeps existing narrative questions
	uv run python -m filinglens.evals.questions

api:              ## API on :8000 (also starts the MCP tool server on :8765)
	uv run uvicorn filinglens.api:app --port 8000

ui:               ## Streamlit UI on :8501 (needs the API running)
	uv run streamlit run src/filinglens/ui.py

mcp:              ## MCP server on its own, for MCP Inspector or Claude Desktop
	uv run python -m filinglens.mcp_server

test:
	uv run pytest -q

lint:
	uv run ruff check src tests

eval:             ## all approaches on the dev split
	uv run python -m filinglens.evals.run --split dev --approaches A,B,C_sdk,C_graph

eval-ablations:
	uv run python -m filinglens.evals.run --split dev --approaches B_no_bm25,B_no_rerank,B_no_filters

eval-heldout:     ## run once, at the end
	uv run python -m filinglens.evals.run --split heldout --approaches A,B,C_sdk,C_graph

injection:
	uv run python -m filinglens.evals.injection

gate:             ## what CI runs
	uv run python -m filinglens.evals.gate

label:            ## grade answers yourself for judge calibration
	uv run python -m filinglens.evals.label grade --run dev_v2 --n 40

label-report:
	uv run python -m filinglens.evals.label report
