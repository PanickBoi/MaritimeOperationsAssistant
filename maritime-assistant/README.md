# Greek Fleet Operations Assistant

A GenAI-powered operations assistant for a Greek ferry fleet, built for the **Netcompany Hackathon Athens 2026**, challenge *Smart Maritime Operations Assistant*.

It combines three of the suggested directions in one workflow: **routes and fuel/emissions**, **predictive maintenance**, and **supply chain** (supplier emails turned into orders). The assistant recommends. A person approves.

## The scenario

Atalanta Spirit (GR-001) is sailing Piraeus → Heraklion in Force 7 Meltemi winds. It is the fleet's worst emitter (CII rating D), and its turbocharger is at 82% wear.

1. A supplier emails a quote for a replacement gasket kit.
2. The assistant turns the email into a structured record, and you check it.
3. You ask in plain language: *"Which vessel has the worst emissions, what route should it take instead, and are there maintenance warnings?"* The answer comes with the exact database facts behind it.
4. You approve two actions: the supplier order and a leeward re-route. The order closes the maintenance alert, and the vessel visibly changes course on the map.

**Business value (computed in the app, not hard-coded):** the leeward route saves about 4.5 t of fuel, 14 t of CO₂ and about €2,700 per voyage on this one vessel. At 150 voyages a year that is roughly €400k. All figures use stated demo assumptions: €600/t fuel, 3.151 t CO₂ per t of VLSFO.

## Run it

You need Docker with Docker Compose. Nothing else.

```bash
git clone <your-repo-url>
cd <your-repo-folder>
docker compose up --build
```

Open **http://localhost:8501**.

The app works immediately with no keys and no internet. Without an LLM it uses a rule-based extractor and rule-based answers. To get full natural-language answers, add a key:

```bash
cp .env.example .env
# edit .env and set OPENAI_API_KEY=...
docker compose up --build
```

| Setting | What it does | Required? |
|---|---|---|
| `OPENAI_API_KEY` | Enables GenAI extraction and answers via OpenAI | No |
| `OLLAMA_URL`, `OLLAMA_MODEL` | Use a local Ollama model instead (data stays on your machine) | No |
| `AISSTREAM_API_KEY` | Shows real live AIS ship traffic around Greece (free key at aisstream.io) | No |
| `LLM_PROVIDER` | `auto` (default), `openai`, `ollama` or `offline` | No |

Keys are read from environment variables only. `.env` is git-ignored and never baked into the image.

## How to use the app

**Fleet** shows the live map and fleet table. Ships move along validated sea lanes. Drag and scroll the map and it keeps your view. Blue lines are current routes, green is the AI-recommended alternative, and marker colour is the emissions rating (green A/B, amber C, red D/E). Below the map are the route comparison and the business-value panel.

**Ask the assistant** lets you pick an example question or type your own. You get an answer, a recommendation, a table of "Facts behind this answer", and the actions you can approve right there.

**Inbox** turns documents into records.
1. Choose *Supplier quote* or *Incident report*.
2. Load a sample, upload a `.pdf`, `.txt` or `.eml`, or paste text.
3. Click **Extract fields**, then check and edit the table.
4. Click **Save and send for approval**.

**Approvals** lists everything waiting for a decision. **Approve** executes the action against the data: a route change moves the vessel to the new lane, and a quote approval drafts a purchase order and closes the linked maintenance alert. **Reject** discards it.

**Data** shows the live tables. Use **Reset demo data** in the sidebar to return to the starting state at any time.

### Suggested 3-minute demo

1. Fleet tab: point out the red vessel and the green alternative lane.
2. Inbox: load `quote_email_turbocharger_gasket.txt`, extract, save.
3. Ask: run the first example question and show the facts table.
4. Approvals: approve the quote, then the re-route. Go back to Fleet and watch the vessel switch lane.

## Features

- Structured data model: vessels, ports, route options, maintenance alerts, supplier quotes and an approval queue.
- Emails and PDFs converted into validated records (supplier, vessel, port, item, quantity, price, delivery date), with a human review step.
- Plain-language Q&A where **every answer lists the facts it used**.
- Human-in-the-loop approvals that change the data.
- Real fuel, CO₂ and cost arithmetic from route geometry, vessel speed and burn rate.
- Live sea-state per vessel from the Open-Meteo Marine API (no key).
- Optional real AIS traffic overlay from AISStream.
- Works with OpenAI, local Ollama, or fully offline.

## Architecture

```mermaid
flowchart LR
  subgraph UI[Streamlit UI]
    F[Fleet map, Leaflet] --- A[Ask] --- I[Inbox] --- P[Approvals]
  end
  I -->|text| X[Extraction]
  A -->|question| R[Fact retrieval]
  X -->|JSON| V[Validation vs data model]
  V -->|human review| DB[(SQLite)]
  R -->|FACTS| L[LLM: OpenAI / Ollama / offline rules]
  DB --> R
  L -->|answer + citations| A
  DB <--> P
  S[Sea lanes JSON] --> SIM[Simulation] --> DB
  W[Open-Meteo Marine] --> F
  AIS[AISStream, optional] --> F
```

```mermaid
erDiagram
  vessels ||--o{ route_segments : "has options"
  vessels ||--o{ maintenance_alerts : "has"
  vessels ||--o{ supplier_quotes : "needs"
  vessels ||--o{ actions : "subject of"
  ports ||--o{ supplier_quotes : "delivery at"
```

### How GenAI is used, and why

- **Extraction:** the LLM returns JSON with a fixed schema and may return `null` rather than guess. The result is validated against the data model (known vessel, known port, valid date, numeric price), shown to a person, and only then saved.
- **Q&A:** the model never sees the whole database. Code retrieves the relevant facts first, and the model only phrases an answer and cites fact IDs. This keeps answers checkable and stops invented numbers.
- **Offline fallback:** every GenAI path has a deterministic fallback, so the demo never depends on a network or an API key.
- **Safety:** the assistant can only create *pending* actions. Nothing changes until a person approves it.

### Why the vessels stay on water

Positions are not random jitter. Each vessel has a sea lane and a distance travelled along it, and its position is calculated from those. The lanes were generated once by `scripts/generate_sea_lanes.py` using a 1 km land mask and A* routing with a safety buffer from the coast. Tests sample every lane and fail if any point is on land.

## Testing and accuracy

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q tests
python -m tests.eval_extraction
```

- `tests/test_core.py`: lanes never cross land, vessels stay on lanes, savings are computed, the approval workflow, the end-to-end email flow, grounded Q&A and the AIS parser.
- `tests/eval_extraction.py`: field-level accuracy on labelled sample documents, using whichever provider is configured. The offline extractor scores 16/16 on the three bundled samples. That is a small set, so treat it as a regression check, not a benchmark. Add your own labelled emails to `tests/labels.json`.

## Data and privacy

- All fleet data, suppliers, quotes and emails are **synthetic**. Vessel and company names are fictional. No personal data is used.
- External calls: Open-Meteo Marine (public, no key), AISStream (optional), and your chosen LLM provider.
- For maximum privacy, use Ollama so no operational data leaves the machine.

## Limitations

- The managed fleet is simulated. Real AIS data is shown only as an optional overlay, because a public feed cannot represent a company's own vessels.
- Sea lanes are simplified A* routes, not navigational charts. They are for demonstration and are not for navigation.
- The fuel burn rates, CII ratings, wear levels and prices are demo values.
- The map loads Leaflet and OpenStreetMap tiles from the internet, so the map needs a connection. The map animates ships in the browser and is not redrawn by the 5-second refresh, which is what keeps your pan and zoom in place.
- The AIS overlay is a snapshot (press *Refresh AIS traffic* in the sidebar to update it) and needs a free key and AISStream is a beta service with no uptime guarantee.

## Project layout

```
app.py                  Streamlit UI
database.py             SQLite model, simulation, route economics, approval workflow
ai.py                   LLM client, extraction, grounded Q&A
feeds.py                Open-Meteo weather and optional AISStream client
geo.py                  Sea-lane geometry
sea_lanes.json          Pre-computed water-only lanes
mock_data.json          Synthetic seed data
sample_data/            Example emails and report
scripts/                Lane generator (dev only)
tests/                  Unit tests and extraction evaluation
```
