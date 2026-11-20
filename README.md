# Global Maritime Operations Assistant

A GenAI-powered operations assistant for a synthetic 32-vessel fleet sailing global sea lanes, built for the **Netcompany Hackathon Athens 2026**, challenge *Smart Maritime Operations Assistant*.

It combines **route and fuel optimization**, **weather-aware operations**, **port calls** (arrive when the berth is free), **predictive maintenance**, and **supply chain** (supplier emails turned into orders). The assistant recommends. A person approves.

## The scenario

Ionian Star (GR-003) is on the Rotterdam–New York corridor in a seeded Force 7 gale scenario. The app compares its active North Atlantic route with a southern weather bypass; Atalanta Spirit (GR-001) separately demonstrates an 82%-wear turbocharger alert. The global fleet view covers 32 synthetic vessels, 20 ports and connected sea lanes across the Mediterranean, Atlantic, Pacific and Indian oceans.

1. A supplier emails a quote for a replacement gasket kit.
2. The assistant turns the email into a structured record, and you check it.
3. You ask whether GR-003 should take the weather bypass. The answer cites the active and alternative route conditions, calculated fuel/CO₂/cost, and ETA trade-off.
4. The live speed advisor also balances berth arrival and maintenance limits against 24-hour waves forecast at each vessel's current position.
5. You approve the route and supplier actions. The vessel changes to the approved lane; no recommendation is applied automatically.

Route distance, ETA, fuel, CO₂ and cost comparisons are computed from route geometry and seeded vessel consumption assumptions. In the GR-003 scenario, the bypass is about 14 nm longer and 0.7 h slower, but models lower daily fuel burn in the milder sea state. These are illustrative demo values, not live voyage guarantees. Fuel is €600/t and VLSFO emissions use 3.151 t CO₂/t fuel.

## Run it

You need Docker with Docker Compose. Nothing else.

```bash
git clone <your-repo-url>
cd <your-repo-folder>
docker compose up --build
```

Open **http://localhost:8501**.

The app works without API keys; fleet data and the rule-based assistant are local. Internet access is needed for live marine forecasts, map tiles and the optional AIS overlay. Without an LLM it uses a rule-based extractor and rule-based answers. To get full natural-language answers, add a key:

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

**Fleet** opens on a global map with the 32 simulated vessels, 20 ports and worldwide sea lanes. Ships move along synthetic illustrative routes; pan and zoom are preserved. Blue lines are current routes, green is a recommended alternative, and marker colour is the emissions rating (green A/B, amber C, red D/E). The route table compares distance, ETA, fuel, CO₂, cost and seeded sea-state conditions. The status table includes current waves and peak wave/swell forecasts for the next 24 hours at each vessel's current position; severe forecasts inform the speed advisor.

**Ask the assistant** lets you pick an example question or type your own. You get an answer, a recommendation, a table of "Facts behind this answer", and the actions you can approve right there.

**Inbox** turns documents into records.
1. Choose *Supplier quote* or *Incident report*.
2. Load a sample, upload a `.pdf`, `.txt` or `.eml`, or paste text.
3. Click **Extract fields**, then check and edit the table.
4. Click **Save and send for approval**.

**Speed advisor** (bottom of the Fleet tab) recommends a speed for the rest of a leg, accounting for berth wait, maintenance limits and severe 24-hour wave forecasts when live weather is available. Fuel burn follows the cube of speed, so arriving when the berth is free instead of waiting at anchor can save fuel. Click *Send to approvals* to queue a recommendation.

**Approvals** lists everything waiting for a decision. **Approve** executes the action against the data: a route change moves the vessel to the new lane, a speed change updates its speed, ETA and fuel burn everywhere, and a quote approval drafts a purchase order and closes the linked maintenance alert. **Reject** discards it.

**Data** shows the live tables. Use **Reset demo data** in the sidebar to return to the starting state at any time.

### Suggested 3-minute demo

1. Fleet tab: show the global fleet and the blue North Atlantic route versus the green southern bypass.
2. Ask: run the first example and show the route facts, weather scenario, fuel/CO₂ savings and ETA trade-off.
3. Fleet route optimizer: select any of the 32 vessels, adjust fuel/ETA/weather/CII weights, compare its candidates, then send the highest-scoring route to approvals.
4. Approvals: approve the GR-003 route recommendation and return to Fleet to see the approved lane change.
5. Inbox: load `quote_email_turbocharger_gasket.txt`, extract the quote, and save it for approval.
6. Approvals: approve the quote; optionally show the live weather-aware speed advisor.

## Features

- Structured data model: vessels, ports, route options, maintenance alerts, supplier quotes and an approval queue.
- Emails and PDFs converted into validated records (supplier, vessel, port, item, quantity, price, delivery date), with a human review step.
- Plain-language Q&A where **every answer lists the facts it used**.
- Human-in-the-loop approvals that change the data.
- Real fuel, CO₂ and cost arithmetic from route geometry, vessel speed and burn rate (cube law around the service speed).
- A repeatable multi-objective route optimizer is available for any vessel. It compares alternatives against that vessel's current active route using adjustable fuel, ETA, weather and CII weights. Re-run after conditions or route changes; only one route action can be pending per vessel, and recommendations below 5% fuel or €10,000 savings are suppressed. Route changes remain approval-gated and optimized lane geometry is persisted.
- 24-hour marine forecast at each vessel's current position, including peak waves, wind waves and swell.
- Weather-aware speed advisor: just-in-time arrival at congested berths, respecting maintenance speed limits and reducing speed in forecast severe seas.
- Prompt-injection guard: instruction-like text in an email is flagged and treated as data, and the LLM is told the document is untrusted.
- Live sea state and 24-hour marine forecast per vessel from the Open-Meteo Marine API (no key).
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

### How route geometry is represented

Positions are not random jitter. Each vessel has a sea lane and a distance travelled along it, and its position is calculated from those. These synthetic polylines are for global visualization, not navigation: port approaches and narrow canals/straits are schematic, and the complete legacy fleet is not certified against a land mask. The new Rotterdam–New York bypass is sampled over its open-ocean segment; its final 10 nm are treated as the port approach.

## Testing and accuracy

```bash
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q tests          # 28 tests, including repeatable fleet-wide route optimization and headless UI tests
python -m tests.eval_extraction    # extraction accuracy on 14 labelled documents
python -m tests.eval_qa            # fact-retrieval accuracy for 10 questions
```

Measured results (offline rule-based mode, no LLM):

| Check | Result |
|---|---|
| Extraction, field accuracy over 14 documents (clean, European number formats, vessel by name, missing price, vague date, PDF, Greek, unknown vessel, prompt injection) | **77/78 fields (99%)** |
| Injection / unknown-vessel warnings raised | 2/2 |
| Q&A fact retrieval (right vessel, right facts, no unrelated facts) | **10/10** |

Read these numbers with two caveats:
- I wrote both the documents and the rules, and the first run exposed two real bugs (a regex that swallowed prices, and a ship named *Thessaloniki Express* being read as a port), which I fixed. The set is a regression suite, not an independent benchmark.
- The one missed field is a Greek-language item description that needs real language understanding. That is what the LLM mode is for. LLM-mode accuracy depends on your model, so run `python -m tests.eval_extraction` with your key or Ollama to measure it on your setup.

Add your own labelled emails to `tests/eval_docs/` and `tests/labels.json`.

## Data and privacy

- All fleet data, suppliers, quotes and emails are **synthetic**. Vessel and company names are fictional. No personal data is used.
- External calls: Open-Meteo Marine (public, no key), AISStream (optional), and your chosen LLM provider.
- For maximum privacy, use Ollama so no operational data leaves the machine.

## Limitations

- The managed fleet is simulated. Real AIS data is shown only as an optional overlay, because a public feed cannot represent a company's own vessels.
- Sea lanes are simplified A* routes, not navigational charts. They are for demonstration and are not for navigation.
- The fuel burn rates, CII ratings, wear levels, route alternative conditions and prices are demo values. The route bypass compares seeded scenario conditions; live forecast data is sampled at the vessel's current position, not along its full future route, and is not navigational advice. The speed advisor assumes the berth slot equals the service-speed ETA plus the port's typical wait, uses a 10 kn operational floor, and only applies a weather speed adjustment for forecast peak waves of at least 4 m.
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
tests/                  Unit tests, 14 labelled documents, extraction and Q&A evaluations
```
