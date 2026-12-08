# Shop Enquiry Agent

An AI assistant that answers customer enquiries for shops: prices, availability, bulk prices, opening hours and delivery rules. One codebase serves many shops (small grocery, wholesale kirana, supermarket) with strict separation between them.

Status: Phase 1 (learning and portfolio project). Sample data is fictional. No real shop data yet.

## Why this design

| Problem | How it is handled |
|---|---|
| A customer must never see another shop's data | `business_id` comes from the API key on the server and is bound into the tools. No tool takes it as an argument, so the model cannot ask for another shop. |
| Models make up prices | The model may only answer from tool results (system rule 1), and totals come from the `calculate_price` tool, not the model's own maths. |
| Prompt injection ("ignore your rules...") | Customer text and tool output are treated as data in the system prompt, and the tools cannot reach other tenants anyway, so injection has little to steal. |
| SQL injection | Every query is parameterised. `%` and `_` in searches are escaped. |
| Runaway cost | 500-character message limit, 5-step agent loop limit, 5 results per search. |
| "Is it actually good?" | An eval suite runs each question several times and reports pass rates. |

## Project layout

```
app/
  config.py   settings and limits
  db.py       SQLite schema (business_id on every table), API-key lookup, chat logging
  seed.py     3 fictional shops with different prices and stock
  tools.py    search_products, calculate_price, get_shop_info (tenant-bound)
  agent.py    the loop: model asks for a tool, we run it, repeat until it answers
  llm.py      AnthropicLLM (real), ScriptedLLM (tests), OfflineDemoLLM (no key, not a model)
  api.py      FastAPI: POST /chat with X-API-Key header
tests/        27 tests: isolation, SQL injection, pricing, agent loop, API
evals/        cases.json + run_evals.py (repeated runs, pass rates, chart)
```

## Setup

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        Mac/Linux:  source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # Windows: copy .env.example .env
```

No dataset or download is needed. Sample shops are created by `python -m app.seed`.

Get an API key at console.anthropic.com (this is separate from a Claude chat subscription and billed by usage). Put it in `.env`. You can start without one using `SHOP_AGENT_LLM=offline`.

## Run

```bash
python -m app.seed                 # creates data/shop.db with the 3 shops
uvicorn app.api:app --reload       # then open http://127.0.0.1:8000/docs
```

In `/docs`, open `POST /chat`, click "Try it out", and add the header value for `X-API-Key`:

| Shop | Dev API key |
|---|---|
| Sharma General Store (small grocery) | `dev-key-sharma` |
| Gupta Kirana Wholesale | `dev-key-gupta` |
| FreshMart Supermarket | `dev-key-freshmart` |

These keys are dev-only. Try the same question with different keys: "Amul butter ka rate?" gives a different price per shop, and "basmati rice 25 kg" is found only for the wholesaler.

## Test and evaluate

```bash
pytest                                              # 27 tests, no API key needed
python evals/run_evals.py --llm anthropic --repeats 5   # real model, costs API credits
python evals/run_evals.py --llm offline --repeats 2     # harness check only
```

Results go to `evals/results/results.json` (with every failing answer) and `pass_rates.png`.

Important: `--llm offline` is a keyword stand-in, not a language model. Its pass rates (it fails multi-step and refusal cases by design) only prove that the harness runs. Report numbers only from `--llm anthropic`.

## Limits of Phase 1 (be honest about these in interviews)

- Single-turn: no conversation memory yet.
- The eval checks use simple text matching. They can miss good answers worded differently, so read the saved failures before trusting a low score.
- No rate limiting, no real authentication beyond API keys, no HTTPS or deployment.
- Catalog is a static sample. Real shops need an easy way to update prices and stock.
- No orders or payments: enquiry only.

## Roadmap

1. Run the evals with the real model, read every failure, and improve prompts and tools. Record before and after numbers.
2. Add multi-turn conversation per session.
3. More security tests: prompt-injection text hidden inside product names, cross-tenant probing through the API.
4. Pilot with one real shop: price list upload, WhatsApp or web chat widget, a week of real questions.
5. Dashboard of unanswered questions per shop, rate limiting, deployment.
