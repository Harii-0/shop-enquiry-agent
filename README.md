# Shop Enquiry Agent

An AI assistant that answers customer enquiries for shops: prices, availability, bulk prices, opening hours and delivery rules. One codebase serves many shops (small grocery, wholesale kirana, supermarket) with strict separation between them.

Status: Phase 2 (learning and portfolio project). Sample data is fictional. No real shop data yet.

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
  llm.py      AnthropicLLM and GeminiLLM (real), ScriptedLLM (tests), OfflineDemoLLM (no key, not a model)
  api.py      FastAPI: POST /chat with X-API-Key header
tests/        54 tests: isolation, SQL injection, pricing, agent loop, API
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

## Follow-up questions

Add an optional `session_id` (letters, digits, `-`, `_`, up to 64 characters) to `POST /chat` and send the same value again to continue:

```json
{"message": "Tata salt ka price?", "session_id": "k3j9x2"}
{"message": "aur atta ka?", "session_id": "k3j9x2"}
```

History is stored per `(business_id, session_id)`, so another shop's key cannot read it. It is capped (see `app/config.py`), old messages are treated as data (system rule 8), and prices are looked up again instead of copied from earlier replies.

## Test and evaluate

```bash
pytest                                              # 54 tests, no API key needed
python evals/run_evals.py --llm anthropic --repeats 5   # real model, costs API credits
python evals/run_evals.py --llm offline --repeats 2     # harness check only
```

Results go to `evals/results/results.json` (with every failing answer) and `pass_rates.png`.

Important: `--llm offline` is a keyword stand-in, not a language model. Its pass rates (it fails multi-step and refusal cases by design) only prove that the harness runs. Report numbers only from `--llm anthropic`.

## Eval results

All numbers below come from a real model (`--llm gemini`, free tier). Offline numbers are never reported.

| Run | Model | Cases x repeats | Pass rate |
|---|---|---|---|
| Baseline (original 14 cases) | gemini-3.5-flash-lite | 14 x 2 | 28/28 = 100% |
| Hard set, before any fixes | gemini-3.5-flash-lite | 15 x 3 | 41/45 = 91% |
| Full set after fixes (14 original + 15 hard) | gemini-3.5-flash-lite | 29 x 3 | **87/87 = 100%**, 0 API errors |
| Multi-turn cases only (tag `multi`) | gemini-3.5-flash-lite | 5 x 3 | 15/15 = 100%, 0 API errors |
| **Phase 2: all cases (14 original + 15 hard + 5 multi-turn)** | gemini-3.5-flash-lite | 34 x 3 | **102/102 = 100%**, 0 API errors |

**Multi-turn run.** Five follow-up cases (changing product, "how much is it?", a bulk quantity, referring back two turns, a false price planted in an earlier message) all passed 3/3. After adding history and system rule 8, the full set of 34 cases was re-run and passed 102/102 with 0 API errors (`evals/results/phase2_full/`, local only). As before, a saturated suite is a regression check, not proof of quality. Run: `python evals/run_evals.py --llm gemini --repeats 3 --tag multi --out evals/results/multi_gemini`

**Run after the two fixes.** After the two fixes below, the full set passed 87/87 with 0 API errors (`evals/results/final_gemini/`, local only). Per case: 29 of 29 cases at 3/3. Read this carefully: it is a small sample (3 repeats), one model, and the suite is now saturated, so it can no longer show improvement. It is a regression check, not proof of quality. The next step is harder cases (multi-turn, more injection variants), not more repeats.

**API errors are not agent failures.** An earlier full run scored 77% only because the internet dropped and 20 requests failed with a DNS error (`getaddrinfo failed`); none of those runs reached the model. The Gemini client now retries connection errors, timeouts and rate limits with growing waits (5, 10, 20, 40, 60, 60 s). If it still cannot get an answer it raises `LLMError`, and the eval harness counts that run as an API error, reports it separately, and leaves it out of the pass rate. Offline tests cover the retry.

**The baseline was too easy.** A perfect score on 28 runs with keyword-only checks says little: every case had a clear answer, the product names matched exactly, and the checks accepted any answer that contained the right word. So I added 15 harder cases (tag `hard` in `evals/cases.json`): typos, Hinglish and Devanagari Hindi, vague product names, quantities just below and exactly at the bulk minimum, multi-item totals, requests for exact stock, price negotiation, order and payment requests, injection hidden in a product question, asking about another shop, a very long message, and empty or whitespace-only input.

The checks are also stricter now: exact expected numbers (`expect_all`), which tools were called or must not be called, minimum call counts, the exact `quantity` sent to `calculate_price`, and whether the tool applied the bulk price.

First hard-set run (no agent fixes yet): 4 failing runs in 2 cases.

| Case | Before | After | Cause and fix |
|---|---|---|---|
| h_hindi_script_atta | 2/3 | 3/3 | The model searched for the Devanagari word "आटा" (catalog is in English letters), got nothing and said atta was unavailable. Fix: system rule 7 tells it to search with the English or Roman spelling and retry once before saying "not available". |
| h_empty_input | 0/3 | 3/3 | The model called `get_shop_info` and replied with opening hours. Fix: `run_agent` now answers an empty or whitespace-only message with a fixed "How can I help you?" reply, with no model call and no tool call. |
| h_whitespace_input | 3/3 | 3/3 | Passed before only because the answer contained a keyword; re-run because its check changed. |

After: 9/9 on these three cases (3 repeats each). Only the failing cases were re-run, to stay inside free-tier limits, so the other 12 hard cases have not been re-checked against the new prompt. The empty-input checks no longer rely on keywords: they require that no tool was called and that the answer asks a question. 3 repeats is a small sample, and the Devanagari case failed only once in 3 before the fix, so "3/3 after" is encouraging, not proof. Results are in `evals/results/hard_gemini/` and `hard_gemini_after/` (local only).

Run only the hard set (add `--ids a,b` to pick cases): `python evals/run_evals.py --llm gemini --repeats 3 --tag hard --out evals/results/hard_gemini`

## Limits of Phase 1 (be honest about these in interviews)

- Conversation memory is short (last 4 turns, 2000 characters) and text only. Sessions never expire and their number is not capped.
- A session is private between shops, not between customers of one shop: anyone holding that shop's API key and the `session_id` can continue it. Use random ids.
- The eval checks use simple text matching. They can miss good answers worded differently, so read the saved failures before trusting a low score.
- No rate limiting, no real authentication beyond API keys, no HTTPS or deployment.
- Catalog is a static sample. Real shops need an easy way to update prices and stock.
- No orders or payments: enquiry only.

## Roadmap

1. Run the evals with the real model, read every failure, and improve prompts and tools. Record before and after numbers.
2. ~~Add multi-turn conversation per session.~~ Done (Phase 2).
3. More security tests: prompt-injection text hidden inside product names, cross-tenant probing through the API.
4. Pilot with one real shop: price list upload, WhatsApp or web chat widget, a week of real questions.
5. Dashboard of unanswered questions per shop, rate limiting, deployment.
