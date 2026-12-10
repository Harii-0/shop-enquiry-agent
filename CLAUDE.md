# Project context for Claude Code

## Who I am working with
Hari, a B.Tech IT student (5th semester). Knows Python, new to LLM APIs and agents. Explain steps simply, say what each command does, and ask before big or risky steps.

## What this project is
A shop enquiry agent: an AI assistant that answers customer enquiries (prices, availability, bulk prices, opening hours, delivery rules) for grocery shops. It is a learning and portfolio project first, not a business yet. It will go on his CV and GitHub (Harii-0), so quality, honesty and a strong README matter more than speed.

Target shop types, all served by one codebase:
- small neighbourhood grocery shop
- wholesale kirana shop (bulk prices)
- large store or supermarket (like Reliance or BigBasket)

## Current status (Phase 1 is done)
- FastAPI app with a Claude tool-use agent loop (app/agent.py), tenant-bound tools (app/tools.py), SQLite with business_id on every table (app/db.py), sample shops (app/seed.py).
- 27 tests pass (`pytest`). They need no API key.
- Eval harness exists (evals/run_evals.py, evals/cases.json) with repeated runs, pass rates and a chart.
- NOT done yet: the evals have never been run against the real model. The only run used the offline keyword stand-in (79%, meaningless).

## Design rules to keep
1. business_id comes from the API key on the server and is bound into the tools. No tool may take business_id as an argument.
2. Answers come only from tool results. Totals come from calculate_price, not model arithmetic.
3. All SQL is parameterised.
4. Keep the input and loop limits in app/config.py.
5. Never commit .env or API keys. Dev API keys in seed.py are fake and dev-only.
6. Report eval numbers only from `--llm anthropic`. Offline numbers only prove the harness runs.

## Plan from here (do one step per session, commit after each)
1. Set up the venv, install requirements.txt, run pytest.
2. Help me create .env with my ANTHROPIC_API_KEY (from console.anthropic.com, billed by usage, separate from my Claude Pro plan).
3. Run `python evals/run_evals.py --llm anthropic --repeats 5`. Read every failure in evals/results/results.json. Improve prompts and tools. Re-run. Record before and after pass rates in the README.
4. Add multi-turn conversation per session.
5. Add more security tests: prompt-injection text hidden inside product names, cross-tenant probing through the API.
6. Run a small real pilot with one real shop (grocery): price list upload, a week of real questions, then write up what happened.
7. Keep the README strong: what it does, design decisions, eval results with a chart, limits, and what I learned.

## Working style
- My Claude Pro usage limit is shared with chat, so keep sessions short and focused. Prefer a small model (Sonnet) for routine coding.
- Do not claim results, users or pilots that did not happen.
- Push to GitHub: https://github.com/Harii-0/shop-enquiry-agent (public). I sign in to GitHub myself.

Also read docs/phases.pdf (local only, not in git) for the full phase plan. If it conflicts with this file, ask me.
