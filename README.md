# Agentic asset allocation

A prototype investment committee made of AI agents. Pick a case, or build your own, and watch a
supervisor hand work to analysts, a six-member construction panel, a risk officer and a CIO. Where the
recommendation misses a soft target, the review pauses and you decide as the investment committee.

The use case follows Ang, Azimbayev & Kim (2026), *The Self-Driving Portfolio: Agentic Architecture for
Institutional Asset Management*, Financial Analysts Journal. The client policy is the published
investment policy of a US public pension fund (the Vermont Pension Investment Commission).

> Not investment advice. Not affiliated with or endorsed by VPIC, the paper's authors or CFA Institute.
> Private-market asset classes use listed stand-ins and are approximate. Verify any figure independently.

## The one design rule

The model plans, explains, criticises, votes and writes. Code computes every number and sets every
verdict. That is why each case shows an outcome **proved by arithmetic before any agent runs**, and why
the app can tell you whether the agents reached it.

## Run it

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

With no API key the app runs as a **dry run**: a scripted stand-in plays every agent. Numbers, checks and
outcomes are real; the agents' sentences are scripted. For a live model, set secrets (never commit them):

| Secret | Purpose |
|---|---|
| `OPENAI_API_KEY`, `OPENAI_API_BASE` | Live model (any OpenAI-compatible endpoint). `AAA_MODEL` overrides `gpt-4o-mini`. |
| `APP_PASSWORD` | Asks visitors for a password. **Set this before making the app public with a live key**, or anyone with the link can spend it. |
| `AAA_MAX_RUNS` | Runs allowed per browser session (default 12). |

## What is where

| Path | What |
|---|---|
| `streamlit_app.py` | The web page |
| `aaa/engine.py`, `aaa/feed.py`, `aaa/chat_ui.py` | Runs the agents for the page; turns each real hand-off into a chat message; draws the chat |
| `aaa/agents.py`, `aaa/graph.py` | The agents and the LangGraph workflow (rework loop, pause for the committee) |
| `aaa/tool_server.py`, `aaa/tools.py` | MCP tool server and every calculation |
| `aaa/a2a_service.py` | The risk officer as an A2A service |
| `aaa/knowledge.py` | Retrieval for the governance agents |
| `aaa/eval_harness.py` | DeepEval harness in three layers |
| `aaa/test_*.py` | Test suite (`pip install -r requirements-dev.txt && pytest aaa`) |
| `notebook/` | The full write-up as a notebook |
| `data/` | Frozen month-end prices from Yahoo Finance |

## Knowledge sources

`knowledge_sources/VPIC_IPS.pdf` is the client's public policy. The agents can also be grounded in four
professional-standards readings (`R90.pdf`, `R92.pdf`, `R97.pdf`, `R99.pdf`). Those are third-party study
notes, are **not** in this repository, and are ignored by git. Without them the knowledge layer uses the
policy alone and the app says so.

## Limits

- Six client situations to pick from as quick replies; the committee decision is a button in the same chat.
- The chat shows each agent's output when its step finishes, not token by token. Each message's short line is composed from that agent's real figures and verdicts; its full output is folded underneath. Agent names, job titles and faces are display choices for the roles; the faces are drawn in code (`aaa/faces.py`). The board chair's words on the start screen are scenario wording (`aaa/scenarios.py`); the policy, limits, dates and prices behind each situation are real.
- The regime rule reads market prices only. The bias screen is keyword-based.
- An agentic pipeline cannot be cleanly backtested; nothing here claims historical performance.

## Showcase notebook

`notebook/Agentic_Asset_Allocation_Showcase_2026-12-26.ipynb` is the presentation edition of the notebook: the same cells, styled section banners, an architecture diagram, the team gallery, and the saved results of a dry run (scripted stand-in model; numbers, policy checks and outcomes are computed for real). Designed by Afra Al Zadjali.
