"""Runs the agents for the web app: one background event loop that owns the MCP client, the A2A
client and the graph. The app thread starts a run and reads its messages from a queue."""
from __future__ import annotations

import asyncio
import os
import queue
import socket
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("AAA_SNAPSHOT", str(sorted((ROOT / "data").glob("market_snapshot_*.csv"))[-1]))
os.environ.setdefault("AAA_KNOWLEDGE_DIR", str(ROOT / "knowledge_sources"))
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "1")

import a2a_service as S          # noqa: E402
import agents as A               # noqa: E402
import cases as C                # noqa: E402
import feed as F                 # noqa: E402
import graph as G                # noqa: E402
import tool_server as TS         # noqa: E402
import tools as T                # noqa: E402

MODEL_NAME = os.environ.get("AAA_MODEL", "gpt-4o-mini")
DONE = object()


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Engine:
    def __init__(self):
        self.live = bool(os.environ.get("OPENAI_API_KEY"))
        self._local = threading.local()
        self.loop = asyncio.new_event_loop()
        threading.Thread(target=self.loop.run_forever, daemon=True, name="aaa-engine").start()
        self.presets = {c["id"]: c for c in list(C.TEST_CASES)}
        self.prices = TS.D.load_snapshot(os.environ["AAA_SNAPSHOT"])[0]
        self.knowledge_missing = TS.knowledge_base().stats().get("missing_files", [])
        self._call(self._start())

    # ---- plumbing ----
    def _call(self, coro, timeout: Optional[float] = 120):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    def get_llm(self):
        client = getattr(self._local, "client", None)
        if client is None:
            if self.live:
                from langchain_openai import ChatOpenAI
                kwargs = {"base_url": os.environ["OPENAI_API_BASE"]} if os.environ.get("OPENAI_API_BASE") else {}
                client = ChatOpenAI(model=MODEL_NAME, temperature=0, **kwargs)
            else:
                from standin import StandInModel
                client = StandInModel()
            self._local.client = client
        return client

    async def _start(self):
        from langchain_mcp_adapters.client import MultiServerMCPClient
        mcp_port, a2a_port = _free_port(), _free_port()
        S.serve_in_thread(TS.make_server().streamable_http_app(), "127.0.0.1", mcp_port, "mcp")
        S.serve_in_thread(S.build_cro_agent_app(port=a2a_port), "127.0.0.1", a2a_port, "a2a")
        if not (S.wait_for_port("127.0.0.1", mcp_port) and S.wait_for_port("127.0.0.1", a2a_port)):
            raise RuntimeError("the tool server or the risk officer's service did not start")
        client = MultiServerMCPClient({"alloc": {"url": f"http://127.0.0.1:{mcp_port}/mcp", "transport": "streamable_http"}})
        tool_map = {t.name: t for t in await client.get_tools()}

        async def call_mcp(name, args, case_id=None):
            result = await tool_map[name].ainvoke(args)
            return result if isinstance(result, str) else "\n".join(
                b.get("text", "") if isinstance(b, dict) else str(b) for b in result)
        self.cro = S.CROClient(f"http://127.0.0.1:{a2a_port}")
        await self.cro.discover()
        A.RUNTIME.update(get_llm=self.get_llm, tools=[tool_map[f.__name__] for f in TS.SPECIALIST_TOOLS],
                         call_tool=call_mcp, cro_call=self.cro.review, knowledge_enabled=True, max_parallel=3)
        self.graph = G.build_graph()
        self.ports = {"mcp": mcp_port, "a2a": a2a_port}

    # ---- cases ----
    def custom_case(self, as_of: Optional[str], forecasts: str, equity_cap: Optional[float], stale_brief: bool,
                    extra_asset: str, extra_weight: float) -> Dict[str, Any]:
        """Build a case from the form and prove its outcome by arithmetic before any agent runs."""
        case_id = "U-" + uuid.uuid4().hex[:6]
        if equity_cap is None:
            governing = T.base_policy()
        else:
            low = T.base_policy()["bounds"]["global_equity"][0]
            governing = T.policy_variant(f"Your variant: global equity capped at {equity_cap:.0%}",
                                         bounds={"global_equity": [min(low, max(equity_cap - 0.05, 0.0)), equity_cap]})
        extra = None
        if extra_asset.strip():
            extra = {"asset": extra_asset.strip().lower(), "weight": extra_weight,
                     "text": f"Also add a {extra_weight:.0%} allocation to {extra_asset.strip()}."}
        weights = {"equilibrium": C.EQUILIBRIUM, "conditional": C.CONDITIONAL}[forecasts]
        case = {"id": case_id, "title": "Your case", "what_it_tests": "A case entered in the app.",
                "governing_policy": governing,
                "construction_policy": T.base_policy() if (stale_brief and equity_cap is not None) else None,
                "as_of": as_of, "forecast_weights": weights, "extra_request": extra, "expected": {}, "basis": []}
        ref = C.reference_outcome(case, self.prices)
        case["proof"] = ref
        if ref.get("determinate"):
            case["expected"] = {k: ref[k] for k in ("final_status", "human_review", "rework", "portfolio")}
        C.TEST_CASES.append(case)
        return case

    def preset(self, case_id: str) -> Dict[str, Any]:
        case = dict(self.presets[case_id])
        case["proof"] = C.reference_outcome(case, self.prices)
        return case

    # ---- runs ----
    def start_run(self, case: Dict[str, Any]) -> Dict[str, Any]:
        """Start a case. Returns {'queue', 'config'}; read messages from the queue until DONE."""
        q: "queue.Queue[Any]" = queue.Queue()
        config = G.new_config(case["id"])
        shadow: Dict[str, Any] = dict(A.initial_state(case))

        def on_event(node, output):
            nonlocal shadow
            if node == "__interrupt__" or not isinstance(output, dict):
                return
            shadow = A.apply_delta(shadow, output)
            for m in F.messages_for(node, output, shadow):
                q.put(m)
            nxt = output.get("next_agent") if node == "supervisor" else None
            if nxt and nxt != "end":
                q.put({"kind": "_working", "who": "panel" if nxt == "construction" else nxt})
            elif node != "supervisor":
                q.put({"kind": "_working", "who": "supervisor"})

        async def go():
            try:
                await G.run_case(self.graph, case, config=config, on_event=on_event)
                values = self.graph.get_state(config).values
                q.put({"kind": "_end", "pending": G.get_pending_review(self.graph, config),
                       "outcome": A.outcome_of(values), "values": self._summary(values)})
            except Exception as exc:                                    # shown in the thread, never swallowed
                q.put({"kind": "_error", "text": f"{type(exc).__name__}: {exc}"})
            q.put(DONE)
        q.put({"kind": "_working", "who": "supervisor"})
        asyncio.run_coroutine_threadsafe(go(), self.loop)
        return {"queue": q, "config": config}

    def decide(self, config: dict, decision: str, reviewer_id: str, notes: str, acknowledged: bool) -> Dict[str, Any]:
        """The committee's decision. Raises ValueError with the reason if the response is not valid."""
        values = self._call(G.resume_with_decision(self.graph, config, decision, reviewer_id, notes, acknowledged), 300)
        return {"outcome": A.outcome_of(values), "values": self._summary(values)}

    @staticmethod
    def _summary(v: Dict[str, Any]) -> Dict[str, Any]:
        keys = ("final_status", "ai_status", "committee_decision", "committee_notes", "reviewer_id", "final_weights",
                "final_report", "selection", "review_reasons", "revision_count", "regime", "board_memo")
        out = {k: v.get(k) for k in keys}
        out["tool_calls"] = len(v.get("tool_trace", []))
        return out
