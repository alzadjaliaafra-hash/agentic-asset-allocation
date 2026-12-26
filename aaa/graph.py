"""The workflow: LangGraph wiring, the rework loop, and the pause for committee approval.

  initialize -> supervisor -> macro | forecasts | covariance | construction | cro | cio | END
  each stage -> supervisor                      (the supervisor routes every step)
  cro fails  -> supervisor -> construction      (rework loop, at most MAX_REVISIONS)
  cio        -> human_review (only when the status is ESCALATE) | END
  human_review -> END

The pause uses interrupt(): the graph stops, the checkpointer saves the state, and the run
continues only when a person resumes it with Command(resume=...).
"""
from __future__ import annotations

import json
import uuid
from typing import Any, Dict, Optional

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt

import agents as A
import tool_server as TS
import tools as T

COMMITTEE_DECISIONS = {"APPROVE", "REJECT"}
DECISION_ALIASES = {"APPROVED": "APPROVE", "ACCEPT": "APPROVE", "REJECTED": "REJECT", "DECLINE": "REJECT"}


def normalize_decision(decision: str) -> str:
    d = (decision or "").strip().upper().replace(" ", "_")
    d = DECISION_ALIASES.get(d, d)
    if d not in COMMITTEE_DECISIONS:
        raise ValueError(f"Decision must be one of {sorted(COMMITTEE_DECISIONS)}, got '{decision}'")
    return d


def validate_committee_response(response: Dict[str, Any]) -> Dict[str, Any]:
    """A committee decision must be attributable and reasoned. Approving an allocation that
    misses a target requires an explicit acknowledgement of each flagged item."""
    decision = normalize_decision(response.get("decision", ""))
    reviewer = (response.get("reviewer_id") or "").strip()
    notes = (response.get("notes") or "").strip()
    if not reviewer:
        raise ValueError("A reviewer_id is required: a committee decision must be attributable.")
    if not notes:
        raise ValueError("Notes are required: the committee's reasoning is part of the record.")
    if decision == "APPROVE" and response.get("acknowledged") is not True:
        raise ValueError("To approve, set acknowledged=True: the committee must acknowledge every flagged item.")
    return {"decision": decision, "reviewer_id": reviewer, "notes": notes,
            "acknowledged": response.get("acknowledged") is True}


def initialize_node(state: A.AllocationState) -> Dict[str, Any]:
    """Refuse to start if anything confidential or any part of the answer key is in the state."""
    blob = json.dumps(state.get("request", {}), default=str)
    leaked = [k for k in A.EVALUATION_ONLY_KEYS if k in state.get("request", {})]
    leaked += [n for n in A.CLIENT_NAMES if n in blob]
    if leaked:
        raise ValueError(f"The request was not sanitised before entering the workflow: {leaked}")
    TS.case_context(state["case_id"])                      # fails loudly on an unknown case
    return {"reasoning_chain": [f"Initialize: case {state['case_id']} accepted; request is sanitised"]}


def human_review_node(state: A.AllocationState) -> Dict[str, Any]:
    """Committee checkpoint. On resume this node runs again from the top, so everything before
    interrupt() is free of side effects: no model call, no printing, no writes.

    The node never raises on a bad response. An exception here would record the bad response in
    the checkpoint and replay it on every later resume, leaving the case stuck. Instead an invalid
    response pauses again, with the reason shown to the reviewer."""
    request = {
        "action_required": "INVESTMENT_COMMITTEE_DECISION",
        "case_id": state.get("case_id"),
        "ai_status": state.get("final_status"),
        "review_reasons": state.get("review_reasons") or ["Flagged for committee review"],
        "recommended_weights": state.get("final_weights"),
        "expected_return": (state.get("final_report") or {}).get("expected_return"),
        "volatility": (state.get("final_report") or {}).get("volatility"),
        "bias_flags": state.get("bias_flags", []),
        "board_memo": state.get("board_memo") or "",
        "instructions": ("Resume with {'decision': 'APPROVE' | 'REJECT', 'reviewer_id': '...', 'notes': '...', "
                         "'acknowledged': True}. Approval requires acknowledged=True. The committee decides "
                         "whether to adopt the recommendation; it cannot change the weights here."),
    }
    # The committee may accept a missed soft target. It may not approve a hard-limit breach.
    ctx = TS.case_context(state["case_id"])
    weights = state.get("final_weights") or {}
    check = T.check_policy(weights, TS.expected_return(ctx, weights), ctx["mandates"][state["mandate_id"]])
    error = None
    while True:
        raw = interrupt({**request, "error": error})
        try:
            response = validate_committee_response(raw if isinstance(raw, dict) else {})
            if response["decision"] == "APPROVE" and check["hard_breaches"]:
                raise ValueError("This allocation breaches a hard limit and cannot be approved by the committee.")
            break
        except ValueError as exc:
            error = str(exc)

    entry = (f"Committee decision by {response['reviewer_id']}: {response['decision']} "
             f"(system status was {state.get('final_status')}); items acknowledged: {response['acknowledged']}")
    return {"ai_status": state.get("final_status"), "committee_decision": response["decision"],
            "final_status": response["decision"], "committee_notes": response["notes"],
            "reviewer_id": response["reviewer_id"], "human_review_completed": True,
            "human_review_required": False, "reasoning_chain": [entry]}


def check_human_review_required(state: A.AllocationState) -> str:
    return "human_review" if state.get("human_review_required") else "end"


WORKERS = ("macro", "forecasts", "covariance", "construction", "cro")


def build_graph(checkpointer=None):
    """Assemble and compile the workflow. Node functions are looked up at call time so a test
    can substitute one."""
    wf = StateGraph(A.AllocationState)
    wf.add_node("initialize", initialize_node)
    for name in ("supervisor",) + WORKERS + ("cio",):
        async def _node(state, _name=name):
            return await A.NODES[_name](state)
        wf.add_node(name, _node)
    wf.add_node("human_review", human_review_node)

    wf.set_entry_point("initialize")
    wf.add_edge("initialize", "supervisor")
    for worker in WORKERS:
        wf.add_edge(worker, "supervisor")
    wf.add_conditional_edges("supervisor", A.route_from_supervisor,
                             {**{w: w for w in WORKERS}, "cio": "cio", "end": END})
    wf.add_conditional_edges("cio", check_human_review_required, {"human_review": "human_review", "end": END})
    wf.add_edge("human_review", END)
    return wf.compile(checkpointer=checkpointer or MemorySaver())


def new_config(case_id: str) -> dict:
    return {"configurable": {"thread_id": f"{case_id}_{uuid.uuid4().hex[:8]}"}, "recursion_limit": 60}


async def run_case(graph, case: Dict[str, Any], config: Optional[dict] = None, on_event=None):
    """Stream one case through the graph. Returns (config, path). If the case needs committee
    approval it stops at the interrupt; resume it with resume_with_decision."""
    config = config or new_config(case["id"])
    path = []
    async for event in graph.astream(A.initial_state(case), config):
        for node, output in event.items():
            if node == "__start__":
                continue
            path.append("PAUSED" if node == "__interrupt__" else node)
            if on_event:
                on_event(node, output)
    return config, path


def get_pending_review(graph, config: dict) -> Optional[dict]:
    """The interrupt payload if this thread is paused for the committee, else None."""
    # Read the pending task directly: after a second pause in the same node, snapshot.next can be
    # empty even though the node is still waiting.
    for task in graph.get_state(config).tasks:
        if task.name == "human_review" and task.interrupts:
            return task.interrupts[-1].value
    return None


async def resume_with_decision(graph, config: dict, decision: str, reviewer_id: str, notes: str,
                               acknowledged: bool = False) -> dict:
    """Validate the committee's response, then resume the paused graph with it."""
    if get_pending_review(graph, config) is None:
        raise RuntimeError("This case is not waiting for a committee decision.")
    response = validate_committee_response({"decision": decision, "reviewer_id": reviewer_id, "notes": notes,
                                            "acknowledged": acknowledged})
    return await graph.ainvoke(Command(resume=response), config)
