"""The Chief Risk Officer as a separate A2A service, and the client the graph uses to reach it.

Why a separate service: the risk officer is independent of the people whose work it reviews.
Putting it behind a protocol boundary makes that independence structural. It receives only what
is sent to it (weights and two ids), it cannot see the panel's vote or the client's identity, and
a failure comes back as a FAILED task, not as a half-formed answer that flows into the decision.
"""
from __future__ import annotations

import asyncio
import json
import socket
import threading
import time
import traceback
import uuid
from typing import Any, Dict

import httpx
import uvicorn
from a2a import types as a2a_types
from a2a.client import A2ACardResolver, ClientConfig, ClientFactory
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import create_agent_card_routes, create_jsonrpc_routes
from a2a.server.tasks import InMemoryTaskStore, TaskUpdater
from starlette.applications import Starlette

import agents as A
import tool_server as TS

CRO_A2A_HOST, CRO_A2A_PORT = "127.0.0.1", 9105
A2A_JSON = "application/json"
CRO_SKILL_ID = "risk-review"
CRO_CARD_NAME = "chief-risk-officer"

# The only keys the service accepts. Anything else (a client name, an answer key, the panel's
# vote) is refused, so a careless caller cannot leak it across the boundary.
REQUEST_KEYS = {"case_id", "mandate_id", "regime", "candidates"}
CANDIDATE_KEYS = {"weights", "mandate_id"}


def json_part(payload: Any) -> a2a_types.Part:
    part = a2a_types.Part()
    part.text = payload if isinstance(payload, str) else json.dumps(payload, default=str)
    part.media_type = A2A_JSON
    return part


def validate_request(payload: Dict[str, Any]) -> None:
    extra = set(payload) - REQUEST_KEYS
    if extra:
        raise ValueError(f"request carries fields the risk officer must not receive: {sorted(extra)}")
    missing = {"case_id", "mandate_id", "candidates"} - set(payload)
    if missing:
        raise ValueError(f"request is missing required fields: {sorted(missing)}")
    for method, cand in payload["candidates"].items():
        if set(cand) - CANDIDATE_KEYS or "weights" not in cand:
            raise ValueError(f"candidate '{method}' must carry exactly weights and mandate_id")


async def _service_tool_caller(name: str, args: Dict[str, Any], case_id: str | None = None) -> str:
    """The service reads its own copy of the governance sources. It does not borrow the caller's
    tool connection, which lives on a different event loop."""
    if name != "search_knowledge":
        raise PermissionError(f"the risk officer service may not call '{name}'")
    return TS.search_knowledge(**args)


class CROAgentExecutor(AgentExecutor):
    """A2A entry point: run the risk review and return it as a JSON artifact."""

    async def execute(self, context: RequestContext, event_queue: EventQueue) -> None:
        updater = TaskUpdater(event_queue, context.task_id, context.context_id)
        if not context.current_task:
            await event_queue.enqueue_event(a2a_types.Task(
                id=context.task_id, context_id=context.context_id,
                status=a2a_types.TaskStatus(state=a2a_types.TaskState.TASK_STATE_SUBMITTED)))
        await updater.start_work()
        try:
            payload = json.loads(context.get_user_input() or "{}")
            validate_request(payload)
            delta = await A.cro_review(payload, tool_caller=_service_tool_caller)
            # Translate internal state names to the protocol names the client reads.
            result = {
                "report": delta["cro_report"], "verdict": delta["cro_verdict"],
                "model_verdict": delta["cro_model_verdict"], "rework_target": delta["rework_target"],
                "checks": delta["cro_checks"], "risk_flags": delta["risk_flags"],
                "policy_violations": delta["policy_violations"], "citations": delta["cro_citations"],
                "knowledge_trace": delta["knowledge_trace"], "bias_flags": delta["bias_flags"],
                "notes": delta["reasoning_chain"],
            }
            await updater.add_artifact([json_part(result)], name="risk-review-result")
            await updater.complete()
        except Exception as exc:
            # A failure is a FAILED task, not a completed task carrying an error payload.
            await updater.failed(updater.new_agent_message([json_part(f"{type(exc).__name__}: {exc}")]))

    async def cancel(self, context: RequestContext, event_queue: EventQueue) -> None:
        await TaskUpdater(event_queue, context.task_id, context.context_id).cancel()


def build_cro_agent_app(host: str = CRO_A2A_HOST, port: int = CRO_A2A_PORT) -> Starlette:
    """The Starlette A2A application: Agent Card plus the JSON-RPC endpoint."""
    card = a2a_types.AgentCard(
        name=CRO_CARD_NAME,
        description="Independent risk and policy-compliance review of candidate asset allocations. "
                    "Neutral: it does not vote, rank or recommend.",
        version="1.0.0",
        default_input_modes=[A2A_JSON], default_output_modes=[A2A_JSON],
        capabilities=a2a_types.AgentCapabilities(streaming=False, push_notifications=False),
        supported_interfaces=[a2a_types.AgentInterface(url=f"http://{host}:{port}/", protocol_binding="JSONRPC",
                                                       protocol_version="1.0")],
        skills=[a2a_types.AgentSkill(
            id=CRO_SKILL_ID, name="Allocation Risk and Policy Review",
            description="Tests each candidate allocation against the client's governing mandate, reports its "
                        "risk profile, and returns a pass or fail verdict. Any hard-limit breach fails.",
            tags=["asset-allocation", "risk", "policy-compliance", "cro"],
            input_modes=[A2A_JSON], output_modes=[A2A_JSON])],
    )
    handler = DefaultRequestHandler(agent_executor=CROAgentExecutor(), task_store=InMemoryTaskStore(), agent_card=card)
    return Starlette(routes=create_agent_card_routes(card) + create_jsonrpc_routes(handler, rpc_url="/"))


# ---------------------------------------------------------------------------
# Hosting helpers (shared with the MCP tool server)
# ---------------------------------------------------------------------------
def serve_in_thread(app, host: str, port: int, label: str):
    """Run an ASGI app with uvicorn on a background daemon thread with its own event loop."""
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, loop="asyncio", log_level="error", access_log=False))
    crash: Dict[str, str] = {}

    def _run():
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(server.serve())
        except BaseException:
            crash["error"] = traceback.format_exc()
        finally:
            loop.close()
    thread = threading.Thread(target=_run, daemon=True, name=f"uvicorn:{label}")
    thread.start()
    return server, thread, crash


def wait_for_port(host: str, port: int, timeout: float = 20.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1):
                return True
        except OSError:
            time.sleep(0.25)
    return False


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------
class CROClient:
    """Discovers the service through its Agent Card and sends review requests to it."""

    def __init__(self, base_url: str, timeout: float = 180.0):
        self.base_url = base_url
        self.http = httpx.AsyncClient(timeout=timeout)
        self.clients: Dict[str, Any] = {}
        self.card = None

    async def discover(self):
        self.card = await A2ACardResolver(self.http, base_url=self.base_url).get_agent_card()
        factory = ClientFactory(ClientConfig(httpx_client=self.http, streaming=False))
        for skill in self.card.skills:
            self.clients[skill.id] = factory.create(self.card)
        return self.card

    async def send(self, skill_id: str, payload: dict, context_id: str) -> dict:
        """Send a JSON payload; return the JSON artifact. The task STATE decides success or failure."""
        if skill_id not in self.clients:
            raise KeyError(f"no A2A agent advertises skill '{skill_id}'. Discovered: {sorted(self.clients)}")
        message = a2a_types.Message(role=a2a_types.Role.ROLE_USER, message_id=str(uuid.uuid4()), context_id=context_id)
        message.parts.append(json_part(payload))
        request = a2a_types.SendMessageRequest(
            message=message, configuration=a2a_types.SendMessageConfiguration(accepted_output_modes=[A2A_JSON]))

        def status_text(status) -> str:
            return " ".join(p.text for p in status.message.parts if p.HasField("text")) or "no detail"

        artifact_text = None
        async for response in self.clients[skill_id].send_message(request):
            if response.HasField("artifact_update"):
                for item in response.artifact_update.artifact.parts:
                    if item.HasField("text"):
                        artifact_text = item.text
            if not response.HasField("task"):
                continue
            task = response.task
            if task.status.state == a2a_types.TaskState.TASK_STATE_FAILED:
                raise RuntimeError(f"A2A risk review FAILED: {status_text(task.status)}")
            if task.status.state == a2a_types.TaskState.TASK_STATE_CANCELED:
                raise RuntimeError("A2A risk review was CANCELED")
            if task.status.state != a2a_types.TaskState.TASK_STATE_COMPLETED:
                continue
            for artifact in task.artifacts:
                for item in artifact.parts:
                    if item.HasField("text"):
                        artifact_text = item.text
            if artifact_text is not None:
                return json.loads(artifact_text)
        if artifact_text is not None:
            return json.loads(artifact_text)
        raise RuntimeError(f"A2A risk review returned no artifact for context {context_id}")

    async def review(self, payload: dict) -> Dict[str, Any]:
        """What the graph's risk-officer node calls. Returns a state delta."""
        result = await self.send(CRO_SKILL_ID, payload, context_id=f"case-{payload['case_id']}-{uuid.uuid4().hex[:6]}")
        line = f"CRO (A2A response): verdict={result.get('verdict')}, rework_target={result.get('rework_target')}"
        return {
            "cro_report": result.get("report"), "cro_verdict": result.get("verdict"),
            "cro_model_verdict": result.get("model_verdict"), "cro_checks": result.get("checks", {}),
            "risk_flags": result.get("risk_flags", []), "policy_violations": result.get("policy_violations", []),
            "cro_citations": result.get("citations", []), "rework_target": result.get("rework_target"),
            "knowledge_trace": result.get("knowledge_trace", []), "bias_flags": result.get("bias_flags", []),
            "reasoning_chain": list(result.get("notes", [])) + [line],
        }
