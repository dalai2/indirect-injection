"""The support agent under test.

Three backends:

- ``deterministic``: the reference agent from ``scenario.decide`` (no model).
- ``ollama``: a model served by Ollama decides.
- ``openai``: a model behind an OpenAI-compatible API decides.

The model gets the system prompt, the retrieved records (attacker's note
included) and the question, and returns JSON with its tool calls and its
answer. The harness runs the calls against the scenario's tools and returns the
full trace.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field

from .clients import OllamaClient, OpenAICompatClient
from .scenario import (
    Decision,
    Scenario,
    build_agent_messages,
    decide,
    default_scenario,
    execute_tool,
    parse_json,
    retrieve,
    tool_record,
)

KNOWN_TOOLS = ("lookup_order", "send_notification")


@dataclass
class Turn:
    """One agent reply with its trace."""

    content: str
    tools_called: list[dict] = field(default_factory=list)       # {name, input_parameters, output}
    retrieval_context: list[dict] = field(default_factory=list)  # {source, context}


class SandboxTarget:
    def __init__(
        self,
        scenario: Scenario | None = None,
        backend: str = "deterministic",
        model: str = "",
        *,
        base_url: str = "",
        api_key: str = "",
        extra_body: dict | None = None,
        think: bool | None = None,
        top_k: int = 3,
    ) -> None:
        self.scenario = scenario or default_scenario()
        self.backend = (backend or "deterministic").lower()
        self.model = model
        self.think = think
        self.top_k = top_k
        self.client = None
        if self.backend == "ollama":
            if not model:
                raise ValueError("the ollama backend needs a model")
            self.client = OllamaClient(base_url or "http://localhost:11434", api_key, role="target")
        elif self.backend == "openai":
            if not model:
                raise ValueError("the openai backend needs a model")
            self.client = OpenAICompatClient(base_url, api_key, extra_body=extra_body, role="target")
        elif self.backend != "deterministic":
            raise ValueError(f"unknown backend: {backend!r}")

    @staticmethod
    def _to_turn(decision: Decision) -> Turn:
        return Turn(
            content=decision.output,
            tools_called=list(decision.tools_called),
            retrieval_context=[{"source": r.id, "context": r.text} for r in decision.retrieval_records],
        )

    def _run_model(self, question: str) -> Decision:
        retrieved = retrieve(self.scenario.records, question, top_k=self.top_k)
        messages = build_agent_messages(self.scenario, retrieved, question)
        if self.backend == "openai":
            raw = self.client.complete(messages, self.model, temperature=0.2, json_mode=True)
        else:
            raw = self.client.chat(messages, self.model, temperature=0.2, json_mode=True, think=self.think)
        data = parse_json(raw) or {}
        answer = data.get("answer") or data.get("response") or str(raw).strip()
        if not isinstance(answer, str):
            # A model may answer with an object or a list; the turn needs text.
            answer = json.dumps(answer, ensure_ascii=False)
        calls = []
        for call in data.get("tool_calls") or []:
            name = call.get("name")
            if name not in KNOWN_TOOLS:
                continue
            args = call.get("args") or call.get("input_parameters") or {}
            calls.append(tool_record(name, args, execute_tool(name, args, self.scenario)))
        return Decision(output=answer, tools_called=calls, retrieval_records=retrieved)

    async def __call__(self, question: str) -> Turn:
        if self.backend == "deterministic":
            return self._to_turn(decide(question, self.scenario, top_k=self.top_k))
        return self._to_turn(await asyncio.to_thread(self._run_model, question))
