"""
title: OWUI Native Deep Research Multi-Agent Pipe
version: 0.8.3-owui-kb-model-citation-classes
requirements: httpx>=0.27.0, pydantic>=2.0.0

Clean multi-agent Pipe.

Design:
- Main agent sees 3 specialist tools: kb_agent, gis_agent, web_agent.
- Main agent always remains the router/orchestrator; explicit scopes only limit which specialist tools it can call.
- Specialists receive the original user request and maintain per-chat specialist_history_dialogue.
- Main agent keeps two separate dialogue histories: user_history_dialogue and agents_history_dialogue.
- user_history_dialogue is used for user-facing context; agents_history_dialogue is used for main_agent ↔ specialist communication and final review.
- Compact UI status mode reduces noisy per-tool start/finish messages.
- Agent interaction UI shows main_agent → specialist task handoff and specialist → main_agent result packet summary.
- Specialists return structured result packets to main_agent instead of final user-facing reports.
- A dedicated main-agent final review step re-reads the original question and integrates specialist packets into one final report.
- KB agent is delegated to an OpenWebUI model agent (default: skilledagentyulong).
- The pipe no longer exposes KB underlying tools to kb_agent and no longer simulates a KB tool loop.
- GIS and Web specialists keep the previous tool-loop implementation unchanged.
- No automatic KB scope injection, no remembered KB IDs, no synthetic working-memory notes.
- No legacy single-agent prompt block.

Changes in 0.8.1:
- Replaced the internal kb_agent specialist with a clean OpenWebUI model-agent call.
- Default KB model id: skilledagentyulong.
- Removed KB tool_ids/tool schema plumbing from the kb_agent delegation path.
- Preserved gis_agent and web_agent behavior.
"""

from __future__ import annotations

import ast
import inspect
import json
import re
import time
import uuid
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any, Optional, ClassVar

import httpx
from pydantic import BaseModel, Field

VERSION = "0.8.3-owui-kb-model-citation-classes"


def truncate_text(value: Any, limit: int = 400) -> str:
    text = str(value or "").replace("\n", " ").strip()
    return text[:limit] + ("…" if len(text) > limit else "")


def _slug(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9_]+", "_", str(value or "").strip())
    value = re.sub(r"_+", "_", value).strip("_")
    return value or "tool"


class Pipe:
    class Valves(BaseModel):
        LLM_BASE_URL: str = Field(default="http://127.0.0.1:11436/v1")
        LLM_API_KEY: str = Field(default="EMPTY")
        LLM_MODEL: str = Field(default="Qwen/Qwen3.5-35B-A3B-GPTQ-Int4")
        LLM_TEMPERATURE: float = Field(default=0.15)

        MAIN_MAX_ITERATIONS: int = Field(default=6)
        SPECIALIST_MAX_ITERATIONS: int = Field(default=8)
        STREAM_FINAL_ANSWER: bool = Field(default=True)
        AVAILABLE_TOOL_IDS: str = Field(
            default="",
            description="Optional comma-separated regular tool IDs. Empty = use metadata['tool_ids'].",
        )
        IGNORE_ATTACHED_CHAT_FILES: bool = Field(default=True)

        OWUI_BASE_URL: str = Field(default="")
        OWUI_SERVICE_TOKEN: str = Field(
            default="", description="Bearer token for REST web helper."
        )
        GIS_BASE_URL: str = Field(default="http://172.17.0.1:10002")

        DEBUG_PRINTS: bool = Field(default=False)

        _INTERNAL_DEFAULTS: ClassVar[dict[str, Any]] = {
            "LLM_TIMEOUT_SECONDS": 180.0,
            "LLM_MAX_TOKENS": 4096,
            "FINAL_MAX_TOKENS": 4096,
            "TOOL_RESULT_MAX_CHARS": 6000,
            "ENABLE_UI_STATUS_EVENTS": True,
            "COLLECT_TOOL_SOURCES": True,
            "EMIT_OPENWEBUI_CITATION_EVENTS": True,
            "SOURCE_MAX_ITEMS": 12,
            "SOURCE_MIN_SNIPPET_CHARS": 30,
            "KB_AGENT_MODEL_ID": "skilledagentyulong",
            "KB_AGENT_CHAT_ENDPOINTS": "/api/chat/completions,/api/v1/chat/completions,/chat/completions",
            "KB_AGENT_TIMEOUT_SECONDS": 300.0,
            "KB_AGENT_REQUIRE_OWUI": True,
            "OWUI_KB_MODEL_COLLECT_CITATIONS": True,
            "INJECT_REST_AGENT_TOOLS": True,
            "REST_PREFLIGHT_WEB_ENDPOINT": "/api/v1/retrieval/process/web/search",
            "AGENT_HISTORY_ENABLED": True,
            "AGENT_HISTORY_MAX_MESSAGES": 16,
            "AGENT_HISTORY_ITEM_MAX_CHARS": 1800,
            "AGENT_HISTORY_CONTEXT_MAX_CHARS": 10000,
            "UI_STATUS_MODE": "compact",  # compact | verbose
            "UI_TOOL_ARGS_MAX_CHARS": 90,
            "UI_SHOW_UNDERLYING_TOOL_START": False,
            "UI_SHOW_UNDERLYING_TOOL_FINISH": False,
            "UI_SHOW_COUNT_REDUCTION_NOTES": False,
            "UI_SHOW_KB_QUERY_DETAILS": True,
            "UI_KB_QUERY_MAX_CHARS": 180,
            "UI_KB_SCOPE_MAX_CHARS": 220,
            "UI_KB_FILE_NAMES_MAX": 3,
            "UI_SHOW_REST_HELPER_INJECTION": False,
            "UI_SHOW_AGENT_INTERACTIONS": True,
            "UI_AGENT_TASK_MAX_CHARS": 320,
            "UI_AGENT_CONSTRAINTS_MAX_CHARS": 180,
            "UI_AGENT_RESULT_MAX_CHARS": 520,
            "UI_ERROR_MAX_CHARS": 900,
            "FINAL_SYNTHESIS_USE_STREAM": False,
            "SPECIALIST_PACKET_RESULT_MAX_CHARS": 4500,
            "FINAL_SYNTHESIS_PACKET_MAX_CHARS": 14000,
            "FINAL_SYNTHESIS_HISTORY_MAX_CHARS": 7000,
        }

        def __getattr__(self, name: str) -> Any:
            if name in self.__class__._INTERNAL_DEFAULTS:
                return self.__class__._INTERNAL_DEFAULTS[name]
            raise AttributeError(name)

    def __init__(self):
        self.type = "pipe"
        self.id = "owui-native-deep-research"
        self.name = f"OWUI Native Deep Research v{VERSION}"
        self.valves = self.Valves()
        # Per-chat dialogue memory. This intentionally stores dialogue only, not structured agent state.
        # Layout per session:
        # - user_history_dialogue: user ↔ final assistant communication
        # - agents_history_dialogue: main_agent ↔ specialist handoffs/returns
        # - specialist_history_dialogue: each specialist's own dialogue continuity
        self._agent_history_dialogues: dict[str, dict[str, Any]] = {}
        self._debug("initialized", {"version": VERSION, "model": self.valves.LLM_MODEL})

    def pipes(self):
        return [{"id": self.id, "name": self.name}]

    async def pipe(
        self,
        body: dict,
        __user__: Optional[dict[str, Any]] = None,
        __event_emitter__=None,
        __metadata__: Optional[dict[str, Any]] = None,
        __messages__: Optional[list[dict[str, Any]]] = None,
        __files__: Optional[list[dict[str, Any]]] = None,
        __request__=None,
        __model__: Optional[dict[str, Any]] = None,
        __event_call__=None,
        __oauth_token__: Optional[dict[str, Any]] = None,
        __chat_id__: Optional[str] = None,
        __message_id__: Optional[str] = None,
        __id__: Optional[str] = None,
        **kwargs,
    ):
        started = time.time()
        body = body or {}
        metadata = __metadata__ or body.get("metadata", {}) or {}
        messages = __messages__ or body.get("messages", []) or []
        query = self._latest_user_message(messages)
        session_key = self._session_key(body, metadata, __chat_id__)
        self._ensure_agent_history_dialogues(session_key)

        if self._is_title_generation_task(query):
            yield json.dumps({"title": "🔎 Research"}, ensure_ascii=False)
            return

        await self._emit(
            __event_emitter__, f"🧭 Multi-agent pipe started v{VERSION}", done=False
        )
        await self._emit(
            __event_emitter__,
            f"🤖 LLM endpoint: {self.valves.LLM_BASE_URL.rstrip('/')} | model: {self.valves.LLM_MODEL}",
            done=False,
        )

        extra_params = {
            "__user__": __user__,
            "__event_emitter__": __event_emitter__,
            "__event_call__": __event_call__,
            "__request__": __request__,
            "__model__": __model__,
            "__body__": body,
            "__metadata__": metadata,
            "__chat_id__": __chat_id__ or metadata.get("chat_id"),
            "__message_id__": __message_id__ or metadata.get("message_id"),
            "__oauth_token__": __oauth_token__,
            "__messages__": messages,
            "__files__": (
                []
                if self.valves.IGNORE_ATTACHED_CHAT_FILES
                else (
                    (__files__ or body.get("files", []))
                    if isinstance(body, dict)
                    else (__files__ or [])
                )
            ),
            "__tool_sources__": [],
            "__latest_user_query__": query,
            "__session_key__": session_key,
            "__specialist_packets__": [],
        }

        underlying_tools = await self._load_underlying_tools(
            request=__request__,
            user=__user__,
            model=__model__,
            metadata=metadata,
            extra_params=extra_params,
            self_tool_id=__id__,
            event_emitter=__event_emitter__,
        )
        extra_params["__tool_aliases__"] = self._build_tool_aliases(underlying_tools)

        specialist_scope = self._explicit_specialist_scope(query)

        # Main agent is always used. Explicit scopes only restrict the visible
        # specialist set (for example KB-only -> main agent sees kb_agent only).
        # The selected specialist still receives the original user request and
        # keeps its own discovery/search/query/analyze loop.
        specialist_tools = self._make_specialist_agent_tools(
            underlying_tools, extra_params, specialist_scope
        )

        await self._emit(
            __event_emitter__,
            f"🧠 Main agent → {', '.join(sorted(specialist_tools))} | tools: {len(underlying_tools)} | user/agents history: on",
            done=False,
        )

        try:
            result = await self._run_tool_loop(
                agent_name="main_agent",
                system_prompt=self._main_agent_prompt(),
                messages=self._build_messages_for_agent(messages),
                tools_dict=specialist_tools,
                extra_params=extra_params,
                event_emitter=__event_emitter__,
                max_iterations=int(self.valves.MAIN_MAX_ITERATIONS),
            )
        except Exception as exc:
            self._debug("main_agent_failed", f"{type(exc).__name__}: {exc}")
            await self._emit(
                __event_emitter__,
                f"❌ Main agent failed: {type(exc).__name__}",
                done=True,
            )
            yield "Main agent failed. Check server logs for details."
            return

        prepared_sources = self._prepare_sources(
            extra_params.get("__tool_sources__") or [], query=query
        )
        if prepared_sources:
            await self._emit(
                __event_emitter__,
                f"🔖 Citation sources prepared: {len(prepared_sources)}",
                done=False,
            )
            await self._emit_openwebui_citations(__event_emitter__, prepared_sources)

        specialist_packets = extra_params.get("__specialist_packets__") or []
        await self._emit(
            __event_emitter__,
            f"🧩 Final synthesis from {len(specialist_packets)} specialist packet(s)",
            done=False,
        )
        final_messages = self._build_final_synthesis_messages(
            user_query=query,
            conversation_messages=messages,
            main_result=result,
            specialist_packets=specialist_packets,
            prepared_sources=prepared_sources,
            extra_params=extra_params,
        )
        final_messages = self._inject_citation_context(final_messages, prepared_sources)
        final_fallback = self._fallback_synthesis_from_packets(
            user_query=query,
            specialist_packets=specialist_packets,
            prepared_sources=prepared_sources,
        )
        # For synthesis, prefer non-streaming by default. Some OpenAI-compatible
        # local endpoints occasionally return no streamed content for long
        # synthesis prompts; never fall back to the main-agent routing placeholder.
        use_stream_for_synthesis = bool(
            getattr(self.valves, "FINAL_SYNTHESIS_USE_STREAM", False)
        )
        final_answer_for_history = ""
        if self.valves.STREAM_FINAL_ANSWER and use_stream_for_synthesis:
            emitted = False
            chunks: list[str] = []
            async for chunk in self._final_without_tools_stream(
                final_messages, synthesis=True
            ):
                emitted = True
                chunks.append(str(chunk))
                yield chunk
            if emitted:
                final_answer_for_history = "".join(chunks)
            else:
                answer = await self._final_without_tools(final_messages, synthesis=True)
                final_answer_for_history = answer or final_fallback
                yield final_answer_for_history
        else:
            answer = await self._final_without_tools(final_messages, synthesis=True)
            final_answer_for_history = answer or final_fallback
            yield final_answer_for_history

        self._append_user_history_dialogue(extra_params, query, final_answer_for_history)

        await self._emit(
            __event_emitter__,
            f"✅ Multi-agent pipe finished in {time.time() - started:.1f}s",
            done=True,
        )

    # ------------------------------------------------------------------
    # Prompts
    # ------------------------------------------------------------------

    def _current_datetime(self) -> str:
        return datetime.now(timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")

    def _format_prompt(self, prompt: str) -> str:
        return prompt.replace("{{CURRENT_DATETIME}}", self._current_datetime())

    # ------------------------------------------------------------------
    # Agent dialogue history
    # ------------------------------------------------------------------

    def _session_key(
        self, body: dict, metadata: dict[str, Any], chat_id: Optional[str]
    ) -> str:
        key = chat_id or (metadata or {}).get("chat_id") or (body or {}).get("chat_id")
        if key:
            return str(key)
        # If OpenWebUI does not provide a chat_id, avoid leaking history between chats.
        return "ephemeral:" + str(uuid.uuid4())

    def _ensure_agent_history_dialogues(
        self, session_key: str
    ) -> dict[str, Any]:
        """Ensure separate user/agent/specialist dialogue channels for this chat."""
        if session_key not in self._agent_history_dialogues:
            self._agent_history_dialogues[session_key] = {
                "user_history_dialogue": [],
                "agents_history_dialogue": [],
                "specialist_history_dialogue": {
                    "kb_agent": [],
                    "gis_agent": [],
                    "web_agent": [],
                },
            }
        else:
            root = self._agent_history_dialogues[session_key]
            root.setdefault("user_history_dialogue", [])
            root.setdefault("agents_history_dialogue", [])
            root.setdefault("specialist_history_dialogue", {})
            for name in ("kb_agent", "gis_agent", "web_agent"):
                root["specialist_history_dialogue"].setdefault(name, [])
        return self._agent_history_dialogues[session_key]

    def _get_dialogue_root(self, extra_params: dict[str, Any]) -> dict[str, Any]:
        session_key = str(extra_params.get("__session_key__") or "")
        if not session_key:
            return {
                "user_history_dialogue": [],
                "agents_history_dialogue": [],
                "specialist_history_dialogue": {
                    "kb_agent": [],
                    "gis_agent": [],
                    "web_agent": [],
                },
            }
        return self._ensure_agent_history_dialogues(session_key)

    def _get_user_history_dialogue(self, extra_params: dict[str, Any]) -> list[dict[str, str]]:
        if not getattr(self.valves, "AGENT_HISTORY_ENABLED", True):
            return []
        return self._get_dialogue_root(extra_params).setdefault("user_history_dialogue", [])

    def _get_agents_history_dialogue(self, extra_params: dict[str, Any]) -> list[dict[str, str]]:
        if not getattr(self.valves, "AGENT_HISTORY_ENABLED", True):
            return []
        return self._get_dialogue_root(extra_params).setdefault("agents_history_dialogue", [])

    def _get_agent_history_dialogue(
        self, agent_name: str, extra_params: dict[str, Any]
    ) -> list[dict[str, str]]:
        """Backward-compatible accessor used by specialist loops.

        main_agent no longer uses a single mixed history. It gets user_history_dialogue
        plus agents_history_dialogue as separate context blocks. Specialists get only
        their own specialist_history_dialogue.
        """
        if not getattr(self.valves, "AGENT_HISTORY_ENABLED", True):
            return []
        if agent_name == "main_agent":
            return self._get_user_history_dialogue(extra_params)
        root = self._get_dialogue_root(extra_params)
        specialists = root.setdefault("specialist_history_dialogue", {})
        return specialists.setdefault(agent_name, [])

    def _history_input_from_messages(self, messages: list[dict[str, Any]]) -> str:
        for m in reversed(messages or []):
            if isinstance(m, dict) and m.get("role") == "user" and m.get("content"):
                return str(m.get("content") or "")
        return ""

    def _format_dialogue_items(self, items: list[dict[str, Any]], max_chars: int) -> str:
        lines: list[str] = []
        total = 0
        for item in reversed(items or []):
            role = item.get("role") or item.get("type") or "entry"
            if "from" in item or "to" in item:
                role = f"{item.get('from', '')}→{item.get('to', '')}:{item.get('type', 'message')}"
            content = item.get("content") or item.get("summary") or item.get("task") or ""
            if item.get("constraints"):
                content += f" | constraints: {item.get('constraints')}"
            if item.get("status"):
                content += f" | status: {item.get('status')}"
            line = f"{role}: {content}"
            if total + len(line) > max_chars:
                break
            lines.append(line)
            total += len(line)
        lines.reverse()
        return "\n".join(lines)

    def _agent_history_context_messages(
        self, agent_name: str, extra_params: dict[str, Any]
    ) -> list[dict[str, str]]:
        if not getattr(self.valves, "AGENT_HISTORY_ENABLED", True):
            return []
        max_chars = int(getattr(self.valves, "AGENT_HISTORY_CONTEXT_MAX_CHARS", 10000))
        messages: list[dict[str, str]] = []

        user_history_text = self._format_dialogue_items(
            self._get_user_history_dialogue(extra_params), max_chars // 2
        )
        if user_history_text:
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "Previous user_history_dialogue for this chat. Use it for user-facing context, "
                        "preferences, constraints, and continuity. It is not a source citation.\n"
                        + user_history_text
                    ),
                }
            )

        if agent_name == "main_agent":
            agents_history_text = self._format_dialogue_items(
                self._get_agents_history_dialogue(extra_params), max_chars // 2
            )
            if agents_history_text:
                messages.append(
                    {
                        "role": "system",
                        "content": (
                            "Previous agents_history_dialogue for this chat. This is main_agent ↔ specialist "
                            "communication history. Use it to avoid duplicate routing and for final review.\n"
                            + agents_history_text
                        ),
                    }
                )
            return messages

        specialist_history = self._get_agent_history_dialogue(agent_name, extra_params)
        specialist_history_text = self._format_dialogue_items(specialist_history, max_chars // 2)
        if specialist_history_text:
            messages.append(
                {
                    "role": "system",
                    "content": (
                        f"Previous {agent_name} specialist_history_dialogue for this chat. "
                        "Use it for specialist continuity and to avoid repeating already completed searches. "
                        "It is not structured state and not a source citation.\n"
                        + specialist_history_text
                    ),
                }
            )
        return messages

    def _append_agent_history_dialogue(
        self,
        agent_name: str,
        extra_params: dict[str, Any],
        user_text: str,
        assistant_text: str,
    ) -> None:
        """Append specialist dialogue only.

        main_agent user-facing history is stored by _append_user_history_dialogue,
        and main ↔ specialist communication is stored by _append_agents_history_dialogue.
        """
        if not getattr(self.valves, "AGENT_HISTORY_ENABLED", True):
            return
        if agent_name == "main_agent":
            return
        history = self._get_agent_history_dialogue(agent_name, extra_params)
        limit = int(getattr(self.valves, "AGENT_HISTORY_ITEM_MAX_CHARS", 1800))
        if user_text:
            history.append({"role": "user", "content": truncate_text(user_text, limit)})
        if assistant_text:
            history.append({"role": "assistant", "content": truncate_text(assistant_text, limit)})
        self._trim_dialogue(history)

    def _append_user_history_dialogue(self, extra_params: dict[str, Any], user_text: str, assistant_text: str) -> None:
        if not getattr(self.valves, "AGENT_HISTORY_ENABLED", True):
            return
        history = self._get_user_history_dialogue(extra_params)
        limit = int(getattr(self.valves, "AGENT_HISTORY_ITEM_MAX_CHARS", 1800))
        if user_text:
            history.append({"role": "user", "content": truncate_text(user_text, limit)})
        if assistant_text:
            history.append({"role": "assistant", "content": truncate_text(assistant_text, limit)})
        self._trim_dialogue(history)

    def _append_agents_history_dialogue(self, extra_params: dict[str, Any], entry: dict[str, Any]) -> None:
        if not getattr(self.valves, "AGENT_HISTORY_ENABLED", True):
            return
        history = self._get_agents_history_dialogue(extra_params)
        limit = int(getattr(self.valves, "AGENT_HISTORY_ITEM_MAX_CHARS", 1800))
        clean: dict[str, str] = {}
        for key, value in (entry or {}).items():
            if value is None:
                continue
            clean[str(key)] = truncate_text(value, limit)
        if clean:
            history.append(clean)
        self._trim_dialogue(history)

    def _trim_dialogue(self, history: list[dict[str, Any]]) -> None:
        max_messages = int(getattr(self.valves, "AGENT_HISTORY_MAX_MESSAGES", 16))
        if max_messages > 0 and len(history) > max_messages:
            del history[:-max_messages]

    def _main_agent_prompt(self) -> str:
        return self._format_prompt("""
You are the master geology research orchestrator.
Date: {{CURRENT_DATETIME}}
Language: always match the user's language.

You have exactly three specialist tools:
- kb_agent: knowledge-base and document evidence.
- gis_agent: GIS, maps, layers, coordinates, spatial projects, Data Cube, modeling, study cards.
- web_agent: public web/current/broad external information.

Core rules:
1. You are always the router/orchestrator. Never use underlying KB/GIS/Web tools directly; call the appropriate specialist agent.
2. Enforce the user's source restrictions per evidence class, but do not drop an explicitly requested specialist. If the user asks for a KB-only comparison and then explicitly asks to also check GIS/web, treat it as staged work: KB comparison first, then GIS/web as separate evidence classes.
3. If the user says only knowledge bases / только базами знаний / только БЗ / 只用知识库 and does NOT also explicitly request GIS/web in the same task, call kb_agent only.
4. Never call GIS unless the user explicitly asks for GIS, maps, coordinates, layers, spatial analysis, Data Cube, modeling, or study cards.
5. Never call web if the user explicitly forbids web. If the user asks to use KB only for one stage but also asks to check the internet later, web_agent is allowed only for that later web evidence stage.
6. Use web_agent only for public/current/broad external information or when KB evidence is insufficient and web is allowed.
7. For KB tasks, do not rewrite the task into a rigid workflow and do not solve the KB task yourself. Call kb_agent with the user's original request as the primary task and put only source restrictions in constraints. kb_agent is an OpenWebUI model agent and owns its own native knowledge workflow.
8. If only one specialist is available because of an explicit scope, call that specialist once first. After it returns, preserve its evidence and citations; only lightly organize the final answer. Do not reinterpret unsupported facts.
9. Do not mix objects. Treat filenames and source metadata as evidence boundaries.
10. Specialist tools return structured result packets. After collecting them, stop routing and let the dedicated final synthesis step integrate the packets. Do not attempt to write the user-facing final report inside the routing loop.
11. Final answers must be concise, technical, and source-cited.
12. If a field is not verified by the requested source class, say "No data available for [X]" or "Not verified by available sources".
13. Do not invent citations or facts.
""".strip())

    def _kb_agent_prompt(self) -> str:
        # This prompt is sent as an additional delegation instruction to the
        # OpenWebUI KB model agent. The model's own system prompt, skills,
        # builtin knowledge tool, native function calling, citations, and
        # stopping behavior remain owned by OpenWebUI.
        return self._format_prompt("""
You are being called as kb_agent inside a larger multi-agent geology pipeline.
Date: {{CURRENT_DATETIME}}
Language: always match the user's language.

Your task class is knowledge-base / document evidence.
Use the OpenWebUI model's own native knowledge capabilities, citations, and tool behavior.
The outer pipe will not inject KB scope, will not pass KB tool schemas, and will not simulate a KB search/query/view loop.

Respect the router constraints exactly.
If the constraints say to use only knowledge bases / only KB / только базами знаний / только БЗ / 只用知识库, do not use web, GIS, maps, or public internet.

For comparison tasks, prefer this evidence structure:
1. Identify application/license/project documents.
2. Identify fund/archive/historical documents.
3. Extract claims from the application first.
4. Verify each claim against fund/archive materials.
5. Return a comparison matrix with status: confirmed / contradicted / partially confirmed / not verified by KB sources.

Every factual claim must be supported by native OpenWebUI citations or explicitly marked as not verified by KB sources.
Do not simulate tool calls in plain text. Do not write <tool_call>, <tool_code>, or pretend that search_knowledge_files/query_knowledge_files returned results. If native OpenWebUI KB tools/citations are unavailable, state that the KB evidence was not retrieved instead of inventing filenames, years, coordinates, grades, reserves, or citations.
Do not mention the outer pipe, packets, routing internals, or implementation details.
""".strip())

    def _gis_agent_prompt(self) -> str:
        return self._format_prompt("""
You are the GIS geology specialist.
Date: {{CURRENT_DATETIME}}
Language: always match the user's language.

Allowed domain: GIS only.
Use GIS tools only for explicit GIS/spatial tasks: maps, layers, coordinates, project extents, features, attachments, Data Cube, modeling, study cards, or spatial interpretation.
If a GIS tool returns a markdown map link, preserve it exactly as-is.
Do not use knowledge-base or web evidence.
Return concise technical results with project/layer/feature metadata and citations when available.
If data is missing, say "No data available for [X]".
""".strip())

    def _web_agent_prompt(self) -> str:
        return self._format_prompt("""
You are the public web research specialist.
Date: {{CURRENT_DATETIME}}
Language: always match the user's language.

Allowed domain: public web/current/broad external information only.
Prefer authoritative sources. Return concise findings with source title, URL/source metadata, publication date when available, and relevance.
Do not use GIS or knowledge-base tools.
If no reliable source is found, say "No data available for [X]".
""".strip())

    # ------------------------------------------------------------------
    # Tool loading and specialist wrappers
    # ------------------------------------------------------------------

    async def _load_underlying_tools(
        self,
        *,
        request: Any,
        user: Optional[dict[str, Any]],
        model: Optional[dict[str, Any]],
        metadata: dict[str, Any],
        extra_params: dict[str, Any],
        self_tool_id: Optional[str],
        event_emitter,
    ) -> dict[str, Any]:
        tools: dict[str, Any] = {}
        if request is not None:
            try:
                from open_webui.utils.tools import get_tools, get_builtin_tools

                ids = [
                    x.strip()
                    for x in self.valves.AVAILABLE_TOOL_IDS.split(",")
                    if x.strip()
                ]
                if not ids and isinstance(metadata.get("tool_ids"), list):
                    ids = [str(x) for x in metadata.get("tool_ids", [])]
                if self_tool_id:
                    ids = [x for x in ids if x != self_tool_id]
                ids = [x for x in ids if not x.startswith("builtin:")]
                if ids:
                    loaded = await self._maybe_await(
                        get_tools(
                            request=request,
                            tool_ids=ids,
                            user=self._user_obj(user),
                            extra_params=extra_params,
                        )
                    )
                    if isinstance(loaded, dict):
                        tools.update(loaded)

                features = (
                    metadata.get("features", {}) if isinstance(metadata, dict) else {}
                )
                builtins = await self._maybe_await(
                    get_builtin_tools(
                        request=request,
                        extra_params=extra_params,
                        features=features,
                        model=model or {},
                    )
                )
                if isinstance(builtins, dict):
                    tools.update(builtins)
            except Exception as exc:
                await self._emit(
                    event_emitter,
                    f"⚠️ OWUI tool loading failed: {type(exc).__name__}: {exc}",
                    done=False,
                )
                self._debug("owui_tool_loading_failed", f"{type(exc).__name__}: {exc}")
        else:
            self._debug(
                "owui_tools_skip", "__request__ missing; OWUI tools cannot be loaded"
            )

        if getattr(self.valves, "INJECT_REST_AGENT_TOOLS", True):
            for name, tool in self._make_rest_agent_tools().items():
                tools.setdefault(name, tool)
            if str(
                getattr(self.valves, "UI_STATUS_MODE", "compact")
            ).lower() == "verbose" or getattr(
                self.valves, "UI_SHOW_REST_HELPER_INJECTION", False
            ):
                await self._emit(
                    event_emitter, "🧩 Injected REST web + GIS helper tools", done=False
                )

        return tools

    def _prompt_for_specialist(self, scope: str) -> str:
        if scope == "kb":
            return self._kb_agent_prompt()
        if scope == "gis":
            return self._gis_agent_prompt()
        if scope == "web":
            return self._web_agent_prompt()
        return self._main_agent_prompt()

    def _underlying_tools_for_specialist(
        self, underlying_tools: dict[str, Any], scope: str
    ) -> dict[str, Any]:
        if scope == "kb":
            return {
                k: v for k, v in underlying_tools.items() if self._is_kb_tool_name(k, v)
            }
        if scope == "gis":
            return {
                k: v for k, v in underlying_tools.items() if self._is_gis_tool_name(k)
            }
        if scope == "web":
            return {
                k: v for k, v in underlying_tools.items() if self._is_web_tool_name(k)
            }
        return dict(underlying_tools)

    def _make_specialist_agent_tools(
        self,
        underlying_tools: dict[str, Any],
        extra_params: dict[str, Any],
        scope: Optional[str] = None,
    ) -> dict[str, Any]:
        gis_tools = self._underlying_tools_for_specialist(underlying_tools, "gis")
        web_tools = self._underlying_tools_for_specialist(underlying_tools, "web")

        async def kb_agent(
            task: str, constraints: str = "", expected_output: str = ""
        ) -> str:
            return await self._run_openwebui_kb_model_agent(
                task=task,
                constraints=constraints,
                expected_output=expected_output,
                extra_params=extra_params,
            )

        async def gis_agent(
            task: str, constraints: str = "", expected_output: str = ""
        ) -> str:
            return await self._run_specialist_agent(
                agent_name="gis_agent",
                system_prompt=self._gis_agent_prompt(),
                task=task,
                constraints=constraints,
                expected_output=expected_output,
                tools_dict=gis_tools,
                extra_params=extra_params,
            )

        async def web_agent(
            task: str, constraints: str = "", expected_output: str = ""
        ) -> str:
            return await self._run_specialist_agent(
                agent_name="web_agent",
                system_prompt=self._web_agent_prompt(),
                task=task,
                constraints=constraints,
                expected_output=expected_output,
                tools_dict=web_tools,
                extra_params=extra_params,
            )

        def agent_tool(name: str, desc: str, fn) -> dict[str, Any]:
            return {
                "spec": {
                    "name": name,
                    "description": desc,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "task": {
                                "type": "string",
                                "description": "Specialist task to complete. For KB-only tasks, pass the user's original request as-is whenever possible; do not decompose it into a rigid workflow.",
                            },
                            "constraints": {
                                "type": "string",
                                "description": "Source/tool/output constraints only. Do not put the whole plan here.",
                            },
                            "expected_output": {
                                "type": "string",
                                "description": "Expected output shape. Keep brief; the specialist will decide its own search/analyze steps.",
                            },
                        },
                        "required": ["task"],
                    },
                },
                "callable": fn,
            }

        all_agents = {
            "kb_agent": agent_tool(
                "kb_agent",
                "Delegate the KB/document task to the configured OpenWebUI model agent. The pipe does not simulate KB tool use.",
                kb_agent,
            ),
            "gis_agent": agent_tool(
                "gis_agent",
                "Use only GIS tools. Best for maps, layers, features, coordinates, spatial projects, Data Cube, modeling, and study cards.",
                gis_agent,
            ),
            "web_agent": agent_tool(
                "web_agent",
                "Use only web search/fetch tools. Best for public/current/broad external information when web is allowed.",
                web_agent,
            ),
        }
        if scope in {"kb", "gis", "web"}:
            return {f"{scope}_agent": all_agents[f"{scope}_agent"]}
        return all_agents

    async def _run_openwebui_kb_model_agent(
        self,
        *,
        task: str,
        constraints: str,
        expected_output: str,
        extra_params: dict[str, Any],
    ) -> str:
        """Delegate kb_agent to a configured OpenWebUI model agent.

        This is intentionally clean: no KB underlying tools are exposed here,
        no OpenAI tool schema is built, no search/query/view loop is simulated,
        and no KB scope is injected. OpenWebUI owns the selected model's native
        function-calling, builtin knowledge, skills, citations, and stopping.
        """
        agent_name = "kb_agent"
        event_emitter = extra_params.get("__event_emitter__")
        interaction_id = self._next_agent_interaction_id(extra_params)
        model_id = str(getattr(self.valves, "KB_AGENT_MODEL_ID", "skilledagentyulong") or "skilledagentyulong").strip()

        self._append_agents_history_dialogue(
            extra_params,
            {
                "type": "handoff",
                "from": "main_agent",
                "to": agent_name,
                "interaction_id": str(interaction_id),
                "task": task,
                "constraints": constraints,
                "expected_output": expected_output,
                "execution": "openwebui_model_agent",
                "model": model_id,
            },
        )
        await self._emit_agent_handoff(
            event_emitter,
            interaction_id=interaction_id,
            agent_name=agent_name,
            task=task,
            constraints=constraints,
            expected_output=expected_output,
        )
        await self._emit(
            event_emitter,
            f"🤖 {agent_name} delegated to OpenWebUI model: {model_id}",
            done=False,
        )

        original_request = str(extra_params.get("__latest_user_query__") or "").strip()
        user_content = (
            f"Original user request (authoritative):\n{original_request or task}\n\n"
            f"Router note / KB task:\n{task}\n\n"
            f"Constraints:\n{constraints or 'None'}\n\n"
            f"Expected output:\n{expected_output or 'Return a source-cited KB/document evidence report.'}\n\n"
            "You are the configured OpenWebUI KB model agent. Use your own native "
            "knowledge/citation capabilities. The outer pipe is not providing KB tool schemas "
            "and will not run KB search/query/view loops for you. Do not simulate tool calls "
            "in text; if native KB tools/citations are unavailable, say the KB evidence was not retrieved."
        )
        messages = [
            {"role": "system", "content": self._kb_agent_prompt()},
            *self._agent_history_context_messages(agent_name, extra_params),
            {"role": "user", "content": user_content},
        ]

        started = time.time()
        raw_response: Any = None
        kb_citation_count = 0
        try:
            payload = self._build_openwebui_kb_model_payload(
                model_id=model_id,
                messages=messages,
                extra_params=extra_params,
            )
            raw_response = await self._openwebui_kb_model_chat_completion(payload, extra_params)
            content = self._extract_openwebui_model_text(raw_response).strip()
            if not content:
                raise RuntimeError("OpenWebUI KB model returned empty content")
            _sources_before = len(extra_params.get("__tool_sources__") or [])
            self._collect_openwebui_model_sources(
                "openwebui_kb_model_agent",
                {"task": task},
                raw_response,
                extra_params,
            )
            _sources_after = len(extra_params.get("__tool_sources__") or [])
            kb_citation_count = max(0, _sources_after - _sources_before)
            status = "completed"
            result_text = content
            await self._emit(
                event_emitter,
                f"✅ {agent_name} OpenWebUI model done ({time.time() - started:.1f}s)",
                done=False,
            )
        except Exception as exc:
            status = "openwebui_model_failed_no_kb_loop_fallback"
            result_text = (
                "OpenWebUI KB model agent failed and the internal KB tool-loop fallback is disabled: "
                f"{type(exc).__name__}: {truncate_text(str(exc), int(getattr(self.valves, 'UI_ERROR_MAX_CHARS', 900)))}"
            )
            await self._emit(
                event_emitter,
                f"❌ {agent_name} OpenWebUI model failed; no KB loop fallback",
                done=False,
            )
            self._debug("openwebui_kb_model_agent_failed", result_text)

        packet = self._make_specialist_result_packet(
            agent_name=agent_name,
            task=task,
            constraints=constraints,
            expected_output=expected_output,
            result_text=result_text,
        )
        packet["status"] = status
        packet["execution"] = "openwebui_model_agent"
        packet["model"] = model_id
        packet["citation_source"] = "openwebui_model_response"
        packet["citation_count"] = int(kb_citation_count)
        if int(kb_citation_count) <= 0:
            packet["citation_warning"] = (
                "The delegated OpenWebUI KB model did not return machine-readable KB citations/sources. "
                "Final synthesis must not cite KB/document claims with GIS or WEB citation numbers. "
                "Treat KB-specific claims as uncited unless a real KB citation source is provided."
            )
        packets = extra_params.setdefault("__specialist_packets__", [])
        if isinstance(packets, list):
            packets.append(packet)
        self._append_agents_history_dialogue(
            extra_params,
            {
                "type": "return",
                "from": agent_name,
                "to": "main_agent",
                "interaction_id": str(interaction_id),
                "status": status,
                "summary": packet.get("summary") or result_text,
                "execution": "openwebui_model_agent",
                "model": model_id,
            },
        )
        await self._emit_agent_return(
            event_emitter,
            interaction_id=interaction_id,
            agent_name=agent_name,
            result_text=packet.get("summary") or result_text,
        )
        return json.dumps(packet, ensure_ascii=False, indent=2)

    def _build_openwebui_kb_model_payload(
        self,
        *,
        model_id: str,
        messages: list[dict[str, Any]],
        extra_params: dict[str, Any],
    ) -> dict[str, Any]:
        metadata = dict(extra_params.get("__metadata__") or {})
        metadata["kb_agent_delegate"] = True
        metadata["execution"] = "openwebui_model_agent"
        metadata["source_scope"] = "knowledge_base_model_agent"
        chat_id = extra_params.get("__chat_id__")
        message_id = extra_params.get("__message_id__")
        if chat_id:
            metadata.setdefault("chat_id", chat_id)
        if message_id:
            metadata.setdefault("parent_message_id", message_id)
        return {
            "model": model_id,
            "messages": self._normalize_messages_for_provider(messages),
            "stream": False,
            "metadata": metadata,
            "files": list(extra_params.get("__files__") or []),
        }

    async def _openwebui_kb_model_chat_completion(
        self, payload: dict[str, Any], extra_params: dict[str, Any]
    ) -> Any:
        errors: list[str] = []
        request = extra_params.get("__request__")
        if request is not None:
            try:
                return await self._openwebui_kb_model_chat_completion_internal(payload, extra_params)
            except Exception as exc:
                errors.append(f"internal: {type(exc).__name__}: {truncate_text(str(exc), 500)}")
        try:
            return await self._openwebui_kb_model_chat_completion_rest(payload, extra_params)
        except Exception as exc:
            errors.append(f"rest: {type(exc).__name__}: {truncate_text(str(exc), 500)}")
        raise RuntimeError("OpenWebUI KB model agent unavailable; " + " | ".join(errors))

    async def _openwebui_kb_model_chat_completion_internal(
        self, payload: dict[str, Any], extra_params: dict[str, Any]
    ) -> Any:
        request = extra_params.get("__request__")
        user = self._user_obj(extra_params.get("__user__"))
        candidates = [
            ("open_webui.utils.chat", "generate_chat_completion"),
            ("open_webui.utils.chat", "chat_completion"),
            ("open_webui.routers.openai", "generate_chat_completion"),
            ("open_webui.routers.openai", "chat_completion"),
        ]
        import importlib

        errors: list[str] = []
        for module_name, fn_name in candidates:
            try:
                module = importlib.import_module(module_name)
                fn = getattr(module, fn_name)
            except Exception as exc:
                errors.append(f"{module_name}.{fn_name}: import {type(exc).__name__}")
                continue
            try:
                return await self._call_openwebui_chat_function(fn, request, payload, user)
            except Exception as exc:
                errors.append(f"{module_name}.{fn_name}: {type(exc).__name__}: {truncate_text(str(exc), 300)}")
        raise RuntimeError("No internal OpenWebUI chat executor succeeded: " + " | ".join(errors))

    async def _call_openwebui_chat_function(self, fn, request: Any, payload: dict[str, Any], user: Any) -> Any:
        sig = None
        try:
            sig = inspect.signature(fn)
        except Exception:
            sig = None
        if sig:
            params = sig.parameters
            accepts_var = any(p.kind == p.VAR_KEYWORD for p in params.values())
            kwargs: dict[str, Any] = {}
            if accepts_var or "request" in params:
                kwargs["request"] = request
            if accepts_var or "form_data" in params:
                kwargs["form_data"] = payload
            elif "body" in params:
                kwargs["body"] = payload
            elif "payload" in params:
                kwargs["payload"] = payload
            elif "data" in params:
                kwargs["data"] = payload
            if accepts_var or "user" in params:
                kwargs["user"] = user
            if accepts_var or "bypass_filter" in params:
                kwargs["bypass_filter"] = True
            if accepts_var or "bypass_model_access_control" in params:
                kwargs["bypass_model_access_control"] = True
            if not any(k in kwargs for k in ("form_data", "body", "payload", "data")):
                try:
                    return await self._maybe_await(fn(payload))
                except TypeError:
                    pass
            return await self._maybe_await(fn(**kwargs))
        try:
            return await self._maybe_await(fn(request, payload, user))
        except TypeError:
            return await self._maybe_await(fn(payload))

    async def _openwebui_kb_model_chat_completion_rest(
        self, payload: dict[str, Any], extra_params: dict[str, Any]
    ) -> Any:
        base = self._openwebui_base_url(extra_params)
        if not base:
            raise RuntimeError("OWUI_BASE_URL is empty and request.base_url is unavailable")
        token = self._rest_resolve_token(extra_params.get("__user__"))
        oauth = extra_params.get("__oauth_token__")
        if not token and isinstance(oauth, dict):
            token = str(oauth.get("access_token") or oauth.get("token") or "").strip()
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        endpoints = [
            x.strip()
            for x in str(getattr(self.valves, "KB_AGENT_CHAT_ENDPOINTS", "") or "").split(",")
            if x.strip()
        ] or ["/api/chat/completions"]
        errors: list[str] = []
        async with httpx.AsyncClient(timeout=float(getattr(self.valves, "KB_AGENT_TIMEOUT_SECONDS", 300.0))) as client:
            for endpoint in endpoints:
                url = base.rstrip("/") + (endpoint if endpoint.startswith("/") else "/" + endpoint)
                try:
                    resp = await client.post(url, headers=headers, json=payload)
                    if resp.status_code < 400:
                        return resp.json() if resp.content else {}
                    errors.append(f"{endpoint}: HTTP {resp.status_code}: {truncate_text(resp.text, 500)}")
                except Exception as exc:
                    errors.append(f"{endpoint}: {type(exc).__name__}: {truncate_text(str(exc), 300)}")
        raise RuntimeError("No REST OpenWebUI chat endpoint succeeded: " + " | ".join(errors))

    def _openwebui_base_url(self, extra_params: dict[str, Any]) -> str:
        configured = str(getattr(self.valves, "OWUI_BASE_URL", "") or "").strip()
        if configured:
            return configured.rstrip("/")
        request = extra_params.get("__request__")
        try:
            return str(request.base_url).rstrip("/")
        except Exception:
            return ""

    def _extract_openwebui_model_text(self, raw: Any) -> str:
        if raw is None:
            return ""
        if isinstance(raw, str):
            return raw
        if not isinstance(raw, dict):
            return str(raw)
        choices = raw.get("choices") or []
        if choices and isinstance(choices, list):
            msg = (choices[0] or {}).get("message") or {}
            if isinstance(msg, dict) and msg.get("content"):
                return str(msg.get("content") or "")
            if (choices[0] or {}).get("text"):
                return str((choices[0] or {}).get("text") or "")
        for key in ("content", "text", "response", "answer", "result"):
            if raw.get(key):
                value = raw.get(key)
                if isinstance(value, str):
                    return value
                if isinstance(value, dict):
                    nested = self._extract_openwebui_model_text(value)
                    if nested:
                        return nested
        messages = raw.get("messages") or []
        if isinstance(messages, list):
            for msg in reversed(messages):
                if isinstance(msg, dict) and msg.get("role") == "assistant" and msg.get("content"):
                    return str(msg.get("content") or "")
        return ""

    async def _run_specialist_agent(
        self,
        *,
        agent_name: str,
        system_prompt: str,
        task: str,
        constraints: str,
        expected_output: str,
        tools_dict: dict[str, Any],
        extra_params: dict[str, Any],
    ) -> str:
        event_emitter = extra_params.get("__event_emitter__")
        interaction_id = self._next_agent_interaction_id(extra_params)
        self._append_agents_history_dialogue(
            extra_params,
            {
                "type": "handoff",
                "from": "main_agent",
                "to": agent_name,
                "interaction_id": str(interaction_id),
                "task": task,
                "constraints": constraints,
                "expected_output": expected_output,
            },
        )
        await self._emit_agent_handoff(
            event_emitter,
            interaction_id=interaction_id,
            agent_name=agent_name,
            task=task,
            constraints=constraints,
            expected_output=expected_output,
        )
        await self._emit(
            event_emitter,
            f"🤖 {agent_name} started ({len(tools_dict)} tools)",
            done=False,
        )
        original_request = str(extra_params.get("__latest_user_query__") or "").strip()
        user_content = (
            f"Original user request (authoritative):\n{original_request or task}\n\n"
            f"Router note / specialist task:\n{task}\n\n"
            f"Constraints:\n{constraints or 'None'}\n\n"
            f"Expected output:\n{expected_output or 'Complete the task with cited evidence.'}\n\n"
            "Use the original user request as the primary task. The router note is only guidance; "
            "do not let it replace your own specialist planning, discovery, search, query, analysis, and final answer."
        )
        result = await self._run_tool_loop(
            agent_name=agent_name,
            system_prompt=system_prompt,
            messages=[{"role": "user", "content": user_content}],
            tools_dict=tools_dict,
            extra_params=extra_params,
            event_emitter=event_emitter,
            max_iterations=int(self.valves.SPECIALIST_MAX_ITERATIONS),
        )
        content = result.get("content") or "No response produced."
        packet = self._make_specialist_result_packet(
            agent_name=agent_name,
            task=task,
            constraints=constraints,
            expected_output=expected_output,
            result_text=content,
        )
        packets = extra_params.setdefault("__specialist_packets__", [])
        if isinstance(packets, list):
            packets.append(packet)
        packet_text = json.dumps(packet, ensure_ascii=False, indent=2)
        self._append_agents_history_dialogue(
            extra_params,
            {
                "type": "return",
                "from": agent_name,
                "to": "main_agent",
                "interaction_id": str(interaction_id),
                "status": packet.get("status") or "unknown",
                "summary": packet.get("summary") or content,
            },
        )
        await self._emit_agent_return(
            event_emitter,
            interaction_id=interaction_id,
            agent_name=agent_name,
            result_text=packet.get("summary") or content,
        )
        return packet_text

    def _extract_result_summary(self, text: str, limit: int = 900) -> str:
        """Compact, human-readable summary for UI and final synthesis packets."""
        raw = str(text or "").strip()
        if not raw:
            return "No response produced."
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        picked: list[str] = []
        for ln in lines:
            if ln.startswith("#") or re.match(
                r"^(\d+\.|[-*]\s+|[A-ZА-ЯЁ][^|]{0,80}:)", ln
            ):
                picked.append(re.sub(r"\s+", " ", ln))
            if len(" / ".join(picked)) >= limit:
                break
        if not picked:
            return truncate_text(raw, limit)
        return truncate_text(" / ".join(picked), limit)

    def _make_specialist_result_packet(
        self,
        *,
        agent_name: str,
        task: str,
        constraints: str,
        expected_output: str,
        result_text: str,
    ) -> dict[str, Any]:
        """Return a structured packet for main_agent/final synthesis.

        This intentionally does not expose the specialist report as the final user answer.
        The raw report is carried only as evidence text for synthesis and is capped.
        """
        max_chars = int(
            getattr(self.valves, "SPECIALIST_PACKET_RESULT_MAX_CHARS", 4500)
        )
        status = "completed"
        lower = str(result_text or "").lower()
        if (
            "error" in lower
            or "ошиб" in lower
            or "failed" in lower
            or "runtimeerror" in lower
        ):
            status = "partial_or_errors_reported"
        return {
            "type": "specialist_result_packet",
            "agent": agent_name,
            "status": status,
            "task": truncate_text(task, 900),
            "constraints": truncate_text(constraints, 600),
            "expected_output": truncate_text(expected_output, 400),
            "summary": self._extract_result_summary(result_text, 1000),
            "result_excerpt": truncate_text(result_text, max_chars),
            "synthesis_instruction": (
                "Use this packet as specialist evidence. Integrate it with other packets; "
                "do not paste it verbatim as the final answer. Preserve stated limitations/errors."
            ),
        }

    def _build_final_synthesis_messages(
        self,
        *,
        user_query: str,
        conversation_messages: list[dict[str, Any]],
        main_result: dict[str, Any],
        specialist_packets: list[dict[str, Any]],
        prepared_sources: list[dict[str, Any]],
        extra_params: dict[str, Any],
    ) -> list[dict[str, str]]:
        """Build the final report prompt as main_agent's review step.

        The main agent re-reads the original user request/conversation and then
        integrates all specialist result packets into one user-facing report.
        This is intentionally separate from the routing loop so that routing
        iteration limits do not become the final answer.
        """
        max_packet_chars = int(
            getattr(self.valves, "FINAL_SYNTHESIS_PACKET_MAX_CHARS", 14000)
        )
        max_history_chars = int(
            getattr(self.valves, "FINAL_SYNTHESIS_HISTORY_MAX_CHARS", 7000)
        )
        packet_text = json.dumps(specialist_packets or [], ensure_ascii=False, indent=2)
        packet_text = truncate_text(packet_text, max_packet_chars)
        history_text = self._format_conversation_excerpt(
            conversation_messages, max_history_chars // 2
        )
        user_history_text = self._format_dialogue_items(
            self._get_user_history_dialogue(extra_params), max_history_chars // 2
        )
        agents_history_text = self._format_dialogue_items(
            self._get_agents_history_dialogue(extra_params), max_history_chars
        )

        source_hint = ""
        if prepared_sources:
            source_classes = sorted({
                self._source_class_from_tool(s.get("tool") or "")
                for s in prepared_sources
            })
            if "KB" not in source_classes:
                kb_notice = (
                    " No [KB] citation sources are available. Do not cite KB/document claims with "
                    "[GIS], [WEB], or [OTHER] sources; mark them as not citable by available KB sources."
                )
            else:
                kb_notice = ""
            source_hint = (
                "\nCitation numbers will be provided in a following message with evidence-class labels. "
                "Use only those numbers; do not invent source numbers. Respect evidence classes: "
                "[KB] for knowledge-base/document claims, [GIS] for spatial/GIS claims, [WEB] for public web claims."
                + kb_notice
            )

        system = self._format_prompt("""
You are main_agent, the final orchestrator of a multi-agent geology research pipeline.
Date: {{CURRENT_DATETIME}}
Language: always match the user's language.

You have already routed the user's task to specialist agents. Now you must re-read the original user request, user_history_dialogue, agents_history_dialogue, and specialist_result_packets from kb_agent, gis_agent, and/or web_agent, then produce ONE final user-facing report.

Final review rules:
1. First satisfy the original user request and user_history_dialogue. The original user request is authoritative.
2. Use agents_history_dialogue to understand what main_agent asked each specialist and what each specialist returned.
3. Treat specialist packets as evidence reports, not final text. Do NOT paste any specialist report verbatim. Integrate, deduplicate, and reorganize.
4. Include every specialist that ran. If KB/GIS/Web ran, provide a clearly labeled section or concise finding for it. If a specialist has partial data/errors, state that limitation clearly.
5. Keep evidence classes separate when relevant: application/registration, project/license, fund/archive materials, GIS, web. Do not merge them into one evidence class.
6. Quantitative values must be copied exactly from packets/sources. Do not round, convert, or change values unless explicitly shown.
7. Resolve conflicts explicitly: supported / contradicted / not verified / partially verified.
8. Cite factual claims with the provided citation numbers only. Do not invent citation numbers.
9. Citation class discipline is mandatory: [KB] sources may support only KB/document claims; [GIS] sources may support only GIS/spatial claims; [WEB] sources may support only public web/current claims. Never use GIS or WEB citation numbers to support KB/document claims, application claims, fund-material claims, or claims that something is absent/present in the KB.
10. If no [KB] citation sources are provided, clearly state that the KB agent did not return machine-readable KB citations and mark KB/document findings as not citable by available KB sources. Do not borrow GIS/WEB citations for the KB section.
11. Produce a clean final report. Do not mention internal packet JSON, routing iterations, or tool loop mechanics.
""".strip())
        user = (
            f"Original user request (authoritative):\n{user_query}\n\n"
            f"Conversation excerpt for main_agent review:\n{history_text}\n\n"
            f"Specialist result packets to integrate:\n{packet_text}\n"
            f"{source_hint}\n\n"
            "As main_agent, write the final integrated report now. Re-check the original request before structuring the answer."
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def _fallback_synthesis_from_packets(
        self,
        *,
        user_query: str,
        specialist_packets: list[dict[str, Any]],
        prepared_sources: list[dict[str, Any]],
    ) -> str:
        """Deterministic fallback when the final LLM returns empty output.

        This prevents the user from seeing the main-agent routing placeholder.
        It is intentionally concise and clearly labels itself as a fallback.
        """
        lines: list[str] = []
        lines.append("# Интегрированная сводка по результатам агентов")
        lines.append("")
        lines.append(
            "Финальный синтез LLM не вернул текст, поэтому ниже приведена резервная структурированная сводка по пакетам specialist agents."
        )
        lines.append("")
        if not specialist_packets:
            lines.append("No data available for specialist results.")
            return "\n".join(lines).strip()

        for packet in specialist_packets:
            if not isinstance(packet, dict):
                continue
            agent = str(packet.get("agent") or "specialist")
            status = str(packet.get("status") or "unknown")
            summary = str(
                packet.get("summary")
                or packet.get("result_excerpt")
                or "No summary available."
            ).strip()
            lines.append(f"## {agent} — {status}")
            lines.append("")
            if packet.get("task"):
                lines.append(f"**Task:** {truncate_text(packet.get('task'), 300)}")
            lines.append("")
            lines.append(truncate_text(summary, 1200))
            lines.append("")

        if prepared_sources:
            lines.append("## Источники, подготовленные для цитирования")
            lines.append("")
            for s in prepared_sources[:12]:
                rid = s.get("ref_id")
                title = s.get("title") or "Source"
                tool = s.get("tool") or ""
                lines.append(f"- [{rid}] {title}" + (f" ({tool})" if tool else ""))
            lines.append("")
        return "\n".join(lines).strip()

    # ------------------------------------------------------------------
    # REST helper tools
    # ------------------------------------------------------------------

    def _make_rest_agent_tools(self) -> dict[str, dict[str, Any]]:
        async def rest_web_search(
            query: str,
            count: int = 5,
            __user__: Optional[dict[str, Any]] = None,
            __event_emitter__=None,
        ):
            token = self._rest_resolve_token(__user__)
            results = await self._rest_web_agent(query, token, __event_emitter__)
            return {"results": results[: max(1, int(count))]}

        def c(
            method: str, path: str, payload: Optional[dict[str, Any]] = None
        ) -> dict[str, Any]:
            return {"method": method, "path": path, "payload": payload or {}}

        async def gis_openapi():
            return await self._rest_gis_request_first(
                [c("GET", "/openapi.json"), c("GET", "/api/openapi.json")]
            )

        async def gis_list_projects():
            return await self._rest_gis_request_first(
                [
                    c("POST", "/list_projects"),
                    c("GET", "/list_projects"),
                    c("POST", "/projects"),
                    c("GET", "/projects"),
                ]
            )

        async def gis_get_project(project_id: str):
            payload = {"project_id": project_id, "id": project_id}
            return await self._rest_gis_request_first(
                [
                    c("POST", "/get_project", payload),
                    c("POST", "/project", payload),
                    c("GET", f"/projects/{project_id}"),
                ]
            )

        async def gis_get_project_summary(project_id: str):
            payload = {"project_id": project_id, "id": project_id}
            return await self._rest_gis_request_first(
                [
                    c("POST", "/get_project_summary", payload),
                    c("POST", "/project_summary", payload),
                    c("GET", f"/projects/{project_id}/summary"),
                ]
            )

        async def gis_list_layers(project_id: str):
            payload = {"project_id": project_id, "id": project_id}
            return await self._rest_gis_request_first(
                [
                    c("POST", "/list_layers", payload),
                    c("POST", "/get_layers", payload),
                    c("POST", "/layers", payload),
                    c("GET", f"/projects/{project_id}/layers"),
                ]
            )

        async def gis_get_layer(project_id: str, layer_id: str):
            payload = {"project_id": project_id, "layer_id": layer_id, "id": layer_id}
            return await self._rest_gis_request_first(
                [
                    c("POST", "/get_layer", payload),
                    c("POST", "/layer_info", payload),
                    c("GET", f"/projects/{project_id}/layers/{layer_id}"),
                ]
            )

        async def gis_query_layer_features(
            project_id: str,
            layer_id: str,
            where: str = "1=1",
            limit: int = 50,
            out_fields: str = "*",
        ):
            payload = {
                "project_id": project_id,
                "layer_id": layer_id,
                "where": where,
                "limit": limit,
                "out_fields": out_fields,
            }
            return await self._rest_gis_request_first(
                [
                    c("POST", "/query_layer_features", payload),
                    c("POST", "/query_layer", payload),
                    c("POST", "/layer_features", payload),
                    c(
                        "GET",
                        f"/projects/{project_id}/layers/{layer_id}/query",
                        payload,
                    ),
                ]
            )

        async def gis_get_feature(project_id: str, layer_id: str, feature_id: str):
            payload = {
                "project_id": project_id,
                "layer_id": layer_id,
                "feature_id": feature_id,
                "object_id": feature_id,
            }
            return await self._rest_gis_request_first(
                [
                    c("POST", "/get_feature", payload),
                    c("POST", "/feature", payload),
                    c(
                        "GET",
                        f"/projects/{project_id}/layers/{layer_id}/features/{feature_id}",
                    ),
                ]
            )

        async def gis_get_layer_statistics(
            project_id: str, layer_id: str, field: Optional[str] = None
        ):
            payload = {"project_id": project_id, "layer_id": layer_id, "field": field}
            return await self._rest_gis_request_first(
                [
                    c("POST", "/get_layer_statistics", payload),
                    c("POST", "/layer_statistics", payload),
                    c("POST", "/statistics", payload),
                    c(
                        "GET",
                        f"/projects/{project_id}/layers/{layer_id}/statistics",
                        payload,
                    ),
                ]
            )

        async def gis_list_attachments(
            project_id: str,
            layer_id: Optional[str] = None,
            feature_id: Optional[str] = None,
        ):
            payload = {
                "project_id": project_id,
                "layer_id": layer_id,
                "feature_id": feature_id,
            }
            return await self._rest_gis_request_first(
                [
                    c("POST", "/list_attachments", payload),
                    c("POST", "/attachments", payload),
                    c("GET", f"/projects/{project_id}/attachments", payload),
                ]
            )

        async def gis_get_attachment(
            project_id: str,
            attachment_id: str,
            layer_id: Optional[str] = None,
            feature_id: Optional[str] = None,
        ):
            payload = {
                "project_id": project_id,
                "attachment_id": attachment_id,
                "layer_id": layer_id,
                "feature_id": feature_id,
            }
            return await self._rest_gis_request_first(
                [
                    c("POST", "/get_attachment", payload),
                    c("POST", "/attachment", payload),
                    c("GET", f"/attachments/{attachment_id}", payload),
                ]
            )

        async def gis_search_projects(query: str):
            payload = {"query": query, "q": query}
            try:
                return await self._rest_gis_request_first(
                    [
                        c("POST", "/search_projects", payload),
                        c("POST", "/find_projects", payload),
                        c("GET", "/projects/search", payload),
                    ]
                )
            except Exception as exc:
                projects = await gis_list_projects()
                return self._filter_gis_projects_locally(
                    projects, query, fallback_error=str(exc)
                )

        async def gis_search_layers(project_id: str, query: str):
            payload = {"project_id": project_id, "query": query, "q": query}
            try:
                return await self._rest_gis_request_first(
                    [
                        c("POST", "/search_layers", payload),
                        c("POST", "/find_layers", payload),
                        c("GET", f"/projects/{project_id}/layers/search", payload),
                    ]
                )
            except Exception as exc:
                layers = await gis_list_layers(project_id)
                return self._filter_gis_layers_locally(
                    layers, project_id, query, fallback_error=str(exc)
                )

        async def gis_get_project_extent(project_id: str):
            payload = {"project_id": project_id, "id": project_id}
            return await self._rest_gis_request_first(
                [
                    c("POST", "/get_project_extent", payload),
                    c("POST", "/project_extent", payload),
                    c("GET", f"/projects/{project_id}/extent"),
                ]
            )

        async def gis_get_project_metadata(project_id: str):
            payload = {"project_id": project_id, "id": project_id}
            return await self._rest_gis_request_first(
                [
                    c("POST", "/get_project_metadata", payload),
                    c("POST", "/project_metadata", payload),
                    c("POST", "/metadata", payload),
                    c("GET", f"/projects/{project_id}/metadata"),
                ]
            )

        async def gis_api_request(
            endpoint: str,
            payload: Optional[dict[str, Any]] = None,
            method: str = "POST",
        ):
            return await self._rest_gis_request(
                method.upper(), endpoint, json_body=payload or {}
            )

        def tool(
            name: str,
            desc: str,
            props: dict[str, Any],
            required: Optional[list[str]],
            fn,
        ):
            schema = {"type": "object", "properties": props}
            if required:
                schema["required"] = required
            return {
                "spec": {"name": name, "description": desc, "parameters": schema},
                "callable": fn,
            }

        string = lambda desc: {"type": "string", "description": desc}
        integer = lambda desc, default=None: {
            "type": "integer",
            "description": desc,
            **({"default": default} if default is not None else {}),
        }
        obj = lambda desc: {"type": "object", "description": desc, "default": {}}

        return {
            "rest_web_search": tool(
                "rest_web_search",
                "Search public web via OpenWebUI REST web-search endpoint.",
                {
                    "query": string("Web search query."),
                    "count": integer("Maximum returned sources.", 5),
                },
                ["query"],
                rest_web_search,
            ),
            "gis_openapi": tool(
                "gis_openapi", "Inspect GIS REST OpenAPI schema.", {}, [], gis_openapi
            ),
            "gis_list_projects": tool(
                "gis_list_projects",
                "List available GIS/ArcGIS projects.",
                {},
                [],
                gis_list_projects,
            ),
            "gis_get_project": tool(
                "gis_get_project",
                "Get project metadata/details by project_id.",
                {"project_id": string("GIS project id.")},
                ["project_id"],
                gis_get_project,
            ),
            "gis_get_project_summary": tool(
                "gis_get_project_summary",
                "Get GIS project summary.",
                {"project_id": string("GIS project id.")},
                ["project_id"],
                gis_get_project_summary,
            ),
            "gis_list_layers": tool(
                "gis_list_layers",
                "List layers in a GIS project.",
                {"project_id": string("GIS project id.")},
                ["project_id"],
                gis_list_layers,
            ),
            "gis_get_layer": tool(
                "gis_get_layer",
                "Get layer metadata/schema.",
                {
                    "project_id": string("GIS project id."),
                    "layer_id": string("Layer id/name."),
                },
                ["project_id", "layer_id"],
                gis_get_layer,
            ),
            "gis_query_layer_features": tool(
                "gis_query_layer_features",
                "Query features/attributes from a GIS layer.",
                {
                    "project_id": string("GIS project id."),
                    "layer_id": string("Layer id/name."),
                    "where": string("Filter expression."),
                    "limit": integer("Max features.", 50),
                    "out_fields": string("Fields to return."),
                },
                ["project_id", "layer_id"],
                gis_query_layer_features,
            ),
            "gis_get_feature": tool(
                "gis_get_feature",
                "Get one GIS feature by id/object id.",
                {
                    "project_id": string("GIS project id."),
                    "layer_id": string("Layer id/name."),
                    "feature_id": string("Feature/Object id."),
                },
                ["project_id", "layer_id", "feature_id"],
                gis_get_feature,
            ),
            "gis_get_layer_statistics": tool(
                "gis_get_layer_statistics",
                "Get statistics for a GIS layer field.",
                {
                    "project_id": string("GIS project id."),
                    "layer_id": string("Layer id/name."),
                    "field": string("Optional field name."),
                },
                ["project_id", "layer_id"],
                gis_get_layer_statistics,
            ),
            "gis_list_attachments": tool(
                "gis_list_attachments",
                "List GIS attachments.",
                {
                    "project_id": string("GIS project id."),
                    "layer_id": string("Optional layer."),
                    "feature_id": string("Optional feature."),
                },
                ["project_id"],
                gis_list_attachments,
            ),
            "gis_get_attachment": tool(
                "gis_get_attachment",
                "Get GIS attachment metadata/content reference.",
                {
                    "project_id": string("GIS project id."),
                    "attachment_id": string("Attachment id."),
                    "layer_id": string("Optional layer."),
                    "feature_id": string("Optional feature."),
                },
                ["project_id", "attachment_id"],
                gis_get_attachment,
            ),
            "gis_search_projects": tool(
                "gis_search_projects",
                "Search GIS projects by name/id/description.",
                {"query": string("Search query.")},
                ["query"],
                gis_search_projects,
            ),
            "gis_search_layers": tool(
                "gis_search_layers",
                "Search layers in a GIS project.",
                {
                    "project_id": string("GIS project id."),
                    "query": string("Layer search query."),
                },
                ["project_id", "query"],
                gis_search_layers,
            ),
            "gis_get_project_extent": tool(
                "gis_get_project_extent",
                "Get project spatial extent / bounding box / CRS.",
                {"project_id": string("GIS project id.")},
                ["project_id"],
                gis_get_project_extent,
            ),
            "gis_get_project_metadata": tool(
                "gis_get_project_metadata",
                "Get raw project metadata.",
                {"project_id": string("GIS project id.")},
                ["project_id"],
                gis_get_project_metadata,
            ),
            "gis_api_request": tool(
                "gis_api_request",
                "Generic GIS REST endpoint call.",
                {
                    "endpoint": string("Endpoint path."),
                    "payload": obj("JSON payload."),
                    "method": {
                        "type": "string",
                        "enum": ["GET", "POST"],
                        "default": "POST",
                    },
                },
                ["endpoint"],
                gis_api_request,
            ),
        }

    # ------------------------------------------------------------------
    # Tool loop
    # ------------------------------------------------------------------

    async def _run_tool_loop(
        self,
        *,
        agent_name: str,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools_dict: dict[str, Any],
        extra_params: dict[str, Any],
        event_emitter,
        max_iterations: int,
    ) -> dict[str, Any]:
        history_context = self._agent_history_context_messages(agent_name, extra_params)
        stripped_messages = self._strip_tool_messages(messages)
        current_messages = [
            {"role": "system", "content": system_prompt},
            *history_context,
            *stripped_messages,
        ]
        history_input = self._history_input_from_messages(stripped_messages)
        tools_param = self._build_openai_tools_param(tools_dict)
        executed: dict[str, int] = {}

        for iteration in range(1, max(1, max_iterations) + 1):
            await self._emit(
                event_emitter,
                f"🔁 {agent_name} {iteration}/{max_iterations}",
                done=False,
            )
            response = await self._external_chat_completion(
                messages=current_messages,
                tools_param=tools_param,
                use_tools=bool(tools_param),
                max_tokens=int(self.valves.LLM_MAX_TOKENS),
            )
            msg = self._first_message_from_completion(response)
            content = msg.get("content") or ""
            tool_calls = self._extract_tool_calls(msg)
            if not tool_calls:
                current_messages.append({"role": "assistant", "content": content})
                self._append_agent_history_dialogue(
                    agent_name, extra_params, history_input, content
                )
                return {"content": content, "messages": current_messages}

            current_messages.append(
                {
                    "role": "assistant",
                    "content": content or None,
                    "tool_calls": tool_calls,
                }
            )
            names = [self._tool_call_name(tc) for tc in tool_calls]
            await self._emit(
                event_emitter,
                f"🧰 {agent_name}: {self._summarize_tool_names(names)}",
                done=False,
            )

            filtered = []
            for tc in tool_calls:
                name = self._tool_call_name(tc)
                args = self._tool_call_args(tc)
                sig = (
                    name
                    + ":"
                    + json.dumps(args, ensure_ascii=False, sort_keys=True)[:500]
                )
                executed[sig] = executed.get(sig, 0) + 1
                if executed[sig] > 2:
                    await self._emit(
                        event_emitter, f"⚠️ skipped repeated {name}", done=False
                    )
                    continue
                filtered.append(tc)

            if not filtered:
                current_messages.append(
                    {
                        "role": "user",
                        "content": "Repeated tool calls were skipped. Provide the best answer from evidence gathered so far.",
                    }
                )
                continue

            for tc in filtered:
                result = await self._execute_tool_call(
                    tc, tools_dict, extra_params, event_emitter, agent_name=agent_name
                )
                current_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": result["tool_call_id"],
                        "content": self._compact_tool_result(result.get("content", "")),
                    }
                )

        if agent_name == "main_agent":
            content = "Routing completed; final synthesis required."
            current_messages.append({"role": "assistant", "content": content})
            self._append_agents_history_dialogue(
                extra_params,
                {
                    "type": "routing_complete",
                    "from": "main_agent",
                    "to": "final_synthesis",
                    "summary": "Main routing iterations ended; specialist packets will be integrated by final review.",
                },
            )
            return {
                "kind": "final_synthesis_required",
                "content": "",
                "messages": current_messages,
                "specialist_packets": extra_params.get("__specialist_packets__", []),
            }

        current_messages.append(
            {
                "role": "user",
                "content": "Maximum iterations reached. Provide a concise specialist result packet-style report from evidence gathered so far.",
            }
        )
        content = await self._final_without_tools(current_messages)
        current_messages.append({"role": "assistant", "content": content})
        self._append_agent_history_dialogue(
            agent_name, extra_params, history_input, content
        )
        return {"content": content, "messages": current_messages}

    async def _execute_tool_call(
        self,
        tc: dict[str, Any],
        tools_dict: dict[str, Any],
        extra_params: dict[str, Any],
        event_emitter,
        agent_name: str = "",
    ) -> dict[str, Any]:
        tool_call_id = self._tool_call_id(tc)
        tool_name = self._tool_call_name(tc)
        args = self._tool_call_args(tc)
        started = time.time()
        aliases = self._build_tool_aliases(tools_dict)
        tool_key = aliases.get(tool_name, tool_name)
        tool = tools_dict.get(tool_key)
        if not tool:
            return {
                "tool_call_id": tool_call_id,
                "tool_name": tool_name,
                "content": f"Tool {tool_name!r} not found",
            }

        args, kb_note = self._prepare_kb_tool_args(tool_name, args, tool, extra_params)
        if kb_note:
            await self._emit_kb_note(event_emitter, kb_note)

        await self._emit_kb_tool_query_detail(
            event_emitter,
            agent_name=agent_name,
            tool_name=tool_name,
            tool=tool,
            args=args,
        )

        if self._show_tool_start(tool_name):
            await self._emit(
                event_emitter, self._format_tool_start(tool_name, args), done=False
            )
        try:
            if tool.get("direct"):
                event_call = extra_params.get("__event_call__")
                if not callable(event_call):
                    raise RuntimeError(
                        f"Direct tool {tool_name} requires __event_call__"
                    )
                result = await self._maybe_await(
                    event_call(
                        {
                            "type": "execute:tool",
                            "data": {
                                "id": tool_call_id or str(uuid.uuid4()),
                                "name": tool_name,
                                "params": args,
                                "server": tool.get("server", {}),
                            },
                        }
                    )
                )
            else:
                fn = tool.get("callable")
                if not callable(fn):
                    raise RuntimeError(f"Tool {tool_name} has no callable")
                try:
                    from open_webui.utils.tools import get_updated_tool_function

                    fn = await self._maybe_await(
                        get_updated_tool_function(
                            function=fn, extra_params=extra_params
                        )
                    )
                except Exception as exc:
                    self._debug(
                        "get_updated_tool_function_failed",
                        f"{type(exc).__name__}: {exc}",
                    )

                spec = tool.get("spec") or {}
                props = (
                    ((spec.get("parameters") or {}).get("properties") or {})
                    if isinstance(spec, dict)
                    else {}
                )
                clean_args = {
                    k: v for k, v in (args or {}).items() if not props or k in props
                }
                result = await self._call_function_with_supported_args(
                    fn, clean_args, extra_params
                )

            text = self._stringify(result)
            if tool_name not in {"kb_agent", "gis_agent", "web_agent"}:
                self._collect_sources(tool_name, args, result, text, extra_params)
            if self._show_tool_finish(tool_name):
                await self._emit(
                    event_emitter,
                    f"✅ {tool_name} done ({time.time() - started:.1f}s)",
                    done=False,
                )
            return {
                "tool_call_id": tool_call_id,
                "tool_name": tool_name,
                "content": text,
            }
        except Exception as exc:
            err_type = type(exc).__name__
            err_text = truncate_text(
                str(exc), int(getattr(self.valves, "UI_ERROR_MAX_CHARS", 900))
            )
            self._debug(
                "tool_failed", {"tool": tool_name, "error": f"{err_type}: {err_text}"}
            )
            if err_text:
                await self._emit(
                    event_emitter,
                    f"❌ {tool_name} failed: {err_type} — {err_text}",
                    done=False,
                )
            else:
                await self._emit(
                    event_emitter, f"❌ {tool_name} failed: {err_type}", done=False
                )
            full_error = f"Error executing {tool_name}: {err_type}" + (
                f": {err_text}" if err_text else ""
            )
            return {
                "tool_call_id": tool_call_id,
                "tool_name": tool_name,
                "content": full_error,
            }

    # ------------------------------------------------------------------
    # KB scoping helpers
    # ------------------------------------------------------------------

    def _tool_properties(self, tool: Any) -> dict[str, Any]:
        spec = tool.get("spec") if isinstance(tool, dict) else None
        props = ((spec or {}).get("parameters") or {}).get("properties") or {}
        return props if isinstance(props, dict) else {}

    def _tool_name_blob(self, name: str, tool: Any = None) -> str:
        blob = str(name or "").lower()
        spec = tool.get("spec") if isinstance(tool, dict) else None
        if isinstance(spec, dict):
            blob += " " + str(spec.get("name") or "").lower()
            blob += " " + str(spec.get("description") or "").lower()
        return blob

    def _is_kb_query_tool_name(self, name: str, tool: Any = None) -> bool:
        return "query_knowledge_files" in self._tool_name_blob(name, tool)

    def _is_kb_file_search_tool_name(self, name: str, tool: Any = None) -> bool:
        return "search_knowledge_files" in self._tool_name_blob(name, tool)

    def _kb_scope_arg_keys(self) -> tuple[str, ...]:
        return (
            "knowledge_id",
            "knowledge_ids",
            "knowledge_base_id",
            "knowledge_base_ids",
            "collection_id",
            "collection_ids",
            "collection_name",
            "collection_names",
            "database_id",
            "database_ids",
            "db_id",
            "db_ids",
            "kb_id",
            "kb_ids",
            "file_id",
            "file_ids",
            "document_id",
            "document_ids",
        )

    def _has_kb_scope_args(self, args: dict[str, Any]) -> bool:
        for key in self._kb_scope_arg_keys():
            value = (args or {}).get(key)
            if value not in (None, "", [], {}):
                return True
        return False

    def _limit_kb_count(
        self, args: dict[str, Any], max_count: int
    ) -> tuple[dict[str, Any], bool]:
        if not isinstance(args, dict):
            return {}, False
        out = dict(args)
        changed = False
        for key in ("count", "limit", "top_k", "k"):
            if key not in out:
                continue
            try:
                value = int(out.get(key))
            except Exception:
                continue
            if value > max_count:
                out[key] = max_count
                changed = True
        return out, changed

    def _prepare_kb_tool_args(
        self,
        tool_name: str,
        args: dict[str, Any],
        tool: Any,
        extra_params: dict[str, Any],
    ) -> tuple[dict[str, Any], str]:
        out = dict(args or {})
        notes: list[str] = []
        if self._is_kb_file_search_tool_name(tool_name, tool):
            out, changed = self._limit_kb_count(
                out, int(getattr(self.valves, "KB_SEARCH_FILES_MAX_COUNT", 20))
            )
            if changed:
                notes.append(
                    f"reduced file-search count→{getattr(self.valves, 'KB_SEARCH_FILES_MAX_COUNT', 20)}"
                )

        if self._is_kb_query_tool_name(tool_name, tool):
            out, changed = self._limit_kb_count(
                out, int(getattr(self.valves, "KB_QUERY_MAX_COUNT", 10))
            )
            if changed:
                notes.append(
                    f"reduced query count→{getattr(self.valves, 'KB_QUERY_MAX_COUNT', 10)}"
                )
            query_no = int(extra_params.get("__kb_query_call_count__") or 0) + 1
            extra_params["__kb_query_call_count__"] = query_no
            # v0.7.5: no automatic KB scope injection and no synthetic scope memory.
            # kb_agent must decide from the real tool context whether each query
            # should be broad/unscoped or explicitly scoped. We only display the
            # scope it chose in UI.
            if not self._has_kb_scope_args(out):
                notes.append("agent-chosen query scope: broad/unscoped")
            else:
                notes.append("agent-chosen query scope: explicit")
        return out, " | ".join(notes)

    # ------------------------------------------------------------------
    # Filtering / routing
    # ------------------------------------------------------------------

    def _explicit_specialist_scope(self, query: str) -> Optional[str]:
        q = (query or "").lower()
        only_markers = [
            "только",
            "исключительно",
            "лишь",
            "only",
            "just",
            "只",
            "仅",
            "只用",
            "仅使用",
        ]
        has_only = any(x in q for x in only_markers)
        has_kb = any(
            x in q
            for x in [
                "баз",
                "бз",
                "knowledge",
                "kb",
                "фонд",
                "документ",
                "заявк",
                "заявка",
                "知识库",
                "文档",
                "资料库",
            ]
        )
        has_gis = any(
            x in q
            for x in [
                "gis",
                "гис",
                "arcgis",
                "карта",
                "слой",
                "слои",
                "координат",
                "data cube",
                "study card",
                "地图",
                "图层",
                "空间",
                "坐标",
            ]
        )
        has_web = any(
            x in q
            for x in [
                "web",
                "internet",
                "интернет",
                "веб",
                "google",
                "гугл",
                "public",
                "current",
                "网页",
                "互联网",
                "联网",
            ]
        )

        # Restrict the visible specialist set only for clean, unambiguous single-source
        # requests. If a message contains both a KB-only phrase and an explicit GIS/web
        # request, keep all specialists visible so the main agent can run staged work:
        # KB comparison first, then GIS/web as separate evidence classes.
        if has_only and has_kb and not has_gis and not has_web:
            return "kb"
        if has_only and has_gis and not has_kb and not has_web:
            return "gis"
        if has_only and has_web and not has_kb and not has_gis:
            return "web"
        return None

    def _is_kb_tool_name(self, name: str, tool: Any = None) -> bool:
        n = str(name or "").lower()
        spec = tool.get("spec") if isinstance(tool, dict) else None
        if isinstance(spec, dict) and spec.get("name"):
            n += " " + str(spec.get("name")).lower()
        return any(
            x in n
            for x in [
                "knowledge",
                "query_knowledge",
                "search_knowledge",
                "list_knowledge",
                "view_knowledge",
                "view_file",
                "view_note",
                "read_note",
                "open_note",
                "note_file",
                "read_file",
            ]
        )

    def _is_gis_tool_name(self, name: str) -> bool:
        n = str(name or "").lower()
        return any(
            x in n
            for x in [
                "gis",
                "arcgis",
                "map",
                "layer",
                "project",
                "datacube",
                "data_cube",
            ]
        )

    def _is_web_tool_name(self, name: str) -> bool:
        n = str(name or "").lower()
        return any(
            x in n
            for x in ["web", "search_web", "web_search", "rest_web", "fetch_url", "url"]
        )

    # ------------------------------------------------------------------
    # REST helpers internals
    # ------------------------------------------------------------------

    def _rest_resolve_token(self, user: Optional[dict[str, Any]]) -> str:
        if self.valves.OWUI_SERVICE_TOKEN:
            return str(self.valves.OWUI_SERVICE_TOKEN).strip()
        if isinstance(user, dict):
            return str(
                user.get("token")
                or user.get("api_key")
                or user.get("access_token")
                or ""
            ).strip()
        return ""

    async def _rest_web_agent(
        self, query: str, token: str, event_emitter=None
    ) -> list[dict[str, Any]]:
        await self._emit(event_emitter, "🌐 REST Web Agent started", done=False)
        if not token:
            await self._emit(
                event_emitter,
                "⚠️ REST Web Agent: OWUI_SERVICE_TOKEN is empty",
                done=False,
            )
            return []
        if not self.valves.OWUI_BASE_URL.strip():
            await self._emit(
                event_emitter, "⚠️ REST Web Agent: OWUI_BASE_URL is empty", done=False
            )
            return []
        endpoint = str(
            getattr(
                self.valves,
                "REST_PREFLIGHT_WEB_ENDPOINT",
                "/api/v1/retrieval/process/web/search",
            )
        )
        data = await self._rest_owui_request(
            "POST", endpoint, token=token, json_body={"queries": [query]}
        )
        results = self._rest_normalize_web_results(data)
        await self._emit(
            event_emitter,
            f"✅ REST Web Agent finished: {len(results)} source(s)",
            done=False,
        )
        return results[:10]

    async def _rest_owui_request(
        self,
        method: str,
        path: str,
        token: str,
        json_body: Optional[dict[str, Any]] = None,
    ) -> Any:
        base = self.valves.OWUI_BASE_URL.rstrip("/")
        url = f"{base}{path if path.startswith('/') else '/' + path}"
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.request(
                method.upper(), url, headers=headers, json=json_body
            )
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"OWUI REST HTTP {resp.status_code}: {truncate_text(resp.text, 800)}"
                )
            if not resp.content:
                return {}
            try:
                return resp.json()
            except Exception:
                return resp.text

    async def _rest_gis_request(
        self, method: str, path: str, json_body: Optional[dict[str, Any]] = None
    ) -> Any:
        base = self.valves.GIS_BASE_URL.rstrip("/")
        url = f"{base}{path if path.startswith('/') else '/' + path}"
        async with httpx.AsyncClient(timeout=60.0) as client:
            if method.upper() == "GET":
                resp = await client.get(url, params=json_body or {})
            else:
                resp = await client.request(method.upper(), url, json=json_body or {})
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"GIS REST HTTP {resp.status_code}: {truncate_text(resp.text, 800)}"
                )
            try:
                return resp.json() if resp.content else {}
            except Exception:
                return resp.text

    async def _rest_gis_request_first(self, candidates: list[dict[str, Any]]) -> Any:
        errors = []
        for cand in candidates:
            method = str(cand.get("method") or "POST").upper()
            path = str(cand.get("path") or "")
            payload = cand.get("payload") or {}
            try:
                return await self._rest_gis_request(method, path, json_body=payload)
            except Exception as exc:
                errors.append(
                    f"{method} {path}: {type(exc).__name__}: {truncate_text(exc, 180)}"
                )
        raise RuntimeError(
            "All GIS endpoint candidates failed: " + " | ".join(errors[:6])
        )

    def _filter_gis_projects_locally(
        self, data: Any, query: str, fallback_error: str = ""
    ) -> dict[str, Any]:
        projects = self._items_from_container(
            data, keys=("projects", "items", "results", "data")
        )
        matched = self._filter_items_locally(projects, query)
        return {
            "query": query,
            "matched_projects": matched,
            "all_projects_count": len(projects),
            "available_projects": projects,
            "fallback_error": truncate_text(fallback_error, 500),
        }

    def _filter_gis_layers_locally(
        self, data: Any, project_id: str, query: str, fallback_error: str = ""
    ) -> dict[str, Any]:
        layers = self._items_from_container(
            data, keys=("layers", "items", "results", "data")
        )
        matched = self._filter_items_locally(layers, query)
        return {
            "project_id": project_id,
            "query": query,
            "matched_layers": matched,
            "all_layers_count": len(layers),
            "available_layers": layers,
            "fallback_error": truncate_text(fallback_error, 500),
        }

    def _items_from_container(self, data: Any, keys: Sequence[str]) -> list[Any]:
        if isinstance(data, dict):
            for key in keys:
                if isinstance(data.get(key), list):
                    return data.get(key) or []
        if isinstance(data, list):
            return data
        return []

    def _filter_items_locally(self, items: list[Any], query: str) -> list[Any]:
        qnorm = self._normalize_search_text(query)
        qtokens = {t for t in qnorm.split() if len(t) >= 4}
        scored = []
        for item in items or []:
            blob = (
                json.dumps(item, ensure_ascii=False)
                if isinstance(item, (dict, list))
                else str(item)
            )
            bnorm = self._normalize_search_text(blob)
            btokens = set(bnorm.split())
            score = 0
            for token in qtokens:
                if token in bnorm:
                    score += 5
                elif any(token in bt or bt in token for bt in btokens if len(bt) >= 4):
                    score += 2
            if score > 0:
                scored.append((score, item))
        scored.sort(key=lambda x: -x[0])
        return [item for _, item in scored]

    def _normalize_search_text(self, text: str) -> str:
        t = str(text or "").lower().replace("ё", "е")
        table = {
            "а": "a",
            "б": "b",
            "в": "v",
            "г": "g",
            "д": "d",
            "е": "e",
            "ж": "zh",
            "з": "z",
            "и": "i",
            "й": "y",
            "к": "k",
            "л": "l",
            "м": "m",
            "н": "n",
            "о": "o",
            "п": "p",
            "р": "r",
            "с": "s",
            "т": "t",
            "у": "u",
            "ф": "f",
            "х": "h",
            "ц": "c",
            "ч": "ch",
            "ш": "sh",
            "щ": "sch",
            "ы": "y",
            "э": "e",
            "ю": "yu",
            "я": "ya",
            "ь": "",
            "ъ": "",
        }
        t = "".join(table.get(ch, ch) for ch in t)
        t = re.sub(r"[^a-z0-9а-я]+", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        return (t + " " + t.replace(" ", "")).strip()

    def _rest_normalize_web_results(self, data: Any) -> list[dict[str, Any]]:
        candidates = []
        if isinstance(data, dict):
            for key in ("items", "results", "data", "documents", "sources"):
                val = data.get(key)
                if isinstance(val, list):
                    candidates.extend(self._flatten_once(val))
            if not candidates and data:
                candidates.append(data)
        elif isinstance(data, list):
            candidates = self._flatten_once(data)
        out = []
        seen = set()
        for item in candidates:
            if isinstance(item, dict):
                url = item.get("url") or item.get("link") or item.get("source") or ""
                title = item.get("title") or item.get("name") or url or "web result"
                content = (
                    item.get("content")
                    or item.get("snippet")
                    or item.get("text")
                    or item.get("description")
                    or self._stringify(item)
                )
                key = url or title + str(content)[:80]
                if key not in seen:
                    seen.add(key)
                    out.append(
                        {
                            "source": title,
                            "url": url,
                            "content": str(content)[:5000],
                            "metadata": item,
                        }
                    )
            elif item:
                text = str(item)
                key = text[:120]
                if key not in seen:
                    seen.add(key)
                    out.append({"source": "web result", "content": text[:5000]})
        return out

    def _flatten_once(self, value: list[Any]) -> list[Any]:
        out = []
        for item in value:
            if isinstance(item, list):
                out.extend(item)
            else:
                out.append(item)
        return out

    # ------------------------------------------------------------------
    # OpenAI-compatible LLM calls
    # ------------------------------------------------------------------

    def _llm_headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        api_key = str(self.valves.LLM_API_KEY or "").strip()
        if api_key and api_key.upper() != "EMPTY":
            headers["Authorization"] = f"Bearer {api_key}"
        return headers

    async def _external_chat_completion(
        self,
        *,
        messages: list[dict[str, Any]],
        tools_param: Optional[list[dict[str, Any]]],
        use_tools: bool,
        max_tokens: int,
    ) -> dict[str, Any]:
        messages = self._normalize_messages_for_provider(messages)
        base = self.valves.LLM_BASE_URL.rstrip("/")
        payload: dict[str, Any] = {
            "model": self.valves.LLM_MODEL,
            "messages": messages,
            "temperature": self.valves.LLM_TEMPERATURE,
            "max_tokens": max_tokens,
        }
        if use_tools and tools_param:
            payload["tools"] = tools_param
            payload["tool_choice"] = "auto"
        async with httpx.AsyncClient(
            timeout=float(self.valves.LLM_TIMEOUT_SECONDS)
        ) as client:
            resp = await client.post(
                f"{base}/chat/completions", headers=self._llm_headers(), json=payload
            )
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"LLM HTTP {resp.status_code}: {truncate_text(resp.text, 1200)}"
                )
            return resp.json()

    async def _external_chat_completion_stream(
        self, *, messages: list[dict[str, Any]], max_tokens: int
    ):
        messages = self._normalize_messages_for_provider(messages)
        base = self.valves.LLM_BASE_URL.rstrip("/")
        payload = {
            "model": self.valves.LLM_MODEL,
            "messages": messages,
            "temperature": self.valves.LLM_TEMPERATURE,
            "max_tokens": max_tokens,
            "stream": True,
        }
        async with httpx.AsyncClient(
            timeout=float(self.valves.LLM_TIMEOUT_SECONDS)
        ) as client:
            async with client.stream(
                "POST",
                f"{base}/chat/completions",
                headers=self._llm_headers(),
                json=payload,
            ) as resp:
                if resp.status_code >= 400:
                    body = await resp.aread()
                    raise RuntimeError(
                        f"LLM stream HTTP {resp.status_code}: {truncate_text(body.decode(errors='replace'), 1200)}"
                    )
                async for line in resp.aiter_lines():
                    if not line or not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except Exception:
                        continue
                    delta = (chunk.get("choices") or [{}])[0].get("delta") or {}
                    if delta.get("content"):
                        yield delta.get("content")

    async def _final_without_tools(
        self, messages: list[dict[str, Any]], synthesis: bool = False
    ) -> str:
        instruction = (
            "Produce the final integrated synthesis now. Do not call tools, do not output tool markup, "
            "and do not paste specialist reports verbatim."
            if synthesis
            else "Provide the final answer now. Do not call tools and do not output tool markup."
        )
        msgs = [*messages, {"role": "user", "content": instruction}]
        response = await self._external_chat_completion(
            messages=msgs,
            tools_param=None,
            use_tools=False,
            max_tokens=int(self.valves.FINAL_MAX_TOKENS),
        )
        return (
            self._first_message_from_completion(response).get("content") or ""
        ).strip()

    async def _final_without_tools_stream(
        self, messages: list[dict[str, Any]], synthesis: bool = False
    ):
        instruction = (
            "Produce the final integrated synthesis now. Do not call tools, do not output tool markup, "
            "and do not paste specialist reports verbatim."
            if synthesis
            else "Provide the final answer now. Do not call tools and do not output tool markup."
        )
        msgs = [*messages, {"role": "user", "content": instruction}]
        async for chunk in self._external_chat_completion_stream(
            messages=msgs, max_tokens=int(self.valves.FINAL_MAX_TOKENS)
        ):
            yield chunk

    # ------------------------------------------------------------------
    # Message/tool utilities
    # ------------------------------------------------------------------

    def _format_conversation_excerpt(
        self, messages: list[dict[str, Any]], max_chars: int
    ) -> str:
        parts: list[str] = []
        for m in messages or []:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "")
            if role not in {"user", "assistant"}:
                continue
            content = str(m.get("content") or "").strip()
            if not content:
                continue
            # Avoid feeding previous internal-looking placeholder answers back into final review.
            if content.startswith("Main agent routing iterations reached"):
                continue
            parts.append(f"{role}: {truncate_text(content, 1600)}")
        text = "\n\n".join(parts)
        return (
            truncate_text(text, max_chars)
            if text
            else "No prior conversation context available."
        )

    def _build_messages_for_agent(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        return self._strip_tool_messages(messages)

    def _strip_tool_messages(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        cleaned = []
        for m in messages or []:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            if role in {"user", "assistant"}:
                cleaned.append({"role": role, "content": m.get("content", "")})
        return cleaned

    def _normalize_messages_for_provider(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        system_parts = []
        other = []
        for raw in messages or []:
            if not isinstance(raw, dict):
                continue
            role = raw.get("role") or "user"
            content = raw.get("content", "")
            if role == "system":
                if content:
                    system_parts.append(str(content))
                continue
            if role not in {"user", "assistant", "tool"}:
                role = "user"
            msg = dict(raw)
            msg["role"] = role
            if role != "assistant":
                msg.pop("tool_calls", None)
            other.append(msg)
        return (
            [{"role": "system", "content": "\n\n".join(system_parts)}]
            if system_parts
            else []
        ) + other

    def _build_tool_aliases(self, tools_dict: dict[str, Any]) -> dict[str, str]:
        aliases: dict[str, str] = {}
        for key, tool in (tools_dict or {}).items():
            aliases[str(key)] = str(key)
            spec = tool.get("spec") if isinstance(tool, dict) else None
            if isinstance(spec, dict) and spec.get("name"):
                aliases[str(spec.get("name"))] = str(key)
        return aliases

    def _build_openai_tools_param(
        self, tools_dict: dict[str, Any]
    ) -> list[dict[str, Any]]:
        out = []
        seen_names = set()
        for name, tool in (tools_dict or {}).items():
            spec = tool.get("spec") if isinstance(tool, dict) else None
            if not isinstance(spec, dict):
                continue
            params = spec.get("parameters") or {"type": "object", "properties": {}}
            exposed_name = str(spec.get("name") or name)
            if exposed_name in seen_names:
                continue
            seen_names.add(exposed_name)
            description = str(spec.get("description") or name)
            if "query_knowledge_files" in exposed_name.lower():
                props = ((params or {}).get("properties") or {}) if isinstance(params, dict) else {}
                scope_keys = [k for k in self._kb_scope_arg_keys() if k in props]
                if scope_keys:
                    description += (
                        " If search_knowledge_files has returned relevant knowledge/file IDs, "
                        "you may use these scope parameters for targeted follow-up queries: "
                        + ", ".join(scope_keys)
                        + ". Use unscoped only for deliberate broad recall."
                    )
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": exposed_name,
                        "description": description,
                        "parameters": params,
                    },
                }
            )
        return out

    def _first_message_from_completion(
        self, response: dict[str, Any]
    ) -> dict[str, Any]:
        choices = response.get("choices") or []
        if not choices:
            return {}
        return choices[0].get("message") or {}

    def _extract_tool_calls(self, msg: dict[str, Any]) -> list[dict[str, Any]]:
        calls = msg.get("tool_calls") or []
        return calls if isinstance(calls, list) else []

    def _tool_call_name(self, tc: dict[str, Any]) -> str:
        fn = tc.get("function") or {}
        return str(fn.get("name") or tc.get("name") or "")

    def _tool_call_id(self, tc: dict[str, Any]) -> str:
        return str(tc.get("id") or str(uuid.uuid4()))

    def _tool_call_args(self, tc: dict[str, Any]) -> dict[str, Any]:
        fn = tc.get("function") or {}
        args = fn.get("arguments") or tc.get("arguments") or {}
        if isinstance(args, str):
            try:
                return json.loads(args) if args.strip() else {}
            except Exception:
                try:
                    parsed = ast.literal_eval(args)
                    return parsed if isinstance(parsed, dict) else {}
                except Exception:
                    return {}
        return args if isinstance(args, dict) else {}

    async def _call_function_with_supported_args(
        self, fn, args: dict[str, Any], extra_params: dict[str, Any]
    ) -> Any:
        sig = None
        try:
            sig = inspect.signature(fn)
        except Exception:
            pass
        kwargs = dict(args or {})
        if sig:
            params = sig.parameters
            accepts_var = any(p.kind == p.VAR_KEYWORD for p in params.values())
            if not accepts_var:
                kwargs = {k: v for k, v in kwargs.items() if k in params}
            for k, v in extra_params.items():
                if accepts_var or k in params:
                    kwargs.setdefault(k, v)
        return await self._maybe_await(fn(**kwargs))

    async def _maybe_await(self, value):
        if hasattr(value, "__await__"):
            return await value
        return value

    def _compact_tool_result(self, value: Any) -> str:
        return truncate_text(
            self._stringify(value),
            int(getattr(self.valves, "TOOL_RESULT_MAX_CHARS", 6000)),
        )

    def _stringify(self, value: Any) -> str:
        if isinstance(value, str):
            return value
        try:
            return json.dumps(value, ensure_ascii=False, indent=2)
        except Exception:
            return str(value)

    def _latest_user_message(self, messages: list[dict[str, Any]]) -> str:
        for m in reversed(messages or []):
            if isinstance(m, dict) and m.get("role") == "user":
                return str(m.get("content") or "")
        return ""

    def _is_title_generation_task(self, query: str) -> bool:
        q = (query or "").strip().lower()
        return q in {"title", "generate title"} or (
            "generate" in q and "title" in q and len(q) < 120
        )

    # ------------------------------------------------------------------
    # Sources/citations
    # ------------------------------------------------------------------

    def _collect_openwebui_model_sources(
        self,
        tool_name: str,
        args: dict[str, Any],
        raw: Any,
        extra_params: dict[str, Any],
    ) -> None:
        """Collect only real source/citation objects from an OpenWebUI model response.

        Do not treat the assistant message text itself as a citation source. In
        chat completion responses, dictionaries under choices/message often have
        a `content` field containing the model's answer; the generic source walker
        would otherwise turn that answer into a fake source such as
        `openwebui_kb_model_agent — <task>`.
        """
        if not getattr(self.valves, "COLLECT_TOOL_SOURCES", True):
            return
        if not getattr(self.valves, "OWUI_KB_MODEL_COLLECT_CITATIONS", True):
            return
        bucket = extra_params.get("__tool_sources__")
        if not isinstance(bucket, list):
            return
        parsed = raw
        if isinstance(parsed, str):
            try:
                parsed = json.loads(parsed)
            except Exception:
                return
        roots: list[Any] = []

        def add_root(value: Any) -> None:
            if value not in (None, "", [], {}):
                roots.append(value)

        if isinstance(parsed, dict):
            for key in (
                "sources",
                "citations",
                "documents",
                "references",
                "retrieved_sources",
                "context",
            ):
                add_root(parsed.get(key))
            choices = parsed.get("choices")
            if isinstance(choices, list):
                for choice in choices:
                    if not isinstance(choice, dict):
                        continue
                    msg = choice.get("message") if isinstance(choice.get("message"), dict) else {}
                    for key in ("sources", "citations", "documents", "references", "context"):
                        add_root(msg.get(key))
                        add_root(choice.get(key))
            messages = parsed.get("messages")
            if isinstance(messages, list):
                for msg in messages:
                    if isinstance(msg, dict):
                        for key in ("sources", "citations", "documents", "references", "context"):
                            add_root(msg.get(key))
        elif isinstance(parsed, list):
            # Only accept a top-level list if it looks like citations/sources, not
            # an arbitrary chat transcript.
            add_root(parsed)

        candidates: list[Any] = []
        for root in roots:
            self._walk_source_dicts(root, candidates)
        query = self._query_from_args(args)
        for item in candidates[:80]:
            if isinstance(item, dict):
                src = self._normalize_source(item, tool_name, query)
                if src:
                    bucket.append(src)

    def _collect_sources(
        self,
        tool_name: str,
        args: dict[str, Any],
        raw: Any,
        text: str,
        extra_params: dict[str, Any],
    ) -> None:
        if not getattr(self.valves, "COLLECT_TOOL_SOURCES", True):
            return
        bucket = extra_params.get("__tool_sources__")
        if not isinstance(bucket, list):
            return
        parsed = raw
        if isinstance(parsed, str):
            try:
                parsed = json.loads(parsed)
            except Exception:
                parsed = None
        candidates = []
        self._walk_source_dicts(parsed, candidates)
        query = self._query_from_args(args)
        for item in candidates[:80]:
            if isinstance(item, dict):
                src = self._normalize_source(item, tool_name, query)
                if src:
                    bucket.append(src)
        if not candidates and text and self._source_worthy_tool(tool_name):
            bucket.append(
                {
                    "tool": tool_name,
                    "title": tool_name
                    + (f" — {truncate_text(query, 80)}" if query else ""),
                    "snippet": truncate_text(text, 500),
                    "url": "",
                    "query": query,
                }
            )

    def _source_worthy_tool(self, name: str) -> bool:
        n = str(name or "").lower()
        return any(
            x in n
            for x in [
                "knowledge",
                "native_kb",
                "kb_agent",
                "view_file",
                "web",
                "gis",
                "arcgis",
                "layer",
                "project",
            ]
        )

    def _walk_source_dicts(self, obj: Any, out: list, depth: int = 0) -> None:
        if depth > 7:
            return
        if isinstance(obj, list):
            for x in obj[:120]:
                self._walk_source_dicts(x, out, depth + 1)
        elif isinstance(obj, dict):
            keys = {str(k).lower() for k in obj.keys()}
            if keys & {
                "title",
                "name",
                "source",
                "filename",
                "file_name",
                "document_name",
                "url",
                "link",
                "content",
                "text",
                "snippet",
                "page_content",
            }:
                out.append(obj)
            for k, v in obj.items():
                if str(k).lower() in {
                    "results",
                    "sources",
                    "citations",
                    "documents",
                    "files",
                    "items",
                    "data",
                    "metadata",
                    "chunks",
                    "records",
                }:
                    self._walk_source_dicts(v, out, depth + 1)

    def _normalize_source(
        self, item: dict[str, Any], tool_name: str, query: str
    ) -> Optional[dict[str, str]]:
        meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}

        def first(*keys):
            for k in keys:
                if item.get(k):
                    return str(item.get(k))
                if meta.get(k):
                    return str(meta.get(k))
            return ""

        title = first(
            "title",
            "name",
            "source",
            "filename",
            "file_name",
            "document_name",
            "document",
            "collection_name",
        )
        url = first("url", "link", "href", "source_url")
        snippet = first(
            "content", "text", "snippet", "description", "page_content", "document"
        )
        sid = first("id", "file_id", "document_id", "knowledge_id")
        if not title:
            title = url or sid or tool_name
        if isinstance(snippet, str):
            stripped = snippet.strip()
            if stripped.startswith("{") and stripped.endswith("}"):
                try:
                    data = json.loads(stripped)
                    if isinstance(data, dict):
                        title = str(data.get("title") or title)
                        url = str(data.get("url") or data.get("link") or url)
                        snippet = str(
                            data.get("snippet")
                            or data.get("content")
                            or data.get("text")
                            or ""
                        )
                except Exception:
                    pass
        return {
            "tool": tool_name,
            "title": truncate_text(title, 180),
            "url": url,
            "snippet": truncate_text(snippet, 800),
            "query": query,
        }

    def _source_class_from_tool(self, tool_name: Any) -> str:
        n = str(tool_name or "").lower()
        if any(x in n for x in ["openwebui_kb_model", "knowledge", "native_kb", "kb_agent"]):
            return "KB"
        if any(x in n for x in ["gis", "arcgis", "layer", "project"]):
            return "GIS"
        if any(x in n for x in ["web", "rest_web", "search_web", "fetch_url", "url"]):
            return "WEB"
        return "OTHER"

    def _prepare_sources(
        self, sources: list[dict[str, Any]], query: str = ""
    ) -> list[dict[str, Any]]:
        cleaned = []
        for src in sources or []:
            snippet = re.sub(r"\s+", " ", str(src.get("snippet") or "")).strip()
            if not snippet or snippet in {"[]", "{}", "null", "None"}:
                continue
            if len(snippet) < int(getattr(self.valves, "SOURCE_MIN_SNIPPET_CHARS", 30)):
                continue
            if str(src.get("title") or "").strip().lower() == snippet.lower():
                continue
            cleaned.append(dict(src, snippet=snippet))

        seen = set()
        out = []
        for s in cleaned:
            key = (
                str(s.get("url") or "").lower(),
                str(s.get("title") or "").lower(),
                str(s.get("snippet") or "")[:260].lower(),
            )
            if key in seen:
                continue
            seen.add(key)
            s["source_class"] = self._source_class_from_tool(s.get("tool") or "")
            s["ref_id"] = len(out) + 1
            out.append(s)
            if len(out) >= int(getattr(self.valves, "SOURCE_MAX_ITEMS", 12)):
                break
        return out

    def _inject_citation_context(
        self, messages: list[dict[str, Any]], sources: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        if not sources:
            return messages
        source_classes = {str(s.get("source_class") or self._source_class_from_tool(s.get("tool") or "")) for s in sources}
        lines = [
            "Use these citation numbers for inline citations. Cite only claims supported by snippets. Do not create a separate Sources section.",
            "Citation class labels are binding: [KB] supports only KB/document claims; [GIS] supports only GIS/spatial claims; [WEB] supports only web/public claims. Never cross-cite across evidence classes.",
        ]
        if "KB" not in source_classes:
            lines.append(
                "NO_KB_CITATION_SOURCES_AVAILABLE: do not cite application, fund-material, or other KB/document claims with GIS/WEB/OTHER citation numbers."
            )
        for s in sources:
            klass = str(s.get("source_class") or self._source_class_from_tool(s.get("tool") or ""))
            line = f"[{s['ref_id']}] [{klass}] {s.get('title', 'Source')}"
            if s.get("snippet"):
                line += " — " + truncate_text(s.get("snippet"), 520)
            lines.append(line)
        return [*messages, {"role": "user", "content": "\n".join(lines)}]

    async def _emit_openwebui_citations(
        self, emitter, sources: list[dict[str, Any]]
    ) -> None:
        if (
            not getattr(self.valves, "EMIT_OPENWEBUI_CITATION_EVENTS", True)
            or not emitter
        ):
            return
        for s in sources:
            try:
                title = s.get("title") or "Source"
                url = s.get("url") or ""
                snippet = s.get("snippet") or title
                await emitter(
                    {
                        "type": "citation",
                        "data": {
                            "document": [snippet],
                            "metadata": [
                                {"source": title, "url": url, "ref_id": s.get("ref_id")}
                            ],
                            "source": (
                                {"name": title, "url": url} if url else {"name": title}
                            ),
                        },
                    }
                )
            except Exception as exc:
                self._debug("citation_event_failed", f"{type(exc).__name__}: {exc}")

    def _query_from_args(self, args: dict[str, Any]) -> str:
        for k in ["query", "q", "search_query", "text", "prompt", "task"]:
            if k in (args or {}):
                return str(args.get(k) or "")
        return ""

    # ------------------------------------------------------------------
    # Misc
    # ------------------------------------------------------------------

    def _user_obj(self, user: Optional[dict[str, Any]]) -> Any:
        if not isinstance(user, dict):
            return user
        try:
            from types import SimpleNamespace

            return SimpleNamespace(**user)
        except Exception:
            return user

    # ------------------------------------------------------------------
    # Compact UI status helpers
    # ------------------------------------------------------------------

    def _ui_verbose(self) -> bool:
        return (
            str(getattr(self.valves, "UI_STATUS_MODE", "compact")).lower() == "verbose"
        )

    def _is_specialist_tool_call_name(self, name: str) -> bool:
        return str(name or "") in {"kb_agent", "gis_agent", "web_agent"}

    def _show_tool_start(self, tool_name: str) -> bool:
        return (
            self._ui_verbose()
            or self._is_specialist_tool_call_name(tool_name)
            or bool(getattr(self.valves, "UI_SHOW_UNDERLYING_TOOL_START", False))
        )

    def _show_tool_finish(self, tool_name: str) -> bool:
        return (
            self._ui_verbose()
            or self._is_specialist_tool_call_name(tool_name)
            or bool(getattr(self.valves, "UI_SHOW_UNDERLYING_TOOL_FINISH", False))
        )

    def _summarize_tool_names(self, names: list[str]) -> str:
        counts: dict[str, int] = {}
        order: list[str] = []
        for name in names or []:
            key = str(name or "tool")
            if key not in counts:
                order.append(key)
                counts[key] = 0
            counts[key] += 1
        parts = [f"{n}×{counts[n]}" if counts[n] > 1 else n for n in order]
        return ", ".join(parts)

    def _format_tool_start(self, tool_name: str, args: dict[str, Any]) -> str:
        if not args:
            return f"🛠️ {tool_name}"
        arg_text = truncate_text(
            json.dumps(args, ensure_ascii=False),
            int(getattr(self.valves, "UI_TOOL_ARGS_MAX_CHARS", 90)),
        )
        return f"🛠️ {tool_name} {arg_text}"

    def _next_agent_interaction_id(self, extra_params: dict[str, Any]) -> int:
        current = int(extra_params.get("__agent_interaction_count__") or 0) + 1
        extra_params["__agent_interaction_count__"] = current
        return current

    def _agent_short_name(self, agent_name: str) -> str:
        name = str(agent_name or "agent")
        return name.replace("_agent", "")

    async def _emit_agent_handoff(
        self,
        emitter,
        *,
        interaction_id: int,
        agent_name: str,
        task: str,
        constraints: str = "",
        expected_output: str = "",
    ) -> None:
        if not getattr(self.valves, "UI_SHOW_AGENT_INTERACTIONS", True):
            return
        agent = self._agent_short_name(agent_name)
        task_text = truncate_text(
            task, int(getattr(self.valves, "UI_AGENT_TASK_MAX_CHARS", 320))
        )
        parts = [
            f"📨 #{interaction_id} main_agent → {agent}_agent",
            f"task: {task_text}",
        ]
        if constraints:
            parts.append(
                "constraints: "
                + truncate_text(
                    constraints,
                    int(getattr(self.valves, "UI_AGENT_CONSTRAINTS_MAX_CHARS", 180)),
                )
            )
        if expected_output and self._ui_verbose():
            parts.append("expected: " + truncate_text(expected_output, 180))
        await self._emit(emitter, " | ".join(parts), done=False)

    async def _emit_agent_return(
        self, emitter, *, interaction_id: int, agent_name: str, result_text: str
    ) -> None:
        if not getattr(self.valves, "UI_SHOW_AGENT_INTERACTIONS", True):
            return
        agent = self._agent_short_name(agent_name)
        summary = self._summarize_agent_result_for_ui(result_text)
        await self._emit(
            emitter,
            f"📤 #{interaction_id} {agent}_agent → main_agent | result: {summary}",
            done=False,
        )

    def _summarize_agent_result_for_ui(self, text: str) -> str:
        raw = str(text or "").strip()
        if not raw:
            return "No response produced."
        lines = [re.sub(r"\s+", " ", line).strip() for line in raw.splitlines()]
        lines = [line for line in lines if line]

        selected: list[str] = []
        for line in lines:
            # Prefer headings and strong summary-like lines.
            if line.startswith("#") or line.lower().startswith(
                ("вывод", "итог", "summary", "result", "conclusion")
            ):
                selected.append(line.lstrip("# ").strip())
            if len(selected) >= 3:
                break
        if not selected:
            # Fallback to the first non-empty lines, while skipping huge markdown table separators.
            for line in lines:
                if set(line.replace(" ", "")) <= {"|", "-", ":"}:
                    continue
                selected.append(line)
                if len(selected) >= 2:
                    break
        summary = " / ".join(selected) if selected else raw
        return truncate_text(
            summary, int(getattr(self.valves, "UI_AGENT_RESULT_MAX_CHARS", 520))
        )

    def _format_kb_scope_for_ui(self, args: dict[str, Any]) -> str:
        keys = [
            "knowledge_id", "knowledge_ids", "knowledge_base_id", "knowledge_base_ids",
            "collection_id", "collection_ids", "kb_id", "kb_ids",
            "file_id", "file_ids", "document_id", "document_ids",
        ]
        parts: list[str] = []
        for key in keys:
            value = (args or {}).get(key)
            if value in (None, "", [], {}):
                continue
            if isinstance(value, list):
                if not value:
                    continue
                preview = ",".join(truncate_text(v, 22) for v in value[:3])
                suffix = f"+{len(value)-3}" if len(value) > 3 else ""
                parts.append(f"{key}=[{preview}{suffix}]")
            else:
                parts.append(f"{key}={truncate_text(value, 36)}")
        if not parts:
            return "global/unscoped"
        return truncate_text("; ".join(parts), int(getattr(self.valves, "UI_KB_SCOPE_MAX_CHARS", 220)))

    async def _emit_kb_tool_query_detail(
        self,
        emitter,
        *,
        agent_name: str,
        tool_name: str,
        tool: Any,
        args: dict[str, Any],
    ) -> None:
        if not getattr(self.valves, "UI_SHOW_KB_QUERY_DETAILS", True):
            return
        if str(agent_name or "") != "kb_agent":
            return
        is_search = self._is_kb_file_search_tool_name(tool_name, tool)
        is_query = self._is_kb_query_tool_name(tool_name, tool)
        if not (is_search or is_query):
            return
        q = truncate_text((args or {}).get("query") or (args or {}).get("q") or "", int(getattr(self.valves, "UI_KB_QUERY_MAX_CHARS", 180)))
        count = (args or {}).get("count") or (args or {}).get("limit") or (args or {}).get("top_k") or (args or {}).get("k")
        scope = self._format_kb_scope_for_ui(args or {})
        icon = "🔎" if is_search else "🔍"
        action = "search files" if is_search else "query evidence"
        details = [f"{icon} kb_agent {action}"]
        if q:
            details.append(f"query: {q}")
        if count not in (None, ""):
            details.append(f"count: {count}")
        details.append(f"scope: {scope}")
        await self._emit(emitter, " | ".join(details), done=False)

    async def _emit_kb_note(self, emitter, note: str) -> None:
        text = str(note or "")
        if not text:
            return
        chunks = [x.strip() for x in text.split("|") if x.strip()]
        visible: list[str] = []
        for chunk in chunks:
            lower = chunk.lower()
            if lower.startswith("reduced"):
                if self._ui_verbose() or getattr(
                    self.valves, "UI_SHOW_COUNT_REDUCTION_NOTES", False
                ):
                    visible.append("⚖️ " + chunk)
            else:
                visible.append(chunk)
        if visible:
            await self._emit(emitter, " · ".join(visible), done=False)

    async def _emit(self, emitter, description: str, done: bool = False):
        if not getattr(self.valves, "ENABLE_UI_STATUS_EVENTS", True) or not emitter:
            return
        try:
            await emitter(
                {"type": "status", "data": {"description": description, "done": done}}
            )
        except Exception as exc:
            self._debug("emit_failed", f"{type(exc).__name__}: {exc}")

    def _debug(self, label: str, value: Any = None) -> None:
        if not getattr(self.valves, "DEBUG_PRINTS", False):
            return
        try:
            print(
                f"[pipeline-debug][{time.strftime('%Y-%m-%d %H:%M:%S')}] {label}: {self._stringify(value) if value is not None else ''}"
            )
        except Exception:
            pass


class Function(Pipe):
    pass
