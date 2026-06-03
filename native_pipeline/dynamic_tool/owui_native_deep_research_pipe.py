"""
title: OWUI Native Deep Research Pipe
version: 0.0.7-native-dynamic-tools
requirements: httpx>=0.27.0, pydantic>=2.0.0

Native Open WebUI Pipe Function version.

New in v0.0.7:
- Loads Open WebUI available tools dynamically from metadata["tool_ids"] / builtin tools, following the sub_agent pattern.
- Exposes loaded tool names to the supervisor/status stream; optional native tool-loop can be enabled for experimentation.

New in v0.0.6:
- Adds standalone query rewriting for short follow-ups like "Поищи на интернете" / "Поищи на GIS".
- Adds strict explicit tool routing: KB-only, Web-only, or GIS-only requests no longer trigger other tools accidentally.
- Separates chat history from current tool evidence in synthesis, so old answers are not cited as fresh results.
- Filters obviously irrelevant web results against the rewritten research query.

New in v0.0.5:
- Default UX is status-only progress: tool/agent progress is shown via __event_emitter__, not duplicated in the answer body.
- Sends an optional invisible early keepalive token so OWUI starts the response stream without rendering a large progress block.
- Keeps body progress available behind STREAM_PROGRESS_TO_ANSWER=True for debugging/demo mode.

New in v0.0.4:
- Added optional compact progress block before synthesis. Disabled by default in v0.0.5 to avoid duplicate UI/status content.

Inherited from v0.0.3:
- Supervisor can consider the chat history, not only the latest message.
- KB-first policy: web search is deferred and called only if KB has no useful results,
  unless the user explicitly asks for web/internet search.
- "поищи в фондовых данных" / "поищи в базе знаний" routes to KB only by default.
- Multi-fact KB search: the KB agent can issue several focused KB queries for
  lithology / structures / geochemistry / etc.
- Final synthesis supports async-generator streaming token by token.
- Optional structured JSON synthesis {answer, sources, confidence, follow_up_questions}
  can be enabled via STRUCTURED_OUTPUT_JSON, then rendered to markdown with clickable links.
"""

import asyncio
import json
import os
import re
import time
import traceback
from typing import Any, Optional, Callable
from collections.abc import Mapping, Sequence
import ast
import uuid

import httpx
from pydantic import BaseModel, Field


class Pipe:
    class Valves(BaseModel):
        PIPE_NAME: str = Field(default="OWUI Native Deep Research Pipe")

        LLM_BASE_URL: str = Field(
            default=os.getenv("AGENT_LLM_BASE_URL", os.getenv("VLLM_BASE_URL", "http://127.0.0.1:11436/v1")),
            description="OpenAI-compatible base URL.",
        )
        LLM_API_KEY: str = Field(default=os.getenv("AGENT_LLM_API_KEY", os.getenv("VLLM_API_KEY", "EMPTY")))
        LLM_MODEL: str = Field(default=os.getenv("AGENT_LLM_MODEL", os.getenv("VLLM_MODEL", "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4")))
        LLM_TEMPERATURE: float = Field(default=0.2)
        LLM_MAX_TOKENS: int = Field(default=4096)

        OWUI_BASE_URL: str = Field(default=os.getenv("OWUI_BASE_URL", "http://87.228.65.110:8503"))
        OWUI_SERVICE_TOKEN: str = Field(default=os.getenv("OWUI_SERVICE_TOKEN", ""))
        DEFAULT_KNOWLEDGE_IDS: str = Field(default=os.getenv("DEFAULT_KNOWLEDGE_IDS", "2a0b4bcd-aa58-452e-a01d-e90cd16a3229"))
        KB_TOP_K: int = Field(default=5)
        KB_MAX_AUTO_KB: int = Field(default=3)
        OWUI_HYBRID_BM25_WEIGHT: float = Field(default=0.5)

        PREFER_UI_SELECTED_KNOWLEDGE: bool = Field(default=True)
        FALLBACK_TO_DEFAULT_KNOWLEDGE_IDS: bool = Field(default=True)

        ENABLE_KB_AGENT: bool = Field(default=True)
        ENABLE_WEB_AGENT: bool = Field(default=True)
        ENABLE_GIS_AGENT: bool = Field(default=True)

        # Routing / supervisor behavior
        USE_CHAT_HISTORY_IN_SUPERVISOR: bool = Field(default=True)
        CHAT_HISTORY_MAX_MESSAGES: int = Field(default=50)
        CHAT_HISTORY_MAX_CHARS: int = Field(default=60000)
        AUTO_ROUTE_WITH_LLM: bool = Field(
            default=False,
            description="Optional LLM supervisor. Disabled by default for stability with Qwen reasoning mode.",
        )
        HISTORY_CAN_SATISFY_QUESTION: bool = Field(default=True)
        USE_STANDALONE_QUERY_REWRITER: bool = Field(
            default=True,
            description="Rewrite short follow-up tool commands using chat history before sending to KB/Web/GIS.",
        )
        STRICT_EXPLICIT_TOOL_ROUTING: bool = Field(
            default=True,
            description="If the latest message explicitly asks for KB/Web/GIS only, do not call unrelated tools.",
        )
        FILTER_IRRELEVANT_WEB_RESULTS: bool = Field(
            default=True,
            description="Drop web results that do not match the rewritten research query/domain keywords.",
        )
        KB_FIRST_POLICY: bool = Field(default=True)
        WEB_ONLY_IF_KB_EMPTY: bool = Field(default=True)
        ENABLE_MULTI_FACT_KB_QUERIES: bool = Field(default=True)
        KB_FACT_QUERY_LIMIT: int = Field(default=4)
        MIN_KB_RESULTS_BEFORE_SKIP_WEB: int = Field(default=1)

        WEB_SEARCH_ENDPOINT: str = Field(default="/api/v1/retrieval/process/web/search")
        GIS_BASE_URL: str = Field(default=os.getenv("GIS_BASE_URL", "http://127.0.0.1:10002"))
        GIS_LIST_PROJECTS_ENDPOINT: str = Field(default="/list_projects")

        # Synthesis behavior
        STREAM_SYNTHESIS: bool = Field(default=True)
        STRUCTURED_OUTPUT_JSON: bool = Field(
            default=False,
            description="If true, synthesis asks LLM for JSON and renders it to markdown. Streaming final tokens is disabled in this mode.",
        )
        APPEND_SOURCES_MARKDOWN: bool = Field(default=True)
        STREAM_PROGRESS_TO_ANSWER: bool = Field(
            default=False,
            description="If true, the pipe yields a progress block into the answer body. Default false because UI status events already show progress and duplicate otherwise."
        )
        PROGRESS_DETAILS_OPEN: bool = Field(
            default=False,
            description="If true, the streamed progress block starts expanded. Set false to make it collapsible by default."
        )
        SEND_EARLY_KEEPALIVE_TOKEN: bool = Field(
            default=True,
            description="When STREAM_PROGRESS_TO_ANSWER is false, yield an invisible zero-width token immediately so OWUI does not show only the waiting dot while agents run."
        )

        REQUEST_TIMEOUT_SECONDS: float = Field(default=120.0)
        SHOW_DEBUG_IN_ANSWER: bool = Field(default=False)
        DEBUG_PRINTS: bool = Field(default=True)
        DEBUG_PRINT_RAW_RESPONSES: bool = Field(default=False)
        ENABLE_UI_STATUS_EVENTS: bool = Field(default=True)
        VERBOSE_UI_TOOL_EVENTS: bool = Field(default=True)
        BYPASS_TITLE_GENERATION_TASKS: bool = Field(default=True)

        # Dynamic Open WebUI tools, following the sub_agent pattern.
        ENABLE_OWUI_AVAILABLE_TOOLS: bool = Field(
            default=True,
            description="Load tools enabled in the current chat UI from metadata['tool_ids'] and Open WebUI builtin tools."
        )
        AVAILABLE_TOOL_IDS: str = Field(
            default="",
            description="Optional comma-separated tool IDs. Empty means use chat UI selected tools from metadata['tool_ids']."
        )
        EXCLUDED_TOOL_IDS: str = Field(
            default="",
            description="Comma-separated tool IDs to exclude from the dynamic tool registry."
        )
        ENABLE_BUILTIN_OWUI_TOOLS: bool = Field(default=True, description="Include Open WebUI builtin tools such as search_web and knowledge tools when available.")
        ENABLE_BUILTIN_WEB_TOOLS: bool = Field(default=True)
        ENABLE_BUILTIN_KNOWLEDGE_TOOLS: bool = Field(default=True)
        ENABLE_BUILTIN_TIME_TOOLS: bool = Field(default=False)
        ENABLE_BUILTIN_MEMORY_TOOLS: bool = Field(default=False)
        ENABLE_BUILTIN_NOTES_TOOLS: bool = Field(default=False)
        ENABLE_BUILTIN_CODE_TOOLS: bool = Field(default=False)
        DEBUG_PRINT_AVAILABLE_TOOLS: bool = Field(default=True)
        ENABLE_NATIVE_TOOL_LOOP_EXPERIMENT: bool = Field(
            default=False,
            description="Experimental: let an LLM call loaded OWUI tools directly for selected requests. Off by default; current deterministic KB/Web/GIS flow remains primary."
        )
        NATIVE_TOOL_LOOP_MAX_ITERATIONS: int = Field(default=6)

    def __init__(self):
        self.type = "pipe"
        self.id = "owui-native-deep-research"
        self.name = "OWUI Native Deep Research"
        self.valves = self.Valves()
        self._debug("initialized", {
            "version": "0.0.7",
            "LLM_BASE_URL": self.valves.LLM_BASE_URL,
            "OWUI_BASE_URL": self.valves.OWUI_BASE_URL,
            "GIS_BASE_URL": self.valves.GIS_BASE_URL,
            "DEFAULT_KNOWLEDGE_IDS": self.valves.DEFAULT_KNOWLEDGE_IDS,
        })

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
        __chat_id__: Optional[str] = None,
        __message_id__: Optional[str] = None,
        __request__=None,
        __model__: Optional[dict[str, Any]] = None,
        __event_call__: Optional[Callable[[dict], Any]] = None,
        __oauth_token__: Optional[dict[str, Any]] = None,
        __id__: Optional[str] = None,
        **kwargs,
    ):
        """Native Open WebUI Pipe entrypoint. Async generator so synthesis can stream."""
        started = time.time()
        messages = self._extract_messages(body, __messages__)
        query = self._latest_user_message(messages)
        chat_history = self._format_chat_history(messages)

        self._debug("native pipe called", {
            "body_keys": list(body.keys()) if isinstance(body, dict) else type(body).__name__,
            "has_user": bool(__user__),
            "has_event_emitter": bool(__event_emitter__),
            "has_metadata": bool(__metadata__),
            "chat_id": self._short_id(__chat_id__ or ((__metadata__ or {}).get("chat_id"))),
            "message_id": self._short_id(__message_id__ or ((__metadata__ or {}).get("message_id"))),
            "messages_count": len(messages),
            "chat_history_chars": len(chat_history),
            "kwargs_keys": list(kwargs.keys()),
            "body_files_count": len(body.get("files", [])) if isinstance(body, dict) and isinstance(body.get("files"), list) else 0,
            "metadata_files_count": len((__metadata__ or {}).get("files", [])) if isinstance((__metadata__ or {}).get("files", []), list) else 0,
            "reserved_files_count": len(__files__ or []),
            "has_request": bool(__request__),
            "has_model": bool(__model__),
            "has_event_call": bool(__event_call__),
            "metadata_tool_ids_count": len((__metadata__ or {}).get("tool_ids", [])) if isinstance((__metadata__ or {}).get("tool_ids", []), list) else 0,
        })

        dynamic_tools: dict[str, Any] = {}
        dynamic_tool_names: list[str] = []
        dynamic_tool_note = ""
        if self.valves.ENABLE_OWUI_AVAILABLE_TOOLS:
            dynamic_tools = await self._load_owui_available_tools(
                request=__request__,
                user=__user__,
                model=__model__,
                metadata=__metadata__ or (body.get("metadata", {}) if isinstance(body, dict) else {}),
                event_emitter=__event_emitter__,
                event_call=__event_call__,
                chat_id=__chat_id__,
                message_id=__message_id__,
                oauth_token=__oauth_token__,
                messages=messages,
                files=__files__ or (body.get("files", []) if isinstance(body, dict) else []),
                self_tool_id=__id__,
            )
            dynamic_tool_names = sorted(dynamic_tools.keys())
            dynamic_tool_note = f"Loaded OWUI tools: {', '.join(dynamic_tool_names[:30])}" if dynamic_tool_names else "No OWUI tools loaded"
            if dynamic_tool_names:
                await self._emit(__event_emitter__, f"🧰 OWUI tools available: {len(dynamic_tool_names)} ({', '.join(dynamic_tool_names[:8])}{'…' if len(dynamic_tool_names) > 8 else ''})", done=False)
            elif self.valves.DEBUG_PRINT_AVAILABLE_TOOLS:
                await self._emit(__event_emitter__, "🧰 OWUI tools available: 0", done=False)
        

        if self.valves.BYPASS_TITLE_GENERATION_TASKS and self._is_title_generation_task(query):
            await self._emit(__event_emitter__, "🏷️ Generating chat title", done=False)
            title = self._simple_title_from_prompt(query)
            await self._emit(__event_emitter__, "✅ Title generated", done=True)
            yield json.dumps({"title": title}, ensure_ascii=False)
            return

        if not query.strip():
            yield "Error: no user message found in request body."
            return

        # Start the stream immediately without rendering duplicate progress text.
        # UI status events carry the visible tool/agent progress.
        if self.valves.SEND_EARLY_KEEPALIVE_TOKEN and not self.valves.STREAM_PROGRESS_TO_ANSWER:
            yield "\u200b"
            await asyncio.sleep(0)

        token = self._resolve_token(__user__)
        selected_knowledge_ids = self._extract_selected_knowledge_ids(body, __metadata__, __files__)
        if selected_knowledge_ids:
            self._debug("selected_knowledge_ids_from_ui", selected_knowledge_ids)

        progress_open = False
        if self.valves.STREAM_PROGRESS_TO_ANSWER:
            progress_open = True
            details_attr = " open" if self.valves.PROGRESS_DETAILS_OPEN else ""
            yield f"<details{details_attr}>\n<summary>Agent progress</summary>\n\n"
            yield "- 🧭 Deep Research Pipe started\n"
            # Give OWUI a real first token immediately, before any slow network/tool calls.
            await asyncio.sleep(0)

        await self._emit(__event_emitter__, "🧭 Deep Research Pipe started", done=False)
        await self._emit(__event_emitter__, "🧭 Supervisor is reading chat history and latest user message…", done=False)
        if self.valves.STREAM_PROGRESS_TO_ANSWER:
            yield "- 🧭 Supervisor is reading chat history and latest user message…\n"

        plan = await self._supervisor_plan(query, messages, chat_history, selected_knowledge_ids, __event_emitter__)
        plan_description = self._describe_plan(plan)
        await self._emit(__event_emitter__, plan_description, done=False)
        if self.valves.STREAM_PROGRESS_TO_ANSWER:
            yield f"- {plan_description}\n"

        work_query = str(plan.get("standalone_query") or query).strip() or query
        if work_query != query:
            await self._emit(__event_emitter__, f"🧭 Rewritten research query: {self._preview(work_query, 160)}", done=False)
            if self.valves.STREAM_PROGRESS_TO_ANSWER:
                yield f"- 🧭 Rewritten research query: {self._preview(work_query, 160)}\n"

        kb_results: list[dict[str, Any]] = []
        web_results: list[dict[str, Any]] = []
        gis_results: list[dict[str, Any]] = []
        errors: list[str] = []
        notes: list[str] = [f"Supervisor plan: {json.dumps(plan, ensure_ascii=False)}"]
        if dynamic_tool_note:
            notes.append(dynamic_tool_note)

        if plan.get("answer_from_history"):
            await self._emit(__event_emitter__, "🧠 Supervisor: answer appears to be in chat history; skipping KB/Web/GIS", done=False)
            if self.valves.STREAM_PROGRESS_TO_ANSWER:
                yield "- 🧠 Supervisor: answer appears to be in chat history; skipping KB/Web/GIS\n"
        else:
            # KB is first-class by default. GIS can run in parallel only when explicitly needed.
            first_wave = []
            first_names = []
            if plan.get("run_kb"):
                first_wave.append(self._run_kb_agent(work_query, token, selected_knowledge_ids, chat_history, __event_emitter__))
                first_names.append("kb")
                if self.valves.STREAM_PROGRESS_TO_ANSWER:
                    yield "- 📚 KB Agent started\n"
            if plan.get("run_gis"):
                first_wave.append(self._run_gis_agent(work_query, __event_emitter__))
                first_names.append("gis")
                if self.valves.STREAM_PROGRESS_TO_ANSWER:
                    yield "- 🗺️ GIS Agent started\n"

            if first_wave:
                if self.valves.STREAM_PROGRESS_TO_ANSWER:
                    yield "- ⏳ Waiting for first-wave agents to finish…\n"
                raw = await asyncio.gather(*first_wave, return_exceptions=True)
                for name, result in zip(first_names, raw):
                    if isinstance(result, Exception):
                        err = f"{name.upper()} agent error: {type(result).__name__}: {result}"
                        errors.append(err)
                        await self._emit(__event_emitter__, f"⚠️ {err}", done=False)
                        self._debug("agent exception", {"agent": name, "error": err, "trace": traceback.format_exc()})
                    elif name == "kb":
                        kb_results = result.get("results", [])
                        notes.extend(result.get("notes", []))
                    elif name == "gis":
                        gis_results = result.get("results", [])
                        notes.extend(result.get("notes", []))

            if self.valves.STREAM_PROGRESS_TO_ANSWER and first_wave:
                yield f"- ✅ First-wave agents finished — KB:{len(kb_results)} GIS:{len(gis_results)} Errors:{len(errors)}\n"

            run_web = self._should_run_web_after_kb(work_query, plan, kb_results, errors)
            if run_web:
                await self._emit(__event_emitter__, "🌐 Supervisor: KB result is insufficient or web was explicitly requested; running Web Agent", done=False)
                if self.valves.STREAM_PROGRESS_TO_ANSWER:
                    yield "- 🌐 Supervisor: KB insufficient or web explicitly requested; running Web Agent\n"
                try:
                    web = await self._run_web_agent(work_query, token, __event_emitter__)
                    web_results = web.get("results", [])
                    notes.extend(web.get("notes", []))
                    if self.valves.STREAM_PROGRESS_TO_ANSWER:
                        yield f"- ✅ Web Agent finished — {len(web_results)} source(s)\n"
                except Exception as exc:
                    err = f"WEB agent error: {type(exc).__name__}: {exc}"
                    errors.append(err)
                    await self._emit(__event_emitter__, f"⚠️ {err}", done=False)
                    if self.valves.STREAM_PROGRESS_TO_ANSWER:
                        yield f"- ⚠️ {err}\n"
            elif self.valves.ENABLE_WEB_AGENT:
                await self._emit(__event_emitter__, "🌐 Supervisor: Web Agent skipped by KB-first policy", done=False)
                if self.valves.STREAM_PROGRESS_TO_ANSWER:
                    yield "- 🌐 Supervisor: Web Agent skipped by KB-first policy\n"

        await self._emit(
            __event_emitter__,
            f"🧩 Synthesis Agent started — History:{len(messages)} KB:{len(kb_results)} Web:{len(web_results)} GIS:{len(gis_results)}",
            done=False,
        )

        sources = self._build_sources(kb_results, web_results, gis_results)
        if self.valves.STREAM_PROGRESS_TO_ANSWER and progress_open:
            yield f"- 🧩 Synthesis Agent started — History:{len(messages)} KB:{len(kb_results)} Web:{len(web_results)} GIS:{len(gis_results)}\n"
            yield "\n</details>\n\n---\n\n"

        answer_accum = []
        async for chunk in self._synthesize_stream(
            query=query,
            chat_history=chat_history,
            kb_results=kb_results,
            web_results=web_results,
            gis_results=gis_results,
            errors=errors,
            notes=notes,
            sources=sources,
            plan=plan,
        ):
            answer_accum.append(chunk)
            yield chunk

        if self.valves.SHOW_DEBUG_IN_ANSWER:
            debug_tail = "\n\n---\nDebug notes:\n" + "\n".join(f"- {n}" for n in notes)
            if errors:
                debug_tail += "\nErrors:\n" + "\n".join(f"- {e}" for e in errors)
            yield debug_tail

        elapsed = time.time() - started
        await self._emit(__event_emitter__, f"✅ Deep Research finished in {elapsed:.1f}s", done=True)

    async def _supervisor_plan(
        self,
        query: str,
        messages: list[dict[str, Any]],
        chat_history: str,
        selected_knowledge_ids: list[str],
        event_emitter=None,
    ) -> dict[str, Any]:
        if self.valves.AUTO_ROUTE_WITH_LLM:
            try:
                plan = await self._llm_supervisor_plan(query, messages, chat_history, selected_knowledge_ids)
                if isinstance(plan, dict):
                    self._debug("supervisor_plan:llm", plan)
                    return self._normalize_plan(plan)
            except Exception as exc:
                self._debug("supervisor_plan:llm_failed_fallback", f"{type(exc).__name__}: {exc}")

        plan = self._heuristic_supervisor_plan(query, messages, chat_history)
        self._debug("supervisor_plan:heuristic", plan)
        return plan

    async def _llm_supervisor_plan(self, query: str, messages: list[dict[str, Any]], chat_history: str, selected_knowledge_ids: list[str]) -> dict[str, Any]:
        prompt = (
            "You are the supervisor for a multi-agent research pipe. You may use the full chat history. "
            "Decide which tools are necessary. Return JSON only.\n"
            "Important policy:\n"
            "- Prefer KB/fund data first for internal/domain questions.\n"
            "- Web search is only allowed if KB/fund data is missing/insufficient, or user explicitly asks for web/internet.\n"
            "- GIS is only for explicit map/layer/spatial/GIS requests; do not call GIS just because the topic is geology.\n"
            "- If the answer is already in chat history, set answer_from_history=true and do not call tools.\n"
            "JSON schema: {\"answer_from_history\": bool, \"run_kb\": bool, \"run_web_initial\": bool, \"run_gis\": bool, \"reason\": string}\n\n"
            f"Selected UI knowledge ids: {selected_knowledge_ids}\n"
            f"Heuristic standalone query candidate: {self._build_standalone_query(query, messages)}\n"
            f"Chat history:\n{chat_history}\n\nLatest user message:\n{query}"
        )
        raw = await self._chat_completion(
            [{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=1024,
            json_mode=True,
        )
        return self._extract_json(raw)

    def _normalize_plan(self, plan: dict[str, Any]) -> dict[str, Any]:
        return {
            "standalone_query": str(plan.get("standalone_query") or "").strip(),
            "answer_from_history": bool(plan.get("answer_from_history", False)),
            "run_kb": bool(plan.get("run_kb", True)) and self.valves.ENABLE_KB_AGENT,
            "run_web_initial": bool(plan.get("run_web_initial", False)) and self.valves.ENABLE_WEB_AGENT,
            "run_gis": bool(plan.get("run_gis", False)) and self.valves.ENABLE_GIS_AGENT,
            "explicit_kb_only": bool(plan.get("explicit_kb_only", False)),
            "explicit_web_only": bool(plan.get("explicit_web_only", False)),
            "explicit_gis_only": bool(plan.get("explicit_gis_only", False)),
            "explicit_web": bool(plan.get("explicit_web", False) or plan.get("explicit_web_only", False)),
            "web_fallback_allowed": bool(plan.get("web_fallback_allowed", True)),
            "reason": str(plan.get("reason", ""))[:1000],
        }

    def _heuristic_supervisor_plan(self, query: str, messages: list[dict[str, Any]], chat_history: str) -> dict[str, Any]:
        modes = self._detect_explicit_tool_modes(query)
        explicit_kb = modes["kb"]
        explicit_web = modes["web"]
        explicit_gis = modes["gis"]
        standalone_query = self._build_standalone_query(query, messages) if self.valves.USE_STANDALONE_QUERY_REWRITER else self._strip_all_tool_instructions(query)

        history_only = False
        if self.valves.HISTORY_CAN_SATISFY_QUESTION and not (explicit_kb or explicit_web or explicit_gis):
            history_only = self._looks_like_history_followup(query)

        explicit_kb_only = explicit_kb and not explicit_web and not explicit_gis
        explicit_web_only = explicit_web and not explicit_kb and not explicit_gis
        explicit_gis_only = explicit_gis and not explicit_kb and not explicit_web

        if self.valves.STRICT_EXPLICIT_TOOL_ROUTING:
            if explicit_kb_only:
                return {
                    "standalone_query": standalone_query,
                    "answer_from_history": False,
                    "run_kb": self.valves.ENABLE_KB_AGENT,
                    "run_web_initial": False,
                    "run_gis": False,
                    "explicit_kb_only": True,
                    "explicit_web_only": False,
                    "explicit_gis_only": False,
                    "explicit_web": False,
                    "web_fallback_allowed": False,
                    "reason": "explicit KB/fund-data request; no Web/GIS",
                }
            if explicit_web_only:
                return {
                    "standalone_query": standalone_query,
                    "answer_from_history": False,
                    "run_kb": False,
                    "run_web_initial": self.valves.ENABLE_WEB_AGENT,
                    "run_gis": False,
                    "explicit_kb_only": False,
                    "explicit_web_only": True,
                    "explicit_gis_only": False,
                    "explicit_web": True,
                    "web_fallback_allowed": False,
                    "reason": "explicit Web/internet request; using rewritten topic from chat history",
                }
            if explicit_gis_only:
                return {
                    "standalone_query": standalone_query,
                    "answer_from_history": False,
                    "run_kb": False,
                    "run_web_initial": False,
                    "run_gis": self.valves.ENABLE_GIS_AGENT,
                    "explicit_kb_only": False,
                    "explicit_web_only": False,
                    "explicit_gis_only": True,
                    "explicit_web": False,
                    "web_fallback_allowed": False,
                    "reason": "explicit GIS request; no KB/Web fallback",
                }

        run_kb = self.valves.ENABLE_KB_AGENT and not history_only
        run_gis = self.valves.ENABLE_GIS_AGENT and explicit_gis and not history_only
        run_web_initial = self.valves.ENABLE_WEB_AGENT and explicit_web and not explicit_kb and not history_only

        return {
            "standalone_query": standalone_query,
            "answer_from_history": history_only,
            "run_kb": run_kb,
            "run_web_initial": run_web_initial,
            "run_gis": run_gis,
            "explicit_kb_only": explicit_kb_only,
            "explicit_web_only": explicit_web_only,
            "explicit_gis_only": explicit_gis_only,
            "explicit_web": explicit_web,
            "web_fallback_allowed": not (explicit_kb_only or explicit_web_only or explicit_gis_only),
            "reason": (
                "history follow-up" if history_only else
                "explicit mixed tool request" if (explicit_kb or explicit_web or explicit_gis) else
                "KB-first routing; web deferred until KB insufficiency"
            ),
        }

    def _looks_like_history_followup(self, query: str) -> bool:
        q = query.lower().strip()
        # These questions often refer to content already discussed, so try synthesis from history first.
        markers = [
            "выше", "ранее", "до этого", "предыдущ", "в истории", "из истории", "как ты сказал", "что ты имел",
            "это", "этом", "этот", "там", "по нему", "по этому", "по этим", "а какие", "а что", "а где",
            "刚才", "上面", "前面", "这个", "那个", "它", "他们", "继续", "补充",
        ]
        if len(q) < 80 and any(m in q for m in markers):
            return True
        return False

    def _detect_explicit_tool_modes(self, query: str) -> dict[str, bool]:
        q = query.lower()
        explicit_kb = any(x in q for x in [
            "базе знаний", "база знаний", "knowledge base", "kb", "фондовых данных", "фондовые данные",
            "фонд", "в базе", "поищи в базе", "поищи в фонд", "фондов",
        ])
        explicit_web = any(x in q for x in [
            "web", "internet", "интернет", "интернете", "веб", "гугл", "google", "внешн", "поищи в сети", "в сети",
        ])
        explicit_gis = any(x in q for x in [
            "gis", "гис", "arcgis", "карта", "карты", "слой", "слои", "координат", "пространствен",
            "полигон", "растр", "шейп", "shapefile", "layer", "layers", "map",
        ])
        return {"kb": explicit_kb, "web": explicit_web, "gis": explicit_gis}

    def _build_standalone_query(self, query: str, messages: list[dict[str, Any]]) -> str:
        """Rewrite short follow-up tool commands into a full search query using chat history."""
        stripped = self._strip_all_tool_instructions(query)
        previous = self._previous_substantive_user_message(messages)
        modes = self._detect_explicit_tool_modes(query)
        has_explicit_tool = modes["kb"] or modes["web"] or modes["gis"]

        # "Поищи на интернете" / "Поищи на GIS" should reuse the previous topic, not be searched literally.
        if has_explicit_tool and (len(stripped) < 20 or self._is_generic_tool_command(stripped)) and previous:
            return previous

        # Pronoun-style follow-up should also inherit the previous topic.
        if previous and len(stripped) < 80 and any(x in stripped.lower() for x in ["по этому", "по нему", "там", "этот", "это", "эти", "данные"]):
            return f"{previous} {stripped}".strip()

        return stripped or query

    def _previous_substantive_user_message(self, messages: list[dict[str, Any]]) -> str:
        user_messages = [str(m.get("content", "")) for m in messages if isinstance(m, dict) and m.get("role") == "user"]
        if len(user_messages) <= 1:
            return ""
        for msg in reversed(user_messages[:-1]):
            msg = str(msg).strip()
            if not msg or self._is_title_generation_task(msg):
                continue
            stripped = self._strip_all_tool_instructions(msg)
            if len(stripped) >= 25 and not self._is_generic_tool_command(stripped):
                return stripped
        return ""

    def _is_generic_tool_command(self, text: str) -> bool:
        q = text.lower().strip(" .,:;!?\n\t")
        generic = {
            "поищи", "найди", "проверь", "посмотри", "искать", "поиск", "на интернете", "в интернете",
            "на gis", "в gis", "в гис", "gis", "гис", "в базе", "в базе знаний", "в фондовых данных",
            "поищи на интернете", "поищи в интернете", "поищи на gis", "поищи в gis", "поищи в гис",
        }
        return q in generic or len(q.split()) <= 3 and any(x in q for x in ["интернет", "gis", "гис", "баз", "фонд"])

    def _describe_plan(self, plan: dict[str, Any]) -> str:
        calls = []
        if plan.get("answer_from_history"):
            calls.append("history only")
        if plan.get("run_kb"):
            calls.append("KB first")
        if plan.get("run_gis"):
            calls.append("GIS")
        if plan.get("run_web_initial"):
            calls.append("Web now")
        if not calls:
            calls.append("synthesis only")
        return f"🧭 Supervisor plan: {', '.join(calls)} — {plan.get('reason', '')}"

    def _should_run_web_after_kb(self, query: str, plan: dict[str, Any], kb_results: list[dict[str, Any]], errors: list[str]) -> bool:
        if not self.valves.ENABLE_WEB_AGENT:
            return False
        if plan.get("answer_from_history"):
            return False
        if plan.get("explicit_kb_only") or plan.get("explicit_gis_only"):
            return False
        # Explicit Web request runs Web, but should not cause KB/GIS unless explicitly combined.
        if plan.get("run_web_initial") or plan.get("explicit_web_only") or plan.get("explicit_web"):
            return True
        if not self.valves.KB_FIRST_POLICY:
            return False
        if not plan.get("web_fallback_allowed", True):
            return False
        useful_kb = self._count_useful_results(kb_results)
        if self.valves.WEB_ONLY_IF_KB_EMPTY:
            return useful_kb < self.valves.MIN_KB_RESULTS_BEFORE_SKIP_WEB
        return False

    def _count_useful_results(self, results: list[dict[str, Any]]) -> int:
        n = 0
        for r in results or []:
            text = str(r.get("content", "")).strip()
            if len(text) > 80 and "search failed" not in text.lower() and "no owui token" not in text.lower():
                n += 1
        return n

    def _extract_selected_knowledge_ids(
        self,
        body: Any,
        metadata: Optional[dict[str, Any]] = None,
        reserved_files: Optional[list[dict[str, Any]]] = None,
    ) -> list[str]:
        sources: list[Any] = []
        if isinstance(body, dict):
            sources.append(body.get("files"))
            sources.append((body.get("metadata") or {}).get("files") if isinstance(body.get("metadata"), dict) else None)
            sources.append(body.get("knowledge"))
            sources.append(body.get("knowledge_ids"))
        if isinstance(metadata, dict):
            sources.append(metadata.get("files"))
            sources.append(metadata.get("knowledge"))
            sources.append(metadata.get("knowledge_ids"))
        if reserved_files:
            sources.append(reserved_files)

        ids: list[str] = []

        def add_candidate(value: Any):
            if value is None:
                return
            if isinstance(value, list) or isinstance(value, tuple):
                for v in value:
                    add_candidate(v)
                return
            if isinstance(value, str):
                v = value.strip()
                if v and v != "-" and not v.startswith("http://") and not v.startswith("https://"):
                    ids.append(v)
                return
            if not isinstance(value, dict):
                return
            t = str(value.get("type") or value.get("kind") or value.get("source") or "").lower()
            looks_like_knowledge = any(x in t for x in ("collection", "knowledge", "doc", "file"))
            for key in (
                "collection_name", "collection_id", "collectionId",
                "knowledge_id", "knowledgeId", "knowledge_base_id", "knowledgeBaseId",
            ):
                if value.get(key):
                    add_candidate(value.get(key))
            if value.get("collection_names"):
                add_candidate(value.get("collection_names"))
            if looks_like_knowledge and value.get("id"):
                add_candidate(value.get("id"))
            for key in ("collection", "knowledge", "file", "files", "data", "meta", "metadata"):
                if value.get(key) is not None:
                    add_candidate(value.get(key))

        for src in sources:
            add_candidate(src)
        return self._dedupe_keep_order(ids)

    async def _run_kb_agent(
        self,
        query: str,
        token: str,
        ui_knowledge_ids: Optional[list[str]] = None,
        chat_history: str = "",
        event_emitter=None,
    ) -> dict[str, Any]:
        await self._emit(event_emitter, "📚 KB Agent started", done=False)
        if not token:
            msg = "No OWUI token available; cannot query knowledge bases."
            await self._emit(event_emitter, f"⚠️ KB Agent: {msg}", done=False)
            return {"results": [{"source": "Open WebUI KB", "content": msg}], "notes": [msg]}

        kb_ids: list[str] = []
        ui_knowledge_ids = ui_knowledge_ids or []
        if self.valves.PREFER_UI_SELECTED_KNOWLEDGE and ui_knowledge_ids:
            kb_ids = self._dedupe_keep_order(ui_knowledge_ids)
            await self._emit(event_emitter, "📚 KB Agent using UI-selected Knowledge: " + ", ".join(self._short_id(x) for x in kb_ids), done=False)
        elif self.valves.FALLBACK_TO_DEFAULT_KNOWLEDGE_IDS:
            kb_ids = self._split_csv(self.valves.DEFAULT_KNOWLEDGE_IDS)
            if kb_ids:
                await self._emit(event_emitter, "📚 KB Agent using fallback DEFAULT_KNOWLEDGE_IDS: " + ", ".join(self._short_id(x) for x in kb_ids), done=False)

        if not kb_ids:
            await self._emit(event_emitter, "📚 KB Agent → listing visible knowledge bases", done=False)
            kb_ids = await self._list_visible_knowledge_ids(token)
            kb_ids = kb_ids[: max(0, self.valves.KB_MAX_AUTO_KB)]

        if not kb_ids:
            msg = "No UI-selected Knowledge, no DEFAULT_KNOWLEDGE_IDS fallback, and no visible KB IDs could be auto-listed."
            await self._emit(event_emitter, f"⚠️ KB Agent: {msg}", done=False)
            return {"results": [{"source": "Open WebUI KB", "content": msg}], "notes": [msg]}

        fact_queries = self._build_kb_fact_queries(query, chat_history)
        await self._emit(event_emitter, f"📚 KB Agent planned {len(fact_queries)} focused KB query/queries", done=False)

        async def one(kb_id: str, q: str, idx: int):
            return await self._search_knowledge_base(token, kb_id, q, idx, event_emitter)

        tasks = []
        task_meta = []
        for kb_id in kb_ids:
            for idx, q in enumerate(fact_queries, start=1):
                tasks.append(one(kb_id, q, idx))
                task_meta.append((kb_id, q))

        batches = await asyncio.gather(*tasks, return_exceptions=True)
        results: list[dict[str, Any]] = []
        errors = []
        for (kb_id, q), item in zip(task_meta, batches):
            if isinstance(item, Exception):
                err = f"KB:{self._short_id(kb_id)} query failed: {type(item).__name__}: {item}"
                errors.append(err)
                await self._emit(event_emitter, f"⚠️ {err}", done=False)
            else:
                for r in item:
                    r["fact_query"] = q
                    results.append(r)

        results = self._dedupe_results(results)[: self.valves.KB_TOP_K * max(1, len(fact_queries))]
        await self._emit(event_emitter, f"✅ KB Agent finished: {len(results)} deduped result(s)", done=False)
        return {"results": results, "notes": [f"KB searched: {kb_ids}", f"KB fact queries: {fact_queries}", *errors]}

    def _build_kb_fact_queries(self, query: str, chat_history: str) -> list[str]:
        if not self.valves.ENABLE_MULTI_FACT_KB_QUERIES:
            return [query]
        q = self._strip_search_instruction(query)
        queries = [q]
        entity = self._extract_geology_entity(q) or ""
        low = q.lower()
        wants_criteria = any(x in low for x in ["критер", "литолог", "структур", "геохим", "аномал", "фактор"])
        if wants_criteria:
            base = entity or q
            if "литолог" in low or "критер" in low:
                queries.append(f"{base} литология формации вулканогенно осадочные интрузивные породы")
            if "структур" in low or "разлом" in low or "критер" in low:
                queries.append(f"{base} разрывные нарушения структурные узлы рудоконтролирующие структуры")
            if "геохим" in low or "аномал" in low or "критер" in low:
                queries.append(f"{base} геохимические аномалии вторичные ореолы рассеяния элементы зональность")
        return self._dedupe_keep_order([x for x in queries if x.strip()])[: max(1, self.valves.KB_FACT_QUERY_LIMIT)]

    def _strip_search_instruction(self, query: str) -> str:
        return self._strip_all_tool_instructions(query)

    def _strip_all_tool_instructions(self, query: str) -> str:
        patterns = [
            r"поищи\s+в\s+базе\s+знаний", r"поищи\s+в\s+фондовых\s+данных", r"поищи\s+в\s+фонде",
            r"найди\s+в\s+базе\s+знаний", r"найди\s+в\s+фондовых\s+данных", r"поищи\s+на\s+интернете",
            r"поищи\s+в\s+интернете", r"найди\s+в\s+интернете", r"поищи\s+в\s+сети", r"поищи\s+на\s+web",
            r"поищи\s+в\s+web", r"поищи\s+на\s+gis", r"поищи\s+в\s+gis", r"поищи\s+в\s+гис",
            r"найди\s+в\s+gis", r"найди\s+в\s+гис", r"проверь\s+gis", r"проверь\s+гис",
        ]
        out = query
        for pat in patterns:
            out = re.sub(pat, "", out, flags=re.I)
        # Remove leftover short tool-only prepositions.
        out = re.sub(r"\b(поищи|найди|проверь|посмотри)\b", "", out, flags=re.I)
        return re.sub(r"\s+", " ", out).strip(" .,:;\n\t") or ""

    def _extract_geology_entity(self, query: str) -> str:
        # Keep it conservative: extract a phrase around Лекын/Тальбей if present.
        m = re.search(r"([А-ЯA-ZЁ][\w\-–—]+(?:\s+[А-ЯA-ZЁ][\w\-–—]+){0,4}?(?:Лекын|Тальбей|Тальбейск|месторожд)[\w\-–—]*(?:\s+[А-ЯA-ZЁа-яё][\w\-–—]+){0,3})", query, flags=re.I)
        if m:
            return m.group(0).strip()
        m = re.search(r"(Лекын[\w\-–—]*\s*Тальбей[\w\-–—]*|Лекын[\w\-–—]*|Тальбей[\w\-–—]*)", query, flags=re.I)
        return m.group(0).strip() if m else ""

    async def _list_visible_knowledge_ids(self, token: str) -> list[str]:
        paths = ["/api/v1/knowledge", "/api/v1/knowledge/", "/api/v1/knowledge/list"]
        for path in paths:
            try:
                data = await self._owui_request("GET", path, token=token)
                items = data.get("data", data) if isinstance(data, dict) else data
                ids = []
                if isinstance(items, list):
                    for kb in items:
                        if isinstance(kb, dict) and kb.get("id"):
                            ids.append(str(kb["id"]))
                if ids:
                    return ids
            except Exception as exc:
                self._debug("list_visible_knowledge_ids failed", {"path": path, "error": f"{type(exc).__name__}: {exc}"})
        return []

    async def _search_knowledge_base(self, token: str, kb_id: str, query: str, fact_idx: int, event_emitter=None) -> list[dict[str, Any]]:
        payload = {
            "collection_names": [kb_id],
            "query": query,
            "k": self.valves.KB_TOP_K,
            "hybrid_bm25_weight": self.valves.OWUI_HYBRID_BM25_WEIGHT,
        }
        await self._emit(event_emitter, f"📚 KB Fact Agent {fact_idx} → {self._short_id(kb_id)}", done=False)
        data = await self._owui_request("POST", "/api/v1/retrieval/query/collection", token=token, json_body=payload)
        chunks = self._normalize_retrieval_results(data)
        await self._emit(event_emitter, f"📚 KB Fact Agent {fact_idx} ← {len(chunks)} chunk(s)", done=False)
        return [
            {
                "source": f"KB:{kb_id}",
                "content": chunk.get("content", ""),
                "metadata": chunk.get("metadata", {}),
                "score": chunk.get("score"),
            }
            for chunk in chunks
        ]

    def _normalize_retrieval_results(self, data: Any) -> list[dict[str, Any]]:
        chunks: list[dict[str, Any]] = []

        def add(content: Any, metadata: Optional[dict] = None, score: Any = None):
            if content is None:
                return
            text = str(content).strip()
            if text:
                chunks.append({"content": text, "metadata": metadata or {}, "score": score})

        if isinstance(data, dict):
            docs = data.get("documents") or data.get("docs") or data.get("results") or data.get("data")
            metas = data.get("metadatas") or []
            scores = data.get("distances") or data.get("scores") or []
            if isinstance(docs, list):
                flat_docs = self._flatten_once(docs)
                flat_metas = self._flatten_once(metas) if isinstance(metas, list) else []
                flat_scores = self._flatten_once(scores) if isinstance(scores, list) else []
                for i, d in enumerate(flat_docs):
                    if isinstance(d, dict):
                        add(d.get("content") or d.get("text") or d.get("document"), d.get("metadata") or d.get("meta"), d.get("score"))
                    else:
                        add(d, flat_metas[i] if i < len(flat_metas) and isinstance(flat_metas[i], dict) else {}, flat_scores[i] if i < len(flat_scores) else None)
            elif isinstance(docs, dict):
                add(docs.get("content") or docs.get("text"), docs.get("metadata"), docs.get("score"))
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    add(item.get("content") or item.get("text") or item.get("document"), item.get("metadata"), item.get("score"))
                else:
                    add(item)
        return chunks

    async def _run_web_agent(self, query: str, token: str, event_emitter=None) -> dict[str, Any]:
        await self._emit(event_emitter, "🌐 Web Agent started", done=False)
        if not token:
            msg = "No OWUI token available; cannot call OWUI web search."
            await self._emit(event_emitter, f"⚠️ Web Agent: {msg}", done=False)
            return {"results": [{"source": "OWUI Web Search", "content": msg}], "notes": [msg]}
        await self._emit(event_emitter, f"🌐 Web Agent → POST {self.valves.WEB_SEARCH_ENDPOINT}", done=False)
        data = await self._owui_request("POST", self.valves.WEB_SEARCH_ENDPOINT, token=token, json_body={"queries": [query]})
        raw_results = self._normalize_web_results(data)
        if self.valves.FILTER_IRRELEVANT_WEB_RESULTS:
            results = self._filter_web_results_for_query(query, raw_results)
            dropped = len(raw_results) - len(results)
            if dropped:
                await self._emit(event_emitter, f"🌐 Web Agent filtered out {dropped} irrelevant source(s)", done=False)
        else:
            results = raw_results
        await self._emit(event_emitter, f"🌐 Web Agent ← {len(results)} relevant source(s)", done=False)
        await self._emit(event_emitter, f"✅ Web Agent finished: {len(results)} source(s)", done=False)
        return {"results": results, "notes": [f"Web search returned {len(raw_results)} source(s), kept {len(results)} relevant source(s)."]}

    def _filter_web_results_for_query(self, query: str, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not results:
            return []
        keywords = self._web_relevance_keywords(query)
        # If we cannot derive meaningful keywords, avoid over-filtering.
        if not keywords:
            return results
        kept = []
        for r in results:
            hay = " ".join(str(r.get(k, "")) for k in ("source", "url", "content")).lower()
            hits = sum(1 for kw in keywords if kw in hay)
            if hits >= 1:
                r["relevance_hits"] = hits
                kept.append(r)
        return kept

    def _web_relevance_keywords(self, query: str) -> list[str]:
        q = query.lower()
        high_signal = []
        for kw in [
            "лекын", "тальбей", "тальбейск", "месторожд", "геолог", "геохим", "литолог", "структур",
            "разлом", "руд", "аномал", "пирит", "колчедан", "скваж", "фланг",
        ]:
            if kw in q:
                high_signal.append(kw)
        # Also include long non-stopword tokens from the query.
        stop = {"какие", "конкретные", "использовались", "поищи", "найди", "интернет", "интернете", "данные", "результаты", "для", "как", "что", "где", "были", "или", "это"}
        tokens = re.findall(r"[a-zа-яёA-ZА-ЯЁ][a-zа-яёA-ZА-ЯЁ\-]{4,}", query)
        for t in tokens:
            tl = t.lower().strip("-")
            if tl not in stop and len(tl) >= 5:
                high_signal.append(tl[:12])
        return self._dedupe_keep_order(high_signal)[:12]

    def _normalize_web_results(self, data: Any) -> list[dict[str, Any]]:
        candidates: list[Any] = []
        if isinstance(data, dict):
            for key in ("items", "results", "data", "documents", "sources"):
                val = data.get(key)
                if isinstance(val, list):
                    candidates.extend(self._flatten_once(val))
            if not candidates and data:
                candidates.append(data)
        elif isinstance(data, list):
            candidates = self._flatten_once(data)
        results = []
        seen = set()
        for item in candidates:
            if isinstance(item, dict):
                url = item.get("url") or item.get("link") or item.get("source") or ""
                title = item.get("title") or item.get("name") or url or "web result"
                content = item.get("content") or item.get("snippet") or item.get("text") or item.get("description") or self._short_json(item)
                key = url or title + str(content)[:80]
                if key in seen:
                    continue
                seen.add(key)
                results.append({"source": title, "url": url, "content": str(content)[:5000], "metadata": item})
            elif item:
                text = str(item)
                key = text[:120]
                if key not in seen:
                    seen.add(key)
                    results.append({"source": "web result", "content": text[:5000]})
        return results[:10]

    async def _run_gis_agent(self, query: str, event_emitter=None) -> dict[str, Any]:
        await self._emit(event_emitter, "🗺️ GIS Agent started", done=False)
        await self._emit(event_emitter, f"🗺️ GIS Agent → POST {self.valves.GIS_LIST_PROJECTS_ENDPOINT}", done=False)
        data = await self._gis_request("POST", self.valves.GIS_LIST_PROJECTS_ENDPOINT, json_body={})
        projects = data.get("projects", []) if isinstance(data, dict) else []
        await self._emit(event_emitter, f"🗺️ GIS Agent ← {len(projects)} project(s)", done=False)
        content_lines = [f"GIS endpoint {self.valves.GIS_LIST_PROJECTS_ENDPOINT} returned {len(projects)} available project(s)."]
        for p in projects[:20]:
            if isinstance(p, dict):
                content_lines.append(f"- {p.get('id')}: {p.get('name')} ({p.get('layers_count')} layers, attachments={p.get('has_attachments')})")
        content_lines.append("This is project metadata only; detailed anomaly/well recommendations require querying project layers or analysis endpoints next.")
        result = {"source": f"GIS:{self.valves.GIS_LIST_PROJECTS_ENDPOINT}", "content": "\n".join(content_lines), "metadata": data}
        await self._emit(event_emitter, "✅ GIS Agent finished: 1 result", done=False)
        return {"results": [result], "notes": [f"GIS listed {len(projects)} project(s)."]}

    async def _synthesize_stream(
        self,
        query: str,
        chat_history: str,
        kb_results: list[dict[str, Any]],
        web_results: list[dict[str, Any]],
        gis_results: list[dict[str, Any]],
        errors: list[str],
        notes: list[str],
        sources: list[dict[str, Any]],
        plan: dict[str, Any],
    ):
        if self.valves.STRUCTURED_OUTPUT_JSON:
            rendered = await self._synthesize_structured_json(query, chat_history, kb_results, web_results, gis_results, errors, notes, sources, plan)
            yield rendered
            return

        messages = self._build_synthesis_messages(query, chat_history, kb_results, web_results, gis_results, errors, plan)
        if self.valves.STREAM_SYNTHESIS:
            emitted_any = False
            try:
                async for token in self._chat_completion_stream(messages, temperature=self.valves.LLM_TEMPERATURE, max_tokens=self.valves.LLM_MAX_TOKENS):
                    emitted_any = True
                    yield token
                if emitted_any:
                    if self.valves.APPEND_SOURCES_MARKDOWN:
                        yield self._render_sources_markdown(sources)
                    return
            except Exception as exc:
                self._debug("stream_synthesis_failed_fallback", f"{type(exc).__name__}: {exc}")
        answer = await self._chat_completion(messages, temperature=self.valves.LLM_TEMPERATURE, max_tokens=self.valves.LLM_MAX_TOKENS)
        yield answer
        if self.valves.APPEND_SOURCES_MARKDOWN:
            yield self._render_sources_markdown(sources)

    def _build_synthesis_messages(
        self,
        query: str,
        chat_history: str,
        kb_results: list[dict[str, Any]],
        web_results: list[dict[str, Any]],
        gis_results: list[dict[str, Any]],
        errors: list[str],
        plan: dict[str, Any],
    ) -> list[dict[str, str]]:
        context_parts = []
        context_parts.extend(self._format_results("Knowledge Base", kb_results))
        context_parts.extend(self._format_results("Web", web_results))
        context_parts.extend(self._format_results("GIS", gis_results))
        system = (
            "You are the Synthesis Agent in a multi-agent deep research pipeline. "
            "Answer in the same language as the latest user message unless asked otherwise. "
            "Use chat history ONLY to resolve references and understand follow-up intent. "
            "Do NOT present chat history as current tool evidence. Only CURRENT AGENT RESULTS may be cited as retrieved evidence. "
            "If a fact is known only from chat history, label it as 'from previous conversation', not as KB/Web/GIS evidence. "
            "Separate KB, Web and GIS evidence. Do not merge conflicting geological models; mark hypotheses explicitly. "
            "If Web was skipped by policy or returned no relevant results, say so. If GIS is only metadata, say it is metadata only. "
            "Do NOT write a final 'Sources' section; deterministic clickable sources will be appended by the pipe. "
            "Structure the answer with a brief conclusion, details, limitations, and optional follow-up questions."
        )
        standalone = str(plan.get("standalone_query") or query)
        user = (
            f"Latest user message:\n{query}\n\n"
            f"Standalone research query used for current tools:\n{standalone}\n\n"
            f"Chat history for context only, not current evidence:\n{chat_history}\n\n"
            f"Supervisor plan:\n{json.dumps(plan, ensure_ascii=False)}\n\n"
            f"CURRENT AGENT RESULTS ONLY:\n{chr(10).join(context_parts) if context_parts else 'No current external agent results; answer from chat history only if possible and label it clearly.'}\n\n"
            f"Errors, if any:\n{json.dumps(errors, ensure_ascii=False)}"
        )
        return [{"role": "system", "content": system}, {"role": "user", "content": user}]

    async def _synthesize_structured_json(
        self,
        query: str,
        chat_history: str,
        kb_results: list[dict[str, Any]],
        web_results: list[dict[str, Any]],
        gis_results: list[dict[str, Any]],
        errors: list[str],
        notes: list[str],
        sources: list[dict[str, Any]],
        plan: dict[str, Any],
    ) -> str:
        messages = self._build_synthesis_messages(query, chat_history, kb_results, web_results, gis_results, errors, plan)
        messages[0]["content"] += (
            " Return strict JSON with this schema: "
            "{\"answer\": string, \"sources\": [{\"title\": string, \"url\": string|null, \"type\": string}], "
            "\"confidence\": \"low|medium|high\", \"follow_up_questions\": [string]}."
        )
        raw = await self._chat_completion(messages, temperature=self.valves.LLM_TEMPERATURE, max_tokens=self.valves.LLM_MAX_TOKENS, json_mode=True)
        try:
            data = self._extract_json(raw)
        except Exception:
            data = {"answer": raw, "sources": sources, "confidence": "medium", "follow_up_questions": []}
        # Merge deterministic sources so links are clickable even if the LLM omits them.
        if not data.get("sources"):
            data["sources"] = sources
        return self._render_structured_answer(data)

    def _render_structured_answer(self, data: dict[str, Any]) -> str:
        answer = str(data.get("answer") or "")
        confidence = data.get("confidence")
        sources = data.get("sources") or []
        followups = data.get("follow_up_questions") or []
        out = [answer.strip()]
        if confidence:
            out.append(f"\n\n**Confidence:** {confidence}")
        if sources:
            out.append("\n\n## Sources")
            for s in sources:
                if not isinstance(s, dict):
                    continue
                title = str(s.get("title") or s.get("source") or "source")
                url = s.get("url")
                typ = s.get("type") or "source"
                if url:
                    out.append(f"- **{typ}:** [{title}]({url})")
                else:
                    out.append(f"- **{typ}:** {title}")
        if followups:
            out.append("\n\n## Follow-up questions")
            for q in followups[:5]:
                out.append(f"- {q}")
        return "\n".join(out).strip()

    def _build_sources(self, kb_results: list[dict[str, Any]], web_results: list[dict[str, Any]], gis_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        sources: list[dict[str, Any]] = []
        for r in kb_results:
            meta = r.get("metadata") or {}
            title = meta.get("source") or meta.get("name") or r.get("source") or "Knowledge Base"
            sources.append({"type": "KB", "title": str(title), "url": None, "source": r.get("source")})
        for r in web_results:
            title = r.get("source") or r.get("url") or "Web source"
            sources.append({"type": "Web", "title": str(title), "url": r.get("url") or None, "source": r.get("source")})
        for r in gis_results:
            sources.append({"type": "GIS", "title": str(r.get("source") or "GIS"), "url": None, "source": r.get("source")})
        # Deduplicate by type/title/url.
        seen = set()
        out = []
        for s in sources:
            key = (s.get("type"), s.get("title"), s.get("url"))
            if key not in seen:
                seen.add(key)
                out.append(s)
        return out[:20]

    def _render_sources_markdown(self, sources: list[dict[str, Any]]) -> str:
        if not sources:
            return ""
        lines = ["\n\n---\n## Sources"]
        for s in sources:
            title = str(s.get("title") or "source")
            typ = str(s.get("type") or "source")
            url = s.get("url")
            if url:
                lines.append(f"- **{typ}:** [{title}]({url})")
            else:
                lines.append(f"- **{typ}:** {title}")
        return "\n".join(lines)

    def _format_results(self, label: str, results: list[dict[str, Any]]) -> list[str]:
        lines = []
        for i, r in enumerate(results, start=1):
            source = r.get("source", label)
            url = r.get("url", "")
            fact_query = r.get("fact_query", "")
            content = str(r.get("content", "")).strip()
            if not content:
                continue
            source_line = f"[{label} {i}] Source: {source}"
            if url:
                source_line += f" ({url})"
            if fact_query:
                source_line += f"\nFact query: {fact_query}"
            lines.append(f"{source_line}\n{content[:6000]}")
        return lines


    async def _maybe_await(self, value: Any) -> Any:
        if hasattr(value, "__await__"):
            return await value
        return value

    def _normalize_user_for_openwebui(self, user: Optional[dict[str, Any]]) -> Any:
        if user is None or hasattr(user, "id"):
            return user
        if isinstance(user, dict):
            try:
                from open_webui.models.users import UserModel
                return UserModel(**user)
            except Exception:
                from types import SimpleNamespace
                return SimpleNamespace(**user)
        return user

    def _builtin_disabled_tool_names(self) -> set[str]:
        disabled: set[str] = set()
        categories = {
            "web": {"search_web", "fetch_url"},
            "knowledge": {
                "list_knowledge", "list_knowledge_bases", "search_knowledge_bases",
                "query_knowledge_bases", "search_knowledge_files", "query_knowledge_files",
                "view_file", "view_knowledge_file",
            },
            "time": {"get_current_timestamp", "calculate_timestamp"},
            "memory": {"search_memories", "add_memory", "replace_memory_content", "delete_memory", "list_memories"},
            "notes": {"search_notes", "view_note", "write_note", "replace_note_content"},
            "code": {"execute_code"},
        }
        if not self.valves.ENABLE_BUILTIN_WEB_TOOLS:
            disabled.update(categories["web"])
        if not self.valves.ENABLE_BUILTIN_KNOWLEDGE_TOOLS:
            disabled.update(categories["knowledge"])
        if not self.valves.ENABLE_BUILTIN_TIME_TOOLS:
            disabled.update(categories["time"])
        if not self.valves.ENABLE_BUILTIN_MEMORY_TOOLS:
            disabled.update(categories["memory"])
        if not self.valves.ENABLE_BUILTIN_NOTES_TOOLS:
            disabled.update(categories["notes"])
        if not self.valves.ENABLE_BUILTIN_CODE_TOOLS:
            disabled.update(categories["code"])
        return disabled

    async def _load_owui_available_tools(
        self,
        *,
        request: Any,
        user: Optional[dict[str, Any]],
        model: Optional[dict[str, Any]],
        metadata: Optional[dict[str, Any]],
        event_emitter: Optional[Callable[[dict], Any]],
        event_call: Optional[Callable[[dict], Any]],
        chat_id: Optional[str],
        message_id: Optional[str],
        oauth_token: Optional[dict[str, Any]],
        messages: list[dict[str, Any]],
        files: list[dict[str, Any]],
        self_tool_id: Optional[str],
    ) -> dict[str, Any]:
        """Load current-chat Open WebUI tools, following the sub_agent pattern.

        The important part copied from sub_agent is: use metadata['tool_ids'] as the
        chat-selected tool set; if AVAILABLE_TOOL_IDS is set, it overrides metadata.
        Then call Open WebUI internals get_tools() and get_builtin_tools() to create
        a tools_dict of {name: {spec, callable, type, ...}}.
        """
        if request is None:
            self._debug("dynamic_tools:skip", "__request__ is missing; cannot call Open WebUI get_tools/get_builtin_tools")
            return {}

        metadata = metadata or {}
        user_obj = self._normalize_user_for_openwebui(user)
        extra_params = {
            "__user__": user,
            "__event_emitter__": event_emitter,
            "__event_call__": event_call,
            "__request__": request,
            "__model__": model,
            "__metadata__": metadata,
            "__chat_id__": chat_id or metadata.get("chat_id"),
            "__message_id__": message_id or metadata.get("message_id"),
            "__oauth_token__": oauth_token,
            "__messages__": messages,
            "__files__": files or metadata.get("files", []),
        }

        available_tool_ids = []
        if isinstance(metadata.get("tool_ids"), list):
            available_tool_ids = [str(x) for x in metadata.get("tool_ids", []) if x]

        if self.valves.AVAILABLE_TOOL_IDS.strip():
            tool_id_list = [x.strip() for x in self.valves.AVAILABLE_TOOL_IDS.split(",") if x.strip()]
            source = "AVAILABLE_TOOL_IDS valve"
        else:
            tool_id_list = available_tool_ids
            source = "metadata.tool_ids"

        excluded = {x.strip() for x in self.valves.EXCLUDED_TOOL_IDS.split(",") if x.strip()}
        if self_tool_id:
            excluded.add(self_tool_id)

        self._debug("dynamic_tools:ids", {
            "source": source,
            "metadata_tool_ids": available_tool_ids,
            "tool_id_list": tool_id_list,
            "excluded": sorted(excluded),
        })

        tools_dict: dict[str, Any] = {}
        try:
            from open_webui.utils.tools import get_tools, get_builtin_tools
        except Exception as exc:
            self._debug("dynamic_tools:import_failed", f"{type(exc).__name__}: {exc}")
            await self._emit(event_emitter, f"⚠️ Could not import Open WebUI tool loader: {exc}", done=False)
            return {}

        regular_tool_ids = [tid for tid in tool_id_list if tid not in excluded and not str(tid).startswith("builtin:")]
        if regular_tool_ids:
            try:
                loaded = await self._maybe_await(get_tools(
                    request=request,
                    tool_ids=regular_tool_ids,
                    user=user_obj,
                    extra_params=extra_params,
                ))
                if isinstance(loaded, dict):
                    tools_dict.update(loaded)
                    self._debug("dynamic_tools:regular_loaded", list(loaded.keys()))
            except Exception as exc:
                self._debug("dynamic_tools:regular_failed", f"{type(exc).__name__}: {exc}")
                await self._emit(event_emitter, f"⚠️ Could not load selected OWUI tools: {exc}", done=False)

        if self.valves.ENABLE_BUILTIN_OWUI_TOOLS:
            try:
                features = metadata.get("features", {}) if isinstance(metadata, dict) else {}
                model_payload = model or {}
                if not model_payload:
                    try:
                        model_id = (metadata.get("model") or {}).get("id") if isinstance(metadata.get("model"), dict) else metadata.get("model")
                        if model_id and hasattr(request, "app"):
                            model_payload = request.app.state.MODELS.get(model_id, {})
                    except Exception:
                        model_payload = {}

                builtin_extra_params = {
                    "__user__": user,
                    "__event_emitter__": event_emitter,
                    "__event_call__": event_call,
                    "__metadata__": metadata,
                    "__chat_id__": chat_id or metadata.get("chat_id"),
                    "__message_id__": message_id or metadata.get("message_id"),
                    "__oauth_token__": oauth_token,
                }
                builtins = await self._maybe_await(get_builtin_tools(
                    request=request,
                    extra_params=builtin_extra_params,
                    features=features,
                    model=model_payload,
                ))
                disabled = self._builtin_disabled_tool_names()
                builtin_loaded = []
                if isinstance(builtins, dict):
                    for name, tool in builtins.items():
                        if name in disabled:
                            continue
                        if name not in tools_dict:
                            tools_dict[name] = tool
                            builtin_loaded.append(name)
                self._debug("dynamic_tools:builtin_loaded", builtin_loaded)
            except Exception as exc:
                self._debug("dynamic_tools:builtin_failed", f"{type(exc).__name__}: {exc}")
                await self._emit(event_emitter, f"⚠️ Could not load builtin OWUI tools: {exc}", done=False)

        if self.valves.DEBUG_PRINT_AVAILABLE_TOOLS:
            summary = {name: {
                "type": (tool or {}).get("type"),
                "tool_id": (tool or {}).get("tool_id"),
                "direct": bool((tool or {}).get("direct", False)),
                "spec_name": ((tool or {}).get("spec") or {}).get("name"),
            } for name, tool in tools_dict.items()}
            self._debug("dynamic_tools:loaded", summary)

        return tools_dict

    async def _execute_loaded_tool_call(
        self,
        tool_call: dict[str, Any],
        tools_dict: dict[str, Any],
        extra_params: dict[str, Any],
        event_emitter: Optional[Callable[[dict], Any]] = None,
    ) -> dict[str, str]:
        """Execute one loaded Open WebUI tool call. Lightweight version of sub_agent.execute_tool_call."""
        tool_call_id = str(tool_call.get("id") or uuid.uuid4())
        func = tool_call.get("function") if isinstance(tool_call, dict) else None
        if not isinstance(func, Mapping):
            return {"tool_call_id": tool_call_id, "content": "Malformed tool call: missing function"}
        tool_name = str(func.get("name") or "")
        raw_args = func.get("arguments", "{}")
        if isinstance(raw_args, dict):
            args = raw_args
        else:
            try:
                args = json.loads(raw_args or "{}")
            except Exception:
                try:
                    args = ast.literal_eval(raw_args or "{}")
                except Exception as exc:
                    return {"tool_call_id": tool_call_id, "content": f"Error parsing arguments: {exc}"}
        if not isinstance(args, dict):
            args = {}
        tool = tools_dict.get(tool_name)
        if not tool:
            return {"tool_call_id": tool_call_id, "content": f"Tool '{tool_name}' not found"}
        try:
            spec = tool.get("spec", {}) if isinstance(tool, dict) else {}
            allowed = (((spec.get("parameters") or {}).get("properties") or {}).keys()) if isinstance(spec, dict) else []
            if allowed:
                args = {k: v for k, v in args.items() if k in allowed}

            if tool.get("direct"):
                event_call = extra_params.get("__event_call__")
                if not callable(event_call):
                    raise RuntimeError("Direct tool execution requires __event_call__ context")
                result = await event_call({
                    "type": "execute:tool",
                    "data": {
                        "id": str(uuid.uuid4()),
                        "name": tool_name,
                        "params": args,
                        "server": tool.get("server", {}),
                        "session_id": (extra_params.get("__metadata__") or {}).get("session_id"),
                    },
                })
            else:
                fn = tool.get("callable")
                if not callable(fn):
                    raise RuntimeError(f"Tool '{tool_name}' has no callable")
                try:
                    from open_webui.utils.tools import get_updated_tool_function
                    fn = await self._maybe_await(get_updated_tool_function(
                        function=fn,
                        extra_params={
                            "__messages__": extra_params.get("__messages__", []),
                            "__files__": extra_params.get("__files__", []),
                            "__event_emitter__": extra_params.get("__event_emitter__"),
                            "__event_call__": extra_params.get("__event_call__"),
                        },
                    ))
                except Exception:
                    pass
                result = await self._maybe_await(fn(**args))

            if not isinstance(result, str):
                try:
                    result = json.dumps(result, ensure_ascii=False, default=str)
                except Exception:
                    result = str(result)
            return {"tool_call_id": tool_call_id, "content": result or ""}
        except Exception as exc:
            self._debug("dynamic_tools:execute_failed", {"tool": tool_name, "error": f"{type(exc).__name__}: {exc}"})
            return {"tool_call_id": tool_call_id, "content": f"Error executing {tool_name}: {exc}"}

    async def _run_native_tool_loop_experiment(
        self,
        *,
        request: Any,
        user: Optional[dict[str, Any]],
        model_id: str,
        messages: list[dict[str, Any]],
        tools_dict: dict[str, Any],
        extra_params: dict[str, Any],
        event_emitter: Optional[Callable[[dict], Any]],
        max_iterations: Optional[int] = None,
    ) -> str:
        """Experimental direct tool loop using current-chat OWUI tools.

        Off by default. Kept here so we can switch from hardcoded KB/Web/GIS to
        a native Open WebUI tools agent once the loaded tool set is validated.
        """
        if request is None:
            return "Native tool loop unavailable: __request__ is missing."
        try:
            from open_webui.utils.chat import generate_chat_completion
        except Exception as exc:
            return f"Native tool loop unavailable: {exc}"
        user_obj = self._normalize_user_for_openwebui(user)
        max_iterations = max_iterations or self.valves.NATIVE_TOOL_LOOP_MAX_ITERATIONS
        current_messages = list(messages)
        tools_param = [{"type": "function", "function": tool.get("spec", {})} for tool in tools_dict.values() if isinstance(tool, dict) and tool.get("spec")]
        for i in range(1, max_iterations + 1):
            await self._emit(event_emitter, f"🧰 Native tool loop iteration {i}/{max_iterations}", done=False)
            form_data = {
                "model": model_id,
                "messages": current_messages,
                "stream": False,
                "metadata": {"task": "native_dynamic_tools", "iteration": i},
            }
            if tools_param:
                form_data["tools"] = tools_param
            response = await self._maybe_await(generate_chat_completion(request=request, form_data=form_data, user=user_obj, bypass_filter=True))
            if not isinstance(response, dict):
                return f"Native tool loop error: unexpected response {type(response).__name__}"
            choices = response.get("choices") or []
            if not choices:
                return "Native tool loop error: no model response."
            msg = (choices[0] or {}).get("message") or {}
            content = msg.get("content") or ""
            tool_calls = msg.get("tool_calls") or []
            if not tool_calls:
                return content
            current_messages.append({"role": "assistant", "content": content, "tool_calls": tool_calls})
            tool_names = []
            for tc in tool_calls:
                name = ((tc or {}).get("function") or {}).get("name", "unknown") if isinstance(tc, dict) else "malformed"
                tool_names.append(name)
            await self._emit(event_emitter, f"🧰 Native tool calls: {', '.join(tool_names)}", done=False)
            for tc in tool_calls:
                result = await self._execute_loaded_tool_call(tc, tools_dict, {**extra_params, "__messages__": current_messages}, event_emitter)
                current_messages.append({"role": "tool", "tool_call_id": result["tool_call_id"], "content": result["content"]})
        current_messages.append({"role": "user", "content": "Maximum tool iterations reached. Provide the best final answer from the tool results so far."})
        response = await self._maybe_await(generate_chat_completion(request=request, form_data={"model": model_id, "messages": current_messages, "stream": False}, user=user_obj, bypass_filter=True))
        try:
            return (((response.get("choices") or [{}])[0].get("message") or {}).get("content") or "") if isinstance(response, dict) else str(response)
        except Exception:
            return str(response)

    async def _chat_completion(self, messages: list[dict[str, str]], temperature: Optional[float] = None, max_tokens: Optional[int] = None, json_mode: bool = False) -> str:
        base = self.valves.LLM_BASE_URL.rstrip("/")
        headers = {"Content-Type": "application/json"}
        if self.valves.LLM_API_KEY:
            headers["Authorization"] = f"Bearer {self.valves.LLM_API_KEY}"
        payload: dict[str, Any] = {
            "model": self.valves.LLM_MODEL,
            "messages": messages,
            "temperature": self.valves.LLM_TEMPERATURE if temperature is None else temperature,
            "stream": False,
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        self._debug("llm_request", {"url": f"{base}/chat/completions", "model": self.valves.LLM_MODEL, "json_mode": json_mode})
        async with httpx.AsyncClient(timeout=self.valves.REQUEST_TIMEOUT_SECONDS) as client:
            resp = await client.post(f"{base}/chat/completions", headers=headers, json=payload)
            self._debug("llm_response_status", {"status_code": resp.status_code})
            if self.valves.DEBUG_PRINT_RAW_RESPONSES:
                self._debug("llm_response_text", resp.text[:4000])
            resp.raise_for_status()
            data = resp.json()
        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content")
        if content is None:
            content = msg.get("reasoning_content") or msg.get("reasoning") or choice.get("text") or ""
        return str(content)

    async def _chat_completion_stream(self, messages: list[dict[str, str]], temperature: Optional[float] = None, max_tokens: Optional[int] = None):
        base = self.valves.LLM_BASE_URL.rstrip("/")
        headers = {"Content-Type": "application/json"}
        if self.valves.LLM_API_KEY:
            headers["Authorization"] = f"Bearer {self.valves.LLM_API_KEY}"
        payload: dict[str, Any] = {
            "model": self.valves.LLM_MODEL,
            "messages": messages,
            "temperature": self.valves.LLM_TEMPERATURE if temperature is None else temperature,
            "stream": True,
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens
        self._debug("llm_stream_request", {"url": f"{base}/chat/completions", "model": self.valves.LLM_MODEL})
        async with httpx.AsyncClient(timeout=self.valves.REQUEST_TIMEOUT_SECONDS) as client:
            async with client.stream("POST", f"{base}/chat/completions", headers=headers, json=payload) as resp:
                self._debug("llm_stream_response_status", {"status_code": resp.status_code})
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    if line.startswith("data:"):
                        line = line[len("data:"):].strip()
                    if not line or line == "[DONE]":
                        continue
                    try:
                        data = json.loads(line)
                    except Exception:
                        continue
                    choice = (data.get("choices") or [{}])[0]
                    delta = choice.get("delta") or {}
                    token = delta.get("content")
                    if token:
                        yield token

    async def _owui_request(self, method: str, path: str, token: str, json_body: Optional[dict[str, Any]] = None) -> Any:
        base = self.valves.OWUI_BASE_URL.rstrip("/")
        url = f"{base}{path if path.startswith('/') else '/' + path}"
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self._debug("owui_request", {"method": method.upper(), "url": url, "headers": {**headers, "Authorization": self._mask_token(headers.get("Authorization", ""))}, "json": json_body})
        async with httpx.AsyncClient(timeout=self.valves.REQUEST_TIMEOUT_SECONDS) as client:
            resp = await client.request(method.upper(), url, headers=headers, json=json_body)
            self._debug("owui_response_status", {"status_code": resp.status_code, "url": url, "content_type": resp.headers.get("content-type", "")})
            if self.valves.DEBUG_PRINT_RAW_RESPONSES:
                self._debug("owui_response_text", resp.text[:4000])
            resp.raise_for_status()
            if not resp.content:
                return {}
            content_type = resp.headers.get("content-type", "")
            if "application/json" not in content_type and resp.text.lstrip().lower().startswith("<!doctype html"):
                raise RuntimeError(f"OWUI endpoint returned HTML, not JSON: {url}")
            return resp.json()

    async def _gis_request(self, method: str, path: str, json_body: Optional[dict[str, Any]] = None) -> Any:
        base = self.valves.GIS_BASE_URL.rstrip("/")
        url = f"{base}{path if path.startswith('/') else '/' + path}"
        self._debug("gis_request", {"method": method.upper(), "url": url, "json": json_body or {}})
        async with httpx.AsyncClient(timeout=self.valves.REQUEST_TIMEOUT_SECONDS) as client:
            resp = await client.request(method.upper(), url, json=json_body or {})
            self._debug("gis_response_status", {"status_code": resp.status_code, "url": url})
            if self.valves.DEBUG_PRINT_RAW_RESPONSES:
                self._debug("gis_response_text", resp.text[:4000])
            resp.raise_for_status()
            return resp.json() if resp.content else {}

    async def _emit(self, event_emitter, description: str, done: bool = False):
        if not self.valves.ENABLE_UI_STATUS_EVENTS or not event_emitter:
            return
        try:
            await event_emitter({"type": "status", "data": {"description": description, "done": done}})
        except Exception as exc:
            self._debug("event_emit_failed", f"{type(exc).__name__}: {exc}")

    def _extract_messages(self, body: Any, reserved_messages: Optional[list[dict[str, Any]]] = None) -> list[dict[str, Any]]:
        if reserved_messages:
            return reserved_messages
        if isinstance(body, dict) and isinstance(body.get("messages"), list):
            return body.get("messages", [])
        return []

    def _latest_user_message(self, messages: list[dict[str, Any]]) -> str:
        for m in reversed(messages or []):
            if m.get("role") == "user":
                content = m.get("content", "")
                if isinstance(content, list):
                    parts = []
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            parts.append(str(part.get("text", "")))
                    return "\n".join(parts)
                return str(content)
        return ""

    def _format_chat_history(self, messages: list[dict[str, Any]]) -> str:
        if not self.valves.USE_CHAT_HISTORY_IN_SUPERVISOR:
            return ""
        msgs = (messages or [])[-max(1, self.valves.CHAT_HISTORY_MAX_MESSAGES):]
        lines = []
        for m in msgs:
            role = str(m.get("role", "unknown")).upper()
            content = m.get("content", "")
            if isinstance(content, list):
                text_parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        text_parts.append(str(part.get("text", "")))
                content = "\n".join(text_parts)
            content = str(content).strip()
            if content:
                lines.append(f"{role}: {content}")
        text = "\n\n".join(lines)
        max_chars = max(1000, self.valves.CHAT_HISTORY_MAX_CHARS)
        if len(text) > max_chars:
            text = text[-max_chars:]
            text = "[chat history truncated from the beginning]\n" + text
        return text

    def _resolve_token(self, user: Optional[dict[str, Any]]) -> str:
        if self.valves.OWUI_SERVICE_TOKEN:
            return self.valves.OWUI_SERVICE_TOKEN
        if not user:
            return ""
        return str(user.get("token") or user.get("api_key") or user.get("access_token") or "")

    def _extract_json(self, text: str) -> dict[str, Any]:
        text = (text or "").strip()
        if text.startswith("{"):
            return json.loads(text)
        match = re.search(r"\{.*\}", text, flags=re.S)
        if match:
            return json.loads(match.group(0))
        raise ValueError(f"No JSON object found in: {text[:200]}")

    def _split_csv(self, value: str) -> list[str]:
        return [x.strip() for x in (value or "").split(",") if x.strip() and x.strip() != "-"]

    def _flatten_once(self, value: list[Any]) -> list[Any]:
        out: list[Any] = []
        for item in value:
            if isinstance(item, list):
                out.extend(item)
            else:
                out.append(item)
        return out

    def _dedupe_keep_order(self, values: list[str]) -> list[str]:
        seen = set()
        out = []
        for v in values:
            if v not in seen:
                seen.add(v)
                out.append(v)
        return out

    def _dedupe_results(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen = set()
        out = []
        for r in results:
            text = str(r.get("content", ""))
            key = (r.get("source"), text[:300])
            if key not in seen:
                seen.add(key)
                out.append(r)
        return out

    def _preview(self, value: Any, limit: int = 200) -> str:
        text = str(value or "").replace("\n", " ").strip()
        return text[:limit] + ("…" if len(text) > limit else "")

    def _short_json(self, data: Any, limit: int = 2000) -> str:
        try:
            text = json.dumps(data, ensure_ascii=False, indent=2)
        except Exception:
            text = str(data)
        return text[:limit]

    def _short_id(self, value: Optional[str]) -> str:
        if not value:
            return ""
        s = str(value)
        if len(s) <= 12:
            return s
        return f"{s[:8]}…{s[-6:]}"

    def _mask_token(self, token: str) -> str:
        token = str(token or "")
        if not token:
            return "<empty>"
        if token.lower().startswith("bearer "):
            raw = token[7:]
            return "Bearer " + self._mask_token(raw)
        if len(token) <= 10:
            return f"<present:{len(token)} chars>"
        return f"{token[:4]}...{token[-4:]} ({len(token)} chars)"

    def _debug(self, label: str, data: Any):
        if not self.valves.DEBUG_PRINTS:
            return
        try:
            print(f"[native-pipe-debug][{time.strftime('%Y-%m-%d %H:%M:%S')}] {label}: {json.dumps(data, ensure_ascii=False, indent=2) if not isinstance(data, str) else data}")
        except Exception:
            print(f"[native-pipe-debug] {label}: {data}")

    def _is_title_generation_task(self, query: str) -> bool:
        q = (query or "").lower()
        return "generate a concise" in q and "title" in q and "chat history" in q

    def _simple_title_from_prompt(self, query: str) -> str:
        if "гео" in query.lower() or "месторожд" in query.lower():
            return "🗺️ Георазведочный анализ"
        if "agent" in query.lower() or "pipeline" in query.lower():
            return "🤖 Agent Pipeline"
        return "💬 Chat Summary"
