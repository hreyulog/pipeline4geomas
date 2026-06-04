"""
title: OWUI Native Deep Research
version: 0.2.6-system-message-order-fix
license: MIT
requirements: pydantic>=2.0.0, httpx>=0.27.0

Native Open WebUI Pipe.

Design:
- LLM request policy decides direct/tool_loop/tool_introspection; no business hardcoded routing.
- Tool loop uses Open WebUI tools, including builtin knowledge tools and OWUI-selected GIS tools.
- GIS/ArcGIS tools get an additional prompt based on arcgis_mcp workflow.
- Search/query tool status shows the exact query/args used.
- Weak/generic tool queries are replaced with the formulated standalone/HyDE query.
- Tool results are scanned for source/citation metadata and emitted as Open WebUI citation events.
- By default, the assistant no longer appends a visible Markdown Источники/Sources section.
- Final synthesis is instructed to use inline numeric citations like [1], [2].
- Optionally emits Open WebUI citation events in addition to Markdown references.
"""

import ast
import inspect
import json
import re
import time
import uuid
from collections.abc import Mapping, Sequence
from typing import Any, Callable, Optional, ClassVar

import httpx
from pydantic import BaseModel, Field


BUILTIN_TOOL_CATEGORIES: dict[str, set[str]] = {
    "time": {"get_current_timestamp", "calculate_timestamp"},
    "web": {"search_web", "fetch_url"},
    "image": {"generate_image", "edit_image"},
    "knowledge": {
        "list_knowledge",
        "list_knowledge_bases",
        "search_knowledge_bases",
        "query_knowledge_bases",
        "search_knowledge_files",
        "query_knowledge_files",
        "view_file",
        "view_knowledge_file",
    },
    "chat": {"search_chats", "view_chat"},
    "memory": {"search_memories", "add_memory", "replace_memory_content", "delete_memory", "list_memories"},
    "notes": {"search_notes", "view_note", "write_note", "replace_note_content"},
    "channels": {"search_channels", "search_channel_messages", "view_channel_thread", "view_channel_message"},
    "code_interpreter": {"execute_code"},
    "skills": {"view_skill"},
    "tasks": {"create_tasks", "update_task"},
    "automations": {"create_automation", "update_automation", "list_automations", "toggle_automation", "delete_automation"},
    "calendar": {"search_calendar_events", "create_calendar_event", "update_calendar_event", "delete_calendar_event"},
}


def truncate_text(value: Any, limit: int = 400) -> str:
    text = str(value or "").replace("\n", " ").strip()
    return text[:limit] + ("…" if len(text) > limit else "")


class Pipe:
    class Valves(BaseModel):
        """User-facing configuration.

        Keep this small. Everything else is an internal constant so the Open WebUI
        Pipe settings page does not become a wall of rarely-used toggles.
        """

        # LLM endpoint
        LLM_BASE_URL: str = Field(
            default="http://127.0.0.1:11436/v1",
            description="OpenAI-compatible LLM base URL, e.g. local vLLM /v1 endpoint.",
        )
        LLM_API_KEY: str = Field(default="EMPTY", description="API key for LLM endpoint; use EMPTY for local vLLM without auth.")
        LLM_MODEL: str = Field(default="Qwen/Qwen3.5-35B-A3B-GPTQ-Int4")
        LLM_TEMPERATURE: float = Field(default=0.15)

        # Agent behavior
        MAX_ITERATIONS: int = Field(default=5, description="Maximum native tool-call iterations.")
        STREAM_FINAL_ANSWER: bool = Field(default=True, description="Stream the final answer after tool calls finish.")
        IGNORE_ATTACHED_CHAT_FILES: bool = Field(
            default=True,
            description="Ignore chat-attached Knowledge/files; use Open WebUI tools instead.",
        )
        AVAILABLE_TOOL_IDS: str = Field(
            default="",
            description="Optional comma-separated regular tool IDs. Empty means use all UI/model-selected regular tools.",
        )
        DEBUG_PRINTS: bool = Field(default=True)

        # Internal defaults hidden from the Pipe settings UI.
        _INTERNAL_DEFAULTS: ClassVar[dict[str, Any]] = {
            # LLM generation
            "LLM_TIMEOUT_SECONDS": 180.0,
            "LLM_MAX_TOKENS": 2048,
            "FINAL_MAX_TOKENS": 2048,
            "STREAM_DIRECT_ANSWER": True,

            # Citations: use Open WebUI citation events; do not append Markdown Sources.
            "APPEND_TOOL_SOURCES": False,
            "COLLECT_TOOL_SOURCES": True,
            "USE_INLINE_NUMERIC_CITATIONS": True,
            "EMIT_OPENWEBUI_CITATION_EVENTS": True,
            "REFERENCES_HEADING": "## References",
            "SOURCE_MAX_ITEMS": 8,
            "SOURCE_SNIPPET_MAX_CHARS": 260,
            "SOURCE_TITLE_MAX_CHARS": 140,
            "SOURCE_DEDUP_BY_TITLE_URL": True,
            "SHOW_SOURCE_TOOL_DETAILS": False,
            "DROP_KB_METADATA_REFERENCES_WHEN_FILE_SOURCES_EXIST": True,

            # Request policy and query planning
            "USE_LLM_REQUEST_POLICY": True,
            "REQUEST_POLICY_MAX_TOKENS": 384,
            "REQUEST_POLICY_FALLBACK_MODE": "tool_loop",
            "ENABLE_QUERY_PLANNER": True,
            "QUERY_PLANNER_MAX_TOKENS": 768,
            "USE_HYDE_IN_KNOWLEDGE_PROMPT": True,
            "FORCE_HYDE_IN_SEMANTIC_KNOWLEDGE_QUERIES": True,
            "SHOW_FORMULATED_QUERY_IN_STATUS": True,
            "SHOW_HYDE_IN_STATUS": True,
            "SHOW_TOOL_QUERY_IN_STATUS": True,
            "TOOL_QUERY_STATUS_MAX_CHARS": 280,

            # Tool-loop guardrails
            "FORCE_FINAL_AFTER_INFORMATIVE_ROUND": True,
            "MAX_SAME_TOOL_SIGNATURE_CALLS": 1,
            "MAX_CONSECUTIVE_UNINFORMATIVE_ROUNDS": 1,
            "MIN_INFORMATIVE_TOOL_CHARS": 200,
            "TOOL_RESULT_MAX_CHARS": 12000,
            "METADATA_ONLY_KNOWLEDGE_TOOLS_NOT_INFORMATIVE": True,
            "GUIDE_AFTER_KB_METADATA_ONLY": True,
            "ANSWER_TOOL_INTROSPECTION_DETERMINISTICALLY": True,
            "REWRITE_EMPTY_TOOL_QUERIES": True,
            "REWRITE_GENERIC_TOOL_QUERIES": True,
            "REWRITE_WEAK_TOOL_QUERIES": True,
            "WEAK_TOOL_QUERY_MIN_CHARS": 45,
            "MIN_DOMAIN_KEYWORD_HITS": 2,
            "REMOVE_PATHOLOGICAL_REPETITION": True,
            "STRIP_TEXTUAL_TOOL_CALLS_IF_UNRESOLVED": True,

            # GIS prompt support. Enabled automatically when GIS-like tools are loaded.
            "ENABLE_GIS_TOOL_PROMPT": True,
            "GIS_TOOL_PROMPT_ONLY_WHEN_TOOLS_PRESENT": True,
            "GIS_TOOL_NAME_HINTS": "gis,arcgis,mcp,mcpgis,map,layer,project,datacube",
            "SHOW_GIS_PROMPT_STATUS": True,
            "GIS_TOOL_PROMPT": (
                "You are also a GIS/ArcGIS research agent when GIS tools are available. "
                "Use GIS tools according to the arcgis_mcp workflow: first identify relevant projects, "
                "then inspect project summaries, layers, attachments, and feature/attribute data before drawing conclusions.\n"
                "Typical GIS workflow:\n"
                "1. If the user names an area/object, find the closest project id/name. For Лекын-Талбейская, likely projects include LekynTalbey or lekyn_new_data if available.\n"
                "2. Do not stop at list_projects/project metadata. Metadata only proves that a project exists; it is not enough for geological interpretation.\n"
                "3. After selecting a project, call tools that summarize the project and layers, e.g. get_project_summary/list layer tools with project_id.\n"
                "4. Inspect layers relevant to geology: lithology/geology, faults/structures, geochemistry/anomalies, geophysics, wells, drilling, licenses, 3D layers, attachments.\n"
                "5. For layer-level questions, query actual features/attributes/geometries when tools allow it. Report project_id, layer names, feature ids/attributes, CRS/extent, attachments, and limitations.\n"
                "6. For geospatial conclusions, distinguish: project metadata, layer metadata, feature attributes, and interpreted evidence. Never treat metadata-only responses as full GIS analysis.\n"
                "7. If GIS access is limited to summaries or metadata, say that clearly and recommend the next specific GIS tool call/layer to inspect."
            ),

            # UI/debug
            "ENABLE_UI_STATUS_EVENTS": True,

            # Compatibility flags no longer exposed.
            "SIMPLE_QUERIES_USE_NORMAL_MODE": False,
            "HYDE_ONLY_FOR_COMPLEX_QUERIES": False,
            "COMPLEX_QUERY_MIN_CHARS": 80,

            # Main system prompt hidden from settings to reduce clutter.
            "SYSTEM_PROMPT": (
                "You are OWUI Native Deep Research, a tool-using research assistant inside Open WebUI.\n\n"
                "For simple greetings, translations, rewrites, or general questions that do not require internal/external data, answer directly without tools.\n"
                "For complex research requests, use available tools autonomously. If GIS/ArcGIS tools are available, follow the GIS/ArcGIS MCP prompt that may be provided below.\n"
                "Do not rely on chat-attached Knowledge/files or pre-injected RAG context. If internal/fund/knowledge-base data is needed, use builtin knowledge tools directly.\n"
                "Prefer knowledge tools such as list_knowledge_bases, query_knowledge_bases, search_knowledge_files, query_knowledge_files, view_knowledge_file. Stop once enough evidence is gathered.\n"
                "When calling search/query tools, always pass an explicit domain query. Never call tools with vague instructions like 'search the database', 'поищи в базе', or only an object name if a better Search Plan is available.\n"
                "If a Search Plan is provided, use its standalone_query, focused_queries, or HyDE text as the tool arguments.\n"
                "When you need a tool, use native tool calls only. Never print XML, JSON, or text like <tool_call>, <function=...>, or tool_call blocks in the final answer.\n"
                "Use inline numeric citations like [1], [2] after source-backed factual claims when references are provided. Do not write a Sources/References/Источники section; citations are emitted through OpenWebUI citation events.\n"
                "Use current tool results and chat context for source-grounded claims. Distinguish current tool results from prior chat context.\n"
                "If tool results are insufficient or access to knowledge bases appears limited, say so explicitly.\n"
                "Answer in the same language as the user unless asked otherwise."
            ),
        }

        def __getattr__(self, name: str) -> Any:
            defaults = self.__class__._INTERNAL_DEFAULTS
            if name in defaults:
                return defaults[name]
            raise AttributeError(name)

    def __init__(self):
        self.type = "pipe"
        self.id = "owui-native-deep-research"
        self.name = "OWUI Native Deep Research"
        self.valves = self.Valves()
        self._debug("initialized", {"version": "0.2.6", "LLM_BASE_URL": self.valves.LLM_BASE_URL, "LLM_MODEL": self.valves.LLM_MODEL, "tool_visibility": "all_loaded_tools"})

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
        __event_call__: Optional[Callable[[dict], Any]] = None,
        __oauth_token__: Optional[dict[str, Any]] = None,
        __chat_id__: Optional[str] = None,
        __message_id__: Optional[str] = None,
        __id__: Optional[str] = None,
        **kwargs,
    ):
        started = time.time()
        metadata = __metadata__ or (body.get("metadata", {}) if isinstance(body, dict) else {}) or {}
        messages = __messages__ or (body.get("messages", []) if isinstance(body, dict) else []) or []
        query = self._latest_user_message(messages)

        if self._is_title_generation_task(query):
            yield json.dumps({"title": "🔎 Research"}, ensure_ascii=False)
            return

        if self.valves.IGNORE_ATTACHED_CHAT_FILES and ((isinstance(__files__, list) and __files__) or (isinstance(body, dict) and body.get("files"))):
            await self._emit(__event_emitter__, "ℹ️ Chat-attached files/Knowledge detected but ignored; using builtin knowledge tools instead", done=False)

        await self._emit(__event_emitter__, "🧭 Native tool loop started", done=False)
        await self._emit(__event_emitter__, f"🤖 LLM endpoint: {self.valves.LLM_BASE_URL.rstrip('/')} | model: {self.valves.LLM_MODEL}", done=False)

        request_policy = await self._classify_request_policy(query=query, messages=messages, event_emitter=__event_emitter__)

        if request_policy.get("mode") == "direct":
            await self._emit(__event_emitter__, "💬 Request policy: direct answer, no tools/HyDE", done=False)
            if self.valves.STREAM_DIRECT_ANSWER:
                emitted = False
                async for chunk in self._direct_answer_stream(messages):
                    emitted = True
                    yield chunk
                if not emitted:
                    yield "No response produced."
            else:
                answer = await self._direct_answer(messages)
                yield self._sanitize_final_answer(answer or "No response produced.")
            await self._emit(__event_emitter__, f"✅ Direct answer finished in {time.time() - started:.1f}s", done=True)
            return

        extra_params = {
            "__user__": __user__,
            "__event_emitter__": __event_emitter__,
            "__event_call__": __event_call__,
            "__request__": __request__,
            "__model__": __model__,
            "__metadata__": metadata,
            "__chat_id__": __chat_id__ or metadata.get("chat_id"),
            "__message_id__": __message_id__ or metadata.get("message_id"),
            "__oauth_token__": __oauth_token__,
            "__messages__": messages,
            "__files__": [] if self.valves.IGNORE_ATTACHED_CHAT_FILES else ((__files__ or body.get("files", [])) if isinstance(body, dict) else (__files__ or [])),
            "__request_policy__": request_policy,
            "__tool_sources__": [],
        }

        tools_dict = await self._load_tools(
            request=__request__,
            user=__user__,
            model=__model__,
            metadata=metadata,
            extra_params=extra_params,
            self_tool_id=__id__,
            event_emitter=__event_emitter__,
        )
        tool_names = sorted(tools_dict.keys())
        await self._emit(
            __event_emitter__,
            f"🧰 Available OWUI tools: {len(tool_names)}" + (f" ({', '.join(tool_names[:8])}{'…' if len(tool_names) > 8 else ''})" if tool_names else ""),
            done=False,
        )
        await self._emit(__event_emitter__, "🧰 Tool visibility: all loaded OWUI builtin tools + UI-selected regular tools are exposed", done=False)

        gis_prompt = self._build_gis_tool_prompt(tool_names)
        extra_params["__gis_tool_prompt__"] = gis_prompt
        if gis_prompt and self.valves.SHOW_GIS_PROMPT_STATUS:
            gis_names = [n for n in tool_names if self._is_gis_tool_name(n)]
            await self._emit(__event_emitter__, f"🗺️ GIS tool prompt enabled for {len(gis_names)} GIS-like tool(s)", done=False)

        if self.valves.ANSWER_TOOL_INTROSPECTION_DETERMINISTICALLY and request_policy.get("mode") == "tool_introspection":
            await self._emit(__event_emitter__, "🧰 Request policy: tool introspection; answering from loaded OWUI tool registry", done=False)
            yield self._answer_tool_introspection(tool_names, tools_dict)
            await self._emit(__event_emitter__, f"✅ Tool introspection finished in {time.time() - started:.1f}s", done=True)
            return

        if not tool_names:
            await self._emit(__event_emitter__, "ℹ️ No tools loaded; answering directly", done=False)
            if self.valves.STREAM_DIRECT_ANSWER:
                emitted = False
                async for chunk in self._direct_answer_stream(messages):
                    emitted = True
                    yield chunk
                if not emitted:
                    yield "No response produced."
            else:
                answer = await self._direct_answer(messages)
                yield self._sanitize_final_answer(answer or "No response produced.")
            await self._emit(__event_emitter__, f"✅ Direct answer finished in {time.time() - started:.1f}s", done=True)
            return

        search_plan = await self._maybe_formulate_search_plan(query=query, messages=messages, tool_names=tool_names, event_emitter=__event_emitter__, request_policy=request_policy)
        extra_params["__search_plan__"] = search_plan

        try:
            result = await self._run_native_tool_loop(
                messages=messages,
                tools_dict=tools_dict,
                extra_params=extra_params,
                event_emitter=__event_emitter__,
            )
        except Exception as exc:
            self._debug("native_tool_loop_failed", {"error": f"{type(exc).__name__}: {exc}"})
            await self._emit(__event_emitter__, f"❌ Native tool loop failed: {type(exc).__name__}: {exc}", done=True)
            yield f"Native tool loop failed: {type(exc).__name__}: {exc}"
            return

        async for chunk in self._stream_tool_loop_result(result, extra_params.get("__tool_sources__", []), event_emitter=__event_emitter__):
            yield chunk
        await self._emit(__event_emitter__, f"✅ Native tool loop finished in {time.time() - started:.1f}s", done=True)

    def _is_gis_tool_name(self, name: str) -> bool:
        hints = [h.strip().lower() for h in str(self.valves.GIS_TOOL_NAME_HINTS or "").split(",") if h.strip()]
        n = str(name or "").lower()
        return any(h in n for h in hints)

    def _build_gis_tool_prompt(self, tool_names: list[str]) -> str:
        if not self.valves.ENABLE_GIS_TOOL_PROMPT:
            return ""
        gis_tools = [n for n in (tool_names or []) if self._is_gis_tool_name(n)]
        if self.valves.GIS_TOOL_PROMPT_ONLY_WHEN_TOOLS_PRESENT and not gis_tools:
            return ""
        tool_line = ", ".join(gis_tools[:40]) if gis_tools else "No GIS-like tool names detected; use this only if GIS tools appear later."
        return (
            "<gis_arcgis_mcp_prompt>\n"
            "Available GIS-like tools detected: " + tool_line + "\n\n"
            + str(self.valves.GIS_TOOL_PROMPT).strip() + "\n"
            "When using GIS tools, prefer actual project/layer/feature evidence over metadata. "
            "If only project metadata is available, do not claim a full GIS analysis was performed.\n"
            "</gis_arcgis_mcp_prompt>"
        )

    async def _classify_request_policy(self, *, query: str, messages: list[dict[str, Any]], event_emitter) -> dict[str, Any]:
        """LLM-based request policy. Replaces hardcoded keyword intent routing.

        Output modes:
        - direct: answer without tools/HyDE
        - tool_introspection: user asks about available tools/capabilities; answer from actual registry after loading tools
        - tool_loop: expose available tools and let native function-calling decide
        """
        fallback = {"mode": self.valves.REQUEST_POLICY_FALLBACK_MODE, "use_hyde": False, "reason": "fallback"}
        if not self.valves.USE_LLM_REQUEST_POLICY:
            return fallback
        try:
            recent_history = self._compact_recent_history(messages, 8, 6000)
            prompt = (
                "Classify the latest user request for an Open WebUI native tool-using assistant.\n"
                "Return STRICT JSON only with keys: mode, use_hyde, reason.\n"
                "mode must be one of: direct, tool_loop, tool_introspection.\n"
                "Definitions:\n"
                "- direct: ordinary conversation, greeting, translation, rewriting, explanation, or task that does not need external/internal data and is not asking about available tools.\n"
                "- tool_introspection: user asks what tools/capabilities/integrations this assistant has or can use.\n"
                "- tool_loop: request likely needs internal knowledge bases, files, web/GIS/tools, current facts, multi-step research, or the user explicitly asks to search/use a source.\n"
                "use_hyde: true only when semantic retrieval/deep research over documents would benefit from a hypothetical answer/query expansion; false for simple/direct/tool introspection.\n"
                "Do not use keyword matching; judge the intent semantically.\n\n"
                f"Recent chat history:\n{recent_history}\n\n"
                f"Latest user request:\n{query}"
            )
            response = await self._external_chat_completion(
                messages=[
                    {"role": "system", "content": "Return valid JSON only. Do not call tools."},
                    {"role": "user", "content": prompt},
                ],
                tools_param=None,
                use_tools=False,
                max_tokens=self.valves.REQUEST_POLICY_MAX_TOKENS,
            )
            raw = (self._first_message_from_completion(response).get("content") or "").strip()
            parsed = self._extract_json_object(raw)
            mode = str(parsed.get("mode") or fallback["mode"]).strip().lower()
            if mode not in {"direct", "tool_loop", "tool_introspection"}:
                mode = fallback["mode"]
            policy = {
                "mode": mode,
                "use_hyde": bool(parsed.get("use_hyde", False)),
                "reason": str(parsed.get("reason") or "").strip()[:500],
            }
        except Exception as exc:
            self._debug("request_policy:fallback", {"error": f"{type(exc).__name__}: {exc}"})
            policy = fallback
        await self._emit(event_emitter, f"🧭 Request policy: {policy.get('mode')} | HyDE: {bool(policy.get('use_hyde'))} | {truncate_text(policy.get('reason'), 160)}", done=False)
        self._debug("request_policy", policy)
        return policy

    async def _direct_answer(self, messages: list[dict[str, Any]]) -> str:
        direct_messages = [
            {"role": "system", "content": "Answer directly and briefly in the user's language. Do not use tools."},
            *self._strip_tool_messages(messages),
        ]
        response = await self._external_chat_completion(messages=direct_messages, tools_param=None, use_tools=False, max_tokens=self.valves.FINAL_MAX_TOKENS)
        msg = self._first_message_from_completion(response)
        return str(msg.get("content") or "") if isinstance(msg, Mapping) else ""

    async def _maybe_formulate_search_plan(self, *, query: str, messages: list[dict[str, Any]], tool_names: list[str], event_emitter, request_policy: Optional[dict[str, Any]] = None) -> dict[str, Any]:
        if not self.valves.ENABLE_QUERY_PLANNER or not tool_names:
            return {}

        request_policy = request_policy or {}
        if not bool(request_policy.get("use_hyde", False)):
            await self._emit(event_emitter, "💬 Request policy: ordinary tool mode; HyDE disabled", done=False)
            standalone = self._infer_standalone_query(query, messages)
            return {"standalone_query": standalone, "focused_queries": [standalone], "hyde": "", "reason": request_policy.get("reason", "hyde disabled by request policy")}

        fallback = self._fallback_search_plan(query, messages)
        try:
            recent_history = self._compact_recent_history(messages, 12, 12000)
            planner_prompt = (
                "You are a retrieval query planner for a tool-using Open WebUI agent.\n"
                "Convert the latest user request into explicit high-recall search queries.\n"
                "Return STRICT JSON only with keys: standalone_query, focused_queries, hyde, reason.\n"
                "Rules:\n"
                "- standalone_query must be a complete domain query, not a command like 'search in DB'.\n"
                "- focused_queries: 2-5 different queries with object names, geology terms, expected evidence terms.\n"
                "- hyde: a short hypothetical paragraph that could appear in a relevant fund/geological document.\n"
                "- Keep the user's language. Do not answer the task.\n\n"
                f"Available tools: {', '.join(tool_names[:30])}\n\n"
                f"Fallback good query: {fallback.get('standalone_query')}\n"
                f"Fallback focused queries: {json.dumps(fallback.get('focused_queries'), ensure_ascii=False)}\n\n"
                f"Recent chat history:\n{recent_history}\n\n"
                f"Latest user request:\n{query}"
            )
            response = await self._external_chat_completion(
                messages=[
                    {"role": "system", "content": "Return valid JSON only. Do not call tools."},
                    {"role": "user", "content": planner_prompt},
                ],
                tools_param=None,
                use_tools=False,
                max_tokens=self.valves.QUERY_PLANNER_MAX_TOKENS,
            )
            raw = (self._first_message_from_completion(response).get("content") or "").strip()
            plan = self._normalize_search_plan(self._extract_json_object(raw), fallback)
        except Exception as exc:
            self._debug("query_planner:fallback", {"error": f"{type(exc).__name__}: {exc}"})
            plan = fallback

        if self.valves.SHOW_FORMULATED_QUERY_IN_STATUS:
            await self._emit(event_emitter, f"🔎 Formulated search query: {truncate_text(plan.get('standalone_query'), 240)}", done=False)
        if self.valves.SHOW_HYDE_IN_STATUS and plan.get("hyde"):
            await self._emit(event_emitter, f"🧪 HyDE retrieval hint: {truncate_text(plan.get('hyde'), 260)}", done=False)
        self._debug("query_planner:plan", plan)
        return plan

    def _fallback_search_plan(self, query: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
        """Generic fallback only; no business/domain-specific intent rules.

        The preferred path is the LLM query planner. This fallback keeps the
        original request as the search target and creates a generic HyDE prompt
        without hardcoding geology/object names.
        """
        cleaned = self._clean_user_query_for_retrieval(self._infer_standalone_query(query, messages))
        standalone = cleaned or str(query or "").strip()
        focused = self._dedupe([standalone])
        hyde = (
            "A relevant internal document answering this request would likely contain the named entities from the query, "
            "specific facts, source document titles, dates, terminology used by the project, evidence snippets, limitations, "
            "and conclusions directly addressing the user's requested analysis."
        )
        return {"standalone_query": standalone, "focused_queries": focused, "hyde": hyde, "reason": "generic fallback"}

    def _clean_user_query_for_retrieval(self, text: str) -> str:
        # Keep fallback generic: do not remove domain phrases or classify intent via keywords.
        return re.sub(r"\s+", " ", str(text or "")).strip(" .,:;\n\t")

    def _extract_geology_entity(self, text: str) -> str:
        # Deprecated compatibility hook. Entity extraction is now delegated to the LLM query planner.
        return ""

    def _normalize_search_plan(self, parsed: Any, fallback: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(parsed, dict):
            return fallback
        standalone = str(parsed.get("standalone_query") or "").strip()
        if self._is_weak_planned_query(standalone, fallback.get("standalone_query", "")):
            standalone = str(fallback.get("standalone_query") or standalone).strip()
        focused_raw = parsed.get("focused_queries") or parsed.get("queries") or []
        if isinstance(focused_raw, str):
            focused_raw = [focused_raw]
        focused = [standalone] if standalone else []
        if isinstance(focused_raw, list):
            focused.extend(str(x).strip() for x in focused_raw if str(x).strip())
        focused.extend(fallback.get("focused_queries") or [])
        focused = self._dedupe([self._clean_user_query_for_retrieval(x) for x in focused if x])[:6]
        hyde = str(parsed.get("hyde") or "").strip()
        if not hyde or len(hyde) < 80 or "по запросу" in hyde.lower() and len(fallback.get("hyde", "")) > len(hyde):
            hyde = str(fallback.get("hyde") or hyde).strip()
        return {"standalone_query": standalone or fallback.get("standalone_query", ""), "focused_queries": focused, "hyde": hyde, "reason": str(parsed.get("reason") or "")}

    def _is_weak_planned_query(self, query: str, fallback_query: str = "") -> bool:
        q = (query or "").strip()
        if not q:
            return True
        if len(q) < max(30, self.valves.WEAK_TOOL_QUERY_MIN_CHARS):
            return True
        if fallback_query and len(fallback_query) > len(q) + 40 and self._token_overlap_ratio(q, fallback_query) < 0.25:
            return True
        return False

    def _token_overlap_ratio(self, a: str, b: str) -> float:
        ta = set(re.findall(r"[\wА-Яа-яЁё-]{4,}", (a or "").lower()))
        tb = set(re.findall(r"[\wА-Яа-яЁё-]{4,}", (b or "").lower()))
        if not ta or not tb:
            return 0.0
        return len(ta & tb) / max(1, min(len(ta), len(tb)))

    async def _run_native_tool_loop(self, *, messages: list[dict[str, Any]], tools_dict: dict[str, Any], extra_params: dict[str, Any], event_emitter) -> dict[str, Any]:
        current_messages = self._build_agent_messages(messages, search_plan=extra_params.get("__search_plan__"), gis_tool_prompt=extra_params.get("__gis_tool_prompt__"))
        tools_param = self._build_openai_tools_param(tools_dict)
        executed_signatures: dict[str, int] = {}
        informative_seen = False
        uninformative_rounds = 0

        for iteration in range(1, max(1, self.valves.MAX_ITERATIONS) + 1):
            await self._emit(event_emitter, f"🔁 Tool loop iteration {iteration}/{self.valves.MAX_ITERATIONS}", done=False)
            response = await self._external_chat_completion(messages=current_messages, tools_param=tools_param, use_tools=bool(tools_param), max_tokens=self.valves.LLM_MAX_TOKENS)
            message = self._first_message_from_completion(response)
            content = message.get("content") or "" if isinstance(message, Mapping) else ""
            tool_calls = message.get("tool_calls") or [] if isinstance(message, Mapping) else []

            if not tool_calls:
                if content:
                    return {"kind": "answer", "answer": content}
                return self._final_request(current_messages)

            normalized = self._normalize_tool_calls(tool_calls)
            filtered = []
            skipped = []
            for tc in normalized:
                sig = self._tool_call_signature(tc)
                if executed_signatures.get(sig, 0) >= self.valves.MAX_SAME_TOOL_SIGNATURE_CALLS:
                    skipped.append(((tc.get("function") or {}).get("name") or "unknown"))
                    continue
                executed_signatures[sig] = executed_signatures.get(sig, 0) + 1
                filtered.append(tc)
            if skipped:
                await self._emit(event_emitter, f"⏭️ Skipped repeated tool call(s): {', '.join(skipped[:4])}", done=False)
            if not filtered:
                current_messages.append({"role": "user", "content": "Do not repeat tool calls. Provide the final answer now from the evidence gathered."})
                return self._final_request(current_messages)

            names = [((tc.get("function") or {}).get("name") or "unknown") for tc in filtered]
            await self._emit(event_emitter, f"🧰 Tool calls: {', '.join(names)}", done=False)
            current_messages.append({"role": "assistant", "content": content, "tool_calls": filtered})
            round_info = False
            metadata_only_tool_names: list[str] = []
            content_tool_names: list[str] = []
            for tc in filtered:
                tool_name = ((tc.get("function") or {}).get("name") or "unknown")
                result = await self._execute_tool_call(tc, tools_dict, {**extra_params, "__messages__": current_messages}, event_emitter)
                result_content = self._compact_tool_result_for_llm(result.get("content", ""))
                if self._is_knowledge_metadata_tool(tool_name):
                    metadata_only_tool_names.append(tool_name)
                else:
                    content_tool_names.append(tool_name)
                if self._tool_result_is_informative(result_content, tool_name=tool_name):
                    round_info = True
                current_messages.append({"role": "tool", "tool_call_id": result["tool_call_id"], "content": result_content})

            if metadata_only_tool_names and not round_info and self.valves.GUIDE_AFTER_KB_METADATA_ONLY:
                await self._emit(event_emitter, "📚 KB metadata found; requesting file/content-level knowledge search", done=False)
                current_messages.append({
                    "role": "user",
                    "content": (
                        "The previous tool call only found knowledge-base metadata or database names. "
                        "For a deep research answer, call a content-level knowledge tool next: "
                        "query_knowledge_files or search_knowledge_files. Use the search_plan standalone_query/focused_queries/HyDE as the query. "
                        "Do not finalize yet unless you have actual file chunks/content."
                    ),
                })

            if round_info:
                informative_seen = True
                uninformative_rounds = 0
            else:
                uninformative_rounds += 1

            if informative_seen and self.valves.FORCE_FINAL_AFTER_INFORMATIVE_ROUND:
                await self._emit(event_emitter, "🧩 Tool evidence collected; generating final answer", done=False)
                current_messages.append({"role": "user", "content": "You have current tool evidence. Provide the final answer now. Do not call more tools. Do not output tool markup."})
                return self._final_request(current_messages)
            if uninformative_rounds > self.valves.MAX_CONSECUTIVE_UNINFORMATIVE_ROUNDS:
                current_messages.append({"role": "user", "content": "Tool results are not adding useful information. Provide the best final answer with limitations."})
                return self._final_request(current_messages)

        current_messages.append({"role": "user", "content": "Maximum tool iterations reached. Provide the final answer now without tools."})
        return self._final_request(current_messages)

    def _build_agent_messages(self, messages: list[dict[str, Any]], search_plan: Optional[dict[str, Any]] = None, gis_tool_prompt: Optional[str] = None) -> list[dict[str, Any]]:
        system = self.valves.SYSTEM_PROMPT.strip()
        if search_plan:
            system += "\n\n" + self._format_search_plan_for_prompt(search_plan)
        return [{"role": "system", "content": system}, *self._strip_tool_messages(messages)]

    def _format_search_plan_for_prompt(self, plan: dict[str, Any]) -> str:
        lines = ["<search_plan>", "Use this pipeline-formulated search plan when deciding tool calls.", f"standalone_query: {plan.get('standalone_query', '')}"]
        focused = plan.get("focused_queries") or []
        if focused:
            lines.append("focused_queries:")
            for i, q in enumerate(focused, 1):
                lines.append(f"  {i}. {q}")
        if self.valves.USE_HYDE_IN_KNOWLEDGE_PROMPT and plan.get("hyde"):
            lines.append("hyde_for_semantic_retrieval:")
            lines.append(str(plan.get("hyde")))
        lines.append("Instruction: for search_*/query_* tools, pass explicit query arguments based on standalone_query/focused_queries/HyDE. Do not use vague commands.")
        lines.append("</search_plan>")
        return "\n".join(lines)

    async def _final_without_tools(self, messages: list[dict[str, Any]], *, tools_dict: Optional[dict[str, Any]] = None, extra_params: Optional[dict[str, Any]] = None, event_emitter=None) -> str:
        prompt = (
            "Provide the FINAL answer now based only on the conversation and tool results above. "
            "Do not call tools. Do not output XML/JSON/tool markup. Never write <tool_call>, <function=...>, or <parameter>. "
            "If evidence is incomplete, state the limitation. "
            "If a citation_map is present, cite factual claims inline with [1], [2], etc. "
            "Do not create a final Sources/References/Источники section yourself. The pipe emits Open WebUI citation events separately."
        )
        response = await self._external_chat_completion(messages=[*messages, {"role": "user", "content": prompt}], tools_param=None, use_tools=False, max_tokens=self.valves.FINAL_MAX_TOKENS)
        content = self._first_message_from_completion(response).get("content") or ""
        if "<tool_call" in content:
            content = self._strip_textual_tool_call_blocks(content).strip() or "Модель попыталась вывести служебный tool_call вместо финального ответа; блок был удалён."
        return content

    async def _load_tools(self, *, request: Any, user: Optional[dict[str, Any]], model: Optional[dict[str, Any]], metadata: dict[str, Any], extra_params: dict[str, Any], self_tool_id: Optional[str], event_emitter) -> dict[str, Any]:
        if request is None:
            self._debug("tools:skip", "__request__ missing")
            return {}
        metadata = dict(metadata or {})
        if self.valves.IGNORE_ATTACHED_CHAT_FILES:
            for k in ("files", "file_ids", "knowledge", "knowledge_ids"):
                metadata.pop(k, None)
        tools: dict[str, Any] = {}
        try:
            from open_webui.utils.tools import get_tools, get_builtin_tools
        except Exception as exc:
            await self._emit(event_emitter, f"⚠️ Could not import OWUI tool loaders: {exc}", done=False)
            return {}

        # Regular tools: load every tool selected in the chat/model metadata.
        # AVAILABLE_TOOL_IDS is only a manual override for debugging.
        ids = [x.strip() for x in self.valves.AVAILABLE_TOOL_IDS.split(",") if x.strip()]
        if not ids and isinstance(metadata.get("tool_ids"), list):
            ids = [str(x) for x in metadata.get("tool_ids", [])]
        if self_tool_id:
            ids = [x for x in ids if x != self_tool_id]
        ids = [x for x in ids if not str(x).startswith("builtin:")]
        if ids:
            try:
                loaded = await self._maybe_await(get_tools(request=request, tool_ids=ids, user=self._user_obj(user), extra_params=extra_params))
                if isinstance(loaded, dict):
                    tools.update(loaded)
            except Exception as exc:
                await self._emit(event_emitter, f"⚠️ Could not load regular tools: {exc}", done=False)

        # Builtin tools: expose everything Open WebUI returns. No category flags.
        try:
            features = metadata.get("features", {}) if isinstance(metadata, dict) else {}
            loaded = await self._maybe_await(get_builtin_tools(request=request, extra_params=extra_params, features=features, model=model or {}))
            if isinstance(loaded, dict):
                tools.update(loaded)
        except Exception as exc:
            await self._emit(event_emitter, f"⚠️ Could not load builtin tools: {exc}", done=False)
        return tools

    async def _execute_tool_call(self, tool_call: dict[str, Any], tools_dict: dict[str, Any], extra_params: dict[str, Any], event_emitter) -> dict[str, str]:
        tool_call_id = str(tool_call.get("id") or uuid.uuid4())
        func = tool_call.get("function") or {}
        tool_name = str(func.get("name") or "")
        args = self._parse_tool_args(func.get("arguments", "{}"))
        tool = tools_dict.get(tool_name)
        if not tool:
            return {"tool_call_id": tool_call_id, "content": f"Tool {tool_name!r} not found"}
        spec = tool.get("spec") or {}
        props = ((spec.get("parameters") or {}).get("properties") or {}) if isinstance(spec, dict) else {}
        if props:
            args = {k: v for k, v in args.items() if k in props}
        args = self._enrich_tool_args_with_search_plan(tool_name, args, tool, extra_params)
        await self._emit(event_emitter, self._format_running_tool_status(tool_name, args), done=False)
        self._debug("tool_call", {"name": tool_name, "args": args})
        try:
            if tool.get("direct"):
                event_call = extra_params.get("__event_call__")
                if not callable(event_call):
                    raise RuntimeError("Direct tool requires __event_call__")
                result = await event_call({"type": "execute:tool", "data": {"id": str(uuid.uuid4()), "name": tool_name, "params": args, "server": tool.get("server", {})}})
            else:
                fn = tool.get("callable")
                if not callable(fn):
                    raise RuntimeError(f"Tool {tool_name} has no callable")
                try:
                    from open_webui.utils.tools import get_updated_tool_function
                    fn = await self._maybe_await(get_updated_tool_function(function=fn, extra_params=extra_params))
                except Exception:
                    pass
                result = await self._maybe_await(fn(**args))
            text = self._stringify(result)
            self._collect_tool_sources(tool_name, args, result, text, extra_params)
            await self._emit(event_emitter, f"✅ Tool finished: {tool_name}", done=False)
            return {"tool_call_id": tool_call_id, "content": text}
        except Exception as exc:
            await self._emit(event_emitter, f"❌ Tool failed: {tool_name}: {exc}", done=False)
            return {"tool_call_id": tool_call_id, "content": f"Error executing {tool_name}: {exc}"}

    def _collect_tool_sources(self, tool_name: str, args: dict[str, Any], raw_result: Any, text_result: str, extra_params: dict[str, Any]) -> None:
        # Source collection must be independent from visible Markdown rendering.
        # APPEND_TOOL_SOURCES=False only means "do not append a ## Sources block";
        # we still collect tool provenance so OpenWebUI citation events and inline
        # [1]/[2] citation context can work.
        if not self.valves.COLLECT_TOOL_SOURCES:
            return
        bucket = extra_params.get("__tool_sources__")
        if not isinstance(bucket, list):
            return
        extracted = self._extract_sources_from_tool_result(tool_name, args, raw_result, text_result)
        if extracted:
            bucket.extend(extracted)
        elif self._tool_result_is_informative(text_result, tool_name=tool_name) and self._is_source_bearing_tool(tool_name):
            # Fallback provenance when a tool returns plain text with no explicit metadata.
            query = self._extract_query_preview_from_args(args)
            title = f"{tool_name}" + (f" — {truncate_text(query, 80)}" if query else "")
            bucket.append({
                "type": self._source_type_for_tool(tool_name),
                "title": title,
                "url": "",
                "tool": tool_name,
                "query": query,
                "snippet": truncate_text(text_result, self.valves.SOURCE_SNIPPET_MAX_CHARS),
            })

    def _is_source_bearing_tool(self, tool_name: str) -> bool:
        n = str(tool_name or "").lower()
        return any(k in n for k in ["knowledge", "web", "search", "query", "file", "view", "gis", "arcgis", "map", "layer", "project"])

    def _source_type_for_tool(self, tool_name: str) -> str:
        n = str(tool_name or "").lower()
        if "knowledge" in n or "file" in n:
            return "Knowledge"
        if "web" in n or "url" in n:
            return "Web"
        if any(k in n for k in ["gis", "arcgis", "map", "layer", "project"]):
            return "GIS"
        return "Tool"

    def _extract_sources_from_tool_result(self, tool_name: str, args: dict[str, Any], raw_result: Any, text_result: str) -> list[dict[str, Any]]:
        data = raw_result
        if isinstance(data, str):
            parsed = self._try_parse_json_text(data)
            if parsed is not None:
                data = parsed
        elif data is None and isinstance(text_result, str):
            parsed = self._try_parse_json_text(text_result)
            if parsed is not None:
                data = parsed
        candidates: list[dict[str, Any]] = []
        self._walk_source_candidates(data, candidates, depth=0)
        query = self._extract_query_preview_from_args(args)
        sources: list[dict[str, Any]] = []
        for item in candidates:
            src = self._normalize_source_candidate(item, tool_name, query)
            if src:
                sources.append(src)
        return self._dedupe_sources(sources)[: max(1, int(self.valves.SOURCE_MAX_ITEMS))]

    def _try_parse_json_text(self, text: str) -> Any:
        if not isinstance(text, str):
            return None
        t = text.strip()
        if not t or t[0] not in "[{":
            return None
        try:
            return json.loads(t)
        except Exception:
            return None

    def _walk_source_candidates(self, value: Any, out: list[dict[str, Any]], depth: int = 0) -> None:
        if depth > 6:
            return
        if isinstance(value, list):
            for item in value[:80]:
                self._walk_source_candidates(item, out, depth + 1)
            return
        if not isinstance(value, dict):
            return
        lower_keys = {str(k).lower(): k for k in value.keys()}
        source_like_keys = {
            "title", "name", "source", "filename", "file_name", "document", "document_name", "collection_name",
            "knowledge_name", "url", "link", "id", "file_id", "knowledge_id", "content", "text", "snippet"
        }
        if any(k in lower_keys for k in source_like_keys):
            # Avoid tiny dicts that are merely parameters, but keep anything with a source/title/content-ish field.
            if any(k in lower_keys for k in ["title", "name", "source", "filename", "file_name", "url", "link", "content", "text", "snippet", "document_name"]):
                out.append(value)
        for key, child in value.items():
            if str(key).lower() in {"results", "sources", "citations", "documents", "files", "items", "data", "metadatas", "metadata", "records", "chunks"}:
                self._walk_source_candidates(child, out, depth + 1)

    def _normalize_source_candidate(self, item: dict[str, Any], tool_name: str, query: str) -> Optional[dict[str, Any]]:
        if not isinstance(item, dict):
            return None
        meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}
        def first(*keys: str) -> str:
            for key in keys:
                if key in item and item.get(key) not in (None, ""):
                    return str(item.get(key))
                if key in meta and meta.get(key) not in (None, ""):
                    return str(meta.get(key))
            return ""
        title = first("title", "name", "source", "filename", "file_name", "document_name", "document", "collection_name", "knowledge_name")
        url = first("url", "link", "href", "source_url")
        sid = first("id", "file_id", "document_id", "knowledge_id", "collection_id")
        content = first("content", "text", "snippet", "description", "page_content")
        if not title:
            if url:
                title = url
            elif sid:
                title = sid
            else:
                return None
        return {
            "type": self._source_type_for_tool(tool_name),
            "title": truncate_text(title, self.valves.SOURCE_TITLE_MAX_CHARS),
            "url": url,
            "id": sid,
            "tool": tool_name,
            "query": query,
            "snippet": truncate_text(content, self.valves.SOURCE_SNIPPET_MAX_CHARS) if content else "",
        }

    def _dedupe_sources(self, sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen = set()
        out = []
        for s in sources or []:
            key = (s.get("url") or "", s.get("title") or "", s.get("id") or "") if self.valves.SOURCE_DEDUP_BY_TITLE_URL else json.dumps(s, ensure_ascii=False, sort_keys=True)
            if key in seen:
                continue
            seen.add(key)
            out.append(s)
        return out

    def _prepare_sources_for_references(self, sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
        sources = self._dedupe_sources(sources or [])
        if not sources:
            return []

        def is_kb_metadata(src: dict[str, Any]) -> bool:
            tool = str(src.get("tool") or "").lower()
            # KB database search/list results are useful for navigation, but bad as
            # final citations when we have actual file/chunk sources.
            return "knowledge_bases" in tool or "list_knowledge" in tool or "search_knowledge_bases" in tool

        def is_content_source(src: dict[str, Any]) -> bool:
            tool = str(src.get("tool") or "").lower()
            if any(x in tool for x in ["knowledge_files", "view_knowledge_file", "view_file", "fetch", "web", "url", "gis", "arcgis", "layer", "project"]):
                return True
            snippet = str(src.get("snippet") or "")
            return len(snippet) >= 120 and not is_kb_metadata(src)

        if self.valves.DROP_KB_METADATA_REFERENCES_WHEN_FILE_SOURCES_EXIST and any(is_content_source(s) for s in sources):
            sources = [s for s in sources if not is_kb_metadata(s)]

        def sort_key(src: dict[str, Any]) -> tuple[int, str]:
            tool = str(src.get("tool") or "").lower()
            title = str(src.get("title") or "")
            if any(x in tool for x in ["knowledge_files", "view_knowledge_file", "view_file"]):
                rank = 0
            elif any(x in tool for x in ["web", "url", "fetch"]):
                rank = 1
            elif any(x in tool for x in ["gis", "arcgis", "map", "layer", "project"]):
                rank = 2
            elif is_kb_metadata(src):
                rank = 4
            else:
                rank = 3
            return (rank, title)

        prepared = sorted(sources, key=sort_key)[: max(1, int(self.valves.SOURCE_MAX_ITEMS))]
        out = []
        for i, src in enumerate(prepared, 1):
            s2 = dict(src)
            s2["ref_id"] = i
            out.append(s2)
        return out

    def _format_sources_for_llm_citations(self, sources: list[dict[str, Any]]) -> str:
        if not self.valves.USE_INLINE_NUMERIC_CITATIONS or not sources:
            return ""
        lines = [
            "<citation_map>",
            "Use these reference numbers for inline citations in the final answer. Cite factual claims with [n]. Use only these numbers. Do not create a Sources/References/Источники section.",
        ]
        for src in sources:
            i = src.get("ref_id") or "?"
            title = src.get("title") or src.get("tool") or f"Source {i}"
            typ = src.get("type") or "Source"
            snippet = src.get("snippet") or ""
            url = src.get("url") or ""
            line = f"[{i}] {typ}: {title}"
            if url:
                line += f" ({url})"
            if snippet:
                line += f" — {truncate_text(snippet, 420)}"
            lines.append(line)
        lines.append("</citation_map>")
        return "\n".join(lines)

    def _inject_citation_context(self, messages: list[dict[str, Any]], sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not self.valves.USE_INLINE_NUMERIC_CITATIONS or not sources:
            return list(messages or [])
        citation_map = self._format_sources_for_llm_citations(sources)
        if not citation_map:
            return list(messages or [])
        instruction = (
            citation_map
            + "\n\nFinal answer requirements:\n"
            + "- Use inline numeric citations like [1] after source-backed factual claims.\n"
            + "- Prefer file/chunk-level references over knowledge-base metadata.\n"
            + "- Do not write any separate Sources/References/Источники section. Open WebUI citation UI will show references separately.\n"
            + "- If a statement is not supported by the listed references, mark it as an inference or limitation."
        )
        return [*list(messages or []), {"role": "user", "content": instruction}]

    async def _emit_openwebui_citation_events(self, event_emitter, sources: list[dict[str, Any]]) -> None:
        if not self.valves.EMIT_OPENWEBUI_CITATION_EVENTS or not event_emitter or not sources:
            return
        for src in sources:
            try:
                title = str(src.get("title") or src.get("tool") or "Source")
                url = str(src.get("url") or "")
                snippet = str(src.get("snippet") or title)
                metadata = {"source": title, "name": title, "url": url, "type": src.get("type"), "ref_id": src.get("ref_id")}
                await event_emitter({
                    "type": "citation",
                    "data": {
                        "document": [snippet],
                        "metadata": [metadata],
                        "source": {"name": title, "url": url} if url else {"name": title},
                    },
                })
            except Exception as exc:
                self._debug("citation_event_failed", f"{type(exc).__name__}: {exc}")

    def _render_tool_sources_markdown(self, sources: list[dict[str, Any]]) -> str:
        if not self.valves.APPEND_TOOL_SOURCES or not sources:
            return ""
        sources = self._prepare_sources_for_references(sources)
        if not sources:
            return ""
        lines = ["\n\n---", self.valves.REFERENCES_HEADING]
        for src in sources:
            i = src.get("ref_id") or "?"
            title = src.get("title") or src.get("tool") or f"Source {i}"
            url = src.get("url") or ""
            snippet = src.get("snippet") or ""
            if url:
                head = f"[{i}] [{title}]({url})"
            else:
                head = f"[{i}] {title}"
            if self.valves.SHOW_SOURCE_TOOL_DETAILS:
                details = []
                if src.get("tool"):
                    details.append(f"tool: `{src.get('tool')}`")
                if src.get("query"):
                    details.append(f"query: {truncate_text(src.get('query'), 100)}")
                if details:
                    head += " — " + "; ".join(details)
            lines.append(head)
            if snippet:
                lines.append(f"   {truncate_text(snippet, self.valves.SOURCE_SNIPPET_MAX_CHARS)}")
        return "\n".join(lines)

    def _enrich_tool_args_with_search_plan(self, tool_name: str, args: dict[str, Any], tool: dict[str, Any], extra_params: dict[str, Any]) -> dict[str, Any]:
        args = dict(args or {})
        if not any(x in tool_name for x in ["search_", "query_"]):
            return args
        plan = extra_params.get("__search_plan__") or {}
        if not isinstance(plan, dict) or not plan:
            return args
        preferred = self._preferred_query_for_tool(tool_name, plan)
        if not preferred:
            return args
        spec = tool.get("spec") or {}
        props = ((spec.get("parameters") or {}).get("properties") or {}) if isinstance(spec, dict) else {}
        for key in ["query", "q", "search_query", "text", "prompt", "queries"]:
            if props and key not in props and key not in args:
                continue
            if key == "queries":
                current = args.get(key)
                current_text = " ".join(map(str, current)) if isinstance(current, list) else str(current or "")
                if self._should_rewrite_tool_query(current_text, preferred):
                    args[key] = [preferred]
                return args
            current = str(args.get(key) or "")
            if self._should_rewrite_tool_query(current, preferred):
                args[key] = preferred
            if key in args:
                return args
        if not props or "query" in props:
            args["query"] = preferred
        return args

    def _preferred_query_for_tool(self, tool_name: str, plan: dict[str, Any]) -> str:
        focused = [str(x).strip() for x in (plan.get("focused_queries") or []) if str(x).strip()]
        standalone = str(plan.get("standalone_query") or "").strip()
        hyde = str(plan.get("hyde") or "").strip()
        base = focused[0] if focused else standalone
        if self.valves.FORCE_HYDE_IN_SEMANTIC_KNOWLEDGE_QUERIES and "knowledge" in tool_name and tool_name.startswith("query_") and hyde:
            return (base or standalone) + "\n\nHYDE: " + hyde
        return base or standalone

    def _should_rewrite_tool_query(self, current: str, preferred: str) -> bool:
        cur = str(current or "").strip()
        if not cur:
            return self.valves.REWRITE_EMPTY_TOOL_QUERIES
        if self._is_generic_tool_query(cur):
            return self.valves.REWRITE_GENERIC_TOOL_QUERIES
        if self.valves.REWRITE_WEAK_TOOL_QUERIES:
            if len(cur) < self.valves.WEAK_TOOL_QUERY_MIN_CHARS and len(preferred) > len(cur) + 20:
                return True
            if preferred and len(preferred) > len(cur) + 40 and self._token_overlap_ratio(cur, preferred) < 0.25:
                return True
        return False

    def _format_running_tool_status(self, tool_name: str, args: dict[str, Any]) -> str:
        if not self.valves.SHOW_TOOL_QUERY_IN_STATUS:
            return f"🛠️ Running tool: {tool_name}"
        query = self._extract_query_preview_from_args(args)
        if query:
            # Show that HyDE is actually inside the argument without flooding the UI.
            query = query.replace("\n\nHYDE:", " | HYDE:")
            return f"🛠️ Running tool: {tool_name} — query: {truncate_text(query, self.valves.TOOL_QUERY_STATUS_MAX_CHARS)}"
        return f"🛠️ Running tool: {tool_name} — args: {truncate_text(json.dumps(args, ensure_ascii=False), self.valves.TOOL_QUERY_STATUS_MAX_CHARS)}"

    def _extract_query_preview_from_args(self, args: dict[str, Any]) -> str:
        for key in ["query", "queries", "q", "search_query", "text", "prompt"]:
            if key in args:
                v = args.get(key)
                if isinstance(v, list):
                    return "; ".join(str(x) for x in v[:3])
                return str(v or "").strip()
        return ""

    def _final_request(self, messages: list[dict[str, Any]]) -> dict[str, Any]:
        return {"kind": "final_request", "messages": list(messages or [])}

    async def _stream_tool_loop_result(self, result: Any, sources: Optional[list[dict[str, Any]]] = None, event_emitter=None):
        prepared_sources = self._prepare_sources_for_references(sources or [])
        if prepared_sources:
            await self._emit(event_emitter, f"🔖 Citation sources prepared: {len(prepared_sources)}", done=False)
        await self._emit_openwebui_citation_events(event_emitter, prepared_sources)

        if isinstance(result, dict) and result.get("kind") == "final_request":
            messages = result.get("messages") or []
            messages = self._inject_citation_context(messages, prepared_sources)
            if self.valves.STREAM_FINAL_ANSWER:
                emitted = False
                async for token in self._final_without_tools_stream(messages):
                    emitted = True
                    yield token
                if not emitted:
                    answer = await self._final_without_tools(messages)
                    yield self._sanitize_final_answer(answer or "No response produced.")
            else:
                answer = await self._final_without_tools(messages)
                yield self._sanitize_final_answer(answer or "No response produced.")
            sources_md = self._render_tool_sources_markdown(prepared_sources)
            if sources_md:
                yield sources_md
            return

        if isinstance(result, dict) and result.get("kind") == "answer":
            # If the model returned a final answer before the no-tools synthesis
            # stage, we cannot reliably inject citations into the already-created
            # text. Citation events are emitted separately; do not append a visible Sources section unless explicitly enabled.
            yield self._sanitize_final_answer(result.get("answer") or "No response produced.")
            sources_md = self._render_tool_sources_markdown(prepared_sources)
            if sources_md:
                yield sources_md
            return

        yield self._sanitize_final_answer(result or "No response produced.")
        sources_md = self._render_tool_sources_markdown(prepared_sources)
        if sources_md:
            yield sources_md

    async def _direct_answer_stream(self, messages: list[dict[str, Any]]):
        async for token in self._external_chat_completion_stream(
            messages=[{"role": "system", "content": self.valves.SYSTEM_PROMPT}, *self._strip_tool_messages(messages)],
            tools_param=None,
            use_tools=False,
            max_tokens=self.valves.FINAL_MAX_TOKENS,
        ):
            yield token

    async def _final_without_tools_stream(self, messages: list[dict[str, Any]]):
        prompt = (
            "Provide the FINAL answer now based only on the conversation and tool results above. "
            "Do not call tools. Do not output XML/JSON/tool markup. Never write <tool_call>, <function=...>, or <parameter>. "
            "If evidence is incomplete, state the limitation. "
            "If a citation_map is present, cite factual claims inline with [1], [2], etc. "
            "Do not create a final Sources/References/Источники section yourself. The pipe emits Open WebUI citation events separately."
        )
        stream_messages = [*messages, {"role": "user", "content": prompt}]
        async for token in self._external_chat_completion_stream(
            messages=stream_messages,
            tools_param=None,
            use_tools=False,
            max_tokens=self.valves.FINAL_MAX_TOKENS,
        ):
            yield token

    async def _external_chat_completion_stream(self, *, messages: list[dict[str, Any]], tools_param: Optional[list[dict[str, Any]]], use_tools: bool, max_tokens: int):
        messages = self._normalize_messages_for_provider(messages)
        base = self.valves.LLM_BASE_URL.rstrip("/")
        headers = {"Content-Type": "application/json"}
        if self.valves.LLM_API_KEY:
            headers["Authorization"] = f"Bearer {self.valves.LLM_API_KEY}"
        payload = {
            "model": self.valves.LLM_MODEL,
            "messages": messages,
            "stream": True,
            "temperature": self.valves.LLM_TEMPERATURE,
            "max_tokens": max_tokens,
            "frequency_penalty": 0.2,
        }
        if use_tools and tools_param:
            payload["tools"] = tools_param
            payload["tool_choice"] = "auto"
        self._debug("llm_stream_request", {"url": f"{base}/chat/completions", "tools_count": len(tools_param or []) if use_tools else 0, "messages": len(messages)})
        async with httpx.AsyncClient(timeout=self.valves.LLM_TIMEOUT_SECONDS) as client:
            async with client.stream("POST", f"{base}/chat/completions", headers=headers, json=payload) as r:
                if r.status_code >= 400:
                    text = await r.aread()
                    raise RuntimeError(f"LLM HTTP {r.status_code}: {truncate_text(text.decode('utf-8', errors='replace'), 1200)}")
                async for line in r.aiter_lines():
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

    async def _external_chat_completion(self, *, messages: list[dict[str, Any]], tools_param: Optional[list[dict[str, Any]]], use_tools: bool, max_tokens: int) -> dict[str, Any]:
        messages = self._normalize_messages_for_provider(messages)
        base = self.valves.LLM_BASE_URL.rstrip("/")
        headers = {"Content-Type": "application/json"}
        if self.valves.LLM_API_KEY:
            headers["Authorization"] = f"Bearer {self.valves.LLM_API_KEY}"
        payload = {"model": self.valves.LLM_MODEL, "messages": messages, "stream": False, "temperature": self.valves.LLM_TEMPERATURE, "max_tokens": max_tokens, "frequency_penalty": 0.2}
        if use_tools and tools_param:
            payload["tools"] = tools_param
            payload["tool_choice"] = "auto"
        self._debug("llm_request", {"url": f"{base}/chat/completions", "tools_count": len(tools_param or []) if use_tools else 0, "messages": len(messages)})
        async with httpx.AsyncClient(timeout=self.valves.LLM_TIMEOUT_SECONDS) as client:
            r = await client.post(f"{base}/chat/completions", headers=headers, json=payload)
            if r.status_code >= 400:
                raise RuntimeError(f"LLM HTTP {r.status_code}: {truncate_text(r.text, 1200)}")
            return r.json()

    def _build_openai_tools_param(self, tools_dict: dict[str, Any]) -> list[dict[str, Any]]:
        out = []
        for name, tool in (tools_dict or {}).items():
            spec = (tool or {}).get("spec") if isinstance(tool, dict) else None
            if isinstance(spec, dict) and spec.get("name"):
                out.append({"type": "function", "function": spec})
        return out

    def _first_message_from_completion(self, response: dict[str, Any]) -> dict[str, Any]:
        choices = response.get("choices") or []
        if not choices:
            return {}
        msg = (choices[0] or {}).get("message") or {}
        return msg if isinstance(msg, dict) else {}

    def _normalize_tool_calls(self, tool_calls: Any) -> list[dict[str, Any]]:
        out = []
        if not isinstance(tool_calls, Sequence) or isinstance(tool_calls, (str, bytes)):
            return out
        for tc in tool_calls:
            if not isinstance(tc, Mapping):
                continue
            func = tc.get("function") or {}
            if not isinstance(func, Mapping) or not func.get("name"):
                continue
            args = func.get("arguments", "{}")
            if not isinstance(args, str):
                args = json.dumps(args, ensure_ascii=False)
            out.append({"id": str(tc.get("id") or uuid.uuid4()), "type": "function", "function": {"name": str(func.get("name")), "arguments": args}})
        return out

    def _parse_tool_args(self, raw: Any) -> dict[str, Any]:
        if isinstance(raw, dict):
            return raw
        try:
            v = json.loads(raw or "{}")
            return v if isinstance(v, dict) else {}
        except Exception:
            try:
                v = ast.literal_eval(raw or "{}")
                return v if isinstance(v, dict) else {}
            except Exception:
                return {}

    def _tool_call_signature(self, tool_call: dict[str, Any]) -> str:
        func = tool_call.get("function") or {}
        return f"{func.get('name')}:{json.dumps(self._parse_tool_args(func.get('arguments')), ensure_ascii=False, sort_keys=True)}"

    def _compact_tool_result_for_llm(self, text: Any) -> str:
        text = self._stringify(text)
        limit = max(1000, self.valves.TOOL_RESULT_MAX_CHARS)
        return text if len(text) <= limit else text[:limit] + "\n...[tool result truncated]"

    def _tool_result_is_informative(self, text: Any, tool_name: str = "") -> bool:
        t = self._stringify(text).strip()
        if not (t and t not in {"[]", "{}", "null", "None"} and not t.startswith("Error executing") and len(t) >= self.valves.MIN_INFORMATIVE_TOOL_CHARS):
            return False
        if self.valves.METADATA_ONLY_KNOWLEDGE_TOOLS_NOT_INFORMATIVE and self._is_knowledge_metadata_tool(tool_name):
            # list/search/query_knowledge_bases generally returns KB names/IDs/scores, not document evidence.
            # For deep research, require file-level/content-level tools before synthesis.
            return False
        return True

    def _is_knowledge_metadata_tool(self, tool_name: str) -> bool:
        return str(tool_name or "") in {"list_knowledge", "list_knowledge_bases", "search_knowledge_bases", "query_knowledge_bases"}

    def _disabled_builtin_names(self) -> set[str]:
        # Kept for backward compatibility; v0.2.0 exposes all builtin tools.
        return set()

    def _strip_tool_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Return only user/assistant chat turns from inbound OWUI history.

        The pipe builds its own leading system prompt. OpenWebUI may include
        extra system messages or injected context in history/sources, and strict
        vLLM/Qwen backends reject requests where any system message appears
        after the first turn.
        """
        cleaned: list[dict[str, Any]] = []
        for m in messages or []:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            if role not in {"user", "assistant"}:
                continue
            item = {"role": role, "content": m.get("content", "")}
            cleaned.append(item)
        return cleaned

    def _normalize_messages_for_provider(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Merge all system messages into one leading system message.

        This fixes provider errors like: "System message must be at the
        beginning." It also avoids unsupported roles leaking to the external
        OpenAI-compatible endpoint.
        """
        system_parts: list[str] = []
        normalized: list[dict[str, Any]] = []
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
            normalized.append(msg)
        if system_parts:
            return [{"role": "system", "content": "\n\n".join(system_parts)}, *normalized]
        return normalized

    def _latest_user_message(self, messages: list[dict[str, Any]]) -> str:
        for m in reversed(messages or []):
            if isinstance(m, dict) and m.get("role") == "user":
                c = m.get("content", "")
                if isinstance(c, list):
                    return "\n".join(str(p.get("text", "")) for p in c if isinstance(p, dict) and p.get("type") == "text")
                return str(c)
        return ""

    def _infer_standalone_query(self, query: str, messages: list[dict[str, Any]]) -> str:
        q = (query or "").strip()
        if len(q) > 40:
            return q
        for m in reversed(messages[:-1] if messages else []):
            if isinstance(m, dict) and m.get("role") == "user":
                prev = str(m.get("content") or "").strip()
                if len(prev) > 40:
                    return prev
        return q

    def _compact_recent_history(self, messages: list[dict[str, Any]], max_messages: int, max_chars: int) -> str:
        parts = []
        for m in (messages or [])[-max_messages:]:
            if isinstance(m, dict) and m.get("role") in {"user", "assistant"}:
                parts.append(f"{m.get('role')}: {truncate_text(m.get('content'), 1200)}")
        return "\n".join(parts)[-max_chars:]

    def _looks_like_tool_introspection_question(self, query: str) -> bool:
        # Deprecated. Main path uses _classify_request_policy().
        return False

    def _answer_tool_introspection(self, tool_names: list[str], tools_dict: dict[str, Any]) -> str:
        """Deterministic tool-registry answer.

        This intentionally bypasses the LLM for questions like "what tools do you have?".
        If we ask the LLM directly, it often answers from its generic self-knowledge and
        says it has no tools, even though the Pipe has already loaded OWUI tools. This
        block answers from the real tools_dict registry.
        """
        names = sorted(tool_names or [])
        if not names:
            return (
                "No Open WebUI tools are currently loaded. I can still answer ordinary "
                "questions directly, but I cannot execute knowledge-base, web, GIS, or "
                "other tool calls in this chat turn."
            )

        categories = {
            "Knowledge": [],
            "Web": [],
            "GIS / Maps": [],
            "Tasks / Automation": [],
            "Other": [],
        }
        for name in names:
            n = name.lower()
            if "knowledge" in n or "file" in n or "view_file" in n:
                categories["Knowledge"].append(name)
            elif "web" in n or "url" in n or "fetch" in n:
                categories["Web"].append(name)
            elif "gis" in n or "arcgis" in n or "map" in n or "layer" in n:
                categories["GIS / Maps"].append(name)
            elif "task" in n or "automation" in n:
                categories["Tasks / Automation"].append(name)
            else:
                categories["Other"].append(name)

        lines = ["Currently loaded Open WebUI tools:"]
        for cat, items in categories.items():
            if not items:
                continue
            lines.append(f"\n**{cat}**")
            for item in items:
                spec = (tools_dict.get(item) or {}).get("spec") or {}
                desc = str(spec.get("description") or "").strip()
                if desc:
                    lines.append(f"- `{item}` — {desc[:160]}")
                else:
                    lines.append(f"- `{item}`")
        lines.append(
            "\nNote: the request policy decides whether to answer directly or enter the native "
            "tool loop. For internal data, I use builtin knowledge tools instead of relying "
            "on chat-attached Knowledge/RAG context."
        )
        return "\n".join(lines)

    def _looks_like_simple_direct_question(self, query: str) -> bool:
        # Deprecated. Main path uses _classify_request_policy().
        return False

    def _looks_like_complex_research_query(self, query: str) -> bool:
        # Deprecated. HyDE decision comes from _classify_request_policy().
        return True

    def _is_generic_tool_query(self, value: str) -> bool:
        text = (value or "").strip()
        if not text:
            return True
        tokens = re.findall(r"[\wА-Яа-яЁё-]{3,}", text)
        # Generic means too short/low-information, not a business-specific keyword list.
        return len(tokens) <= 2 and len(text) < 30

    def _domain_keyword_hits(self, text: str) -> int:
        # Deprecated compatibility shim. Avoid domain-specific keywords in routing.
        return len(set(re.findall(r"[\wА-Яа-яЁё-]{5,}", (text or "").lower())))

    def _dedupe(self, items: list[str]) -> list[str]:
        out = []
        seen = set()
        for x in items:
            if x and x not in seen:
                seen.add(x)
                out.append(x)
        return out

    def _extract_json_object(self, text: str) -> Any:
        t = (text or "").strip()
        if t.startswith("```"):
            t = re.sub(r"^```(?:json)?\s*", "", t)
            t = re.sub(r"\s*```$", "", t)
        try:
            return json.loads(t)
        except Exception:
            m = re.search(r"\{.*\}", t, flags=re.DOTALL)
            if not m:
                raise
            return json.loads(m.group(0))

    def _sanitize_final_answer(self, text: Any) -> str:
        text = self._stringify(text)
        if self.valves.STRIP_TEXTUAL_TOOL_CALLS_IF_UNRESOLVED and "<tool_call" in text:
            text = self._strip_textual_tool_call_blocks(text).strip() or "Модель попыталась вывести служебный tool_call вместо финального ответа; блок был удалён."
        if self.valves.REMOVE_PATHOLOGICAL_REPETITION:
            m = re.search(r"\b([\wА-Яа-яЁё-]{4,})\b(?:[\s,;:\-–—()]*\1\b){8,}", text, flags=re.IGNORECASE)
            if m:
                return text[:m.start()].rstrip() + "\n\n[Ответ был обрезан: обнаружено патологическое повторение текста.]"
        return text

    def _strip_textual_tool_call_blocks(self, text: str) -> str:
        return re.sub(r"<tool_call[^>]*>.*?</tool_call>", "", str(text or ""), flags=re.DOTALL | re.IGNORECASE)

    def _stringify(self, value: Any) -> str:
        if isinstance(value, str):
            return value
        try:
            return json.dumps(value, ensure_ascii=False, default=str)
        except Exception:
            return str(value)

    async def _emit(self, emitter, description: str, done: bool = False):
        if not self.valves.ENABLE_UI_STATUS_EVENTS or not emitter:
            return
        try:
            maybe = emitter({"type": "status", "data": {"description": description, "done": done}})
            if inspect.isawaitable(maybe):
                await maybe
        except Exception as exc:
            self._debug("emit_failed", str(exc))

    async def _maybe_await(self, value: Any) -> Any:
        if inspect.isawaitable(value):
            return await value
        return value

    def _user_obj(self, user: Optional[dict[str, Any]]) -> Any:
        if user is None or hasattr(user, "id"):
            return user
        try:
            from open_webui.models.users import UserModel
            return UserModel(**user)
        except Exception:
            from types import SimpleNamespace
            return SimpleNamespace(**(user or {}))

    def _is_title_generation_task(self, query: str) -> bool:
        q = (query or "").lower()
        return "generate a concise" in q and "title" in q and "chat" in q

    def _debug(self, label: str, data: Any):
        if not self.valves.DEBUG_PRINTS:
            return
        try:
            print(f"[native-pipe-debug][{time.strftime('%Y-%m-%d %H:%M:%S')}] {label}: {json.dumps(data, ensure_ascii=False, indent=2) if not isinstance(data, str) else data}", flush=True)
        except Exception:
            print(f"[native-pipe-debug] {label}: {data}", flush=True)
