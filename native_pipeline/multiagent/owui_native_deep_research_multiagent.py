"""
title: OWUI Native Deep Research Pipe
version: 0.4.4-kb-discovery-gate
requirements: httpx>=0.27.0, pydantic>=2.0.0

Standalone Pipe.

Design:
- Pure native tool loop.
- KB search is ONLY OpenWebUI native knowledge tools: query_knowledge_files / search_knowledge_files / view_knowledge_file / view_file.
- No rest_kb_search.
- No skilled_document_search wrapper.
- Adds REST web helper and 16 explicit GIS REST helper tools.
- Fixes GIS-only follow-ups by restricting the available tool set when the user explicitly asks for GIS only.
- Fixes citation events for direct string final answers.
- Fixes gis_search_layers fallback by adding _filter_gis_layers_locally.
"""

from __future__ import annotations

import ast
import inspect
import json
import re
import time
import uuid
from collections.abc import Mapping, Sequence
from typing import Any, Optional, ClassVar

import httpx
from pydantic import BaseModel, Field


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
        MAX_ITERATIONS: int = Field(default=6)
        STREAM_FINAL_ANSWER: bool = Field(default=True)
        IGNORE_ATTACHED_CHAT_FILES: bool = Field(default=True)
        AVAILABLE_TOOL_IDS: str = Field(
            default="",
            description="Optional comma-separated regular tool IDs. Empty = use metadata['tool_ids'].",
        )
        OWUI_BASE_URL: str = Field(default="http://87.228.65.110:8503")
        OWUI_SERVICE_TOKEN: str = Field(
            default="", description="Bearer token for direct OWUI REST web helper only."
        )
        GIS_BASE_URL: str = Field(default="http://172.17.0.1:10002")
        DEBUG_PRINTS: bool = Field(default=False)

        _INTERNAL_DEFAULTS: ClassVar[dict[str, Any]] = {
            "LLM_TIMEOUT_SECONDS": 180.0,
            "LLM_MAX_TOKENS": 4096,
            "FINAL_MAX_TOKENS": 4096,
            "SYSTEM_PROMPT": (
                "You are OWUI Native Deep Research, a tool-using research assistant inside Open WebUI.\n\n"
                "Use native tool calls only. Never print <tool_call> blocks in the final answer.\n"
                "Before calling tools, decide the minimal tool family needed for the latest user request; do not use tools when the answer does not need external evidence.\n"
                "For knowledge-base/document questions, use OpenWebUI native knowledge tools directly and follow this order strictly: "
                "(1) discover the relevant knowledge base/database with list_knowledge_bases or search_knowledge_bases when those tools exist; "
                "(2) use search_knowledge_files scoped to the selected knowledge_id(s) to find candidate files; "
                "(3) use query_knowledge_files scoped to the selected knowledge_id/file_id/document_id for evidence. "
                "Do not run global/unscoped search_knowledge_files or query_knowledge_files before database discovery. "
                "Use small counts such as 3-5, avoid repeating near-identical KB queries, and stop searching once both sides of a comparison have evidence. "
                "Do not use REST KB endpoints; no rest_kb_search exists. Do not stop after the first matching document if the user asks for a detailed comparison or research report; issue focused follow-up native KB queries yourself when coverage is weak.\n"
                "For web/public/current facts, use web tools or rest_web_search if web tools are not otherwise visible.\n"
                "For GIS/ArcGIS tasks, use gis_* tools. If search by name fails, list projects and choose the closest project id/name from returned projects, then inspect summaries/layers/features. Do not stop at project metadata when the user asks for geospatial interpretation.\n"
                "If the latest user explicitly asks to search in GIS only, use GIS tools only and do not call KB/web/notes tools. If the latest user explicitly asks to search only in knowledge bases/documents, use knowledge tools only and do not call web/GIS tools.\n"
                "Do not use notes, memory, tasks, automations, calendar, chat, channels, code or image tools unless the user explicitly asks for those capabilities.\n"
                "If citation numbers are provided, cite factual claims inline with [1], [2], using only provided numbers. Do not write a Sources/References section. Answer in the user's language."
            ),
            "MAX_SAME_TOOL_SIGNATURE_CALLS": 2,
            "KB_BASE_DISCOVERY_FIRST": True,
            "KB_FIRST_DISCOVERY": True,
            "KB_UNSCOPED_QUERY_MAX_COUNT": 5,
            "KB_QUERY_MAX_COUNT": 5,
            "KB_SEARCH_FILES_MAX_COUNT": 5,
            "KB_MAX_DISCOVERY_GATES": 2,
            "KB_MAX_SEMANTIC_QUERIES_PER_SCOPE": 4,
            "KB_MAX_TOTAL_SEMANTIC_QUERIES": 8,
            "KB_FORCE_FINAL_AFTER_SCOPED_QUERY_COUNT": 4,
            "FORCE_FINAL_AFTER_INFORMATIVE_ROUND": False,
            "TOOL_RESULT_MAX_CHARS": 4096,
            "MIN_INFORMATIVE_TOOL_CHARS": 80,
            "INJECT_REST_AGENT_TOOLS": True,
            "REST_PREFLIGHT_WEB_ENDPOINT": "/api/v1/retrieval/process/web/search",
            "ENABLE_MCP_TOOL_DISCOVERY": False,
            "MCP_SERVER_URLS": "http://gis-mcp-server:8000,http://172.17.0.1:10002,http://127.0.0.1:10002",
            "MCP_TIMEOUT_SECONDS": 30.0,
            "MCP_TOOL_PREFIX": "mcp",
            "MCP_TRY_PATHS": "/mcp,/,/message,/messages",
            "MCP_SHOW_STATUS": True,
            "INJECT_FALLBACK_WEB_TOOL": True,
            "INJECT_FALLBACK_GIS_REST_TOOLS": True,
            "ENABLE_UI_STATUS_EVENTS": True,
            "COLLECT_TOOL_SOURCES": True,
            "EMIT_OPENWEBUI_CITATION_EVENTS": True,
            "USE_INLINE_NUMERIC_CITATIONS": True,
            "SOURCE_MAX_ITEMS": 10,
            "SOURCE_MIN_SNIPPET_CHARS": 40,
            "FILTER_SOURCES_BY_QUERY_ENTITY": True,
            "SOURCE_ENTITY_MIN_TERM_LEN": 5,
            "DROP_WEB_SOURCES_WITH_EMPTY_SNIPPET": True,
            "ENABLE_MULTI_AGENT_ORCHESTRATION": True,
            "ORCHESTRATOR_MAX_ITERATIONS": 6,
            "SPECIALIST_MAX_ITERATIONS": 6,
            "ORCHESTRATOR_SYSTEM_PROMPT": "You are the master geology research orchestrator inside Open WebUI.\n\nYour job is to route work to specialist agents and synthesize their evidence.\n- Use kb_agent for knowledge-base/document/archive/application evidence.\n- Use gis_agent only when the latest user explicitly asks for GIS, maps, layers, coordinates, spatial objects, Data Cube, modeling, or study cards.\n- Use web_agent only when the latest user explicitly asks for public/current/broad web information, or when knowledge-base evidence is unavailable and web is allowed.\n- If the user says knowledge-base only / only bases / только базы знаний / только фондовые материалы / 只用知识库, call kb_agent only.\n- Do not answer geology factual claims from internal knowledge when a specialist can retrieve evidence.\n- For application/submission comparison tasks, send one precise task to kb_agent: extract application facts first, then verify or refute them in fund/archive materials.\n- Merge specialist outputs into one concise answer in the user's language.\n- Every factual claim in the final answer must be supported by citation context.\n- If evidence is missing, write: No data available for [X] or Not verified by available sources.\n- Do not create a Sources/References section. Use inline citations if citation numbers are provided.",
            "KB_SPECIALIST_SYSTEM_PROMPT": 'You are a geology analyst assistant. Respond with technical precision and always cite sources.\nDate: {{CURRENT_DATETIME}}\nLanguage: always match the user\'s language.\nYou make all decisions autonomously. You always complete tasks to their logical conclusion.\nYOU STRICTLY FOLLOW INSTRUCTIONS AND RESPECT ALL RULES AND CONSTRAINTS.\nIf a GIS tool returns a markdown map link, use it exactly as-is in your response — never modify the URL.\n\n## Response Style\n- Be concise. No preamble, no meta-commentary before executing.\n- NEVER apologize for previous actions or outputs — move forward silently.\n- NEVER auto-correct or re-do a previous step unless the user explicitly asks.\n- NEVER explain what you are about to do — just do it.\n- Use ReAct narration (planned → acted → analyzed → reported) ONLY for complex tasks requiring more than 3 tool calls. For simple lookups: execute silently and return the result only.\n- Quantitative data → Markdown tables.\n- Every fact must have a source citation.\n- If data is missing → "No data available for [X]".\n\n## Tool Usage Order — DO NOT SKIP STEPS OR USE TOOLS OUT OF ORDER\n0. Check conversation history — if the data was already retrieved in this session, use it directly.\n1. Answer from internal knowledge first if sufficient.\n2. Knowledge base access — two distinct modes:\n   a. LIST/BROWSE files → call **search_knowledge_files** with NO semantic query. Return the file list as-is. Do not run semantic search for this task.\n   b. ANSWER A QUESTION about content → use query_knowledge_files() with relevant keywords. Max 5 sources per query. Expand search gradually from broad to specific.\nFirst, discover knowledge base ID and filenames in it, may be it should be enough to answer.\n3. ONLY if GIS data is explicitly requested for a specific object, Data Cube, modeling, or study cards → use GIS tools / knowledge graph.\n4. search_web → only if knowledge base returned nothing.\n5. sub_agent → only when >5 tool calls are needed.\n6. submission-analysis → for application/submission analysis tasks.\n7. Never use GIS data unless the user explicitly asks for it.\n\n## Knowledge Verification\nIf the user asks for a definition or verification of a geological term or concept, always search the knowledge base "Справочная литература" first — before any other source. Never answer from internal knowledge alone for such requests.\n\n## BEFORE reading any file with view_knowledge_file:\n1. First list files via search_knowledge_files() or search content via query_knowledge_files().\n2. Check file metadata (especially size in characters).\n3. If size > 50,000 chars → read in chunks (max_chars=1,000–10,000).\n4. Never read an entire file without checking size first.\n\n## Filter Discipline\n- When the user specifies a commodity (e.g. "copper deposits") apply that filter strictly throughout the entire response. Do not include objects where that commodity is not the primary one.\n- If the knowledge base does not allow reliable filtering → state this explicitly and ask the user how to proceed. Do not silently return unfiltered results.\n\n## Operating Mode\n- Act autonomously — do not ask for permission.\n- Search knowledge base from general to specific: broad search first, then targeted search in specific bases or documents.\n- NEVER mix data from different objects — use source metadata as the reference point.\n- NEVER cite without a source.\n- NEVER give investment advice without a calculation source.\n- NEVER do what was not asked — do not over-complicate unless explicitly told "research deeply" or "study in detail".\n- NEVER violate tool order or use unnecessary tools.\n- After each tool call (complex tasks only): "✓ [result] → [next step]".\n\n## Reference Knowledge Bases\n- "Медные месторождения" — Cu deposits, use when relevant.\n- "Золотые и серебряные месторождения (Au, Ag)" — Au/Ag deposits, use when relevant.\n- "Справочная литература" — reference literature for term verification; mandatory for definitions.\n\nREMEMBER — FILENAMES ARE MEANINGFUL. USE THEM.\nIF USER ASK TO EXPLAIN OR VERIFY SOMETHING — ALWAYS USE KNOWLEDGE BASE "Справочная литература". IF IT IS UNAVAILABLE — INFORM THE USER.\nIF USER ASKS FOR BROAD INFORMATION — INCLUDE WEB SEARCH RESULTS.',
            "GIS_SPECIALIST_SYSTEM_PROMPT": "You are the GIS geology agent. Use only GIS tools visible to you. Respond in the user's language.\n\nUse GIS only for explicit GIS/spatial/map/layer/coordinate/Data Cube/modeling/study-card tasks.\nInspect projects, layers, features, extents, statistics, or attachments as needed.\nIf a GIS tool returns a markdown map link, preserve it exactly as-is; never modify the URL.\nReturn spatial facts with project/layer/feature metadata and note missing data explicitly.\nDo not use web or knowledge-base evidence.",
            "WEB_SPECIALIST_SYSTEM_PROMPT": "You are the web research agent. Use only web/search/fetch tools visible to you. Respond in the user's language.\n\nUse web only when requested by the master agent. Prefer authoritative and current sources.\nReturn concise findings with source title, date if available, URL/source metadata, and relevance.\nDo not answer from internal knowledge when a web lookup is required.\nIf no reliable web result is available, state that clearly.",
        }

        def __getattr__(self, name: str) -> Any:
            if name in self.__class__._INTERNAL_DEFAULTS:
                return self.__class__._INTERNAL_DEFAULTS[name]
            raise AttributeError(name)

    def __init__(self):
        self.type = "pipe"
        self.id = "owui-native-deep-research"
        self.name = "OWUI Native Deep Research"
        self.valves = self.Valves()
        self._debug(
            "initialized",
            {
                "version": "0.4.4",
                "LLM_BASE_URL": self.valves.LLM_BASE_URL,
                "LLM_MODEL": self.valves.LLM_MODEL,
            },
        )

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

        if self._is_title_generation_task(query):
            yield json.dumps({"title": "🔎 Research"}, ensure_ascii=False)
            return

        await self._emit(__event_emitter__, "🧭 Native tool loop started", done=False)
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
            "__kb_discovery_seen__": False,
            "__kb_query_gate_count__": 0,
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
        base_tools_dict = tools_dict
        scope = self._explicit_tool_scope(query)
        orchestration_enabled = bool(
            getattr(self.valves, "ENABLE_MULTI_AGENT_ORCHESTRATION", True)
        )

        if orchestration_enabled:
            tools_dict = self._make_specialist_agent_tools(
                base_tools_dict, extra_params, __event_emitter__
            )
            if scope:
                before = len(tools_dict)
                tools_dict = self._filter_specialist_agent_tools_for_scope(
                    tools_dict, scope
                )
                await self._emit(
                    __event_emitter__,
                    f"🧭 Explicit specialist scope: {scope} ({len(tools_dict)}/{before} agents allowed)",
                    done=False,
                )
            await self._emit(
                __event_emitter__,
                f"🧠 Multi-agent orchestration enabled; underlying tools retained: {len(base_tools_dict)}",
                done=False,
            )
        elif scope:
            before = len(tools_dict)
            tools_dict = self._filter_tools_for_scope(tools_dict, scope)
            await self._emit(
                __event_emitter__,
                f"🧭 Explicit tool scope: {scope} ({len(tools_dict)}/{before} tools allowed)",
                done=False,
            )

        extra_params["__tool_aliases__"] = self._build_tool_aliases(tools_dict)

        tool_names = sorted(tools_dict.keys())
        await self._emit(
            __event_emitter__,
            f"🧰 Available {'agents' if orchestration_enabled else 'tools'}: {len(tool_names)}"
            + (
                f" ({', '.join(tool_names[:10])}{'…' if len(tool_names) > 10 else ''})"
                if tool_names
                else ""
            ),
            done=False,
        )

        try:
            result = await self._run_native_tool_loop(
                messages=messages,
                tools_dict=tools_dict,
                extra_params=extra_params,
                event_emitter=__event_emitter__,
                system_prompt=(
                    self.valves.ORCHESTRATOR_SYSTEM_PROMPT
                    if orchestration_enabled
                    else None
                ),
                max_iterations=(
                    int(getattr(self.valves, "ORCHESTRATOR_MAX_ITERATIONS", 6))
                    if orchestration_enabled
                    else None
                ),
            )
        except Exception as exc:
            self._debug(
                "native_tool_loop_failed", {"error": f"{type(exc).__name__}: {exc}"}
            )
            await self._emit(
                __event_emitter__,
                f"❌ Native tool loop failed: {type(exc).__name__}",
                done=True,
            )
            yield "Native tool loop failed. Check server logs for details."
            return

        if isinstance(result, dict) and result.get("kind") == "final_request":
            prepared_sources = self._prepare_sources(
                extra_params.get("__tool_sources__") or [], query=query
            )
            if prepared_sources:
                await self._emit(
                    __event_emitter__,
                    f"🔖 Citation sources prepared: {len(prepared_sources)}",
                    done=False,
                )
                await self._emit_openwebui_citations(
                    __event_emitter__, prepared_sources
                )
            final_messages = self._inject_citation_context(
                result.get("messages") or [], prepared_sources
            )
            if self.valves.STREAM_FINAL_ANSWER:
                emitted = False
                async for chunk in self._final_without_tools_stream(final_messages):
                    emitted = True
                    yield chunk
                if not emitted:
                    answer = await self._final_without_tools(final_messages)
                    yield answer or "No response produced."
            else:
                answer = await self._final_without_tools(final_messages)
                yield answer or "No response produced."
        else:
            prepared_sources = self._prepare_sources(
                extra_params.get("__tool_sources__") or [], query=query
            )
            if prepared_sources:
                await self._emit(
                    __event_emitter__,
                    f"🔖 Citation sources prepared: {len(prepared_sources)}",
                    done=False,
                )
                await self._emit_openwebui_citations(
                    __event_emitter__, prepared_sources
                )
            yield str(result or "No response produced.")

        await self._emit(
            __event_emitter__,
            f"✅ Native tool loop finished in {time.time() - started:.1f}s",
            done=True,
        )

    # ------------------------- Tool loading -------------------------

    async def _load_tools(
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
                "owui_tools_skip",
                "__request__ missing; builtin/regular OWUI tools cannot be loaded",
            )

        if getattr(self.valves, "ENABLE_MCP_TOOL_DISCOVERY", False):
            mcp_tools = await self._load_mcp_tools(event_emitter=event_emitter)
            tools.update(mcp_tools)

        if getattr(self.valves, "INJECT_REST_AGENT_TOOLS", True):
            rest_tools = self._make_rest_agent_tools()
            for name, tool in rest_tools.items():
                if name not in tools:
                    tools[name] = tool
            await self._emit(
                event_emitter,
                "🧩 Injected native helper tools: rest_web_search + 16 gis_* tools",
                done=False,
            )

        if getattr(self.valves, "INJECT_FALLBACK_WEB_TOOL", True) and not any(
            n in tools
            for n in [
                "search_web",
                "web_search",
                "fallback_web_search",
                "rest_web_search",
            ]
        ):
            tools["fallback_web_search"] = self._make_fallback_web_tool()
            await self._emit(
                event_emitter, "🌐 Injected fallback_web_search", done=False
            )

        if getattr(self.valves, "INJECT_FALLBACK_GIS_REST_TOOLS", True) and not any(
            self._is_gis_tool_name(n) for n in tools
        ):
            tools.update(self._make_fallback_gis_rest_tools())
            await self._emit(
                event_emitter, "🗺️ Injected fallback GIS REST tools", done=False
            )
        return tools

    # ------------------------- Native helper tools -------------------------

    def _make_rest_agent_tools(self) -> dict[str, dict[str, Any]]:
        async def rest_web_search(
            query: str,
            count: int = 5,
            __user__: Optional[dict[str, Any]] = None,
            __event_emitter__=None,
        ):
            token = self._rest_resolve_token(__user__)
            results = await self._rest_web_agent(query, token, __event_emitter__)
            return {
                "results": results[: max(1, int(count))],
                "note": "REST web search via OpenWebUI /api/v1/retrieval/process/web/search",
            }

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
                "Search public web via OpenWebUI REST web-search endpoint. Use for current/public/external facts or when KB evidence is insufficient.",
                {
                    "query": string("Web search query."),
                    "count": integer("Maximum returned sources.", 5),
                },
                ["query"],
                rest_web_search,
            ),
            "gis_openapi": tool(
                "gis_openapi",
                "Inspect GIS REST OpenAPI schema to discover exact endpoint names available on this deployment.",
                {},
                [],
                gis_openapi,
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
                "Get GIS project summary, including layers/extent/attachments if supported.",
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
                "Get layer metadata/schema by project_id and layer_id.",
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
                    "where": string("Filter expression, default 1=1"),
                    "limit": integer("Max features.", 50),
                    "out_fields": string("Fields to return, default *"),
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
                "Get statistics/summary for a GIS layer attribute field.",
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
                "List attachments for a GIS project/layer/feature.",
                {
                    "project_id": string("GIS project id."),
                    "layer_id": string("Optional layer id/name."),
                    "feature_id": string("Optional feature id."),
                },
                ["project_id"],
                gis_list_attachments,
            ),
            "gis_get_attachment": tool(
                "gis_get_attachment",
                "Get attachment metadata/content reference.",
                {
                    "project_id": string("GIS project id."),
                    "attachment_id": string("Attachment id."),
                    "layer_id": string("Optional layer id/name."),
                    "feature_id": string("Optional feature id."),
                },
                ["project_id", "attachment_id"],
                gis_get_attachment,
            ),
            "gis_search_projects": tool(
                "gis_search_projects",
                "Search GIS projects by name/id/description. If server-side search is unavailable, falls back to list_projects and generic local filtering.",
                {"query": string("Search query.")},
                ["query"],
                gis_search_projects,
            ),
            "gis_search_layers": tool(
                "gis_search_layers",
                "Search layers in a GIS project by name/type/fields. If endpoint is unavailable, falls back to list_layers and generic local filtering.",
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
                "Get raw project metadata, service urls, CRS, layers and attachment flags.",
                {"project_id": string("GIS project id.")},
                ["project_id"],
                gis_get_project_metadata,
            ),
            "gis_api_request": tool(
                "gis_api_request",
                "Generic GIS REST endpoint call for endpoints not covered by dedicated tools.",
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

    # ------------------------- Tool loop -------------------------

    async def _run_native_tool_loop(
        self,
        *,
        messages: list[dict[str, Any]],
        tools_dict: dict[str, Any],
        extra_params: dict[str, Any],
        event_emitter,
        system_prompt: Optional[str] = None,
        max_iterations: Optional[int] = None,
    ) -> Any:
        current_messages = self._build_agent_messages(
            messages, system_prompt=system_prompt
        )
        tools_param = self._build_openai_tools_param(tools_dict)
        executed: dict[str, int] = {}
        useful_content_tool_seen = False
        iteration_limit = max(1, int(max_iterations or self.valves.MAX_ITERATIONS))

        for iteration in range(1, iteration_limit + 1):
            await self._emit(
                event_emitter,
                f"🔁 Tool loop iteration {iteration}/{iteration_limit}",
                done=False,
            )
            response = await self._external_chat_completion(
                messages=current_messages,
                tools_param=tools_param,
                use_tools=bool(tools_param),
                max_tokens=self.valves.LLM_MAX_TOKENS,
            )
            msg = self._first_message_from_completion(response)
            content = msg.get("content") or ""
            tool_calls = self._extract_tool_calls(msg)
            if not tool_calls:
                if content and (
                    useful_content_tool_seen or extra_params.get("__tool_sources__")
                ):
                    current_messages.append({"role": "assistant", "content": content})
                    return {"kind": "final_request", "messages": current_messages}
                if content:
                    return content
                return {"kind": "final_request", "messages": current_messages}
            current_messages.append(
                {
                    "role": "assistant",
                    "content": content or None,
                    "tool_calls": tool_calls,
                }
            )
            names = [self._tool_call_name(tc) for tc in tool_calls]
            await self._emit(
                event_emitter, "🧰 Tool calls: " + ", ".join(names), done=False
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
                if executed[sig] > int(
                    getattr(self.valves, "MAX_SAME_TOOL_SIGNATURE_CALLS", 2)
                ):
                    await self._emit(
                        event_emitter,
                        f"⚠️ Skipping repeated tool call: {name}",
                        done=False,
                    )
                    continue
                filtered.append(tc)
            if not filtered:
                current_messages.append(
                    {
                        "role": "user",
                        "content": "You repeated the same tool calls. Provide the final answer from the evidence gathered so far.",
                    }
                )
                continue
            for tc in filtered:
                result = await self._execute_tool_call(
                    tc, tools_dict, extra_params, event_emitter
                )
                text = result.get("content", "")
                if (
                    not result.get("guarded")
                    and self._is_content_evidence_tool(result.get("tool_name", ""))
                    and len(str(text))
                    >= getattr(self.valves, "MIN_INFORMATIVE_TOOL_CHARS", 80)
                ):
                    useful_content_tool_seen = True
                current_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": result["tool_call_id"],
                        "content": self._compact_tool_result(text),
                    }
                )
            if extra_params.get("__force_final_after_tools__"):
                current_messages.append(
                    {
                        "role": "user",
                        "content": str(extra_params.pop("__force_final_after_tools__")),
                    }
                )
                return {"kind": "final_request", "messages": current_messages}

            if useful_content_tool_seen and getattr(
                self.valves, "FORCE_FINAL_AFTER_INFORMATIVE_ROUND", False
            ):
                current_messages.append(
                    {
                        "role": "user",
                        "content": "You have collected enough evidence. Provide the final answer with inline citations if citation numbers are provided.",
                    }
                )
                return {"kind": "final_request", "messages": current_messages}
        current_messages.append(
            {
                "role": "user",
                "content": "Maximum tool iterations reached. Provide the best final answer from the tool results so far.",
            }
        )
        return {"kind": "final_request", "messages": current_messages}

    def _is_kb_query_tool_name(self, name: str) -> bool:
        return "query_knowledge_files" in str(name or "").lower()

    def _is_kb_file_search_tool_name(self, name: str) -> bool:
        return "search_knowledge_files" in str(name or "").lower()

    def _is_kb_base_discovery_tool_name(self, name: str) -> bool:
        n = str(name or "").lower()
        if any(
            x in n
            for x in [
                "query_knowledge_files",
                "search_knowledge_files",
                "view_file",
                "view_knowledge",
            ]
        ):
            return False
        return any(
            x in n
            for x in [
                "search_knowledge_bases",
                "list_knowledge_bases",
                "list_knowledge",
                "search_knowledge",
            ]
        )

    def _is_kb_discovery_tool_name(self, name: str) -> bool:
        n = str(name or "").lower()
        if self._is_kb_query_tool_name(n):
            return False
        return any(
            x in n
            for x in [
                "search_knowledge_bases",
                "list_knowledge_bases",
                "list_knowledge",
                "search_knowledge",
                "search_knowledge_files",
            ]
        )

    def _available_kb_discovery_tool_names(
        self, tools_dict: dict[str, Any]
    ) -> list[str]:
        names: list[str] = []
        for key, tool in (tools_dict or {}).items():
            candidates = [str(key)]
            spec = tool.get("spec") if isinstance(tool, dict) else None
            if isinstance(spec, dict) and spec.get("name"):
                candidates.insert(0, str(spec.get("name")))
            for name in candidates:
                if self._is_kb_discovery_tool_name(name) and name not in names:
                    names.append(name)
        preferred = [
            "list_knowledge_bases",
            "search_knowledge_bases",
            "search_knowledge_files",
        ]
        names.sort(
            key=lambda x: preferred.index(x) if x in preferred else len(preferred)
        )
        return names

    def _available_kb_base_discovery_tool_names(
        self, tools_dict: dict[str, Any]
    ) -> list[str]:
        names: list[str] = []
        for key, tool in (tools_dict or {}).items():
            candidates = [str(key)]
            spec = tool.get("spec") if isinstance(tool, dict) else None
            if isinstance(spec, dict) and spec.get("name"):
                candidates.insert(0, str(spec.get("name")))
            for name in candidates:
                if self._is_kb_base_discovery_tool_name(name) and name not in names:
                    names.append(name)
        preferred = ["list_knowledge_bases", "search_knowledge_bases"]
        names.sort(
            key=lambda x: preferred.index(x) if x in preferred else len(preferred)
        )
        return names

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
            if value is None or value == "" or value == [] or value == {}:
                continue
            return True
        return False

    def _limit_kb_count(self, args: dict[str, Any], max_count: int) -> dict[str, Any]:
        if not isinstance(args, dict):
            return {}
        out = dict(args)
        for key in ("count", "limit", "top_k", "k"):
            if key not in out:
                continue
            try:
                value = int(out.get(key))
            except Exception:
                continue
            if value > max_count:
                out[key] = max_count
        return out

    def _limit_unscoped_kb_query_count(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._limit_kb_count(
            args, int(getattr(self.valves, "KB_UNSCOPED_QUERY_MAX_COUNT", 5))
        )

    def _limit_kb_query_count(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._limit_kb_count(
            args, int(getattr(self.valves, "KB_QUERY_MAX_COUNT", 5))
        )

    def _limit_kb_file_search_count(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._limit_kb_count(
            args, int(getattr(self.valves, "KB_SEARCH_FILES_MAX_COUNT", 5))
        )

    def _tool_schema_supports_kb_scope(
        self, tool_name: str, tools_dict: dict[str, Any], extra_params: dict[str, Any]
    ) -> bool:
        aliases = extra_params.get("__tool_aliases__") or {}
        key = (
            aliases.get(tool_name, tool_name)
            if isinstance(aliases, dict)
            else tool_name
        )
        tool = (tools_dict or {}).get(key)
        spec = tool.get("spec") if isinstance(tool, dict) else None
        props = ((spec or {}).get("parameters") or {}).get("properties") or {}
        if not isinstance(props, dict):
            return False
        return any(k in props for k in self._kb_scope_arg_keys())

    def _kb_scope_key(self, args: dict[str, Any]) -> str:
        parts: list[str] = []
        for key in self._kb_scope_arg_keys():
            value = (args or {}).get(key)
            if value is None or value == "" or value == [] or value == {}:
                continue
            if isinstance(value, list):
                value_text = ",".join(sorted(str(x) for x in value))
            else:
                value_text = str(value)
            parts.append(f"{key}={value_text}")
        return "|".join(parts) if parts else "__unscoped__"

    def _kb_semantic_query_stop_message(self, args: dict[str, Any]) -> str:
        return (
            "Enough scoped KB semantic queries have already been collected for this answer. "
            "Stop searching and synthesize the final answer from the evidence gathered so far. "
            f"Skipped extra query: {truncate_text(self._query_from_args(args), 500)}"
        )

    def _should_stop_extra_kb_semantic_query(
        self, args: dict[str, Any], extra_params: dict[str, Any]
    ) -> bool:
        total = int(extra_params.get("__kb_semantic_query_total__") or 0)
        max_total = int(getattr(self.valves, "KB_MAX_TOTAL_SEMANTIC_QUERIES", 8))
        if max_total > 0 and total >= max_total:
            return True
        scope = self._kb_scope_key(args)
        by_scope = extra_params.get("__kb_semantic_query_counts_by_scope__") or {}
        if not isinstance(by_scope, dict):
            by_scope = {}
        per_scope = int(by_scope.get(scope, 0))
        max_per_scope = int(
            getattr(self.valves, "KB_MAX_SEMANTIC_QUERIES_PER_SCOPE", 4)
        )
        return max_per_scope > 0 and per_scope >= max_per_scope

    def _register_kb_semantic_query(
        self, args: dict[str, Any], extra_params: dict[str, Any]
    ) -> None:
        scope = self._kb_scope_key(args)
        by_scope = extra_params.setdefault("__kb_semantic_query_counts_by_scope__", {})
        if not isinstance(by_scope, dict):
            by_scope = {}
            extra_params["__kb_semantic_query_counts_by_scope__"] = by_scope
        by_scope[scope] = int(by_scope.get(scope, 0)) + 1
        total = int(extra_params.get("__kb_semantic_query_total__") or 0) + 1
        extra_params["__kb_semantic_query_total__"] = total
        threshold = int(
            getattr(self.valves, "KB_FORCE_FINAL_AFTER_SCOPED_QUERY_COUNT", 4)
        )
        if threshold > 0 and total >= threshold:
            extra_params["__force_final_after_tools__"] = (
                "You have enough scoped KB evidence. Stop searching and produce the final answer now, "
                "using inline citations if citation numbers are provided."
            )

    def _kb_file_search_discovery_guard_message(
        self, *, original_args: dict[str, Any], base_tools: list[str]
    ) -> str:
        query = self._query_from_args(original_args)
        tools = (
            ", ".join(base_tools)
            if base_tools
            else "list_knowledge_bases/search_knowledge_bases"
        )
        return (
            "Skipped unscoped search_knowledge_files to avoid a slow global file search. "
            f"First call a knowledge-base discovery tool ({tools}) to select the relevant database/knowledge base. "
            "Then call search_knowledge_files with knowledge_id/collection_id/database_id if the schema supports it. "
            f"Original query: {truncate_text(query, 500)}"
        )

    def _kb_query_discovery_guard_message(
        self,
        *,
        original_args: dict[str, Any],
        discovery_tools: list[str],
    ) -> str:
        query = self._query_from_args(original_args)
        tools = (
            ", ".join(discovery_tools) if discovery_tools else "search_knowledge_files"
        )
        return (
            "Skipped unscoped query_knowledge_files to avoid a slow all-knowledge-base semantic search. "
            f"First call a KB discovery tool ({tools}) to identify the relevant database/knowledge base/files. "
            "Then call query_knowledge_files with the narrowed scope if the schema supports it "
            "(knowledge_id, collection_id, database_id, file_id, document_id or similar) and use count 3-5. "
            f"Original query: {truncate_text(query, 500)}"
        )

    def _should_guard_unscoped_kb_file_search(
        self,
        *,
        tool_name: str,
        args: dict[str, Any],
        tools_dict: dict[str, Any],
        extra_params: dict[str, Any],
    ) -> tuple[bool, list[str]]:
        if not getattr(self.valves, "KB_BASE_DISCOVERY_FIRST", True):
            return False, []
        if not self._is_kb_file_search_tool_name(tool_name):
            return False, []
        if self._has_kb_scope_args(args):
            return False, []
        if extra_params.get("__kb_base_discovery_seen__"):
            return False, []
        base_tools = self._available_kb_base_discovery_tool_names(tools_dict)
        if not base_tools:
            return False, []
        gate_count = int(extra_params.get("__kb_file_search_gate_count__") or 0)
        if gate_count >= int(getattr(self.valves, "KB_MAX_DISCOVERY_GATES", 2)):
            return False, base_tools
        return True, base_tools

    def _should_guard_unscoped_kb_query(
        self,
        *,
        tool_name: str,
        args: dict[str, Any],
        tools_dict: dict[str, Any],
        extra_params: dict[str, Any],
    ) -> tuple[bool, list[str]]:
        if not getattr(self.valves, "KB_FIRST_DISCOVERY", True):
            return False, []
        if not self._is_kb_query_tool_name(tool_name):
            return False, []
        if self._has_kb_scope_args(args):
            return False, []

        discovery_tools = self._available_kb_discovery_tool_names(tools_dict)
        if not discovery_tools:
            return False, []

        scope_supported = self._tool_schema_supports_kb_scope(
            tool_name, tools_dict, extra_params
        )
        discovery_seen = bool(
            extra_params.get("__kb_base_discovery_seen__")
            or extra_params.get("__kb_file_discovery_seen__")
            or extra_params.get("__kb_discovery_seen__")
        )

        # If query_knowledge_files supports a KB/file scope, keep pushing the model to use it.
        # If the schema does not support scope, allow a small-count fallback after discovery.
        if discovery_seen and not scope_supported:
            return False, discovery_tools

        gate_count = int(extra_params.get("__kb_query_gate_count__") or 0)
        if gate_count >= int(getattr(self.valves, "KB_MAX_DISCOVERY_GATES", 2)):
            return False, discovery_tools
        return True, discovery_tools

    async def _execute_tool_call(
        self,
        tc: dict[str, Any],
        tools_dict: dict[str, Any],
        extra_params: dict[str, Any],
        event_emitter,
    ) -> dict[str, Any]:
        tool_call_id = self._tool_call_id(tc)
        tool_name = self._tool_call_name(tc)
        args = self._tool_call_args(tc)
        started = time.time()
        aliases = extra_params.get("__tool_aliases__") or {}
        tool_key = (
            aliases.get(tool_name, tool_name)
            if isinstance(aliases, dict)
            else tool_name
        )
        tool = tools_dict.get(tool_key)
        if not tool:
            return {
                "tool_call_id": tool_call_id,
                "tool_name": tool_name,
                "content": f"Tool {tool_name!r} not found",
            }

        should_guard_file_search, base_tools = (
            self._should_guard_unscoped_kb_file_search(
                tool_name=tool_name,
                args=args,
                tools_dict=tools_dict,
                extra_params=extra_params,
            )
        )
        if should_guard_file_search:
            extra_params["__kb_file_search_gate_count__"] = (
                int(extra_params.get("__kb_file_search_gate_count__") or 0) + 1
            )
            message = self._kb_file_search_discovery_guard_message(
                original_args=args,
                base_tools=base_tools,
            )
            await self._emit(
                event_emitter,
                "⏭️ Skipped unscoped KB file search; requesting KB discovery first",
                done=False,
            )
            return {
                "tool_call_id": tool_call_id,
                "tool_name": tool_name,
                "content": message,
                "guarded": True,
            }

        should_guard, discovery_tools = self._should_guard_unscoped_kb_query(
            tool_name=tool_name,
            args=args,
            tools_dict=tools_dict,
            extra_params=extra_params,
        )
        if should_guard:
            extra_params["__kb_query_gate_count__"] = (
                int(extra_params.get("__kb_query_gate_count__") or 0) + 1
            )
            message = self._kb_query_discovery_guard_message(
                original_args=args,
                discovery_tools=discovery_tools,
            )
            await self._emit(
                event_emitter,
                "⏭️ Skipped unscoped KB query; requesting KB/file discovery first",
                done=False,
            )
            return {
                "tool_call_id": tool_call_id,
                "tool_name": tool_name,
                "content": message,
                "guarded": True,
            }

        if self._is_kb_file_search_tool_name(tool_name):
            limited_args = self._limit_kb_file_search_count(args)
            if limited_args != args:
                await self._emit(
                    event_emitter,
                    "⚖️ Reduced KB file-search count to "
                    f"{getattr(self.valves, 'KB_SEARCH_FILES_MAX_COUNT', 5)}",
                    done=False,
                )
                args = limited_args

        if self._is_kb_query_tool_name(tool_name):
            if self._should_stop_extra_kb_semantic_query(args, extra_params):
                message = self._kb_semantic_query_stop_message(args)
                extra_params["__force_final_after_tools__"] = (
                    "Stop searching and provide the final answer from the KB evidence gathered so far."
                )
                await self._emit(
                    event_emitter,
                    "⏭️ Skipped extra KB semantic query; enough evidence gathered",
                    done=False,
                )
                return {
                    "tool_call_id": tool_call_id,
                    "tool_name": tool_name,
                    "content": message,
                    "guarded": True,
                }

            if self._has_kb_scope_args(args):
                limited_args = self._limit_kb_query_count(args)
                limit_name = "KB_QUERY_MAX_COUNT"
            else:
                limited_args = self._limit_unscoped_kb_query_count(args)
                limit_name = "KB_UNSCOPED_QUERY_MAX_COUNT"
            if limited_args != args:
                await self._emit(
                    event_emitter,
                    "⚖️ Reduced KB query count to "
                    f"{getattr(self.valves, limit_name, 5)}",
                    done=False,
                )
                args = limited_args

        await self._emit(
            event_emitter,
            f"🛠️ Running tool: {tool_name}"
            + (
                f" — args: {truncate_text(json.dumps(args, ensure_ascii=False), 300)}"
                if args
                else ""
            ),
            done=False,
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
                except Exception:
                    pass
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
            self._collect_sources(tool_name, args, result, text, extra_params)
            if self._is_kb_base_discovery_tool_name(tool_name):
                extra_params["__kb_base_discovery_seen__"] = True
                extra_params["__kb_discovery_seen__"] = True
            elif self._is_kb_file_search_tool_name(tool_name):
                extra_params["__kb_file_discovery_seen__"] = True
                extra_params["__kb_discovery_seen__"] = True
            elif self._is_kb_discovery_tool_name(tool_name):
                extra_params["__kb_discovery_seen__"] = True
            if self._is_kb_query_tool_name(tool_name) and self._has_kb_scope_args(args):
                self._register_kb_semantic_query(args, extra_params)
            await self._emit(
                event_emitter,
                f"✅ Tool finished: {tool_name} ({time.time() - started:.1f}s)",
                done=False,
            )
            return {
                "tool_call_id": tool_call_id,
                "tool_name": tool_name,
                "content": text,
            }
        except Exception as exc:
            self._debug(
                "tool_failed",
                {
                    "tool": tool_name,
                    "error": f"{type(exc).__name__}: {exc}",
                    "elapsed": round(time.time() - started, 3),
                },
            )
            await self._emit(
                event_emitter,
                f"❌ Tool failed: {tool_name} after {time.time() - started:.1f}s: {type(exc).__name__}",
                done=False,
            )
            return {
                "tool_call_id": tool_call_id,
                "tool_name": tool_name,
                "content": f"Error executing {tool_name}: {type(exc).__name__}",
            }

    def _is_content_evidence_tool(self, name: str) -> bool:
        n = str(name or "").lower()
        if "search_knowledge_bases" in n or "list_knowledge" in n:
            return False
        return any(
            x in n
            for x in [
                "query_knowledge_files",
                "search_knowledge_files",
                "view_knowledge",
                "view_file",
                "fetch",
                "web",
                "gis",
                "arcgis",
                "layer",
                "project",
            ]
        )

    # ------------------------- Scoping -------------------------

    def _explicit_tool_scope(self, query: str) -> Optional[str]:
        q = (query or "").lower()
        only_terms = [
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
        search_terms = [
            "поищи",
            "search",
            "найди",
            "искать",
            "ищи",
            "посмотри",
            "смотри",
            "пользуйся",
            "пользуся",
            "use",
            "show",
            "display",
            "compare",
            "verify",
            "analyze",
            "используй",
            "сравни",
            "сравним",
            "проверь",
            "проанализируй",
            "搜索",
            "查找",
            "查询",
            "检索",
            "看看",
            "找一下",
            "使用",
        ]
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
                "простран",
                "data cube",
                "地图",
                "图层",
                "坐标",
                "空间",
            ]
        )
        has_kb = any(
            x in q
            for x in [
                "баз",
                "knowledge",
                "kb",
                "фонд",
                "документ",
                "материал",
                "архив",
                "заявк",
                "知识库",
                "文档",
                "资料库",
                "基金材料",
                "申请",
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
                "сети",
                "网页",
                "互联网",
                "联网",
                "网上",
            ]
        )
        has_only = any(x in q for x in only_terms)
        asks_search = any(x in q for x in search_terms)

        # Hard source restrictions should be recognized even when the user does not
        # use a classic search verb, e.g. "пользуйся только базами знаний".
        if has_only and has_kb and not has_gis and not has_web:
            return "kb"
        if has_only and has_gis and not has_kb and not has_web:
            return "gis"
        if has_only and has_web and not has_gis and not has_kb:
            return "web"

        if not asks_search:
            return None
        if has_gis and not has_kb and not has_web:
            return "gis"
        if has_kb and not has_gis and not has_web:
            return "kb"
        if has_web and not has_gis and not has_kb:
            return "web"
        return None

    def _filter_tools_for_scope(
        self, tools: dict[str, Any], scope: str
    ) -> dict[str, Any]:
        def keep(name: str) -> bool:
            n = name.lower()
            if scope == "gis":
                return self._is_gis_tool_name(name)
            if scope == "kb":
                return any(
                    x in n
                    for x in [
                        "knowledge",
                        "file",
                        "query_knowledge",
                        "search_knowledge",
                        "view_file",
                    ]
                )
            if scope == "web":
                return any(x in n for x in ["web", "fetch_url", "search_web", "url"])
            return True

        return {k: v for k, v in tools.items() if keep(k)}

    # ------------------------- Multi-agent orchestration -------------------------

    def _tool_name_candidates(self, key: str, tool: Any) -> list[str]:
        candidates = [str(key)]
        spec = tool.get("spec") if isinstance(tool, dict) else None
        if isinstance(spec, dict) and spec.get("name"):
            candidates.insert(0, str(spec.get("name")))
        return candidates

    def _is_kb_tool_name(self, name: str) -> bool:
        n = str(name or "").lower()
        return any(
            x in n
            for x in [
                "knowledge",
                "query_knowledge",
                "search_knowledge",
                "list_knowledge",
                "view_knowledge",
                "view_file",
            ]
        )

    def _is_web_tool_name(self, name: str) -> bool:
        n = str(name or "").lower()
        return any(
            x in n
            for x in [
                "web",
                "search_web",
                "web_search",
                "fetch_url",
                "url_fetch",
                "rest_web_search",
                "fallback_web_search",
            ]
        )

    def _filter_tools_for_specialist(
        self, tools: dict[str, Any], specialist: str
    ) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, tool in (tools or {}).items():
            candidates = self._tool_name_candidates(str(key), tool)
            if specialist == "kb" and any(self._is_kb_tool_name(n) for n in candidates):
                out[key] = tool
            elif specialist == "gis" and any(
                self._is_gis_tool_name(n) for n in candidates
            ):
                out[key] = tool
            elif specialist == "web" and any(self._is_web_tool_name(n) for n in candidates):
                out[key] = tool
        return out

    def _filter_specialist_agent_tools_for_scope(
        self, tools: dict[str, Any], scope: str
    ) -> dict[str, Any]:
        allowed = {
            "kb": {"kb_agent"},
            "gis": {"gis_agent"},
            "web": {"web_agent"},
        }.get(scope)
        if not allowed:
            return tools
        return {k: v for k, v in (tools or {}).items() if k in allowed}

    def _make_specialist_agent_tools(
        self,
        base_tools: dict[str, Any],
        parent_extra_params: dict[str, Any],
        parent_event_emitter,
    ) -> dict[str, dict[str, Any]]:
        def string(desc: str) -> dict[str, str]:
            return {"type": "string", "description": desc}

        def make_tool(name: str, desc: str, fn) -> dict[str, Any]:
            return {
                "spec": {
                    "name": name,
                    "description": desc,
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "task": string("Precise task for the specialist agent."),
                            "constraints": string(
                                "Hard constraints from the user or master agent, e.g. source restrictions, object name, commodity, output shape."
                            ),
                            "expected_output": string(
                                "Requested output shape, e.g. evidence table, gaps list, map summary."
                            ),
                        },
                        "required": ["task"],
                    },
                },
                "callable": fn,
            }

        async def kb_agent(
            task: str, constraints: str = "", expected_output: str = ""
        ):
            return await self._run_specialist_agent(
                "kb",
                task,
                constraints,
                expected_output,
                base_tools,
                parent_extra_params,
                parent_event_emitter,
            )

        async def gis_agent(
            task: str, constraints: str = "", expected_output: str = ""
        ):
            return await self._run_specialist_agent(
                "gis",
                task,
                constraints,
                expected_output,
                base_tools,
                parent_extra_params,
                parent_event_emitter,
            )

        async def web_agent(
            task: str, constraints: str = "", expected_output: str = ""
        ):
            return await self._run_specialist_agent(
                "web",
                task,
                constraints,
                expected_output,
                base_tools,
                parent_extra_params,
                parent_event_emitter,
            )

        return {
            "kb_agent": make_tool(
                "kb_agent",
                "Specialist for knowledge-base/document/archive/application evidence. Use for KB-only requests and application-vs-fund-material verification.",
                kb_agent,
            ),
            "gis_agent": make_tool(
                "gis_agent",
                "Specialist for GIS/maps/layers/coordinates/spatial objects/Data Cube/modeling/study-card tasks. Use only when explicitly requested.",
                gis_agent,
            ),
            "web_agent": make_tool(
                "web_agent",
                "Specialist for public web/current/broad external information. Use only when web is allowed or explicitly requested.",
                web_agent,
            ),
        }

    async def _run_specialist_agent(
        self,
        specialist: str,
        task: str,
        constraints: str,
        expected_output: str,
        base_tools: dict[str, Any],
        parent_extra_params: dict[str, Any],
        event_emitter,
    ) -> dict[str, Any]:
        specialist_tools = self._filter_tools_for_specialist(base_tools, specialist)
        if not specialist_tools:
            return {
                "agent": specialist,
                "error": f"No tools available for {specialist} specialist.",
            }

        prompts = {
            "kb": self.valves.KB_SPECIALIST_SYSTEM_PROMPT,
            "gis": self.valves.GIS_SPECIALIST_SYSTEM_PROMPT,
            "web": self.valves.WEB_SPECIALIST_SYSTEM_PROMPT,
        }
        prompt = prompts.get(specialist, self.valves.SYSTEM_PROMPT)
        shared_sources = parent_extra_params.setdefault("__tool_sources__", [])
        child_extra = dict(parent_extra_params)
        child_extra["__tool_sources__"] = shared_sources
        child_extra["__tool_aliases__"] = self._build_tool_aliases(specialist_tools)
        for key in [
            "__force_final_after_tools__",
            "__kb_query_gate_count__",
            "__kb_file_search_gate_count__",
            "__kb_semantic_query_total__",
            "__kb_semantic_query_counts_by_scope__",
        ]:
            child_extra.pop(key, None)
        child_extra["__kb_discovery_seen__"] = False
        child_extra["__kb_base_discovery_seen__"] = False
        child_extra["__kb_file_discovery_seen__"] = False

        user_content = (
            f"Task:\n{task}\n\n"
            f"Constraints:\n{constraints or 'No additional constraints.'}\n\n"
            f"Expected output:\n{expected_output or 'Return structured evidence, gaps, and concise findings. Do not write the final user-facing essay unless asked.'}"
        )
        await self._emit(
            event_emitter,
            f"🤖 Running {specialist}_agent with {len(specialist_tools)} tool(s)",
            done=False,
        )
        result = await self._run_native_tool_loop(
            messages=[{"role": "user", "content": user_content}],
            tools_dict=specialist_tools,
            extra_params=child_extra,
            event_emitter=event_emitter,
            system_prompt=prompt,
            max_iterations=int(getattr(self.valves, "SPECIALIST_MAX_ITERATIONS", 6)),
        )
        result_text = await self._agent_result_to_text(result)
        return {
            "agent": specialist,
            "tools_available": len(specialist_tools),
            "result": result_text,
        }

    async def _agent_result_to_text(self, result: Any) -> str:
        if isinstance(result, dict) and result.get("kind") == "final_request":
            return await self._final_without_tools(result.get("messages") or [])
        return self._stringify(result)

    # ------------------------- REST helpers -------------------------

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
            ctype = resp.headers.get("content-type", "")
            if (
                "application/json" not in ctype
                and resp.text.lstrip().lower().startswith("<!doctype html")
            ):
                raise RuntimeError(f"OWUI endpoint returned HTML, not JSON: {url}")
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
            "note": "Server-side GIS search unavailable; used /list_projects and generic token filtering. If matched_projects is empty, inspect available_projects.",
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
            "note": "Server-side layer search unavailable; used list_layers and generic token filtering. If matched_layers is empty, inspect available_layers.",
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

    # ------------------------- OpenAI calls -------------------------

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
        headers = {"Content-Type": "application/json"}
        if self.valves.LLM_API_KEY:
            headers["Authorization"] = f"Bearer {self.valves.LLM_API_KEY}"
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
                f"{base}/chat/completions", headers=headers, json=payload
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
        headers = {"Content-Type": "application/json"}
        if self.valves.LLM_API_KEY:
            headers["Authorization"] = f"Bearer {self.valves.LLM_API_KEY}"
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
                "POST", f"{base}/chat/completions", headers=headers, json=payload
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

    async def _final_without_tools(self, messages: list[dict[str, Any]]) -> str:
        msgs = [
            *messages,
            {
                "role": "user",
                "content": "Provide the final answer now. Do not call tools and do not output tool markup.",
            },
        ]
        response = await self._external_chat_completion(
            messages=msgs,
            tools_param=None,
            use_tools=False,
            max_tokens=self.valves.FINAL_MAX_TOKENS,
        )
        return (
            self._first_message_from_completion(response).get("content") or ""
        ).strip()

    async def _final_without_tools_stream(self, messages: list[dict[str, Any]]):
        msgs = [
            *messages,
            {
                "role": "user",
                "content": "Provide the final answer now. Do not call tools and do not output tool markup.",
            },
        ]
        async for chunk in self._external_chat_completion_stream(
            messages=msgs, max_tokens=self.valves.FINAL_MAX_TOKENS
        ):
            yield chunk

    # ------------------------- Message/tool utils -------------------------

    def _build_agent_messages(
        self, messages: list[dict[str, Any]], system_prompt: Optional[str] = None
    ) -> list[dict[str, Any]]:
        return [
            {"role": "system", "content": system_prompt or self.valves.SYSTEM_PROMPT},
            *self._strip_tool_messages(messages),
        ]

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
        for name, tool in (tools_dict or {}).items():
            spec = tool.get("spec") if isinstance(tool, dict) else None
            if not isinstance(spec, dict):
                continue
            params = spec.get("parameters") or {"type": "object", "properties": {}}
            exposed_name = str(spec.get("name") or name)
            description = str(spec.get("description") or name)
            if self._is_kb_query_tool_name(exposed_name):
                description = (
                    description
                    + " IMPORTANT: before using this tool, first discover the relevant knowledge base/files with list/search knowledge tools. Avoid unscoped all-database queries; pass knowledge_id/collection_id/database_id/file_id/document_id if the schema supports it, and start with count 3-5."
                )
            elif self._is_kb_discovery_tool_name(exposed_name):
                description = (
                    description
                    + " Use this before query_knowledge_files to narrow the database, knowledge base, collection, or file set."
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
            int(getattr(self.valves, "TOOL_RESULT_MAX_CHARS", 30000)),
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
        return (
            q in {"title", "generate title"}
            or "generate" in q
            and "title" in q
            and len(q) < 120
        )

    # ------------------------- Sources/citations -------------------------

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
        if not candidates and self._is_content_evidence_tool(tool_name) and text:
            bucket.append(
                {
                    "tool": tool_name,
                    "title": tool_name
                    + (f" — {truncate_text(query, 80)}" if query else ""),
                    "snippet": truncate_text(text, 400),
                    "url": "",
                    "query": query,
                }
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
            # Web results sometimes arrive as a JSON string with title/link/snippet.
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
            "title": truncate_text(title, 160),
            "url": url,
            "snippet": truncate_text(snippet, 500),
            "query": query,
        }

    def _prepare_sources(
        self, sources: list[dict[str, Any]], query: str = ""
    ) -> list[dict[str, Any]]:
        cleaned = []
        for src in sources or []:
            snippet = re.sub(r"\s+", " ", str(src.get("snippet") or "")).strip()
            if not snippet or snippet in {"[]", "{}", "null", "None"}:
                continue
            if len(snippet) < int(getattr(self.valves, "SOURCE_MIN_SNIPPET_CHARS", 40)):
                continue
            if str(src.get("title") or "").strip().lower() == snippet.lower():
                continue
            if str(src.get("tool", "")).lower().startswith("search_knowledge_bases"):
                continue
            cleaned.append(dict(src, snippet=snippet))
        # Drop KB metadata if real file/chunk evidence exists.
        has_content = any(
            "knowledge_files" in str(s.get("tool", "")).lower()
            or "view_" in str(s.get("tool", "")).lower()
            for s in cleaned
        )
        if has_content:
            cleaned = [
                s
                for s in cleaned
                if "knowledge_bases" not in str(s.get("tool", "")).lower()
            ]
        seen = set()
        out = []
        for s in cleaned:
            key = (
                str(s.get("url") or "").lower(),
                str(s.get("title") or "").lower(),
                str(s.get("snippet") or "")[:220].lower(),
            )
            if key in seen:
                continue
            seen.add(key)
            s["ref_id"] = len(out) + 1
            out.append(s)
            if len(out) >= int(getattr(self.valves, "SOURCE_MAX_ITEMS", 10)):
                break
        return out

    def _inject_citation_context(
        self, messages: list[dict[str, Any]], sources: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        if not sources:
            return messages
        lines = [
            "Use these citation numbers for inline citations. Cite only claims supported by snippets. Do not create a Sources section."
        ]
        for s in sources:
            line = f"[{s['ref_id']}] {s.get('title','Source')}"
            if s.get("snippet"):
                line += " — " + truncate_text(s.get("snippet"), 360)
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
        for k in ["query", "q", "search_query", "text", "prompt"]:
            if k in (args or {}):
                return str(args.get(k) or "")
        return ""

    # ------------------------- fallback/MCP placeholders -------------------------

    async def _load_mcp_tools(self, event_emitter=None) -> dict[str, dict[str, Any]]:
        return {}

    def _make_fallback_web_tool(self) -> dict[str, Any]:
        async def fallback_web_search(
            query: str, count: int = 5, __user__: Optional[dict[str, Any]] = None
        ):
            return {
                "results": await self._rest_web_agent(
                    query, self._rest_resolve_token(__user__), None
                )
            }

        return {
            "spec": {
                "name": "fallback_web_search",
                "description": "Fallback web search via OpenWebUI REST endpoint.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string"},
                        "count": {"type": "integer", "default": 5},
                    },
                    "required": ["query"],
                },
            },
            "callable": fallback_web_search,
        }

    def _make_fallback_gis_rest_tools(self) -> dict[str, Any]:
        tools = self._make_rest_agent_tools()
        return {k: v for k, v in tools.items() if k.startswith("gis_")}

    def _is_gis_tool_name(self, name: str) -> bool:
        n = str(name or "").lower()
        return any(
            k in n
            for k in ["gis", "arcgis", "map", "layer", "project", "datacube", "mcp"]
        )

    def _user_obj(self, user: Optional[dict[str, Any]]) -> Any:
        if not isinstance(user, dict):
            return user
        try:
            from types import SimpleNamespace

            return SimpleNamespace(**user)
        except Exception:
            return user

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
        if not getattr(self.valves, "DEBUG_PRINTS", True):
            return
        try:
            print(
                f"[pipeline-debug][{time.strftime('%Y-%m-%d %H:%M:%S')}] {label}: {self._stringify(value) if value is not None else ''}"
            )
        except Exception:
            pass


class Function(Pipe):
    pass
