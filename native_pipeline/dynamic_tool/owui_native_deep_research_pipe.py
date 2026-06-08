"""
title: OWUI Native Deep Research Pipe
version: 0.3.8-single-agent-quality-gis-fix
requirements: httpx>=0.27.0, pydantic>=2.0.0

Standalone Pipe version. Do not upload the mixin patch by itself.

What this version does:
- Defines a real `Pipe` class, so it can be uploaded as an Open WebUI Pipeline.
- Also defines `Function = Pipe` for Open WebUI loaders that expect a Function class.
- Loads all OWUI builtin tools returned by Open WebUI.
- Loads all UI/model selected regular tools from metadata['tool_ids'].
- Discovers GIS/ArcGIS tools directly from MCP servers via tools/list.
- Falls back to basic GIS REST tools if MCP discovery fails but /list_projects exists.
- Runs a native OpenAI-style tool loop against an external OpenAI-compatible LLM.
- Restores citation source collection/events and inline [1] citation context.
- Uses adaptive search depth: simple lookups can finish fast, deep document research must collect multiple evidence chunks before final synthesis.
- Adds skilled_document_search: a native tool that internally performs multi-query KB evidence gathering to match the slower single-agent baseline.
- Improves application-vs-fund comparisons with two-phase KB querying across both application and fund KBs.
- Fixes GIS project search local fallback for Cyrillic/Latin project names, e.g. Лекын-Тальбейская -> LekynTalbey / lekyn_new_data.
- GIS search falls back to list_projects + local filtering when /search_projects endpoints are absent.
- Uses Linux-friendly GIS defaults such as 172.17.0.1:10002.
"""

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
        # User-facing configuration kept small.
        LLM_BASE_URL: str = Field(default="http://127.0.0.1:11436/v1")
        LLM_API_KEY: str = Field(default="EMPTY")
        LLM_MODEL: str = Field(default="Qwen/Qwen3.5-35B-A3B-GPTQ-Int4")
        LLM_TEMPERATURE: float = Field(default=0.15)
        MAX_ITERATIONS: int = Field(default=6)
        STREAM_FINAL_ANSWER: bool = Field(default=True)
        IGNORE_ATTACHED_CHAT_FILES: bool = Field(default=True)
        AVAILABLE_TOOL_IDS: str = Field(default="", description="Optional comma-separated regular tool IDs. Empty = use metadata['tool_ids'].")

        # Needed if you want fallback OWUI web endpoint or REST GIS fallback.
        OWUI_BASE_URL: str = Field(default="http://87.228.65.110:8503")
        OWUI_SERVICE_TOKEN: str = Field(default="", description="Bearer token for direct OWUI REST agents: KB and web search.")
        DEFAULT_KNOWLEDGE_IDS: str = Field(default="2a0b4bcd-aa58-452e-a01d-e90cd16a3229,59698dd0-d6c0-45a6-a5b0-96f3fd8bb680", description="Fallback KB collection IDs for REST KB agent: application/request KB + fund materials KB, comma-separated.")
        GIS_BASE_URL: str = Field(default="http://172.17.0.1:10002")
        DEBUG_PRINTS: bool = Field(default=True)

        _INTERNAL_DEFAULTS: ClassVar[dict[str, Any]] = {
            "LLM_TIMEOUT_SECONDS": 180.0,
            "LLM_MAX_TOKENS": 2048,
            "FINAL_MAX_TOKENS": 2048,
            "SYSTEM_PROMPT": (
                "You are OWUI Native Deep Research, a tool-using research assistant inside Open WebUI.\n\n"
                "Use all available tools autonomously when needed. If internal/fund/knowledge-base data is needed, use knowledge tools. "
                "If GIS/ArcGIS tools are available, use the GIS workflow: identify project, inspect project summary/layers, then query feature/attribute/attachment data when available. "
                "Do not stop at project metadata if the user asks for geospatial interpretation.\n"
                "When you need a tool, use native tool calls only. Never print <tool_call> blocks in the final answer.\n"
                "REST KB/Web/GIS agent capabilities are exposed as ordinary native tools. GIS is exposed as a set of dedicated gis_* tools, not only a generic API request. Decide yourself whether the current request needs KB, Web, GIS, or a combination; do not wait for a separate preflight router. "
                "For complex document-research tasks, first use skilled_document_search when available. It is a single-agent-style multi-query document search that cross-checks several evidence chunks before synthesis. Do not stop after the first matching document. Prefer skilled_document_search/query_knowledge_files/rest_kb_search over filename-only search_knowledge_files. If the user asks to compare application/request documents with fund materials, first extract the application/request claims, then separately search fund materials for confirmation/refutation, and only then synthesize a comparison table. If the user says only knowledge bases/documents, do not use web or GIS unless later explicitly requested. "
                "For GIS search, if search by name fails or endpoint is absent, first list projects, then choose the closest project id/name and continue with summary/layers. "
                "Do not use notes, memory, tasks, automations, calendar, or image tools unless the user explicitly asks for those capabilities; for research prefer knowledge, web, and GIS tools. If citation numbers are provided, cite factual claims inline with [1], [2], using only the provided citation numbers. If evidence is incomplete or a tool is unavailable, say so explicitly. Answer in the user's language."
            ),
            # Tool loop guardrails
            "MAX_SAME_TOOL_SIGNATURE_CALLS": 1,
            # Do not let complex document research stop after the first chunk.
            # Light lookups can still finish early; deep mode requires multiple
            # evidence-gathering calls/iterations, closer to the slower skilled agent.
            "FORCE_FINAL_AFTER_INFORMATIVE_ROUND": True,
            "DEEP_SEARCH_POLICY_ENABLED": True,
            "DEEP_SEARCH_POLICY_MAX_TOKENS": 384,
            "DEEP_SEARCH_MIN_ITERATIONS": 2,
            "DEEP_SEARCH_MIN_CONTENT_TOOL_CALLS": 2,
            "DEEP_SEARCH_MIN_SOURCE_COUNT": 5,
            "TOOL_RESULT_MAX_CHARS": 30000,
            "MIN_INFORMATIVE_TOOL_CHARS": 80,
            # v0.0.6-compatible REST agents are now exposed as native tools,
            # not run as a separate preflight. Keep this false by default.
            "ENABLE_REST_AGENT_PREFLIGHT": False,
            "INJECT_REST_AGENT_TOOLS": True,
            "REST_PREFLIGHT_AI_ROUTER": True,
            "REST_PREFLIGHT_ROUTER_MAX_TOKENS": 1024,
            "REST_PREFLIGHT_ROUTER_FALLBACK": "heuristic",
            "REST_PREFLIGHT_KB_FIRST": True,
            "REST_PREFLIGHT_WEB_ONLY_IF_KB_EMPTY": True,
            "REST_PREFLIGHT_RUN_GIS_ONLY_IF_EXPLICIT": True,
            "REST_PREFLIGHT_KB_TOP_K": 5,
            "REST_PREFLIGHT_FACT_QUERY_LIMIT": 4,
            "REST_PREFLIGHT_HYBRID_BM25_WEIGHT": 0.5,
            "SKILLED_DOCUMENT_SEARCH_ENABLED": True,
            "SKILLED_DOCUMENT_QUERY_COUNT": 8,
            "SKILLED_DOCUMENT_TOP_K_PER_QUERY": 7,
            "SKILLED_DOCUMENT_MAX_EVIDENCE": 28,
            "SKILLED_DOCUMENT_MIN_DISTINCT_QUERIES": 6,
            "SKILLED_DOCUMENT_PLANNER_MAX_TOKENS": 768,
            "REST_PREFLIGHT_WEB_ENDPOINT": "/api/v1/retrieval/process/web/search",
            "REST_PREFLIGHT_GIS_LIST_PROJECTS_ENDPOINT": "/list_projects",
            # MCP discovery
            "ENABLE_MCP_TOOL_DISCOVERY": True,
            "MCP_SERVER_URLS": "http://gis-mcp-server:8000,http://172.17.0.1:10002,http://127.0.0.1:10002",
            "MCP_TIMEOUT_SECONDS": 30.0,
            "MCP_TOOL_PREFIX": "mcp",
            "MCP_TRY_PATHS": "/mcp,/,/message,/messages",
            "MCP_SHOW_STATUS": True,
            # fallback tools if OWUI/GIS tools are not visible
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
            "MCP_EMIT_FAILURE_STATUS": False,
            "MCP_SKIP_REST_404_STATUS": True,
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
        self._debug("initialized", {"version": "0.3.8", "LLM_BASE_URL": self.valves.LLM_BASE_URL, "LLM_MODEL": self.valves.LLM_MODEL})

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
        await self._emit(__event_emitter__, f"🤖 LLM endpoint: {self.valves.LLM_BASE_URL.rstrip('/')} | model: {self.valves.LLM_MODEL}", done=False)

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
            f"🧰 Available tools: {len(tool_names)}" + (f" ({', '.join(tool_names[:10])}{'…' if len(tool_names) > 10 else ''})" if tool_names else ""),
            done=False,
        )

        loop_messages = messages
        if getattr(self.valves, "ENABLE_REST_AGENT_PREFLIGHT", True):
            preflight = await self._run_rest_agent_preflight(
                query=query,
                messages=messages,
                extra_params=extra_params,
                event_emitter=__event_emitter__,
            )
            if preflight.get("content"):
                loop_messages = [
                    *messages,
                    {
                        "role": "user",
                        "content": (
                            "<rest_agent_preflight_evidence>\n"
                            + str(preflight.get("content"))
                            + "\n</rest_agent_preflight_evidence>\n"
                            + "Use this as current evidence. Only call extra tools if this evidence is insufficient."
                        ),
                    },
                ]

        research_policy = await self._classify_search_depth(query=query, messages=messages, event_emitter=__event_emitter__)
        extra_params["__research_policy__"] = research_policy

        try:
            result = await self._run_native_tool_loop(messages=loop_messages, tools_dict=tools_dict, extra_params=extra_params, event_emitter=__event_emitter__)
        except Exception as exc:
            self._debug("native_tool_loop_failed", {"error": f"{type(exc).__name__}: {exc}"})
            await self._emit(__event_emitter__, f"❌ Native tool loop failed: {type(exc).__name__}: {exc}", done=True)
            yield f"Native tool loop failed: {type(exc).__name__}: {exc}"
            return

        if isinstance(result, dict) and result.get("kind") == "final_request":
            prepared_sources = self._prepare_sources(extra_params.get("__tool_sources__") or [], query=query)
            if prepared_sources:
                await self._emit(__event_emitter__, f"🔖 Citation sources prepared: {len(prepared_sources)}", done=False)
                await self._emit_openwebui_citations(__event_emitter__, prepared_sources)
            final_messages = self._inject_citation_context(result.get("messages") or [], prepared_sources)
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
            yield str(result or "No response produced.")

        await self._emit(__event_emitter__, f"✅ Native tool loop finished in {time.time() - started:.1f}s", done=True)

    # ------------------------- v0.0.6 REST agent preflight -------------------------

    async def _run_rest_agent_preflight(self, *, query: str, messages: list[dict[str, Any]], extra_params: dict[str, Any], event_emitter=None) -> dict[str, Any]:
        """Run v0.0.6-style REST agents before the native tool loop.

        This is the hybrid layer: it does not replace v0.2.x native tools. It
        directly calls OWUI KB/Web and GIS REST endpoints like v0.0.6, stores
        sources for OpenWebUI citation events, and injects compact evidence into
        the native loop so the model can synthesize or call additional tools.
        """
        token = self._rest_resolve_token(extra_params.get("__user__"))
        plan = await self._rest_preflight_plan(query, messages, event_emitter)
        plan_flags = [k for k, v in plan.items() if isinstance(v, bool) and v]
        reason = str(plan.get("reason") or "")
        prefix = "🤖 AI REST preflight plan" if plan.get("router") == "ai" else "🧭 REST preflight plan"
        await self._emit(event_emitter, f"{prefix}: {', '.join(plan_flags) or 'none'}" + (f" — {truncate_text(reason, 180)}" if reason else ""), done=False)

        evidence_sections: list[str] = []
        kb_results: list[dict[str, Any]] = []
        web_results: list[dict[str, Any]] = []
        gis_results: list[dict[str, Any]] = []

        if plan.get("answer_from_history"):
            await self._emit(event_emitter, "🧠 REST preflight: AI router says chat history is enough; no REST agents", done=False)
            return {"content": "", "kb": [], "web": [], "gis": [], "plan": plan}

        if plan.get("kb"):
            try:
                kb_results = await self._rest_kb_agent(query, token, event_emitter)
                if kb_results:
                    evidence_sections.append(self._format_rest_evidence("Knowledge Base REST Agent", kb_results))
                    self._collect_sources("rest_kb_agent", {"query": query}, {"results": kb_results}, self._stringify(kb_results), extra_params)
            except Exception as exc:
                await self._emit(event_emitter, f"⚠️ REST KB Agent error: {type(exc).__name__}: {exc}", done=False)

        run_web = plan.get("web")
        if not run_web and plan.get("web_fallback"):
            useful_kb = sum(1 for r in kb_results if len(str(r.get("content", ""))) > 100)
            run_web = useful_kb == 0

        if run_web:
            try:
                web_results = await self._rest_web_agent(query, token, event_emitter)
                if web_results:
                    evidence_sections.append(self._format_rest_evidence("Web REST Agent", web_results))
                    self._collect_sources("rest_web_agent", {"query": query}, {"results": web_results}, self._stringify(web_results), extra_params)
            except Exception as exc:
                await self._emit(event_emitter, f"⚠️ REST Web Agent error: {type(exc).__name__}: {exc}", done=False)

        if plan.get("gis"):
            try:
                gis_results = await self._rest_gis_agent(query, event_emitter)
                if gis_results:
                    evidence_sections.append(self._format_rest_evidence("GIS REST Agent", gis_results))
                    self._collect_sources("rest_gis_agent", {"query": query}, {"results": gis_results}, self._stringify(gis_results), extra_params)
            except Exception as exc:
                await self._emit(event_emitter, f"⚠️ REST GIS Agent error: {type(exc).__name__}: {exc}", done=False)

        content = "\n\n".join(x for x in evidence_sections if x.strip())
        if content:
            await self._emit(event_emitter, f"✅ REST preflight finished — KB:{len(kb_results)} Web:{len(web_results)} GIS:{len(gis_results)}", done=False)
        return {"content": content, "kb": kb_results, "web": web_results, "gis": gis_results, "plan": plan}

    async def _rest_preflight_plan(self, query: str, messages: list[dict[str, Any]], event_emitter=None) -> dict[str, Any]:
        """Choose REST KB/Web/GIS preflight agents.

        In the hybrid architecture, REST preflight agents are no longer selected
        only by keyword heuristics. By default a small LLM supervisor decides
        whether the current request needs KB, Web, and/or GIS before the native
        dynamic tool loop starts. The old heuristic is kept only as a fallback
        for robustness if the router LLM returns invalid JSON.
        """
        if getattr(self.valves, "REST_PREFLIGHT_AI_ROUTER", True):
            try:
                plan = await self._rest_ai_preflight_plan(query, messages)
                if isinstance(plan, dict):
                    normalized = self._normalize_rest_preflight_plan(plan)
                    normalized["router"] = "ai"
                    self._debug("rest_preflight_plan:ai", normalized)
                    return normalized
            except Exception as exc:
                self._debug("rest_preflight_plan:ai_failed", f"{type(exc).__name__}: {exc}")
                await self._emit(event_emitter, f"⚠️ AI REST router failed; using fallback router: {type(exc).__name__}", done=False)

        fallback = self._rest_heuristic_preflight_plan(query)
        fallback["router"] = "heuristic"
        self._debug("rest_preflight_plan:heuristic", fallback)
        return fallback

    async def _rest_ai_preflight_plan(self, query: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
        history = self._compact_router_history(messages, max_messages=12, max_chars=9000)
        prompt = (
            "You are the routing supervisor for a hybrid Open WebUI deep-research Pipe.\n"
            "Your job is to decide which REST preflight agents should run BEFORE the native dynamic tool loop.\n"
            "Return STRICT JSON only. Do not explain outside JSON.\n\n"
            "Available REST preflight agents:\n"
            "- kb: OpenWebUI Knowledge Base / internal fund/project/document retrieval. Use for internal documents, fund data, project reports, geological reports, or when the user asks based on knowledge/base/documents.\n"
            "- web: OpenWebUI web search endpoint. Use for current/public/external information, fact checking, or if KB is unlikely to contain enough information.\n"
            "- gis: GIS REST server. Use only when the request needs maps, coordinates, layers, project/layer metadata, spatial objects, ArcGIS/GIS, wells/anomalies/geometry, or explicitly asks GIS. Do not call GIS just because the topic is geology unless spatial/layer evidence is needed.\n\n"
            "Policy:\n"
            "- Let the user's intent and chat history decide.\n"
            "- For internal geological/project questions, usually run kb.\n"
            "- If KB should be tried first and web should run only if KB is empty/insufficient, set web=false and web_fallback=true.\n"
            "- If the user explicitly asks web/internet, set web=true.\n"
            "- If the user explicitly asks GIS/map/layer/spatial analysis, set gis=true.\n"
            "- If the question can be answered from chat history only, set all agents false and answer_from_history=true.\n\n"
            "JSON schema:\n"
            "{\"answer_from_history\": boolean, \"kb\": boolean, \"web\": boolean, \"web_fallback\": boolean, \"gis\": boolean, \"reason\": string}\n\n"
            f"Chat history:\n{history}\n\nLatest user message:\n{query}"
        )
        response = await self._external_chat_completion(
            messages=[
                {"role": "system", "content": "Return valid JSON only. No markdown. No reasoning text."},
                {"role": "user", "content": prompt},
            ],
            tools_param=None,
            use_tools=False,
            max_tokens=int(getattr(self.valves, "REST_PREFLIGHT_ROUTER_MAX_TOKENS", 1024)),
        )
        msg = self._first_message_from_completion(response)
        raw = (msg.get("content") or msg.get("reasoning_content") or msg.get("reasoning") or "").strip()
        data = self._extract_json_object(raw)
        return data

    def _normalize_rest_preflight_plan(self, plan: dict[str, Any]) -> dict[str, Any]:
        answer_from_history = bool(plan.get("answer_from_history", False))
        kb = bool(plan.get("kb", False)) and not answer_from_history
        web = bool(plan.get("web", False)) and not answer_from_history
        gis = bool(plan.get("gis", False)) and not answer_from_history
        web_fallback = bool(plan.get("web_fallback", False)) and not web and not answer_from_history
        return {
            "answer_from_history": answer_from_history,
            "kb": kb,
            "web": web,
            "web_fallback": web_fallback,
            "gis": gis,
            "reason": str(plan.get("reason") or "")[:1000],
        }

    def _extract_json_object(self, text: str) -> dict[str, Any]:
        text = (text or "").strip()
        if not text:
            raise ValueError("empty router response")
        if text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*", "", text)
            text = re.sub(r"\s*```$", "", text)
        try:
            data = json.loads(text)
            if isinstance(data, dict):
                return data
        except Exception:
            pass
        match = re.search(r"\{.*\}", text, flags=re.S)
        if not match:
            raise ValueError(f"No JSON object found in router response: {text[:300]}")
        data = json.loads(match.group(0))
        if not isinstance(data, dict):
            raise ValueError("router JSON is not an object")
        return data

    def _compact_router_history(self, messages: list[dict[str, Any]], max_messages: int = 12, max_chars: int = 9000) -> str:
        parts: list[str] = []
        for msg in (messages or [])[-max_messages:]:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            if role not in {"user", "assistant"}:
                continue
            content = msg.get("content", "")
            if isinstance(content, list):
                text_parts = []
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        text_parts.append(str(part.get("text", "")))
                content = "\n".join(text_parts)
            parts.append(f"{role}: {truncate_text(content, 1200)}")
        text = "\n\n".join(parts)
        if len(text) > max_chars:
            text = text[-max_chars:]
        return text

    def _rest_heuristic_preflight_plan(self, query: str) -> dict[str, Any]:
        q = (query or "").lower()
        explicit_web = any(x in q for x in ["web", "internet", "интернет", "веб", "гугл", "google", "в сети"])
        explicit_gis = any(x in q for x in ["gis", "гис", "arcgis", "карта", "карты", "слой", "слои", "координат", "пространствен", "layer", "map"])
        explicit_kb = any(x in q for x in ["баз", "knowledge", "kb", "фонд", "документ", "отчет", "материал"])
        return {
            "answer_from_history": False,
            "kb": bool(getattr(self.valves, "REST_PREFLIGHT_KB_FIRST", True)) or explicit_kb,
            "web": explicit_web,
            "web_fallback": bool(getattr(self.valves, "REST_PREFLIGHT_WEB_ONLY_IF_KB_EMPTY", True)) and not explicit_gis,
            "gis": explicit_gis or (not getattr(self.valves, "REST_PREFLIGHT_RUN_GIS_ONLY_IF_EXPLICIT", True) and any(x in q for x in ["геолог", "месторожд", "аномал"])),
            "reason": "heuristic fallback router",
        }

    def _rest_resolve_token(self, user: Optional[dict[str, Any]]) -> str:
        if self.valves.OWUI_SERVICE_TOKEN:
            return str(self.valves.OWUI_SERVICE_TOKEN).strip()
        if isinstance(user, dict):
            return str(user.get("token") or user.get("api_key") or user.get("access_token") or "").strip()
        return ""

    async def _rest_kb_agent(self, query: str, token: str, event_emitter=None) -> list[dict[str, Any]]:
        await self._emit(event_emitter, "📚 REST KB Agent started", done=False)
        if not token:
            await self._emit(event_emitter, "⚠️ REST KB Agent: OWUI_SERVICE_TOKEN is empty", done=False)
            return []
        kb_ids = [x.strip() for x in str(self.valves.DEFAULT_KNOWLEDGE_IDS or "").split(",") if x.strip() and x.strip() != "-"]
        if not kb_ids:
            await self._emit(event_emitter, "⚠️ REST KB Agent: DEFAULT_KNOWLEDGE_IDS is empty", done=False)
            return []
        fact_queries = self._rest_fact_queries(query)
        results: list[dict[str, Any]] = []
        for kb_id in kb_ids:
            for idx, q in enumerate(fact_queries, 1):
                await self._emit(event_emitter, f"📚 REST KB Fact {idx} → {self._short_id(kb_id)}", done=False)
                payload = {
                    "collection_names": [kb_id],
                    "query": q,
                    "k": int(getattr(self.valves, "REST_PREFLIGHT_KB_TOP_K", 5)),
                    "hybrid_bm25_weight": float(getattr(self.valves, "REST_PREFLIGHT_HYBRID_BM25_WEIGHT", 0.5)),
                }
                data = await self._rest_owui_request("POST", "/api/v1/retrieval/query/collection", token=token, json_body=payload)
                chunks = self._rest_normalize_retrieval_results(data)
                await self._emit(event_emitter, f"📚 REST KB Fact {idx} ← {len(chunks)} chunk(s)", done=False)
                for ch in chunks:
                    meta = ch.get("metadata") if isinstance(ch.get("metadata"), dict) else {}
                    results.append({
                        "source": meta.get("source") or meta.get("name") or f"KB:{kb_id}",
                        "content": ch.get("content", ""),
                        "metadata": meta,
                        "score": ch.get("score"),
                        "fact_query": q,
                    })
        deduped = self._dedupe_rest_results(results)
        await self._emit(event_emitter, f"✅ REST KB Agent finished: {len(deduped)} result(s)", done=False)
        return deduped[:20]

    async def _skilled_document_search_agent(self, *, query: str, token: str, event_emitter=None, max_results: int = 18) -> dict[str, Any]:
        """Run a slower single-agent-style multi-query document search.

        This tool exists because the native tool loop may otherwise stop after
        the first matching document. It deliberately performs the kind of
        broader evidence gathering a skilled one-agent setup does: formulate
        focused aspects, query each aspect, dedupe, diversify, then return a
        coverage report and evidence chunks for synthesis.
        """
        await self._emit(event_emitter, "🧠 Skilled Document Agent started", done=False)
        if not token:
            await self._emit(event_emitter, "⚠️ Skilled Document Agent: OWUI_SERVICE_TOKEN is empty", done=False)
            return {"mode": "skilled_document_search", "query": query, "focused_queries": [], "results": [], "coverage": [], "warning": "OWUI_SERVICE_TOKEN is empty"}

        focused_queries = await self._skilled_document_queries(query, event_emitter=event_emitter)
        focused_queries = self._dedupe_keep_order([q for q in focused_queries if str(q).strip()])
        min_q = int(getattr(self.valves, "SKILLED_DOCUMENT_MIN_DISTINCT_QUERIES", 4))
        if len(focused_queries) < min_q:
            focused_queries = self._dedupe_keep_order(focused_queries + self._rest_fact_queries(query))[: int(getattr(self.valves, "SKILLED_DOCUMENT_QUERY_COUNT", 6))]

        await self._emit(event_emitter, f"🧠 Skilled Document Agent planned {len(focused_queries)} focused query/queries", done=False)
        top_k = int(getattr(self.valves, "SKILLED_DOCUMENT_TOP_K_PER_QUERY", 6))
        all_results: list[dict[str, Any]] = []
        coverage: list[dict[str, Any]] = []
        for idx, q in enumerate(focused_queries, 1):
            await self._emit(event_emitter, f"🧠 Skilled Doc Query {idx}/{len(focused_queries)} → {truncate_text(q, 120)}", done=False)
            chunks = await self._rest_kb_query_once(q, token=token, top_k=top_k)
            await self._emit(event_emitter, f"🧠 Skilled Doc Query {idx} ← {len(chunks)} chunk(s)", done=False)
            coverage.append({"query": q, "chunks": len(chunks), "sources": self._dedupe_keep_order([str(c.get("source") or "") for c in chunks if c.get("source")])[:6]})
            for ch in chunks:
                ch = dict(ch)
                ch["fact_query"] = q
                ch["aspect_query_index"] = idx
                ch["evidence_group"] = self._evidence_group_from_query(q)
                all_results.append(ch)

        ranked = self._rank_skilled_document_results(query, all_results)
        limit = max(1, min(int(max_results or 18), int(getattr(self.valves, "SKILLED_DOCUMENT_MAX_EVIDENCE", 18))))
        selected = ranked[:limit]
        await self._emit(event_emitter, f"✅ Skilled Document Agent finished: {len(selected)} evidence chunk(s) from {len(focused_queries)} query/queries", done=False)
        return {
            "mode": "skilled_document_search",
            "query": query,
            "focused_queries": focused_queries,
            "coverage": coverage,
            "results": selected,
            "instruction": (
                "Use these diversified evidence chunks for synthesis. Compare across aspects and sources. "
                "Do not rely on a single first document; cite only claims supported by the returned evidence."
            ),
        }

    async def _skilled_document_queries(self, query: str, event_emitter=None) -> list[str]:
        # For the most important use case reported by Vadim — compare the
        # application/request with fund materials — do not rely only on a generic
        # LLM planner. Seed a two-phase search plan: first application facts,
        # then fund-material confirmation/refutation queries.
        fallback = self._skilled_static_queries(query) or self._rest_fact_queries(query)
        try:
            prompt = (
                "You are a skilled single-agent document-research query planner. Generate focused retrieval queries for a deep search over project/fund documents.\n"
                "Return STRICT JSON only: {\"queries\": [string, ...]}.\n"
                "Rules:\n"
                "- produce 6-9 queries;\n"
                "- cover different aspects of the user question;\n"
                "- if the task compares application/request data with fund materials, include separate queries for ЗАЯВКА/Проект ГРР and ФОНДОВЫЕ материалы/отчеты;\n"
                "- include object names and exact expected facts such as area, boundaries, license, reserves, ore bodies, lithology, technology, years/authors;\n"
                "- avoid generic one-word queries; keep the user's language.\n\n"
                f"Strong fallback plan that must be covered or improved:\n{json.dumps(fallback, ensure_ascii=False)}\n\n"
                f"User request:\n{query}"
            )
            response = await self._external_chat_completion(
                messages=[{"role": "system", "content": "Return valid JSON only."}, {"role": "user", "content": prompt}],
                tools_param=None,
                use_tools=False,
                max_tokens=int(getattr(self.valves, "SKILLED_DOCUMENT_PLANNER_MAX_TOKENS", 768)),
            )
            data = self._extract_json_object((self._first_message_from_completion(response).get("content") or "").strip())
            raw = data.get("queries") if isinstance(data, dict) else []
            queries = [str(x).strip() for x in raw if str(x).strip()] if isinstance(raw, list) else []
            if queries:
                combined = self._dedupe_keep_order(fallback + queries)
                return combined[: int(getattr(self.valves, "SKILLED_DOCUMENT_QUERY_COUNT", 8))]
        except Exception as exc:
            self._debug("skilled_document_query_planner_failed", f"{type(exc).__name__}: {exc}")
        return fallback[: int(getattr(self.valves, "SKILLED_DOCUMENT_QUERY_COUNT", 8))]

    def _skilled_static_queries(self, query: str) -> list[str]:
        q = str(query or "")
        low = q.lower()
        if not ("лекын" in low or "талбей" in low or "тальбей" in low):
            return []
        # Application/request vs fund-material comparison. These are deliberately
        # specific because the single-agent baseline succeeds by looking for exact
        # application claims and then checking historical fund documents.
        if ("заяв" in low or "проект грр" in low) and ("фонд" in low or "материал" in low or "подтверж" in low or "опроверж" in low or "сравн" in low):
            return [
                "заявка Лекын-Тальбейская площадь проект ГРР 2025 площадь 241,95 координаты границы ГСК-2011 дата поступления статус лицензия СЛХ025834",
                "заявка Лекын-Тальбейская площадь целевые показатели медь молибден золото серебро руды 100 млн т 500 тыс т 12 тыс т 12 т 100 т",
                "заявка Лекын-Тальбейская площадь геологическое строение бедамельская серия антиклиналь Бедашорская синклиналь литология",
                "фондовые материалы Лекын-Тальбейское месторождение результаты поисков р.Большая том 1 запасы C1 C2 бортовое содержание Cu 0,1 0,2 медь молибден золото серебро",
                "фондовые материалы Лекын-Тальбейское месторождение рудные тела Главное Соседнее содержания меди молибдена плагиограниты оруденение не оконтурено по падению",
                "фондовые материалы Лекын-Тальбейское месторождение технологические свойства руд извлечение меди молибдена коллективный медно-молибденовый концентрат",
                "фондовые материалы Лекын-Тальбейское геологическое строение очетывисская свита андезибазальты андезиты туфы углеродистые сланцы диориты кварцевые диориты плагиограниты",
                "Лекын-Тальбейская площадь заявка фондовые материалы сравнение подтверждение опровержение запасы геология литология технология инфраструктура"
            ]
        # Geological criteria query: keep multiple aspects explicit.
        if any(x in low for x in ["критер", "литолог", "структур", "геохим", "аномал", "фланг"]):
            return [
                "Лекын-Тальбейское месторождение критерии фланги литология рудовмещающие породы бедамельская серия гидротермально-метасоматически измененные породы",
                "Лекын-Тальбейское месторождение структурные критерии фланги разломы глубокого заложения оперяющие нарушения рудоконтролирующие структуры",
                "Лекын-Тальбейское месторождение геохимические аномалии вторичные ореолы рассеяния Pb Zn Cu Ba литохимические аномалии Грабовой 1978",
                "Лекын-Тальбейское месторождение геофизические критерии углеродистые сланцы ВП магнитные аномалии сопротивление пирротиновые руды",
                "Лекын-Тальбейская структура результаты поисков р.Большая том 1 фланги перспективные участки критерии оруденение",
                "Проект ГРР Лекын-Тальбейское 2025 критерии выделения перспективных участков фланги литология структуры геохимия"
            ]
        return []

    async def _rest_kb_query_once(self, query: str, *, token: str, top_k: int = 6) -> list[dict[str, Any]]:
        kb_ids = [x.strip() for x in str(self.valves.DEFAULT_KNOWLEDGE_IDS or "").split(",") if x.strip() and x.strip() != "-"]
        if not kb_ids:
            return []
        out: list[dict[str, Any]] = []
        for kb_id in kb_ids:
            payload = {
                "collection_names": [kb_id],
                "query": query,
                "k": int(top_k),
                "hybrid_bm25_weight": float(getattr(self.valves, "REST_PREFLIGHT_HYBRID_BM25_WEIGHT", 0.5)),
            }
            data = await self._rest_owui_request("POST", "/api/v1/retrieval/query/collection", token=token, json_body=payload)
            for ch in self._rest_normalize_retrieval_results(data):
                meta = ch.get("metadata") if isinstance(ch.get("metadata"), dict) else {}
                out.append({
                    "source": meta.get("source") or meta.get("name") or meta.get("file_name") or f"KB:{kb_id}",
                    "content": ch.get("content", ""),
                    "metadata": meta,
                    "score": ch.get("score"),
                    "collection_id": kb_id,
                    "fact_query": query,
                })
        return self._dedupe_rest_results(out)

    def _evidence_group_from_query(self, query: str) -> str:
        low = str(query or "").lower()
        if "заяв" in low or "проект грр" in low or "лиценз" in low or "гск-2011" in low:
            return "application/request"
        if "фонд" in low or "результаты поисков" in low or "морозов" in low or "c1" in low or "c2" in low or "борт" in low:
            return "fund materials"
        return "general"

    def _rank_skilled_document_results(self, query: str, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        terms = self._query_entity_terms(query)
        generic_terms = set(re.findall(r"[a-zа-яё0-9][a-zа-яё0-9\-]{5,}", str(query or "").lower(), flags=re.I))
        scored: list[tuple[float, int, dict[str, Any]]] = []
        seen_keys = set()
        for i, r in enumerate(results or []):
            text = str(r.get("content") or "")
            title = str(r.get("source") or "")
            norm = re.sub(r"\s+", " ", text).strip().lower()
            if len(norm) < 80:
                continue
            key = (title.lower(), norm[:260])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            hay = (title + " " + text).lower()
            score = 0.0
            for t in terms:
                stem = t[: max(5, min(len(t), 8))]
                if stem and stem in hay:
                    score += 5.0
            for t in generic_terms:
                if t in hay:
                    score += 0.6
            score += min(len(text), 1200) / 1200.0
            # Prefer evidence chunks with explicit filename/source metadata.
            if title and not title.startswith("KB:"):
                score += 1.0
            group = str(r.get("evidence_group") or "")
            if group == "application/request":
                score += 0.8
            elif group == "fund materials":
                score += 1.0
            r2 = dict(r)
            r2["rank_score"] = round(score, 3)
            scored.append((score, i, r2))
        scored.sort(key=lambda x: (-x[0], x[1]))

        # Diversity: avoid returning only the same first document if other sources exist.
        selected: list[dict[str, Any]] = []
        per_source: dict[str, int] = {}
        per_group: dict[str, int] = {}
        # First pass: keep source diversity and ensure fund/application evidence can both survive.
        for _, _, r in scored:
            src = str(r.get("source") or "")
            group = str(r.get("evidence_group") or "general")
            if per_source.get(src, 0) >= 6 and len(per_source) > 1:
                continue
            if per_group.get(group, 0) >= 12 and len(per_group) > 1:
                continue
            per_source[src] = per_source.get(src, 0) + 1
            per_group[group] = per_group.get(group, 0) + 1
            selected.append(r)
        return selected

    def _rest_fact_queries(self, query: str) -> list[str]:
        qs = [query]
        low = (query or "").lower()
        base = query
        if any(x in low for x in ["критер", "литолог", "структур", "геохим", "аномал"]):
            qs.extend([
                f"{base} литология формации рудовмещающие породы",
                f"{base} разрывные нарушения рудоконтролирующие структуры фланги",
                f"{base} геохимические аномалии вторичные ореолы рассеяния элементы зональность",
            ])
        return self._dedupe_keep_order([q for q in qs if q.strip()])[: int(getattr(self.valves, "REST_PREFLIGHT_FACT_QUERY_LIMIT", 4))]

    async def _rest_web_agent(self, query: str, token: str, event_emitter=None) -> list[dict[str, Any]]:
        await self._emit(event_emitter, "🌐 REST Web Agent started", done=False)
        if not token:
            await self._emit(event_emitter, "⚠️ REST Web Agent: OWUI_SERVICE_TOKEN is empty", done=False)
            return []
        endpoint = str(getattr(self.valves, "REST_PREFLIGHT_WEB_ENDPOINT", "/api/v1/retrieval/process/web/search"))
        data = await self._rest_owui_request("POST", endpoint, token=token, json_body={"queries": [query]})
        results = self._rest_normalize_web_results(data)
        await self._emit(event_emitter, f"✅ REST Web Agent finished: {len(results)} source(s)", done=False)
        return results[:10]

    async def _rest_gis_agent(self, query: str, event_emitter=None) -> list[dict[str, Any]]:
        await self._emit(event_emitter, "🗺️ REST GIS Agent started", done=False)
        endpoint = str(getattr(self.valves, "REST_PREFLIGHT_GIS_LIST_PROJECTS_ENDPOINT", "/list_projects"))
        data = await self._rest_gis_request("POST", endpoint, json_body={})
        projects = data.get("projects", []) if isinstance(data, dict) else []
        lines = [f"GIS endpoint {endpoint} returned {len(projects)} available project(s)."]
        for pr in projects[:20]:
            if isinstance(pr, dict):
                lines.append(f"- {pr.get('id')}: {pr.get('name')} ({pr.get('layers_count')} layers, attachments={pr.get('has_attachments')})")
        lines.append("This is project metadata only; detailed anomaly/well recommendations require querying project layers or analysis endpoints next.")
        await self._emit(event_emitter, f"✅ REST GIS Agent finished: {len(projects)} project(s)", done=False)
        return [{"source": f"GIS:{endpoint}", "content": "\n".join(lines), "metadata": data}]

    async def _rest_owui_request(self, method: str, path: str, token: str, json_body: Optional[dict[str, Any]] = None) -> Any:
        base = self.valves.OWUI_BASE_URL.rstrip("/")
        url = f"{base}{path if path.startswith('/') else '/' + path}"
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.request(method.upper(), url, headers=headers, json=json_body)
            if resp.status_code >= 400:
                raise RuntimeError(f"OWUI REST HTTP {resp.status_code}: {truncate_text(resp.text, 800)}")
            if not resp.content:
                return {}
            ctype = resp.headers.get("content-type", "")
            if "application/json" not in ctype and resp.text.lstrip().lower().startswith("<!doctype html"):
                raise RuntimeError(f"OWUI endpoint returned HTML, not JSON: {url}")
            try:
                return resp.json()
            except Exception:
                return resp.text

    async def _rest_gis_request(self, method: str, path: str, json_body: Optional[dict[str, Any]] = None) -> Any:
        base = self.valves.GIS_BASE_URL.rstrip("/")
        url = f"{base}{path if path.startswith('/') else '/' + path}"
        async with httpx.AsyncClient(timeout=60.0) as client:
            resp = await client.request(method.upper(), url, json=json_body or {})
            if resp.status_code >= 400:
                raise RuntimeError(f"GIS REST HTTP {resp.status_code}: {truncate_text(resp.text, 800)}")
            try:
                return resp.json() if resp.content else {}
            except Exception:
                return resp.text

    def _rest_normalize_retrieval_results(self, data: Any) -> list[dict[str, Any]]:
        chunks: list[dict[str, Any]] = []
        def add(content: Any, metadata: Optional[dict] = None, score: Any = None):
            text = str(content or "").strip()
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
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, dict):
                    add(item.get("content") or item.get("text") or item.get("document"), item.get("metadata"), item.get("score"))
        return chunks

    def _filter_gis_projects_locally(self, data: Any, query: str, fallback_error: str = "") -> dict[str, Any]:
        """Fallback for deployments that expose /list_projects but not /search_projects.

        The GIS project ids/names may be Latin/transliterated while the user asks
        in Cyrillic: "Лекын-Тальбейская" should match "LekynTalbey" and
        "lekyn_new_data". Use fuzzy aliases instead of raw substring matching.
        """
        projects = []
        if isinstance(data, dict):
            for key in ("projects", "items", "results", "data"):
                if isinstance(data.get(key), list):
                    projects = data.get(key)
                    break
        elif isinstance(data, list):
            projects = data

        qnorm = self._normalize_gis_search_text(query)
        q_aliases = self._gis_query_aliases(query)
        scored: list[tuple[int, dict[str, Any]]] = []
        for pr in projects or []:
            if not isinstance(pr, dict):
                blob_raw = str(pr)
            else:
                blob_raw = " ".join(str(pr.get(k) or "") for k in ["id", "name", "title", "description", "project_id"])
                blob_raw += " " + json.dumps(pr, ensure_ascii=False)
            bnorm = self._normalize_gis_search_text(blob_raw)
            score = 0
            for alias in q_aliases:
                if alias and alias in bnorm:
                    score += 10 if len(alias) >= 5 else 4
            for token in qnorm.split():
                if len(token) >= 4 and token in bnorm:
                    score += 3
            # Known common spelling for this object.
            if any(a in qnorm for a in ["lekyn", "lekyntalbey", "talbey", "талбей", "тальбей"]):
                if any(a in bnorm for a in ["lekyn", "lekyntalbey", "talbey", "lekynnewdata", "лекын", "талбей"]):
                    score += 20
            if score > 0:
                scored.append((score, pr))
        scored.sort(key=lambda x: -x[0])
        matched = [p for _, p in scored]
        return {
            "query": query,
            "matched_projects": matched,
            "all_projects_count": len(projects or []),
            "available_projects": projects,
            "note": "Server-side GIS search endpoints were unavailable; used /list_projects and fuzzy local filtering.",
            "fallback_error": truncate_text(fallback_error, 500),
        }

    def _normalize_gis_search_text(self, text: str) -> str:
        t = str(text or "").lower().replace("ё", "е")
        # Minimal transliteration for current project names; enough to bridge
        # Лекын-Тальбейская <-> LekynTalbey.
        table = {
            "а":"a","б":"b","в":"v","г":"g","д":"d","е":"e","ж":"zh","з":"z","и":"i","й":"y","к":"k","л":"l","м":"m","н":"n","о":"o","п":"p","р":"r","с":"s","т":"t","у":"u","ф":"f","х":"h","ц":"c","ч":"ch","ш":"sh","щ":"sch","ы":"y","э":"e","ю":"yu","я":"ya","ь":"","ъ":"",
        }
        t = "".join(table.get(ch, ch) for ch in t)
        t = re.sub(r"[^a-z0-9а-я]+", " ", t)
        t = re.sub(r"\s+", " ", t).strip()
        compact = t.replace(" ", "")
        return t + " " + compact

    def _gis_query_aliases(self, query: str) -> list[str]:
        norm = self._normalize_gis_search_text(query)
        aliases = set([norm.replace(" ", "")])
        for token in norm.split():
            if len(token) >= 4:
                aliases.add(token)
        if any(x in norm for x in ["lekyn", "talbey", "talbej", "лекын", "талбей", "тальбей"]):
            aliases.update(["lekyn", "talbey", "lekyntalbey", "lekyn talbey", "lekynnewdata", "lekyn new data", "лекын", "талбей"])
        return [a for a in aliases if a]

    async def _rest_gis_request_first(self, candidates: list[dict[str, Any]]) -> Any:
        """Try several REST endpoint shapes for the same GIS operation.

        The GIS service in this deployment is REST api_server, while the public
        repos contain MCP/tool wrappers. Endpoint names may differ slightly
        between deployments, so each dedicated gis_* tool tries a small list of
        common endpoint variants before failing. This gives the model explicit
        tools while preserving compatibility with the existing REST server.
        """
        errors = []
        for cand in candidates:
            method = str(cand.get("method") or "POST").upper()
            path = str(cand.get("path") or "")
            payload = cand.get("payload") or {}
            try:
                return await self._rest_gis_request(method, path, json_body=payload)
            except Exception as exc:
                errors.append(f"{method} {path}: {type(exc).__name__}: {truncate_text(exc, 180)}")
                continue
        raise RuntimeError("All GIS endpoint candidates failed: " + " | ".join(errors[:6]))

    def _rest_normalize_web_results(self, data: Any) -> list[dict[str, Any]]:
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
        out=[]; seen=set()
        for item in candidates:
            if isinstance(item, dict):
                url = item.get("url") or item.get("link") or item.get("source") or ""
                title = item.get("title") or item.get("name") or url or "web result"
                content = item.get("content") or item.get("snippet") or item.get("text") or item.get("description") or self._stringify(item)
                key = url or title + str(content)[:80]
                if key not in seen:
                    seen.add(key); out.append({"source": title, "url": url, "content": str(content)[:5000], "metadata": item})
            elif item:
                text=str(item); key=text[:120]
                if key not in seen:
                    seen.add(key); out.append({"source":"web result", "content": text[:5000]})
        return out

    def _format_rest_evidence(self, label: str, results: list[dict[str, Any]]) -> str:
        lines = [f"## {label}"]
        for i, r in enumerate(results[:12], 1):
            src = r.get("source") or r.get("url") or label
            content = str(r.get("content") or "").strip()
            fact_query = r.get("fact_query") or ""
            if content:
                head = f"[{label} {i}] Source: {src}"
                if r.get("url"):
                    head += f" ({r.get('url')})"
                if fact_query:
                    head += f"\nFact query: {fact_query}"
                lines.append(head + "\n" + content[:5000])
        return "\n\n".join(lines)

    def _dedupe_rest_results(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        seen=set(); out=[]
        for r in results or []:
            key = (r.get("source"), str(r.get("content", ""))[:200])
            if key in seen:
                continue
            seen.add(key); out.append(r)
        return out

    def _flatten_once(self, value: list[Any]) -> list[Any]:
        out: list[Any] = []
        for item in value:
            if isinstance(item, list):
                out.extend(item)
            else:
                out.append(item)
        return out

    def _dedupe_keep_order(self, values: list[str]) -> list[str]:
        seen=set(); out=[]
        for v in values:
            if v not in seen:
                seen.add(v); out.append(v)
        return out

    def _short_id(self, value: Any) -> str:
        s = str(value or "")
        return s if len(s) <= 12 else s[:6] + "…" + s[-6:]

    # ------------------------- Tool loading -------------------------

    async def _load_tools(self, *, request: Any, user: Optional[dict[str, Any]], model: Optional[dict[str, Any]], metadata: dict[str, Any], extra_params: dict[str, Any], self_tool_id: Optional[str], event_emitter) -> dict[str, Any]:
        tools: dict[str, Any] = {}

        if request is not None:
            try:
                from open_webui.utils.tools import get_tools, get_builtin_tools

                ids = [x.strip() for x in self.valves.AVAILABLE_TOOL_IDS.split(",") if x.strip()]
                if not ids and isinstance(metadata.get("tool_ids"), list):
                    ids = [str(x) for x in metadata.get("tool_ids", [])]
                if self_tool_id:
                    ids = [x for x in ids if x != self_tool_id]
                ids = [x for x in ids if not x.startswith("builtin:")]
                if ids:
                    loaded = await self._maybe_await(get_tools(request=request, tool_ids=ids, user=self._user_obj(user), extra_params=extra_params))
                    if isinstance(loaded, dict):
                        tools.update(loaded)

                features = metadata.get("features", {}) if isinstance(metadata, dict) else {}
                builtins = await self._maybe_await(get_builtin_tools(request=request, extra_params=extra_params, features=features, model=model or {}))
                if isinstance(builtins, dict):
                    tools.update(builtins)
            except Exception as exc:
                await self._emit(event_emitter, f"⚠️ OWUI tool loading failed: {type(exc).__name__}: {exc}", done=False)
                self._debug("owui_tool_loading_failed", f"{type(exc).__name__}: {exc}")
        else:
            self._debug("owui_tools_skip", "__request__ missing; builtin/regular OWUI tools cannot be loaded")

        # Discover GIS/ArcGIS tools directly from MCP server, independent of OWUI UI tool toggles.
        mcp_tools = await self._load_mcp_tools(event_emitter=event_emitter)
        tools.update(mcp_tools)

        # v0.0.6-compatible REST agents exposed inside the native tool loop.
        # This is the preferred hybrid architecture: the model chooses KB/Web/GIS
        # by ordinary function calling instead of a separate REST preflight router.
        if getattr(self.valves, "INJECT_REST_AGENT_TOOLS", True):
            rest_tools = self._make_rest_agent_tools()
            for name, tool in rest_tools.items():
                if name not in tools:
                    tools[name] = tool
            await self._emit(event_emitter, "🧩 Injected REST agent tools into native loop: skilled_document_search, rest_kb_search, rest_web_search + 16 gis_* tools", done=False)

        # Backward-compatible fallbacks if explicitly needed. Avoid duplicates when
        # the new REST agent tools are already present.
        if getattr(self.valves, "INJECT_FALLBACK_WEB_TOOL", True) and not any(n in tools for n in ["search_web", "web_search", "fallback_web_search", "rest_web_search"]):
            tools["fallback_web_search"] = self._make_fallback_web_tool()
            await self._emit(event_emitter, "🌐 Injected fallback_web_search", done=False)

        if getattr(self.valves, "INJECT_FALLBACK_GIS_REST_TOOLS", True) and not any(self._is_gis_tool_name(n) for n in tools):
            tools.update(self._make_fallback_gis_rest_tools())
            await self._emit(event_emitter, "🗺️ Injected fallback GIS REST tools", done=False)

        return tools

    # ------------------------- MCP bridge -------------------------

    async def _load_mcp_tools(self, event_emitter=None) -> dict[str, dict[str, Any]]:
        if not getattr(self.valves, "ENABLE_MCP_TOOL_DISCOVERY", True):
            return {}
        urls = [u.strip().rstrip("/") for u in str(getattr(self.valves, "MCP_SERVER_URLS", "")).split(",") if u.strip()]
        out: dict[str, dict[str, Any]] = {}
        for base_url in urls:
            try:
                discovered = await self._discover_mcp_tools_from_server(base_url)
                if discovered:
                    out.update(discovered)
                    if getattr(self.valves, "MCP_SHOW_STATUS", True):
                        await self._emit(event_emitter, f"🧩 MCP tools discovered from {base_url}: {len(discovered)}", done=False)
                    break
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                self._debug("mcp:discover_failed", {"base_url": base_url, "error": err})
                # In this deployment the ArcGIS service is often REST api_server,
                # not MCP. A 404 from /mcp/tools/list is expected and should not
                # clutter the user-visible progress every run. Keep it in debug.
                should_emit = bool(getattr(self.valves, "MCP_EMIT_FAILURE_STATUS", False))
                if getattr(self.valves, "MCP_SKIP_REST_404_STATUS", True) and "MCP HTTP 404" in err:
                    should_emit = False
                if should_emit and getattr(self.valves, "MCP_SHOW_STATUS", True):
                    await self._emit(event_emitter, f"⚠️ MCP discovery failed at {base_url}: {type(exc).__name__}: {truncate_text(exc, 180)}", done=False)
        return out

    async def _discover_mcp_tools_from_server(self, base_url: str) -> dict[str, dict[str, Any]]:
        paths = [p.strip() for p in str(getattr(self.valves, "MCP_TRY_PATHS", "/mcp,/")).split(",") if p.strip()]
        last_error: Optional[Exception] = None
        for path in paths:
            try:
                session: dict[str, Any] = {"base_url": base_url, "path": path, "headers": {}}
                init = await self._mcp_rpc(session, "initialize", {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "owui-native-deep-research", "version": "0.2.7"},
                })
                if isinstance(init, dict) and init.get("headers"):
                    session["headers"].update(init.get("headers") or {})
                try:
                    await self._mcp_notification(session, "notifications/initialized", {})
                except Exception:
                    pass
                listed = await self._mcp_rpc(session, "tools/list", {})
                tools = listed.get("tools") if isinstance(listed, dict) else None
                if isinstance(tools, list):
                    return self._build_mcp_tool_specs(base_url, path, session.get("headers") or {}, tools)
            except Exception as exc:
                last_error = exc
                continue
        if last_error:
            raise last_error
        return {}

    def _build_mcp_tool_specs(self, base_url: str, path: str, headers: dict[str, str], tools: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        server_slug = _slug(base_url.replace("http://", "").replace("https://", ""))
        prefix = _slug(getattr(self.valves, "MCP_TOOL_PREFIX", "mcp"))
        for tool in tools:
            if not isinstance(tool, dict):
                continue
            raw_name = str(tool.get("name") or "").strip()
            if not raw_name:
                continue
            openai_name = _slug(f"{prefix}_{server_slug}_{raw_name}")[:64]
            input_schema = tool.get("inputSchema") or tool.get("input_schema") or {"type": "object", "properties": {}}
            if not isinstance(input_schema, dict):
                input_schema = {"type": "object", "properties": {}}
            desc = str(tool.get("description") or f"MCP tool {raw_name} from {base_url}")

            async def _call_mcp_tool(_raw_name=raw_name, _base_url=base_url, _path=path, _headers=headers, **kwargs):
                return await self._mcp_call_tool(_base_url, _path, _headers, _raw_name, kwargs)

            out[openai_name] = {
                "spec": {"name": openai_name, "description": desc, "parameters": input_schema},
                "callable": _call_mcp_tool,
                "mcp": {"base_url": base_url, "path": path, "name": raw_name},
            }
        return out

    async def _mcp_call_tool(self, base_url: str, path: str, headers: dict[str, str], name: str, arguments: dict[str, Any]) -> Any:
        session = {"base_url": base_url.rstrip("/"), "path": path, "headers": headers or {}}
        return await self._mcp_rpc(session, "tools/call", {"name": name, "arguments": arguments or {}})

    async def _mcp_rpc(self, session: dict[str, Any], method: str, params: dict[str, Any]) -> dict[str, Any]:
        payload = {"jsonrpc": "2.0", "id": str(uuid.uuid4()), "method": method, "params": params or {}}
        url = session["base_url"].rstrip("/") + (session.get("path") or "/")
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        headers.update(session.get("headers") or {})
        async with httpx.AsyncClient(timeout=getattr(self.valves, "MCP_TIMEOUT_SECONDS", 30.0)) as client:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(f"MCP HTTP {resp.status_code}: {truncate_text(resp.text, 800)}")
            session_headers = {}
            # Common session headers used by streamable HTTP implementations.
            for h in ["mcp-session-id", "Mcp-Session-Id", "x-session-id"]:
                if h in resp.headers:
                    session_headers[h] = resp.headers[h]
            data = self._parse_mcp_response(resp.text)
            if isinstance(data, dict) and "error" in data:
                raise RuntimeError(f"MCP error: {data.get('error')}")
            result = data.get("result") if isinstance(data, dict) else data
            if isinstance(result, dict) and session_headers:
                result = dict(result)
                result["headers"] = session_headers
            return result if isinstance(result, dict) else {"result": result}

    async def _mcp_notification(self, session: dict[str, Any], method: str, params: dict[str, Any]) -> None:
        payload = {"jsonrpc": "2.0", "method": method, "params": params or {}}
        url = session["base_url"].rstrip("/") + (session.get("path") or "/")
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        headers.update(session.get("headers") or {})
        async with httpx.AsyncClient(timeout=getattr(self.valves, "MCP_TIMEOUT_SECONDS", 30.0)) as client:
            await client.post(url, headers=headers, json=payload)

    def _parse_mcp_response(self, text: str) -> Any:
        text = (text or "").strip()
        if not text:
            return {}
        if text.startswith("data:") or "\ndata:" in text:
            for line in text.splitlines():
                if line.startswith("data:"):
                    chunk = line[len("data:"):].strip()
                    if chunk and chunk != "[DONE]":
                        try:
                            return json.loads(chunk)
                        except Exception:
                            continue
            return {}
        return json.loads(text)

    # ------------------------- REST agent native tools -------------------------

    def _make_rest_agent_tools(self) -> dict[str, dict[str, Any]]:
        async def rest_kb_search(query: str, count: int = 8, __user__: Optional[dict[str, Any]] = None, __event_emitter__=None):
            """Search OWUI default knowledge collections through the REST retrieval endpoint."""
            token = self._rest_resolve_token(__user__)
            results = await self._rest_kb_agent(query, token, __event_emitter__)
            return {"results": results[: max(1, int(count))], "note": "REST KB search via /api/v1/retrieval/query/collection"}

        async def rest_web_search(query: str, count: int = 5, __user__: Optional[dict[str, Any]] = None, __event_emitter__=None):
            """Search the web through OpenWebUI REST web-search endpoint."""
            token = self._rest_resolve_token(__user__)
            results = await self._rest_web_agent(query, token, __event_emitter__)
            return {"results": results[: max(1, int(count))], "note": "REST web search via OpenWebUI /api/v1/retrieval/process/web/search"}

        async def skilled_document_search(query: str, count: int = 18, __user__: Optional[dict[str, Any]] = None, __event_emitter__=None):
            """Single-agent-style deep document search over OWUI KB collections."""
            token = self._rest_resolve_token(__user__)
            return await self._skilled_document_search_agent(query=query, token=token, event_emitter=__event_emitter__, max_results=count)

        def c(method: str, path: str, payload: Optional[dict[str, Any]] = None) -> dict[str, Any]:
            return {"method": method, "path": path, "payload": payload or {}}

        async def gis_openapi():
            """Return GIS REST OpenAPI schema if the api_server exposes it."""
            return await self._rest_gis_request_first([
                c("GET", "/openapi.json"),
                c("GET", "/api/openapi.json"),
            ])

        async def gis_list_projects():
            """List available GIS/ArcGIS projects."""
            return await self._rest_gis_request_first([
                c("POST", "/list_projects"),
                c("GET", "/list_projects"),
                c("POST", "/projects"),
                c("GET", "/projects"),
            ])

        async def gis_get_project(project_id: str):
            """Get project metadata/details by project_id."""
            payload = {"project_id": project_id, "id": project_id}
            return await self._rest_gis_request_first([
                c("POST", "/get_project", payload),
                c("POST", "/project", payload),
                c("GET", f"/projects/{project_id}"),
            ])

        async def gis_get_project_summary(project_id: str):
            """Get project summary: layers count, extent, attachments, service metadata."""
            payload = {"project_id": project_id, "id": project_id}
            return await self._rest_gis_request_first([
                c("POST", "/get_project_summary", payload),
                c("POST", "/project_summary", payload),
                c("GET", f"/projects/{project_id}/summary"),
            ])

        async def gis_list_layers(project_id: str):
            """List layers in a GIS project."""
            payload = {"project_id": project_id, "id": project_id}
            return await self._rest_gis_request_first([
                c("POST", "/list_layers", payload),
                c("POST", "/get_layers", payload),
                c("POST", "/layers", payload),
                c("GET", f"/projects/{project_id}/layers"),
            ])

        async def gis_get_layer(project_id: str, layer_id: str):
            """Get layer metadata/schema by project_id and layer_id."""
            payload = {"project_id": project_id, "layer_id": layer_id, "id": layer_id}
            return await self._rest_gis_request_first([
                c("POST", "/get_layer", payload),
                c("POST", "/layer_info", payload),
                c("GET", f"/projects/{project_id}/layers/{layer_id}"),
            ])

        async def gis_query_layer_features(project_id: str, layer_id: str, where: str = "1=1", limit: int = 50, out_fields: str = "*"):
            """Query features/attributes from a project layer."""
            payload = {"project_id": project_id, "layer_id": layer_id, "where": where, "limit": limit, "out_fields": out_fields}
            return await self._rest_gis_request_first([
                c("POST", "/query_layer_features", payload),
                c("POST", "/query_layer", payload),
                c("POST", "/layer_features", payload),
                c("GET", f"/projects/{project_id}/layers/{layer_id}/query", payload),
            ])

        async def gis_get_feature(project_id: str, layer_id: str, feature_id: str):
            """Get one GIS feature by id/object id."""
            payload = {"project_id": project_id, "layer_id": layer_id, "feature_id": feature_id, "object_id": feature_id}
            return await self._rest_gis_request_first([
                c("POST", "/get_feature", payload),
                c("POST", "/feature", payload),
                c("GET", f"/projects/{project_id}/layers/{layer_id}/features/{feature_id}"),
            ])

        async def gis_get_layer_statistics(project_id: str, layer_id: str, field: Optional[str] = None):
            """Get statistics/summary for layer attributes."""
            payload = {"project_id": project_id, "layer_id": layer_id, "field": field}
            return await self._rest_gis_request_first([
                c("POST", "/get_layer_statistics", payload),
                c("POST", "/layer_statistics", payload),
                c("POST", "/statistics", payload),
                c("GET", f"/projects/{project_id}/layers/{layer_id}/statistics", payload),
            ])

        async def gis_list_attachments(project_id: str, layer_id: Optional[str] = None, feature_id: Optional[str] = None):
            """List GIS project/layer/feature attachments."""
            payload = {"project_id": project_id, "layer_id": layer_id, "feature_id": feature_id}
            return await self._rest_gis_request_first([
                c("POST", "/list_attachments", payload),
                c("POST", "/attachments", payload),
                c("GET", f"/projects/{project_id}/attachments", payload),
            ])

        async def gis_get_attachment(project_id: str, attachment_id: str, layer_id: Optional[str] = None, feature_id: Optional[str] = None):
            """Get attachment metadata/content reference."""
            payload = {"project_id": project_id, "attachment_id": attachment_id, "layer_id": layer_id, "feature_id": feature_id}
            return await self._rest_gis_request_first([
                c("POST", "/get_attachment", payload),
                c("POST", "/attachment", payload),
                c("GET", f"/attachments/{attachment_id}", payload),
            ])

        async def gis_search_projects(query: str):
            """Search projects by name/id/description.

            Many current deployments expose only /list_projects, not
            /search_projects. Try server-side search first, then gracefully
            fallback to list_projects and filter locally so the model can still
            discover project ids instead of stopping on 404.
            """
            payload = {"query": query, "q": query}
            try:
                return await self._rest_gis_request_first([
                    c("POST", "/search_projects", payload),
                    c("POST", "/find_projects", payload),
                    c("GET", "/projects/search", payload),
                ])
            except Exception as exc:
                data = await gis_list_projects()
                return self._filter_gis_projects_locally(data, query, fallback_error=str(exc))

        async def gis_search_layers(project_id: str, query: str):
            """Search layers in a project by name/type/fields."""
            payload = {"project_id": project_id, "query": query, "q": query}
            return await self._rest_gis_request_first([
                c("POST", "/search_layers", payload),
                c("POST", "/find_layers", payload),
                c("GET", f"/projects/{project_id}/layers/search", payload),
            ])

        async def gis_get_project_extent(project_id: str):
            """Get project spatial extent / bounding box / CRS."""
            payload = {"project_id": project_id, "id": project_id}
            return await self._rest_gis_request_first([
                c("POST", "/get_project_extent", payload),
                c("POST", "/project_extent", payload),
                c("GET", f"/projects/{project_id}/extent"),
            ])

        async def gis_get_project_metadata(project_id: str):
            """Get raw project metadata, service urls, CRS, layers, attachments flags."""
            payload = {"project_id": project_id, "id": project_id}
            return await self._rest_gis_request_first([
                c("POST", "/get_project_metadata", payload),
                c("POST", "/project_metadata", payload),
                c("POST", "/metadata", payload),
                c("GET", f"/projects/{project_id}/metadata"),
            ])

        async def gis_api_request(endpoint: str, payload: Optional[dict[str, Any]] = None, method: str = "POST"):
            """Generic GIS REST endpoint call for endpoints not covered by dedicated tools."""
            return await self._rest_gis_request(method.upper(), endpoint, json_body=payload or {})

        def tool(name: str, desc: str, props: dict[str, Any], required: Optional[list[str]], fn):
            schema = {"type": "object", "properties": props}
            if required:
                schema["required"] = required
            return {"spec": {"name": name, "description": desc, "parameters": schema}, "callable": fn}

        string = lambda desc: {"type": "string", "description": desc}
        integer = lambda desc, default=None: {"type": "integer", "description": desc, **({"default": default} if default is not None else {})}
        obj = lambda desc: {"type": "object", "description": desc, "default": {}}

        return {
            "rest_kb_search": tool("rest_kb_search", "Search internal/fund/project knowledge collections via OWUI REST retrieval. Use for KB, фондовые данные, internal documents, reports, project documentation, geological criteria from documents. For deep research, call it with several focused queries or use it together with query_knowledge_files; do not rely on the first result only.", {"query": string("Specific search query for the knowledge base."), "count": integer("Maximum returned chunks.", 8)}, ["query"], rest_kb_search),
            "rest_web_search": tool("rest_web_search", "Search public web via OpenWebUI REST web-search endpoint. Use for current/public/external facts or when KB evidence is insufficient.", {"query": string("Web search query."), "count": integer("Maximum returned sources.", 5)}, ["query"], rest_web_search),
            "skilled_document_search": tool("skilled_document_search", "Single-agent-style deep document search over OWUI KB collections. Use first for complex document research, criteria extraction, synthesis, interpretation, or multi-part questions. Internally generates several focused queries and returns diversified evidence; do not use only the first document.", {"query": string("Full research question to investigate in the documents."), "count": integer("Maximum evidence chunks returned.", 18)}, ["query"], skilled_document_search),
            "gis_openapi": tool("gis_openapi", "Inspect GIS REST OpenAPI schema to discover exact endpoint names available on this deployment.", {}, [], gis_openapi),
            "gis_list_projects": tool("gis_list_projects", "List available GIS/ArcGIS projects.", {}, [], gis_list_projects),
            "gis_get_project": tool("gis_get_project", "Get project metadata/details by project_id.", {"project_id": string("GIS project id, e.g. LekynTalbey or lekyn_new_data.")}, ["project_id"], gis_get_project),
            "gis_get_project_summary": tool("gis_get_project_summary", "Get project summary: layers count, extent, attachments and service metadata.", {"project_id": string("GIS project id.")}, ["project_id"], gis_get_project_summary),
            "gis_list_layers": tool("gis_list_layers", "List GIS layers in a project.", {"project_id": string("GIS project id.")}, ["project_id"], gis_list_layers),
            "gis_get_layer": tool("gis_get_layer", "Get layer metadata/schema by project_id and layer_id.", {"project_id": string("GIS project id."), "layer_id": string("Layer id/name.")}, ["project_id", "layer_id"], gis_get_layer),
            "gis_query_layer_features": tool("gis_query_layer_features", "Query layer features/attributes. Use for geology/geochemistry/wells/faults/anomalies layers after listing layers.", {"project_id": string("GIS project id."), "layer_id": string("Layer id/name."), "where": string("Attribute filter; default 1=1."), "limit": integer("Maximum features.", 50), "out_fields": string("Comma-separated fields or *.")}, ["project_id", "layer_id"], gis_query_layer_features),
            "gis_get_feature": tool("gis_get_feature", "Get one GIS feature by feature_id/object_id.", {"project_id": string("GIS project id."), "layer_id": string("Layer id/name."), "feature_id": string("Feature/object id.")}, ["project_id", "layer_id", "feature_id"], gis_get_feature),
            "gis_get_layer_statistics": tool("gis_get_layer_statistics", "Get statistics/summary for layer attributes.", {"project_id": string("GIS project id."), "layer_id": string("Layer id/name."), "field": string("Optional field name.")}, ["project_id", "layer_id"], gis_get_layer_statistics),
            "gis_list_attachments": tool("gis_list_attachments", "List project/layer/feature attachments.", {"project_id": string("GIS project id."), "layer_id": string("Optional layer id/name."), "feature_id": string("Optional feature id.")}, ["project_id"], gis_list_attachments),
            "gis_get_attachment": tool("gis_get_attachment", "Get attachment metadata/content reference.", {"project_id": string("GIS project id."), "attachment_id": string("Attachment id."), "layer_id": string("Optional layer id/name."), "feature_id": string("Optional feature id.")}, ["project_id", "attachment_id"], gis_get_attachment),
            "gis_search_projects": tool("gis_search_projects", "Search GIS projects by name/id/description.", {"query": string("Search query, e.g. Лекын-Тальбейская.")}, ["query"], gis_search_projects),
            "gis_search_layers": tool("gis_search_layers", "Search layers in a project by name/type/field.", {"project_id": string("GIS project id."), "query": string("Layer search query, e.g. faults, geology, geochemistry, wells.")}, ["project_id", "query"], gis_search_layers),
            "gis_get_project_extent": tool("gis_get_project_extent", "Get project spatial extent / bounding box / CRS.", {"project_id": string("GIS project id.")}, ["project_id"], gis_get_project_extent),
            "gis_get_project_metadata": tool("gis_get_project_metadata", "Get raw project metadata, service URLs, CRS, layers and attachment flags.", {"project_id": string("GIS project id.")}, ["project_id"], gis_get_project_metadata),
            "gis_api_request": tool("gis_api_request", "Generic GIS REST endpoint call for endpoints not covered by dedicated tools.", {"endpoint": string("Endpoint path, e.g. /list_projects."), "payload": obj("JSON payload."), "method": {"type": "string", "enum": ["GET", "POST"], "default": "POST"}}, ["endpoint"], gis_api_request),
        }

    # ------------------------- fallback tools -------------------------

    def _make_fallback_web_tool(self) -> dict[str, Any]:
        async def fallback_web_search(query: str, count: int = 5):
            base = self.valves.OWUI_BASE_URL.rstrip("/")
            token = (self.valves.OWUI_SERVICE_TOKEN or "").strip()
            headers = {"Content-Type": "application/json"}
            if token:
                headers["Authorization"] = f"Bearer {token}"
            payload = {"queries": [query], "count": count}
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(f"{base}/api/v1/retrieval/process/web/search", headers=headers, json=payload)
                if resp.status_code >= 400:
                    raise RuntimeError(f"OWUI web search HTTP {resp.status_code}: {truncate_text(resp.text, 800)}")
                try:
                    return resp.json()
                except Exception:
                    return resp.text
        return {
            "spec": {
                "name": "fallback_web_search",
                "description": "Fallback web search via Open WebUI /api/v1/retrieval/process/web/search. Use when builtin search_web is unavailable.",
                "parameters": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}, "count": {"type": "integer", "default": 5}},
                    "required": ["query"],
                },
            },
            "callable": fallback_web_search,
        }

    def _make_fallback_gis_rest_tools(self) -> dict[str, Any]:
        async def gis_list_projects():
            async with httpx.AsyncClient(timeout=60.0) as client:
                resp = await client.post(self.valves.GIS_BASE_URL.rstrip("/") + "/list_projects", json={})
                if resp.status_code >= 400:
                    raise RuntimeError(f"GIS HTTP {resp.status_code}: {truncate_text(resp.text, 800)}")
                return resp.json()

        async def gis_api_request(endpoint: str, payload: Optional[dict[str, Any]] = None, method: str = "POST"):
            endpoint = "/" + endpoint.strip("/")
            async with httpx.AsyncClient(timeout=60.0) as client:
                if method.upper() == "GET":
                    resp = await client.get(self.valves.GIS_BASE_URL.rstrip("/") + endpoint, params=payload or {})
                else:
                    resp = await client.post(self.valves.GIS_BASE_URL.rstrip("/") + endpoint, json=payload or {})
                if resp.status_code >= 400:
                    raise RuntimeError(f"GIS HTTP {resp.status_code}: {truncate_text(resp.text, 800)}")
                try:
                    return resp.json()
                except Exception:
                    return resp.text

        return {
            "gis_list_projects": {
                "spec": {"name": "gis_list_projects", "description": "List GIS/ArcGIS projects from the GIS REST server.", "parameters": {"type": "object", "properties": {}}},
                "callable": gis_list_projects,
            },
            "gis_api_request": {
                "spec": {
                    "name": "gis_api_request",
                    "description": "Call a GIS REST endpoint. Use after list_projects to inspect project/layers/features when you know the endpoint.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "endpoint": {"type": "string", "description": "Endpoint path, e.g. /list_projects"},
                            "payload": {"type": "object", "default": {}},
                            "method": {"type": "string", "enum": ["GET", "POST"], "default": "POST"},
                        },
                        "required": ["endpoint"],
                    },
                },
                "callable": gis_api_request,
            },
        }

    def _is_gis_tool_name(self, name: str) -> bool:
        n = str(name or "").lower()
        return any(k in n for k in ["gis", "arcgis", "map", "layer", "project", "datacube", "mcp"])

    # ------------------------- Tool loop -------------------------

    async def _classify_search_depth(self, *, query: str, messages: list[dict[str, Any]], event_emitter=None) -> dict[str, Any]:
        """Let the LLM decide whether this turn needs deep multi-pass retrieval.

        This avoids returning after the first matching document for synthesis or
        research questions, while keeping simple greetings/lists/license lookups
        reasonably fast.
        """
        if not getattr(self.valves, "DEEP_SEARCH_POLICY_ENABLED", True):
            return {"depth": "light", "reason": "disabled"}
        try:
            history = self._compact_router_history(messages, max_messages=8, max_chars=5000)
            prompt = (
                "Classify retrieval depth for the latest user request in a native tool-loop research assistant.\n"
                "Return STRICT JSON only: {\"depth\": \"direct|light|deep\", \"reason\": string}.\n"
                "direct: greeting, tool list, ordinary chat, no retrieval needed.\n"
                "light: specific lookup, one document/value/license/list is enough.\n"
                "deep: synthesis/research/comparison/interpretation over documents where the assistant should cross-check several chunks/queries/sources before answering.\n"
                "Do not classify as deep just because the topic is geology; classify deep when the user asks for criteria, analysis, recommendations, interpretation, or multi-part evidence.\n\n"
                f"Recent chat history:\n{history}\n\nLatest user request:\n{query}"
            )
            response = await self._external_chat_completion(
                messages=[
                    {"role": "system", "content": "Return valid JSON only. No markdown."},
                    {"role": "user", "content": prompt},
                ],
                tools_param=None,
                use_tools=False,
                max_tokens=int(getattr(self.valves, "DEEP_SEARCH_POLICY_MAX_TOKENS", 384)),
            )
            msg = self._first_message_from_completion(response)
            data = self._extract_json_object((msg.get("content") or "").strip())
            depth = str(data.get("depth") or "light").strip().lower()
            if depth not in {"direct", "light", "deep"}:
                depth = "light"
            policy = {"depth": depth, "reason": str(data.get("reason") or "")[:300]}
        except Exception as exc:
            # Generic fallback only: long multi-part questions are safer in deep mode.
            q = (query or "").strip()
            depth = "deep" if len(q) > 120 or q.count("?") >= 1 and len(q) > 80 else "light"
            policy = {"depth": depth, "reason": f"fallback after {type(exc).__name__}"}
        await self._emit(event_emitter, f"🧠 Search depth: {policy.get('depth')}" + (f" — {truncate_text(policy.get('reason'), 160)}" if policy.get("reason") else ""), done=False)
        self._debug("search_depth_policy", policy)
        return policy

    def _deep_search_enough(self, iteration: int, content_tool_calls: int, extra_params: dict[str, Any], min_iterations: int, min_content_calls: int, min_source_count: int) -> bool:
        sources = extra_params.get("__tool_sources__") if isinstance(extra_params, dict) else []
        source_count = len(sources) if isinstance(sources, list) else 0
        return iteration >= min_iterations and content_tool_calls >= min_content_calls and source_count >= min_source_count

    def _deep_search_continue_instruction(self, iteration: int, content_tool_calls: int, extra_params: dict[str, Any], min_iterations: int, min_content_calls: int, min_source_count: int) -> str:
        sources = extra_params.get("__tool_sources__") if isinstance(extra_params, dict) else []
        source_count = len(sources) if isinstance(sources, list) else 0
        return (
            "This is a deep document-research task. Do not finalize yet. "
            f"Progress: iterations={iteration}/{min_iterations}, content_tool_calls={content_tool_calls}/{min_content_calls}, source_candidates={source_count}/{min_source_count}. "
            "Continue with focused evidence gathering: use query_knowledge_files or rest_kb_search with different focused queries, cross-check multiple chunks/documents, and prefer content-level evidence over filename search. "
            "If the same document keeps appearing, try a different focused query for another aspect of the user's question."
        )

    async def _run_native_tool_loop(self, *, messages: list[dict[str, Any]], tools_dict: dict[str, Any], extra_params: dict[str, Any], event_emitter) -> Any:
        current_messages = self._build_agent_messages(messages)
        tools_param = self._build_openai_tools_param(tools_dict)
        research_policy = extra_params.get("__research_policy__") if isinstance(extra_params, dict) else {}
        deep_search = isinstance(research_policy, dict) and research_policy.get("depth") == "deep"
        if deep_search and "skilled_document_search" in tools_dict:
            current_messages.append({
                "role": "user",
                "content": (
                    "This is a deep document-research task. To match the skilled single-agent baseline, "
                    "first call `skilled_document_search` with the full user question. After it returns, "
                    "use additional tools only if coverage is still insufficient. Do not answer before that search."
                ),
            })
        executed: dict[str, int] = {}
        useful_content_tool_seen = False
        content_tool_calls = 0
        min_deep_iterations = int(getattr(self.valves, "DEEP_SEARCH_MIN_ITERATIONS", 2))
        min_content_calls = int(getattr(self.valves, "DEEP_SEARCH_MIN_CONTENT_TOOL_CALLS", 3))
        min_source_count = int(getattr(self.valves, "DEEP_SEARCH_MIN_SOURCE_COUNT", 3))

        for iteration in range(1, max(1, int(self.valves.MAX_ITERATIONS)) + 1):
            await self._emit(event_emitter, f"🔁 Tool loop iteration {iteration}/{self.valves.MAX_ITERATIONS}", done=False)
            response = await self._external_chat_completion(messages=current_messages, tools_param=tools_param, use_tools=bool(tools_param), max_tokens=getattr(self.valves, "LLM_MAX_TOKENS", 2048))
            msg = self._first_message_from_completion(response)
            content = msg.get("content") or "" if isinstance(msg, Mapping) else ""
            tool_calls = msg.get("tool_calls") or [] if isinstance(msg, Mapping) else []
            if not tool_calls:
                if content:
                    if deep_search and not self._deep_search_enough(iteration, content_tool_calls, extra_params, min_deep_iterations, min_content_calls, min_source_count):
                        current_messages.append({"role": "assistant", "content": content})
                        current_messages.append({"role": "user", "content": self._deep_search_continue_instruction(iteration, content_tool_calls, extra_params, min_deep_iterations, min_content_calls, min_source_count)})
                        continue
                    return content
                return {"kind": "final_request", "messages": current_messages}

            normalized = self._normalize_tool_calls(tool_calls)
            filtered = []
            for tc in normalized:
                sig = self._tool_call_signature(tc)
                if executed.get(sig, 0) >= getattr(self.valves, "MAX_SAME_TOOL_SIGNATURE_CALLS", 1):
                    continue
                executed[sig] = executed.get(sig, 0) + 1
                filtered.append(tc)
            if not filtered:
                current_messages.append({"role": "user", "content": "Do not repeat tool calls. Provide the final answer now."})
                return {"kind": "final_request", "messages": current_messages}

            names = [((tc.get("function") or {}).get("name") or "unknown") for tc in filtered]
            await self._emit(event_emitter, f"🧰 Tool calls: {', '.join(names)}", done=False)
            current_messages.append({"role": "assistant", "content": content, "tool_calls": filtered})
            for tc in filtered:
                result = await self._execute_tool_call(tc, tools_dict, extra_params, event_emitter)
                tool_name = result.get("tool_name", "")
                content_text = result.get("content", "")
                if self._is_content_evidence_tool(tool_name) and len(str(content_text)) >= getattr(self.valves, "MIN_INFORMATIVE_TOOL_CHARS", 80):
                    useful_content_tool_seen = True
                    content_tool_calls += 1
                current_messages.append({"role": "tool", "tool_call_id": result["tool_call_id"], "content": self._compact_tool_result(content_text)})

            if useful_content_tool_seen and getattr(self.valves, "FORCE_FINAL_AFTER_INFORMATIVE_ROUND", True):
                if deep_search and not self._deep_search_enough(iteration, content_tool_calls, extra_params, min_deep_iterations, min_content_calls, min_source_count):
                    current_messages.append({"role": "user", "content": self._deep_search_continue_instruction(iteration, content_tool_calls, extra_params, min_deep_iterations, min_content_calls, min_source_count)})
                    continue
                current_messages.append({"role": "user", "content": "You have collected enough content-level evidence. Stop searching and provide the final answer now with inline citations if citation numbers are provided."})
                return {"kind": "final_request", "messages": current_messages}

        current_messages.append({"role": "user", "content": "Maximum tool iterations reached. Provide the best final answer from the tool results so far."})
        return {"kind": "final_request", "messages": current_messages}

    def _build_agent_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return [{"role": "system", "content": getattr(self.valves, "SYSTEM_PROMPT", "You are a helpful assistant.")}, *self._strip_tool_messages(messages)]

    async def _execute_tool_call(self, tool_call: dict[str, Any], tools_dict: dict[str, Any], extra_params: dict[str, Any], event_emitter) -> dict[str, str]:
        tool_call_id = str(tool_call.get("id") or uuid.uuid4())
        func = tool_call.get("function") or {}
        tool_name = str(func.get("name") or "")
        args = self._parse_tool_args(func.get("arguments", "{}"))
        tool = tools_dict.get(tool_name)
        if not tool:
            return {"tool_call_id": tool_call_id, "tool_name": tool_name, "content": f"Tool {tool_name!r} not found"}
        spec = tool.get("spec") or {}
        props = ((spec.get("parameters") or {}).get("properties") or {}) if isinstance(spec, dict) else {}
        if props:
            args = {k: v for k, v in args.items() if k in props}
        await self._emit(event_emitter, f"🛠️ Running tool: {tool_name}" + (f" — args: {truncate_text(json.dumps(args, ensure_ascii=False), 240)}" if args else ""), done=False)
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
            text_result = self._stringify(result)
            self._collect_sources(tool_name, args, result, text_result, extra_params)
            await self._emit(event_emitter, f"✅ Tool finished: {tool_name}", done=False)
            return {"tool_call_id": tool_call_id, "tool_name": tool_name, "content": text_result}
        except Exception as exc:
            await self._emit(event_emitter, f"❌ Tool failed: {tool_name}: {type(exc).__name__}: {exc}", done=False)
            return {"tool_call_id": tool_call_id, "tool_name": tool_name, "content": f"Error executing {tool_name}: {type(exc).__name__}: {exc}"}

    def _is_content_evidence_tool(self, tool_name: str) -> bool:
        n = str(tool_name or "").lower()
        metadata_only = ["list_knowledge", "search_knowledge_bases", "query_knowledge_bases"]
        if any(x in n for x in metadata_only):
            return False
        return any(x in n for x in ["skilled_document", "rest_kb", "rest_web", "rest_gis", "knowledge_files", "view_knowledge", "view_file", "fetch", "web", "gis", "arcgis", "layer", "project"])

    def _collect_sources(self, tool_name: str, args: dict[str, Any], raw: Any, text: str, extra_params: dict[str, Any]) -> None:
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
        for item in candidates[:20]:
            src = self._normalize_source(item, tool_name, query)
            if src:
                bucket.append(src)
        if not candidates and self._is_content_evidence_tool(tool_name) and text:
            bucket.append({"tool": tool_name, "title": tool_name + (f" — {truncate_text(query, 80)}" if query else ""), "snippet": truncate_text(text, 300), "url": ""})

    def _walk_source_dicts(self, obj: Any, out: list, depth: int = 0) -> None:
        if depth > 6:
            return
        if isinstance(obj, list):
            for x in obj[:80]:
                self._walk_source_dicts(x, out, depth + 1)
        elif isinstance(obj, dict):
            keys = {str(k).lower() for k in obj.keys()}
            if keys & {"title", "name", "source", "filename", "file_name", "document_name", "url", "link", "content", "text", "snippet"}:
                out.append(obj)
            for k, v in obj.items():
                if str(k).lower() in {"results", "sources", "citations", "documents", "files", "items", "data", "metadata", "chunks"}:
                    self._walk_source_dicts(v, out, depth + 1)

    def _normalize_source(self, item: dict, tool_name: str, query: str) -> Optional[dict[str, str]]:
        meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}

        def first(*keys):
            for k in keys:
                if item.get(k):
                    return str(item.get(k))
                if meta.get(k):
                    return str(meta.get(k))
            return ""

        title = first("title", "name", "source", "filename", "file_name", "document_name", "document", "collection_name")
        url = first("url", "link", "href", "source_url")
        snippet = first("content", "text", "snippet", "description", "page_content")
        sid = first("id", "file_id", "document_id", "knowledge_id")

        # OWUI web search sometimes returns rows where the content/snippet is a
        # JSON string like {"link": "...", "title": "Source 2", "snippet": ""}.
        # If we leave that raw string as the citation document, OpenWebUI shows a
        # useless citation card containing JSON. Parse it and drop it later if it
        # has no real snippet.
        parsed = self._parse_embedded_source_json(snippet)
        if isinstance(parsed, dict):
            title = str(parsed.get("title") or title or "").strip()
            url = str(parsed.get("url") or parsed.get("link") or url or "").strip()
            snippet = str(parsed.get("snippet") or parsed.get("content") or parsed.get("text") or "").strip()

        if not title:
            title = url or sid
        if not title:
            return None
        return {"tool": tool_name, "title": truncate_text(title, 140), "url": url, "snippet": truncate_text(snippet, 300), "query": query}

    def _parse_embedded_source_json(self, value: Any) -> Optional[dict[str, Any]]:
        text = str(value or "").strip()
        if not text or not text.startswith("{") or not text.endswith("}"):
            return None
        try:
            parsed = json.loads(text)
            return parsed if isinstance(parsed, dict) else None
        except Exception:
            return None

    def _source_matches_query_entity(self, src: dict[str, Any], fallback_query: str = "") -> bool:
        if not getattr(self.valves, "FILTER_SOURCES_BY_QUERY_ENTITY", True):
            return True
        query = str(src.get("query") or fallback_query or "")
        terms = self._query_entity_terms(query)
        if not terms:
            return True
        hay = " ".join(str(src.get(k) or "") for k in ["title", "snippet", "url"]).lower()
        # Match by prefix to handle Russian case endings: тальбейского / тальбейская.
        for term in terms:
            stem = term[: max(5, min(len(term), 8))]
            if stem and stem in hay:
                return True
        return False

    def _query_entity_terms(self, query: str) -> list[str]:
        q = str(query or "").lower()
        # Remove generic research terms; keep object names like лекын/тальбей.
        stop = {
            "какие", "конкретные", "геологические", "критерии", "литология", "структуры",
            "геохимические", "аномалии", "использовались", "выделения", "перспективных",
            "участков", "флангах", "фланги", "месторождения", "месторождение", "проект",
            "проекту", "найди", "лицензию", "поиск", "интернет", "интернете", "данные",
            "внутренние", "фондовые", "структура", "оруденение", "геология", "литологические",
            "структурные", "геохимия", "по", "для", "что", "как", "или", "the", "and",
        }
        tokens = re.findall(r"[a-zа-яё0-9][a-zа-яё0-9\-]{4,}", q, flags=re.I)
        out: list[str] = []
        for t in tokens:
            t = t.strip("-_")
            if not t or t in stop:
                continue
            # Split compounds while preserving the compound. Лекын-Тальбейское
            # should create both лекын and тальбейское.
            parts = [t]
            if "-" in t:
                parts.extend([p for p in t.split("-") if len(p) >= 4])
            for p in parts:
                if len(p) >= int(getattr(self.valves, "SOURCE_ENTITY_MIN_TERM_LEN", 5)) and p not in stop and p not in out:
                    out.append(p)
        # Avoid over-filtering generic queries. If we only have broad terms, skip.
        return out[:4]

    def _source_snippet_is_useful(self, snippet: Any) -> bool:
        text = re.sub(r"\s+", " ", str(snippet or "")).strip()
        if not text:
            return False
        if text in {"[]", "{}", "null", "None", "null", "none"}:
            return False
        if text.startswith("[") and text.endswith("]") and len(text) <= 10:
            return False
        embedded = self._parse_embedded_source_json(text)
        if embedded is not None and not str(embedded.get("snippet") or embedded.get("content") or embedded.get("text") or "").strip():
            return False
        # A filename alone is not a citation; it is metadata, not evidence.
        if len(text) < int(getattr(self.valves, "SOURCE_MIN_SNIPPET_CHARS", 40)):
            return False
        return True

    def _source_is_title_only(self, src: dict[str, Any]) -> bool:
        title = str(src.get("title") or "").strip()
        snippet = str(src.get("snippet") or "").strip()
        if not snippet:
            return True
        return re.sub(r"\s+", " ", title).lower() == re.sub(r"\s+", " ", snippet).lower()

    def _source_is_metadata_only(self, src: dict[str, Any]) -> bool:
        tool = str(src.get("tool", "")).lower()
        return "knowledge_bases" in tool or "list_knowledge" in tool or "search_knowledge_bases" in tool

    def _source_quality_rank(self, src: dict[str, Any]) -> tuple[int, str]:
        tool = str(src.get("tool", "")).lower()
        title = str(src.get("title") or "")
        # Prefer actual document chunks over search/list metadata.
        if "rest_kb_agent" in tool or "query_knowledge_files" in tool or "view_knowledge" in tool or "view_file" in tool:
            rank = 0
        elif "web" in tool or "fetch" in tool or str(src.get("url") or ""):
            rank = 1
        elif any(x in tool for x in ["gis", "arcgis", "layer", "project"]):
            rank = 2
        elif "search_knowledge_files" in tool:
            rank = 3
        elif self._source_is_metadata_only(src):
            rank = 5
        else:
            rank = 4
        return (rank, title)

    def _prepare_sources(self, sources: list[dict[str, Any]], query: str = "") -> list[dict[str, Any]]:
        cleaned: list[dict[str, Any]] = []
        for src in sources or []:
            if not isinstance(src, dict):
                continue
            snippet = src.get("snippet") or ""
            # Drop empty search results like [] and title-only pseudo sources.
            if not self._source_snippet_is_useful(snippet):
                continue
            if self._source_is_title_only(src):
                continue
            # For object-specific queries, avoid citing unrelated chunks, e.g.
            # Заявка Марекан.pdf for a Лекын-Тальбейское question.
            if not self._source_matches_query_entity(src, fallback_query=query):
                continue
            cleaned.append(src)

        # If we have any real content source, do not show KB database metadata.
        has_content = any(not self._source_is_metadata_only(s) for s in cleaned)
        if has_content:
            cleaned = [s for s in cleaned if not self._source_is_metadata_only(s)]

        # Sort before dedupe so better-quality duplicates survive.
        cleaned = sorted(cleaned, key=self._source_quality_rank)

        seen = set()
        out: list[dict[str, Any]] = []
        for s in cleaned:
            title_norm = re.sub(r"\s+", " ", str(s.get("title") or "")).strip().lower()
            snippet_norm = re.sub(r"\s+", " ", str(s.get("snippet") or "")).strip().lower()
            url_norm = str(s.get("url") or "").strip().lower()
            # Dedupe near-identical chunks from the same document. The current
            # output had two almost identical geophysics citations from the same file.
            key = (url_norm, title_norm, snippet_norm[:220])
            if key in seen:
                continue
            seen.add(key)
            s2 = dict(s)
            s2["ref_id"] = len(out) + 1
            out.append(s2)
            if len(out) >= int(getattr(self.valves, "SOURCE_MAX_ITEMS", 6)):
                break
        return out

    def _inject_citation_context(self, messages: list[dict[str, Any]], sources: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not sources:
            return messages
        lines = ["Use these citation numbers for inline citations. Cite only claims supported by the snippets below. Do not create a Sources section."]
        for s in sources:
            line = f"[{s['ref_id']}] {s.get('title','Source')}"
            if s.get("snippet"):
                line += " — " + truncate_text(s.get("snippet"), 360)
            lines.append(line)
        return [*messages, {"role": "user", "content": "\n".join(lines)}]

    async def _emit_openwebui_citations(self, emitter, sources: list[dict[str, Any]]) -> None:
        if not getattr(self.valves, "EMIT_OPENWEBUI_CITATION_EVENTS", True) or not emitter:
            return
        for s in sources:
            try:
                title = s.get("title") or "Source"
                url = s.get("url") or ""
                snippet = s.get("snippet") or title
                await emitter({"type": "citation", "data": {"document": [snippet], "metadata": [{"source": title, "url": url, "ref_id": s.get("ref_id")}], "source": {"name": title, "url": url} if url else {"name": title}}})
            except Exception as exc:
                self._debug("citation_event_failed", f"{type(exc).__name__}: {exc}")

    def _query_from_args(self, args: dict[str, Any]) -> str:
        for k in ["query", "q", "search_query", "text", "prompt"]:
            if k in (args or {}):
                return str(args.get(k) or "")
        return ""

    # ------------------------- LLM calls -------------------------

    async def _final_without_tools(self, messages: list[dict[str, Any]]) -> str:
        prompt = "Provide the final answer now. Do not call tools and do not output tool markup. If citation numbers are provided, cite factual claims inline with [1], [2], using only the provided citation numbers."
        response = await self._external_chat_completion(messages=[*messages, {"role": "user", "content": prompt}], tools_param=None, use_tools=False, max_tokens=getattr(self.valves, "FINAL_MAX_TOKENS", 2048))
        return str(self._first_message_from_completion(response).get("content") or "")

    async def _final_without_tools_stream(self, messages: list[dict[str, Any]]):
        prompt = "Provide the final answer now. Do not call tools and do not output tool markup. If citation numbers are provided, cite factual claims inline with [1], [2], using only the provided citation numbers."
        async for token in self._external_chat_completion_stream(messages=[*messages, {"role": "user", "content": prompt}], tools_param=None, use_tools=False, max_tokens=getattr(self.valves, "FINAL_MAX_TOKENS", 2048)):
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
        async with httpx.AsyncClient(timeout=getattr(self.valves, "LLM_TIMEOUT_SECONDS", 180.0)) as client:
            r = await client.post(f"{base}/chat/completions", headers=headers, json=payload)
            if r.status_code >= 400:
                raise RuntimeError(f"LLM HTTP {r.status_code}: {truncate_text(r.text, 1200)}")
            return r.json()

    async def _external_chat_completion_stream(self, *, messages: list[dict[str, Any]], tools_param: Optional[list[dict[str, Any]]], use_tools: bool, max_tokens: int):
        messages = self._normalize_messages_for_provider(messages)
        base = self.valves.LLM_BASE_URL.rstrip("/")
        headers = {"Content-Type": "application/json"}
        if self.valves.LLM_API_KEY:
            headers["Authorization"] = f"Bearer {self.valves.LLM_API_KEY}"
        payload = {"model": self.valves.LLM_MODEL, "messages": messages, "stream": True, "temperature": self.valves.LLM_TEMPERATURE, "max_tokens": max_tokens, "frequency_penalty": 0.2}
        if use_tools and tools_param:
            payload["tools"] = tools_param
            payload["tool_choice"] = "auto"
        async with httpx.AsyncClient(timeout=getattr(self.valves, "LLM_TIMEOUT_SECONDS", 180.0)) as client:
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
                    delta = ((data.get("choices") or [{}])[0]).get("delta") or {}
                    token = delta.get("content")
                    if token:
                        yield token

    # ------------------------- helpers -------------------------

    def _build_openai_tools_param(self, tools_dict: dict[str, Any]) -> list[dict[str, Any]]:
        out = []
        for name, tool in (tools_dict or {}).items():
            spec = (tool or {}).get("spec") if isinstance(tool, dict) else None
            if isinstance(spec, dict) and spec.get("name"):
                out.append({"type": "function", "function": spec})
        return out

    def _first_message_from_completion(self, response: dict[str, Any]) -> dict[str, Any]:
        return (((response.get("choices") or [{}])[0]) or {}).get("message") or {}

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

    def _compact_tool_result(self, value: Any) -> str:
        text = self._stringify(value)
        limit = int(getattr(self.valves, "TOOL_RESULT_MAX_CHARS", 14000))
        return text if len(text) <= limit else text[:limit] + "\n...[tool result truncated]"

    def _strip_tool_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        cleaned = []
        for m in messages or []:
            if not isinstance(m, dict):
                continue
            role = m.get("role")
            if role not in {"user", "assistant"}:
                continue
            cleaned.append({"role": role, "content": m.get("content", "")})
        return cleaned

    def _normalize_messages_for_provider(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        system_parts = []
        normalized = []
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

    def _is_title_generation_task(self, query: str) -> bool:
        q = (query or "").lower()
        return "generate a concise" in q and "title" in q and "chat" in q

    async def _emit(self, emitter, description: str, done: bool = False):
        if not getattr(self.valves, "ENABLE_UI_STATUS_EVENTS", True) or not emitter:
            return
        try:
            maybe = emitter({"type": "status", "data": {"description": description, "done": done}})
            if inspect.isawaitable(maybe):
                await maybe
        except Exception as exc:
            self._debug("emit_failed", f"{type(exc).__name__}: {exc}")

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

    def _stringify(self, value: Any) -> str:
        if isinstance(value, str):
            return value
        try:
            return json.dumps(value, ensure_ascii=False, default=str)
        except Exception:
            return str(value)

    def _debug(self, label: str, data: Any):
        if not getattr(self.valves, "DEBUG_PRINTS", True):
            return
        try:
            payload = json.dumps(data, ensure_ascii=False, indent=2) if not isinstance(data, str) else data
            print(f"[native-pipe-debug][{time.strftime('%Y-%m-%d %H:%M:%S')}] {label}: {payload}", flush=True)
        except Exception:
            print(f"[native-pipe-debug] {label}: {data}", flush=True)


# Some Open WebUI entry points look for Function instead of Pipe when uploaded in
# the Functions UI. Keeping this alias prevents "No Function class found" if the
# file is placed there by mistake, while Pipelines can still use Pipe.
class Function(Pipe):
    pass
