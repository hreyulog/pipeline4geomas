"""
title: OWUI Deep Research LangGraph Pipeline
author: ChatGPT
version: 0.1.7-auto-event-defaults
license: MIT
requirements: httpx>=0.27.0, pydantic>=2.0.0, langgraph>=0.2.0

MVP multi-agent research Pipeline for Open WebUI with UI status events, including external Event API fallback:
OWUI -> Pipeline -> LangGraph supervisor -> KB / Web / GIS nodes -> synthesis.

Important compatibility note:
Some Open WebUI Pipelines runners call `pipe()` synchronously. Therefore the
public `pipe()` method in this file is intentionally `def pipe(...)`, not
`async def pipe(...)`. It runs the async graph internally.

v0.1.7 changes:
- Defaults OWUI_BASE_URL to http://87.228.65.110:8503.
- Defaults DEFAULT_KNOWLEDGE_IDS to 2a0b4bcd-aa58-452e-a01d-e90cd16a3229.
- External Event API token is optional; the code automatically reuses OWUI_SERVICE_TOKEN
  or the current user token when available.
- Merges top-level kwargs such as messages/metadata/headers into body before event-context
  detection, improving automatic chat_id/message_id discovery when OWUI forwards them.
"""

import asyncio
import json
import operator
import os
import re
import time
import traceback
from typing import Any, Optional, TypedDict, Annotated

import httpx
from pydantic import BaseModel, Field


class ResearchState(TypedDict, total=False):
    query: str
    messages: list[dict[str, Any]]
    user_token: str
    selected_agents: list[str]
    kb_results: Annotated[list[dict[str, Any]], operator.add]
    web_results: Annotated[list[dict[str, Any]], operator.add]
    gis_results: Annotated[list[dict[str, Any]], operator.add]
    agent_notes: Annotated[list[str], operator.add]
    errors: Annotated[list[str], operator.add]
    final_answer: str
    started_at: float
    _event_emitter: Any


class Pipeline:
    class Valves(BaseModel):
        PIPELINE_NAME: str = Field(default="OWUI Deep Research LangGraph")

        LLM_BASE_URL: str = Field(
            default=os.getenv("AGENT_LLM_BASE_URL", os.getenv("VLLM_BASE_URL", "http://host.docker.internal:11436/v1")),
            description="OpenAI-compatible base URL, e.g. http://host.docker.internal:11436/v1 or https://openrouter.ai/api/v1.",
        )
        LLM_API_KEY: str = Field(
            default=os.getenv("AGENT_LLM_API_KEY", os.getenv("VLLM_API_KEY", "EMPTY")),
            description="API key. Use EMPTY for local vLLM if no auth is configured.",
        )
        LLM_MODEL: str = Field(
            default=os.getenv("AGENT_LLM_MODEL", os.getenv("VLLM_MODEL", "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4")),
            description="Model name passed to /v1/chat/completions.",
        )
        LLM_TEMPERATURE: float = Field(default=0.2)
        LLM_MAX_TOKENS: int = Field(default=4096)

        OWUI_BASE_URL: str = Field(
            default=os.getenv("OWUI_BASE_URL", "http://87.228.65.110:8503"),
            description="Open WebUI base URL as seen from the Pipelines container/process.",
        )
        OWUI_SERVICE_TOKEN: str = Field(
            default=os.getenv("OWUI_SERVICE_TOKEN", ""),
            description="Optional service token. If empty, the pipeline tries __user__['token'].",
        )
        DEFAULT_KNOWLEDGE_IDS: str = Field(
            default=os.getenv("DEFAULT_KNOWLEDGE_IDS", "2a0b4bcd-aa58-452e-a01d-e90cd16a3229"),
            description="Comma-separated KB IDs. If empty, the KB agent lists visible KBs and searches up to KB_MAX_AUTO_KB.",
        )
        KB_TOP_K: int = Field(default=5)
        KB_MAX_AUTO_KB: int = Field(default=3)

        ENABLE_KB_AGENT: bool = Field(default=True)
        ENABLE_WEB_AGENT: bool = Field(default=True)
        ENABLE_GIS_AGENT: bool = Field(default=True)
        AUTO_ROUTE_WITH_LLM: bool = Field(default=False)

        WEB_SEARCH_ENDPOINT: str = Field(default="/api/v1/retrieval/process/web/search")
        INDEX_WEB_RESULTS: bool = Field(default=False)
        INDEX_COLLECTION_NAME: str = Field(default="pipeline-web-research")
        MAX_WEB_URLS_TO_INDEX: int = Field(default=3)

        GIS_BASE_URL: str = Field(default=os.getenv("GIS_BASE_URL", "http://host.docker.internal:10002"))
        GIS_HEALTH_ENDPOINT: str = Field(default="/list_projects")

        REQUEST_TIMEOUT_SECONDS: float = Field(default=120.0)
        SHOW_DEBUG: bool = Field(default=False)
        DEBUG_PRINTS: bool = Field(
            default=True,
            description="Print detailed pipeline debug logs to stdout. Disable after connectivity is fixed.",
        )
        DEBUG_PRINT_BODY: bool = Field(
            default=False,
            description="Print body/user keys and message counts, but never full tokens. Keep false unless needed.",
        )
        DEBUG_PRINT_RAW_RESPONSES: bool = Field(
            default=True,
            description="Print shortened raw HTTP responses for OWUI/GIS/LLM calls.",
        )
        BYPASS_TITLE_GENERATION_TASKS: bool = Field(
            default=True,
            description="Bypass research graph for Open WebUI automatic chat-title generation prompts.",
        )
        ENABLE_UI_STATUS_EVENTS: bool = Field(
            default=True,
            description="Emit Open WebUI status events via __event_emitter__ when the runner provides it.",
        )
        VERBOSE_UI_TOOL_EVENTS: bool = Field(
            default=True,
            description="Show detailed agent/tool/endpoint status events in the chat UI.",
        )
        WARN_WHEN_EVENT_EMITTER_MISSING: bool = Field(
            default=True,
            description="Print a warning when the current Pipelines runner does not provide __event_emitter__.",
        )
        ENABLE_EXTERNAL_EVENT_API: bool = Field(
            default=True,
            description="When __event_emitter__ is unavailable, try to POST status events back to Open WebUI via /api/v1/chats/{chat_id}/messages/{message_id}/event.",
        )
        EXTERNAL_EVENT_API_TOKEN: str = Field(
            default=os.getenv("OWUI_EVENT_API_TOKEN", ""),
            description="Optional token for Open WebUI event API. Leave empty: the code automatically reuses OWUI_SERVICE_TOKEN or the current user token.",
        )
        EXTERNAL_EVENT_CHAT_ID: str = Field(
            default=os.getenv("OWUI_EVENT_CHAT_ID", ""),
            description="Optional debug/manual override for chat_id. Normally extracted from request metadata/headers.",
        )
        EXTERNAL_EVENT_MESSAGE_ID: str = Field(
            default=os.getenv("OWUI_EVENT_MESSAGE_ID", ""),
            description="Optional debug/manual override for message_id. Normally extracted from request metadata/headers.",
        )
        EXTERNAL_EVENT_PATH_TEMPLATE: str = Field(
            default="/api/v1/chats/{chat_id}/messages/{message_id}/event",
            description="Open WebUI event API path template.",
        )
        DEBUG_EVENT_CONTEXT: bool = Field(
            default=True,
            description="Print detected chat_id/message_id candidates for external event API debugging.",
        )
        PREFER_NATIVE_EVENT_EMITTER: bool = Field(
            default=True,
            description="If __event_emitter__ is provided, use it. External event API can still be used as fallback when missing.",
        )
        USE_QUERY_DOC_FALLBACK: bool = Field(
            default=False,
            description="Call /api/v1/retrieval/query/doc after collection search returns no chunks. Disabled by default because some OWUI versions raise hybrid_bm25_weight errors.",
        )
        OWUI_HYBRID_BM25_WEIGHT: float = Field(
            default=0.5,
            description="Compatibility field for OWUI retrieval endpoints that expect hybrid_bm25_weight.",
        )

    def __init__(self):
        self.name = "OWUI Deep Research LangGraph"
        self.valves = self.Valves()
        self._graph = None
        self._debug("initialized", {
            "LLM_BASE_URL": self.valves.LLM_BASE_URL,
            "LLM_MODEL": self.valves.LLM_MODEL,
            "OWUI_BASE_URL": self.valves.OWUI_BASE_URL,
            "GIS_BASE_URL": self.valves.GIS_BASE_URL,
            "DEFAULT_KNOWLEDGE_IDS": self.valves.DEFAULT_KNOWLEDGE_IDS,
            "ENABLE_KB_AGENT": self.valves.ENABLE_KB_AGENT,
            "ENABLE_WEB_AGENT": self.valves.ENABLE_WEB_AGENT,
            "ENABLE_GIS_AGENT": self.valves.ENABLE_GIS_AGENT,
            "OWUI_SERVICE_TOKEN": self._mask_token(self.valves.OWUI_SERVICE_TOKEN),
        })

    async def on_startup(self):
        print(f"[pipeline] {self.name} started")
        self._debug("startup valves", {
            "LLM_BASE_URL": self.valves.LLM_BASE_URL,
            "LLM_MODEL": self.valves.LLM_MODEL,
            "OWUI_BASE_URL": self.valves.OWUI_BASE_URL,
            "GIS_BASE_URL": self.valves.GIS_BASE_URL,
            "WEB_SEARCH_ENDPOINT": self.valves.WEB_SEARCH_ENDPOINT,
            "GIS_HEALTH_ENDPOINT": self.valves.GIS_HEALTH_ENDPOINT,
            "DEFAULT_KNOWLEDGE_IDS": self.valves.DEFAULT_KNOWLEDGE_IDS,
            "OWUI_SERVICE_TOKEN": self._mask_token(self.valves.OWUI_SERVICE_TOKEN),
        })

    async def on_shutdown(self):
        print(f"[pipeline] {self.name} stopped")

    # IMPORTANT: keep public pipe() synchronous for Open WebUI Pipelines compatibility.
    def pipe(
        self,
        body: Any = None,
        __user__: Optional[dict[str, Any]] = None,
        __event_emitter__=None,
        *args,
        **kwargs,
    ) -> str:
        """
        OWUI Pipelines may call pipe() synchronously. If this is declared as
        `async def pipe(...)`, some runner versions will log:
        "coroutine 'Pipeline.pipe' was never awaited".
        """
        self._debug("pipe called", {
            "body_type": type(body).__name__,
            "has_user": bool(__user__),
            "has_event_emitter": bool(__event_emitter__),
            "args_len": len(args),
            "kwargs_keys": list(kwargs.keys()),
        })
        return self._run_async(self._pipe_async(body, __user__, __event_emitter__, *args, **kwargs))

    def _run_async(self, coro):
        """Run async graph code from the synchronous Pipeline entrypoint."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(coro)

        # Defensive fallback if a future runner calls pipe() from a thread that
        # already owns an event loop.
        import threading

        box = {"result": None, "error": None}

        def runner():
            try:
                box["result"] = asyncio.run(coro)
            except Exception as exc:
                box["error"] = exc

        t = threading.Thread(target=runner, daemon=True)
        t.start()
        t.join()
        if box["error"]:
            raise box["error"]
        return box["result"]

    async def _pipe_async(
        self,
        body: Any = None,
        __user__: Optional[dict[str, Any]] = None,
        __event_emitter__=None,
        *args,
        **kwargs,
    ) -> str:
        body, __user__, __event_emitter__ = self._normalize_pipe_args(
            body, __user__, __event_emitter__, args, kwargs
        )
        self._debug("normalized args", {
            "body_keys": list(body.keys()) if isinstance(body, dict) else type(body).__name__,
            "user_keys": list((__user__ or {}).keys()) if isinstance(__user__, dict) else type(__user__).__name__,
            "has_event_emitter": bool(__event_emitter__),
        } if self.valves.DEBUG_PRINT_BODY else {
            "body_type": type(body).__name__,
            "has_user": bool(__user__),
            "has_event_emitter": bool(__event_emitter__),
        })
        # Build a UI event emitter. In native OWUI Functions/Pipes this will be the injected
        # __event_emitter__. In external Pipelines it is usually missing, so v0.1.6 can
        # optionally POST events back to OWUI's chat-message event API if chat_id/message_id
        # are available in body/kwargs/metadata/headers.
        ui_event_emitter = self._make_ui_event_emitter(body, __user__, __event_emitter__, kwargs)

        if not __event_emitter__ and not ui_event_emitter and self.valves.WARN_WHEN_EVENT_EMITTER_MISSING:
            self._debug(
                "event_emitter_missing",
                "No native __event_emitter__ and no external event API context. UI status pills will not be visible; stdout debug logs are still active.",
            )

        messages = body.get("messages", []) if isinstance(body, dict) else []
        query = self._latest_user_message(messages)
        if not query and isinstance(body, dict):
            query = str(body.get("user_message", ""))
        if not query.strip():
            return "Error: no user message found in request body."

        if self.valves.BYPASS_TITLE_GENERATION_TASKS and self._is_title_generation_task(query):
            self._debug("bypass:title_generation_task", {"query_preview": query[:300]})
            return self._simple_title_response(query)

        token = self._resolve_token(__user__)
        self._debug("request context", {
            "query_preview": query[:300],
            "messages_count": len(messages),
            "resolved_token": self._mask_token(token),
            "token_source": "OWUI_SERVICE_TOKEN" if self.valves.OWUI_SERVICE_TOKEN else "__user__ token/api_key/access_token or empty",
        })
        await self._emit(ui_event_emitter, "🧭 Routing request across research agents...", done=False)

        state: ResearchState = {
            "query": query,
            "messages": messages,
            "user_token": token,
            "selected_agents": [],
            "kb_results": [],
            "web_results": [],
            "gis_results": [],
            "agent_notes": [],
            "errors": [],
            "started_at": time.time(),
            "_event_emitter": ui_event_emitter,
        }

        try:
            graph = self._get_graph()
            result = await asyncio.wait_for(
                graph.ainvoke(state, config={"recursion_limit": 20}),
                timeout=self.valves.REQUEST_TIMEOUT_SECONDS,
            )
            await self._emit(ui_event_emitter, "✅ Research pipeline finished", done=True)
            return result.get("final_answer") or "No final answer was produced."
        except Exception as exc:
            self._debug("PIPELINE FATAL ERROR", f"{type(exc).__name__}: {exc}")
            traceback.print_exc()
            await self._emit(ui_event_emitter, "❌ Research pipeline failed", done=True)
            return f"Pipeline error: {type(exc).__name__}: {exc}"

    def _normalize_pipe_args(self, body, __user__, __event_emitter__, args, kwargs):
        # Legacy call shape: pipe(user_message, model_id, messages, body)
        if isinstance(body, str):
            user_message = body
            legacy_messages = __event_emitter__ if isinstance(__event_emitter__, list) else []
            legacy_body = args[0] if args and isinstance(args[0], dict) else {}
            if not legacy_messages:
                legacy_messages = legacy_body.get("messages", [{"role": "user", "content": user_message}])
            body = {**legacy_body, "messages": legacy_messages, "user_message": user_message}
            __user__ = legacy_body.get("user") if isinstance(legacy_body.get("user"), dict) else None
            __event_emitter__ = kwargs.get("__event_emitter__")

        if body is None:
            body = kwargs.get("body", {})
        if __user__ is None:
            __user__ = kwargs.get("__user__") or (body.get("user") if isinstance(body, dict) else None) or {}
        if isinstance(body, dict):
            # External Pipelines runners often pass useful values as top-level kwargs
            # rather than inside body. Merge them in so message parsing and external
            # event-context discovery can see them. Existing body values win.
            for key in (
                "user_message", "model_id", "messages", "metadata", "__metadata__",
                "meta", "params", "request", "headers", "request_headers",
                "chat_id", "chatId", "message_id", "messageId",
            ):
                if key in kwargs and key not in body:
                    body[key] = kwargs[key]
        if __event_emitter__ is None:
            __event_emitter__ = kwargs.get("__event_emitter__")
        return body, __user__, __event_emitter__

    def _get_graph(self):
        if self._graph is not None:
            return self._graph

        try:
            from langgraph.graph import END, START, StateGraph
            from langgraph.types import Send
        except Exception as exc:
            raise RuntimeError(
                "Missing dependency 'langgraph'. Install requirements: "
                "pip install 'langgraph>=0.2.0' 'httpx>=0.27.0' 'pydantic>=2.0.0'"
            ) from exc

        async def supervisor_node(state: ResearchState) -> dict[str, Any]:
            self._debug("node:supervisor:start", {"query": state.get("query", "")[:300]})
            selected = await self._select_agents(state)
            self._debug("node:supervisor:selected", selected)
            await self._emit(
                state.get("_event_emitter"),
                f"🧭 Selected agents: {', '.join(selected) if selected else 'synthesis only'}",
                done=False,
            )
            return {"selected_agents": selected, "agent_notes": [f"Supervisor selected: {selected}"]}

        def route_from_supervisor(state: ResearchState):
            selected = state.get("selected_agents") or []
            self._debug("route_from_supervisor", {"selected_agents": selected})
            sends = []
            if "kb" in selected:
                sends.append(Send("kb_node", state))
            if "web" in selected:
                sends.append(Send("web_node", state))
            if "gis" in selected:
                sends.append(Send("gis_node", state))
            if not sends:
                sends.append(Send("synthesis_node", state))
            return sends

        async def kb_node(state: ResearchState) -> dict[str, Any]:
            self._debug("node:kb:start", {"token": self._mask_token(state.get("user_token", ""))})
            await self._emit(state.get("_event_emitter"), "📚 Searching Open WebUI knowledge bases...", done=False)
            try:
                results = await self._kb_research(state["query"], state.get("user_token", ""), state.get("_event_emitter"))
                self._debug("node:kb:done", {"results_count": len(results), "results_preview": self._short_json(results, 1200)})
                await self._emit(state.get("_event_emitter"), f"✅ KB Agent finished: {len(results)} result(s)", done=False)
                return {"kb_results": results, "agent_notes": [f"KB agent returned {len(results)} item(s)."]}
            except Exception as exc:
                self._debug("node:kb:error", f"{type(exc).__name__}: {exc}")
                traceback.print_exc()
                return {"errors": [f"KB agent error: {type(exc).__name__}: {exc}"]}

        async def web_node(state: ResearchState) -> dict[str, Any]:
            self._debug("node:web:start", {"token": self._mask_token(state.get("user_token", ""))})
            await self._emit(state.get("_event_emitter"), "🌐 Running OWUI web search...", done=False)
            try:
                results = await self._web_research(state["query"], state.get("user_token", ""), state.get("_event_emitter"))
                self._debug("node:web:done", {"results_count": len(results), "results_preview": self._short_json(results, 1200)})
                await self._emit(state.get("_event_emitter"), f"✅ Web Agent finished: {len(results)} source(s)", done=False)
                return {"web_results": results, "agent_notes": [f"Web agent returned {len(results)} item(s)."]}
            except Exception as exc:
                self._debug("node:web:error", f"{type(exc).__name__}: {exc}")
                traceback.print_exc()
                return {"errors": [f"Web agent error: {type(exc).__name__}: {exc}"]}

        async def gis_node(state: ResearchState) -> dict[str, Any]:
            self._debug("node:gis:start", {"GIS_BASE_URL": self.valves.GIS_BASE_URL, "endpoint": self.valves.GIS_HEALTH_ENDPOINT})
            await self._emit(state.get("_event_emitter"), "🗺️ Querying GIS REST API...", done=False)
            try:
                results = await self._gis_research(state["query"], state.get("_event_emitter"))
                self._debug("node:gis:done", {"results_count": len(results), "results_preview": self._short_json(results, 1200)})
                await self._emit(state.get("_event_emitter"), f"✅ GIS Agent finished: {len(results)} result(s)", done=False)
                return {"gis_results": results, "agent_notes": [f"GIS agent returned {len(results)} item(s)."]}
            except Exception as exc:
                self._debug("node:gis:error", f"{type(exc).__name__}: {exc}")
                traceback.print_exc()
                return {"errors": [f"GIS agent error: {type(exc).__name__}: {exc}"]}

        async def synthesis_node(state: ResearchState) -> dict[str, Any]:
            self._debug("node:synthesis:start", {
                "kb_results": len(state.get("kb_results", [])),
                "web_results": len(state.get("web_results", [])),
                "gis_results": len(state.get("gis_results", [])),
                "errors": state.get("errors", []),
            })
            await self._emit(state.get("_event_emitter"), "🧩 Synthesizing final answer...", done=False)
            answer = await self._synthesize(state)
            self._debug("node:synthesis:done", {"answer_preview": answer[:1200]})
            await self._emit(state.get("_event_emitter"), "✅ Synthesis Agent finished", done=False)
            return {"final_answer": answer}

        graph = StateGraph(ResearchState)
        graph.add_node("supervisor", supervisor_node)
        graph.add_node("kb_node", kb_node)
        graph.add_node("web_node", web_node)
        graph.add_node("gis_node", gis_node)
        graph.add_node("synthesis_node", synthesis_node)
        graph.add_edge(START, "supervisor")
        graph.add_conditional_edges("supervisor", route_from_supervisor)
        graph.add_edge("kb_node", "synthesis_node")
        graph.add_edge("web_node", "synthesis_node")
        graph.add_edge("gis_node", "synthesis_node")
        graph.add_edge("synthesis_node", END)
        self._graph = graph.compile()
        return self._graph

    async def _select_agents(self, state: ResearchState) -> list[str]:
        query = state["query"]
        enabled = []
        if self.valves.ENABLE_KB_AGENT:
            enabled.append("kb")
        if self.valves.ENABLE_WEB_AGENT:
            enabled.append("web")
        if self.valves.ENABLE_GIS_AGENT:
            enabled.append("gis")

        self._debug("select_agents:enabled", enabled)
        if not self.valves.AUTO_ROUTE_WITH_LLM:
            selected = self._heuristic_route(query, enabled)
            self._debug("select_agents:heuristic_only", selected)
            return selected

        prompt = (
            "You are a router for a multi-agent research pipeline. "
            "Return strict JSON only: {\"agents\": [\"kb\", \"web\", \"gis\"]}.\n"
            "Rules:\n"
            "- kb: internal/project/document/knowledge-base questions.\n"
            "- web: current, external, public, or fact-checking questions.\n"
            "- gis: maps, geospatial, ArcGIS, coordinates, layers, projects, geology, or spatial analysis.\n"
            "- If unsure, include kb and web.\n"
            f"Enabled agents: {enabled}\n"
            f"User query: {query}"
        )
        try:
            raw = await self._chat_completion(
                [{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=256,
                json_mode=True,
            )
            self._debug("select_agents:llm_raw", raw[:1200])
            data = self._extract_json(raw)
            selected = [a for a in data.get("agents", []) if a in enabled]
            fallback = self._heuristic_route(query, enabled)
            self._debug("select_agents:llm_parsed", {"parsed": data, "selected": selected, "fallback": fallback})
            return selected or fallback
        except Exception as exc:
            self._debug("select_agents:llm_failed_fallback", f"{type(exc).__name__}: {exc}")
            traceback.print_exc()
            selected = self._heuristic_route(query, enabled)
            self._debug("select_agents:fallback_selected", selected)
            return selected

    def _heuristic_route(self, query: str, enabled: list[str]) -> list[str]:
        q = query.lower()
        selected = []
        gis_words = ["gis", "arcgis", "map", "maps", "layer", "coordinate", "координ", "карта", "слой", "гео", "геолог", "spatial", "polygon", "raster"]
        web_words = ["latest", "current", "today", "news", "web", "internet", "сейчас", "новост", "актуаль", "2026"]
        kb_words = ["document", "docs", "kb", "knowledge", "internal", "project", "owui", "документ", "база", "знани", "проект"]
        if "gis" in enabled and any(w in q for w in gis_words):
            selected.append("gis")
        if "web" in enabled and any(w in q for w in web_words):
            selected.append("web")
        if "kb" in enabled and (any(w in q for w in kb_words) or not selected):
            selected.append("kb")
        if "web" in enabled and not selected:
            selected.append("web")
        if len(query) > 80:
            if "kb" in enabled and "kb" not in selected:
                selected.append("kb")
            if "web" in enabled and "web" not in selected:
                selected.append("web")
        return selected

    async def _kb_research(self, query: str, token: str, event_emitter=None) -> list[dict[str, Any]]:
        self._debug("kb_research:start", {"query": query[:300], "token": self._mask_token(token)})
        if not token:
            self._debug("kb_research:no_token", "No OWUI token available")
            return [{"source": "Open WebUI KB", "content": "No OWUI token available; cannot query knowledge bases."}]

        kb_ids = self._split_csv(self.valves.DEFAULT_KNOWLEDGE_IDS)
        self._debug("kb_research:default_kb_ids", kb_ids)
        if not kb_ids:
            kb_ids = await self._list_visible_knowledge_ids(token, event_emitter)
            self._debug("kb_research:visible_kb_ids", kb_ids)
            kb_ids = kb_ids[: max(0, self.valves.KB_MAX_AUTO_KB)]
            self._debug("kb_research:limited_kb_ids", kb_ids)

        if not kb_ids:
            return [{"source": "Open WebUI KB", "content": "No knowledge bases configured or visible to the current user."}]

        batches = await asyncio.gather(
            *(self._search_knowledge_base(token, kb_id, query, event_emitter) for kb_id in kb_ids),
            return_exceptions=True,
        )
        results: list[dict[str, Any]] = []
        for kb_id, item in zip(kb_ids, batches):
            if isinstance(item, Exception):
                results.append({"source": f"KB:{kb_id}", "content": f"Search failed: {type(item).__name__}: {item}"})
            else:
                results.extend(item)
        return results[: self.valves.KB_TOP_K * max(1, len(kb_ids))]

    async def _list_visible_knowledge_ids(self, token: str, event_emitter=None) -> list[str]:
        self._debug("list_visible_knowledge_ids:start", {"path": "/api/v1/knowledge"})
        await self._emit(event_emitter, "📚 KB Agent → GET /api/v1/knowledge", done=False)
        data = await self._owui_request("GET", "/api/v1/knowledge", token=token)
        self._debug("list_visible_knowledge_ids:raw", self._short_json(data, 3000))
        items = data.get("data", data) if isinstance(data, dict) else data
        ids = []
        if isinstance(items, list):
            for kb in items:
                if isinstance(kb, dict) and kb.get("id"):
                    ids.append(str(kb["id"]))
        self._debug("list_visible_knowledge_ids:ids", ids)
        await self._emit(event_emitter, f"📚 KB Agent ← visible KBs: {len(ids)}", done=False)
        return ids

    async def _search_knowledge_base(self, token: str, kb_id: str, query: str, event_emitter=None) -> list[dict[str, Any]]:
        self._debug("search_knowledge_base:start", {"kb_id": kb_id, "query": query[:300]})
        base_payload = {
            "query": query,
            "k": self.valves.KB_TOP_K,
            # OWUI compatibility: some retrieval implementations read this attr even
            # when hybrid search is not explicitly enabled.
            "hybrid_bm25_weight": self.valves.OWUI_HYBRID_BM25_WEIGHT,
        }
        payloads = [
            ("/api/v1/retrieval/query/collection", {"collection_names": [kb_id], **base_payload}),
        ]
        if self.valves.USE_QUERY_DOC_FALLBACK:
            payloads.append(("/api/v1/retrieval/query/doc", {"collection_name": kb_id, **base_payload}))

        last_error = None
        for path, payload in payloads:
            try:
                self._debug("search_knowledge_base:request", {"path": path, "payload": payload})
                if self.valves.VERBOSE_UI_TOOL_EVENTS:
                    await self._emit(event_emitter, f"📚 KB Agent → POST {path} (kb={self._short_id(kb_id)})", done=False)
                data = await self._owui_request("POST", path, token=token, json_body=payload)
                self._debug("search_knowledge_base:raw_response", self._short_json(data, 3000))
                chunks = self._normalize_retrieval_results(data)
                self._debug("search_knowledge_base:chunks", {"path": path, "chunks_count": len(chunks)})
                if self.valves.VERBOSE_UI_TOOL_EVENTS:
                    await self._emit(event_emitter, f"📚 KB Agent ← {len(chunks)} chunk(s) from {path}", done=False)
                if chunks:
                    return [
                        {
                            "source": f"KB:{kb_id}",
                            "content": chunk.get("content", ""),
                            "metadata": chunk.get("metadata", {}),
                            "score": chunk.get("score"),
                        }
                        for chunk in chunks
                    ]
            except Exception as exc:
                last_error = exc
                self._debug("search_knowledge_base:request_failed", {"path": path, "error": f"{type(exc).__name__}: {exc}"})
                await self._emit(event_emitter, f"⚠️ KB Agent tool failed: {path} ({type(exc).__name__})", done=False)
                traceback.print_exc()
                continue

        if last_error and self.valves.USE_QUERY_DOC_FALLBACK:
            return [{"source": f"KB:{kb_id}", "content": f"Search failed: {type(last_error).__name__}: {last_error}"}]
        return [{"source": f"KB:{kb_id}", "content": "No chunks returned from /api/v1/retrieval/query/collection for this query and KB ID."}]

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

    async def _web_research(self, query: str, token: str, event_emitter=None) -> list[dict[str, Any]]:
        self._debug("web_research:start", {"query": query[:300], "token": self._mask_token(token), "endpoint": self.valves.WEB_SEARCH_ENDPOINT})
        if not token:
            self._debug("web_research:no_token", "No OWUI token available")
            return [{"source": "OWUI Web Search", "content": "No OWUI token available; cannot call OWUI web search."}]

        if self.valves.VERBOSE_UI_TOOL_EVENTS:
            await self._emit(event_emitter, f"🌐 Web Agent → POST {self.valves.WEB_SEARCH_ENDPOINT}", done=False)
        data = await self._owui_request(
            "POST",
            self.valves.WEB_SEARCH_ENDPOINT,
            token=token,
            json_body={"queries": [query]},
        )
        self._debug("web_research:raw_response", self._short_json(data, 3000))
        results = self._normalize_web_results(data)
        self._debug("web_research:normalized", {"results_count": len(results), "preview": self._short_json(results, 1200)})
        if self.valves.VERBOSE_UI_TOOL_EVENTS:
            await self._emit(event_emitter, f"🌐 Web Agent ← {len(results)} source(s)", done=False)

        if self.valves.INDEX_WEB_RESULTS:
            urls = [r.get("url") for r in results if r.get("url")]
            await self._index_web_urls(token, urls[: self.valves.MAX_WEB_URLS_TO_INDEX])

        return results or [{"source": "OWUI Web Search", "content": f"Raw response: {self._short_json(data)}"}]

    def _normalize_web_results(self, data: Any) -> list[dict[str, Any]]:
        candidates: list[Any] = []
        if isinstance(data, dict):
            for key in ("items", "results", "data", "documents", "sources"):
                val = data.get(key)
                if isinstance(val, list):
                    candidates.extend(self._flatten_once(val))
            if not candidates and isinstance(data.get("filenames"), list):
                candidates.extend({"link": u, "title": u, "snippet": ""} for u in data.get("filenames", []))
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
                results.append({"source": title, "url": url, "content": str(content)[:4000], "metadata": item})
            elif item:
                text = str(item)
                key = text[:120]
                if key not in seen:
                    seen.add(key)
                    results.append({"source": "web result", "content": text[:4000]})
        return results[:10]

    async def _index_web_urls(self, token: str, urls: list[str]) -> None:
        async def index_one(url: str):
            try:
                await self._owui_request(
                    "POST",
                    "/api/v1/retrieval/process/web?process=true&overwrite=false",
                    token=token,
                    json_body={"url": url, "collection_name": self.valves.INDEX_COLLECTION_NAME},
                )
            except Exception as exc:
                print(f"[pipeline] web index failed for {url}: {exc}")

        await asyncio.gather(*(index_one(u) for u in urls if u), return_exceptions=True)

    async def _gis_research(self, query: str, event_emitter=None) -> list[dict[str, Any]]:
        self._debug("gis_research:start", {"query": query[:300], "base_url": self.valves.GIS_BASE_URL, "endpoint": self.valves.GIS_HEALTH_ENDPOINT})
        if self.valves.VERBOSE_UI_TOOL_EVENTS:
            await self._emit(event_emitter, f"🗺️ GIS Agent → POST {self.valves.GIS_HEALTH_ENDPOINT}", done=False)
        data = await self._gis_request("POST", self.valves.GIS_HEALTH_ENDPOINT, json_body={})
        self._debug("gis_research:raw_response", self._short_json(data, 3000))
        projects = data.get("projects", []) if isinstance(data, dict) else []
        if self.valves.VERBOSE_UI_TOOL_EVENTS:
            await self._emit(event_emitter, f"🗺️ GIS Agent ← {len(projects) if isinstance(projects, list) else 0} project(s)", done=False)
        if isinstance(projects, list) and projects:
            lines = []
            for p in projects[:20]:
                if isinstance(p, dict):
                    lines.append(
                        f"- {p.get('id', '<no-id>')}: {p.get('name', '<no-name>')} "
                        f"({p.get('layers_count', '?')} layers, attachments={p.get('has_attachments', '?')})"
                    )
            summary = (
                f"GIS endpoint {self.valves.GIS_HEALTH_ENDPOINT} returned {len(projects)} available project(s).\n"
                + "\n".join(lines)
                + "\nThis is project metadata only; detailed anomaly/well recommendations require querying project layers or analysis endpoints next."
            )
        else:
            summary = f"GIS endpoint {self.valves.GIS_HEALTH_ENDPOINT} returned: {self._short_json(data, 3000)}"
        return [{"source": f"GIS:{self.valves.GIS_HEALTH_ENDPOINT}", "content": summary, "metadata": data}]

    async def _synthesize(self, state: ResearchState) -> str:
        context_parts = []
        context_parts.extend(self._format_results("Knowledge Base", state.get("kb_results", [])))
        context_parts.extend(self._format_results("Web", state.get("web_results", [])))
        context_parts.extend(self._format_results("GIS", state.get("gis_results", [])))
        errors = state.get("errors", [])
        notes = state.get("agent_notes", [])

        if not context_parts and errors:
            return "I could not complete the research step.\n\n" + "\n".join(f"- {e}" for e in errors)

        system = (
            "You are the Synthesis Agent in a multi-agent deep research pipeline. "
            "Answer the user in the same language as the user unless asked otherwise. "
            "Use only the supplied agent results when making source-grounded claims. "
            "If sources conflict or are incomplete, say so explicitly. "
            "Structure the answer with a brief conclusion first, then details, then sources/limitations."
        )
        user = (
            f"User query:\n{state['query']}\n\n"
            f"Agent results:\n{chr(10).join(context_parts) if context_parts else 'No external agent results.'}\n\n"
            f"Errors, if any:\n{json.dumps(errors, ensure_ascii=False)}"
        )
        answer = await self._chat_completion(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=self.valves.LLM_TEMPERATURE,
            max_tokens=self.valves.LLM_MAX_TOKENS,
        )
        if self.valves.SHOW_DEBUG:
            answer += "\n\n---\nDebug notes:\n" + "\n".join(f"- {n}" for n in notes)
            if errors:
                answer += "\nErrors:\n" + "\n".join(f"- {e}" for e in errors)
        return answer

    def _format_results(self, label: str, results: list[dict[str, Any]]) -> list[str]:
        lines = []
        for i, r in enumerate(results, start=1):
            source = r.get("source", label)
            url = r.get("url", "")
            content = str(r.get("content", "")).strip()
            if not content:
                continue
            source_line = f"[{label} {i}] Source: {source}"
            if url:
                source_line += f" ({url})"
            lines.append(f"{source_line}\n{content[:6000]}")
        return lines

    async def _chat_completion(
        self,
        messages: list[dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
    ) -> str:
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

        url = f"{base}/chat/completions"
        safe_headers = dict(headers)
        if "Authorization" in safe_headers:
            safe_headers["Authorization"] = f"Bearer {self._mask_token(self.valves.LLM_API_KEY)}"
        self._debug("llm_request", {
            "url": url,
            "model": self.valves.LLM_MODEL,
            "json_mode": json_mode,
            "temperature": payload.get("temperature"),
            "max_tokens": payload.get("max_tokens"),
            "headers": safe_headers,
            "messages_preview": self._short_json(messages, 1200),
        })
        try:
            async with httpx.AsyncClient(timeout=self.valves.REQUEST_TIMEOUT_SECONDS) as client:
                resp = await client.post(url, headers=headers, json=payload)
                self._debug("llm_response_status", {"status_code": resp.status_code, "url": url})
                if self.valves.DEBUG_PRINT_RAW_RESPONSES:
                    self._debug("llm_response_text", resp.text[:3000])
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            self._debug("llm_request_error", {"url": url, "error": f"{type(exc).__name__}: {exc}"})
            traceback.print_exc()
            raise

        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content")
        if not content:
            content = msg.get("reasoning_content") or msg.get("reasoning") or choice.get("text") or ""
        return str(content)

    async def _owui_request(
        self,
        method: str,
        path: str,
        token: str,
        json_body: Optional[dict[str, Any]] = None,
    ) -> Any:
        base = self.valves.OWUI_BASE_URL.rstrip("/")
        url = f"{base}{path if path.startswith('/') else '/' + path}"
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        safe_headers = dict(headers)
        if "Authorization" in safe_headers:
            safe_headers["Authorization"] = f"Bearer {self._mask_token(token)}"
        self._debug("owui_request", {
            "method": method.upper(),
            "url": url,
            "headers": safe_headers,
            "json": json_body,
        })
        try:
            async with httpx.AsyncClient(timeout=self.valves.REQUEST_TIMEOUT_SECONDS) as client:
                resp = await client.request(method.upper(), url, headers=headers, json=json_body)
                self._debug("owui_response_status", {"status_code": resp.status_code, "url": url})
                if self.valves.DEBUG_PRINT_RAW_RESPONSES:
                    self._debug("owui_response_text", resp.text[:3000])
                resp.raise_for_status()
                if resp.content:
                    return resp.json()
                return {}
        except Exception as exc:
            self._debug("owui_request_error", {
                "method": method.upper(),
                "url": url,
                "base": base,
                "path": path,
                "error": f"{type(exc).__name__}: {exc}",
            })
            traceback.print_exc()
            raise

    async def _gis_request(
        self,
        method: str,
        path: str,
        json_body: Optional[dict[str, Any]] = None,
    ) -> Any:
        base = self.valves.GIS_BASE_URL.rstrip("/")
        url = f"{base}{path if path.startswith('/') else '/' + path}"
        self._debug("gis_request", {"method": method.upper(), "url": url, "json": json_body or {}})
        try:
            async with httpx.AsyncClient(timeout=self.valves.REQUEST_TIMEOUT_SECONDS) as client:
                resp = await client.request(method.upper(), url, json=json_body or {})
                self._debug("gis_response_status", {"status_code": resp.status_code, "url": url})
                if self.valves.DEBUG_PRINT_RAW_RESPONSES:
                    self._debug("gis_response_text", resp.text[:3000])
                resp.raise_for_status()
                if resp.content:
                    return resp.json()
                return {}
        except Exception as exc:
            self._debug("gis_request_error", {
                "method": method.upper(),
                "url": url,
                "base": base,
                "path": path,
                "error": f"{type(exc).__name__}: {exc}",
            })
            traceback.print_exc()
            raise

    def _make_ui_event_emitter(self, body: Any, user: Optional[dict[str, Any]], native_event_emitter: Any, kwargs: dict[str, Any]):
        """Return a callable emitter for UI status events.

        Priority:
        1) Native __event_emitter__ when provided by OWUI Function/Pipe runtime.
        2) External Open WebUI event API fallback when the external Pipelines runner
           exposes chat_id and message_id via body/metadata/headers, or when manual
           debug overrides are configured in Valves.
        """
        emitters = []
        if native_event_emitter and self.valves.PREFER_NATIVE_EVENT_EMITTER:
            emitters.append(native_event_emitter)

        external = self._build_external_event_api_emitter(body, user, kwargs)
        if external:
            emitters.append(external)

        if not emitters:
            return None
        if len(emitters) == 1:
            return emitters[0]

        async def combined(payload: dict[str, Any]):
            for emitter in emitters:
                try:
                    result = emitter(payload)
                    if hasattr(result, "__await__"):
                        await result
                except Exception as exc:
                    self._debug("combined_event_emitter_failed", f"{type(exc).__name__}: {exc}")
        return combined

    def _build_external_event_api_emitter(self, body: Any, user: Optional[dict[str, Any]], kwargs: dict[str, Any]):
        if not self.valves.ENABLE_EXTERNAL_EVENT_API:
            return None

        ctx = self._extract_external_event_context(body, user, kwargs)
        chat_id = ctx.get("chat_id")
        message_id = ctx.get("message_id")
        token = (
            self.valves.EXTERNAL_EVENT_API_TOKEN
            or self.valves.OWUI_SERVICE_TOKEN
            or self._resolve_token(user)
        )

        if self.valves.DEBUG_EVENT_CONTEXT:
            self._debug("external_event_context", {
                "chat_id": self._short_id(chat_id or ""),
                "message_id": self._short_id(message_id or ""),
                "chat_id_source": ctx.get("chat_id_source", "<missing>"),
                "message_id_source": ctx.get("message_id_source", "<missing>"),
                "token": self._mask_token(token),
                "manual_chat_id_set": bool(self.valves.EXTERNAL_EVENT_CHAT_ID),
                "manual_message_id_set": bool(self.valves.EXTERNAL_EVENT_MESSAGE_ID),
                "body_keys": list(body.keys()) if isinstance(body, dict) else type(body).__name__,
                "kwargs_keys": list(kwargs.keys()),
            })

        if not chat_id or not message_id or not token:
            self._debug("external_event_api_unavailable", {
                "reason": "missing chat_id/message_id/token",
                "has_chat_id": bool(chat_id),
                "has_message_id": bool(message_id),
                "has_token": bool(token),
                "hint": "External Pipelines only gets user_message/model_id/messages in many OWUI versions. Enable forwarded metadata/headers or use native Function/Pipe for guaranteed __event_emitter__.",
            })
            return None

        base = self.valves.OWUI_BASE_URL.rstrip("/")
        path = self.valves.EXTERNAL_EVENT_PATH_TEMPLATE.format(chat_id=chat_id, message_id=message_id)
        url = f"{base}{path if path.startswith('/') else '/' + path}"
        headers = {"Content-Type": "application/json", "Authorization": f"Bearer {token}"}

        async def external_emit(payload: dict[str, Any]):
            # The external endpoint expects the same event payload shape used by
            # __event_emitter__, e.g. {"type":"status","data":{...}}.
            try:
                async with httpx.AsyncClient(timeout=min(30.0, float(self.valves.REQUEST_TIMEOUT_SECONDS))) as client:
                    resp = await client.post(url, headers=headers, json=payload)
                    self._debug("external_event_api_response", {
                        "status_code": resp.status_code,
                        "url": url,
                        "payload_type": payload.get("type"),
                        "description": (payload.get("data") or {}).get("description", "")[:160],
                        "response_preview": resp.text[:500],
                    })
                    resp.raise_for_status()
            except Exception as exc:
                self._debug("external_event_api_error", {
                    "url": url,
                    "error": f"{type(exc).__name__}: {exc}",
                    "payload_preview": self._short_json(payload, 1000),
                })
        return external_emit

    def _extract_external_event_context(self, body: Any, user: Optional[dict[str, Any]], kwargs: dict[str, Any]) -> dict[str, str]:
        ctx: dict[str, str] = {}

        # Manual overrides are useful for proving the event API path works, but
        # message_id is turn-specific, so this is not a production mechanism.
        if self.valves.EXTERNAL_EVENT_CHAT_ID:
            ctx["chat_id"] = self.valves.EXTERNAL_EVENT_CHAT_ID
            ctx["chat_id_source"] = "Valves.EXTERNAL_EVENT_CHAT_ID"
        if self.valves.EXTERNAL_EVENT_MESSAGE_ID:
            ctx["message_id"] = self.valves.EXTERNAL_EVENT_MESSAGE_ID
            ctx["message_id_source"] = "Valves.EXTERNAL_EVENT_MESSAGE_ID"

        if ctx.get("chat_id") and ctx.get("message_id"):
            return ctx

        dict_sources: list[tuple[str, Any]] = []
        dict_sources.append(("kwargs", kwargs))
        if isinstance(body, dict):
            dict_sources.append(("body", body))
            for k in ("metadata", "__metadata__", "meta", "params", "request", "event", "chat", "message"):
                if isinstance(body.get(k), dict):
                    dict_sources.append((f"body.{k}", body.get(k)))
        if isinstance(user, dict):
            dict_sources.append(("user", user))
        for k in ("metadata", "__metadata__", "meta", "params", "request", "event", "chat", "message"):
            if isinstance(kwargs.get(k), dict):
                dict_sources.append((f"kwargs.{k}", kwargs.get(k)))

        # Direct key search first.
        chat_keys = ["chat_id", "chatId", "chat-id", "conversation_id", "conversationId", "conversation-id"]
        message_keys = [
            "message_id", "messageId", "message-id", "response_message_id", "responseMessageId",
            "assistant_message_id", "assistantMessageId", "current_message_id", "currentMessageId",
        ]
        for source_name, obj in dict_sources:
            if not isinstance(obj, dict):
                continue
            if not ctx.get("chat_id"):
                val, key = self._first_key_recursive(obj, chat_keys)
                if val:
                    ctx["chat_id"] = str(val)
                    ctx["chat_id_source"] = f"{source_name}.{key}"
            if not ctx.get("message_id"):
                val, key = self._first_key_recursive(obj, message_keys)
                if val:
                    ctx["message_id"] = str(val)
                    ctx["message_id_source"] = f"{source_name}.{key}"
            if ctx.get("chat_id") and ctx.get("message_id"):
                return ctx

        # Try request headers if the runner forwards a request object.
        req = kwargs.get("__request__") or kwargs.get("request")
        headers = self._extract_headers(req)
        if isinstance(body, dict):
            body_headers = body.get("headers") or body.get("request_headers")
            if isinstance(body_headers, dict):
                headers.update({str(k).lower(): str(v) for k, v in body_headers.items()})

        if headers:
            chat_header_keys = [
                "x-openwebui-chat-id", "x-open-webui-chat-id", "x-owui-chat-id",
                "x-chat-id", "chat-id", "chat_id",
            ]
            message_header_keys = [
                "x-openwebui-message-id", "x-open-webui-message-id", "x-owui-message-id",
                "x-message-id", "message-id", "message_id",
            ]
            if not ctx.get("chat_id"):
                for k in chat_header_keys:
                    if headers.get(k):
                        ctx["chat_id"] = headers[k]
                        ctx["chat_id_source"] = f"header.{k}"
                        break
            if not ctx.get("message_id"):
                for k in message_header_keys:
                    if headers.get(k):
                        ctx["message_id"] = headers[k]
                        ctx["message_id_source"] = f"header.{k}"
                        break

        return ctx

    def _first_key_recursive(self, obj: Any, keys: list[str], max_depth: int = 4, _depth: int = 0):
        if _depth > max_depth:
            return None, ""
        if isinstance(obj, dict):
            for k in keys:
                if k in obj and obj[k] not in (None, ""):
                    return obj[k], k
            for k, v in obj.items():
                val, found_key = self._first_key_recursive(v, keys, max_depth, _depth + 1)
                if val:
                    return val, f"{k}.{found_key}"
        elif isinstance(obj, list):
            for i, item in enumerate(obj[:10]):
                val, found_key = self._first_key_recursive(item, keys, max_depth, _depth + 1)
                if val:
                    return val, f"[{i}].{found_key}"
        return None, ""

    def _extract_headers(self, request_obj: Any) -> dict[str, str]:
        headers: dict[str, str] = {}
        if not request_obj:
            return headers
        raw = None
        try:
            raw = getattr(request_obj, "headers", None)
        except Exception:
            raw = None
        if raw is None and isinstance(request_obj, dict):
            raw = request_obj.get("headers")
        try:
            if raw:
                headers = {str(k).lower(): str(v) for k, v in dict(raw).items()}
        except Exception:
            pass
        return headers

    async def _emit(self, event_emitter, description: str, done: bool = False, hidden: bool = False, extra: Optional[dict[str, Any]] = None):
        if not self.valves.ENABLE_UI_STATUS_EVENTS:
            return
        if not event_emitter:
            return
        payload = {"type": "status", "data": {"description": description, "done": done, "hidden": hidden}}
        if extra:
            payload["data"].update(extra)
        try:
            maybe = event_emitter(payload)
            if hasattr(maybe, "__await__"):
                await maybe
        except Exception as exc:
            print(f"[pipeline] event emit failed: {exc}", flush=True)

    def _short_id(self, value: str, n: int = 8) -> str:
        value = str(value or "")
        if len(value) <= n * 2 + 3:
            return value
        return f"{value[:n]}…{value[-n:]}"

    def _debug(self, label: str, data: Any = None):
        if not getattr(self.valves, "DEBUG_PRINTS", True):
            return
        try:
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            if data is None:
                print(f"[pipeline-debug][{ts}] {label}", flush=True)
            elif isinstance(data, str):
                print(f"[pipeline-debug][{ts}] {label}: {data}", flush=True)
            else:
                print(f"[pipeline-debug][{ts}] {label}: {self._short_json(data, 8000)}", flush=True)
        except Exception as exc:
            print(f"[pipeline-debug] failed to print debug log for {label}: {exc}", flush=True)

    def _mask_token(self, token: Optional[str]) -> str:
        token = str(token or "")
        if not token:
            return "<empty>"
        if len(token) <= 8:
            return f"<present:{len(token)} chars>"
        return f"{token[:4]}...{token[-4:]} ({len(token)} chars)"

    def _resolve_token(self, user: Optional[dict[str, Any]]) -> str:
        if self.valves.OWUI_SERVICE_TOKEN:
            return self.valves.OWUI_SERVICE_TOKEN
        if not user:
            return ""
        return str(user.get("token") or user.get("api_key") or user.get("access_token") or "")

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

    def _extract_json(self, text: str) -> dict[str, Any]:
        text = text.strip()
        if text.startswith("{"):
            return json.loads(text)
        match = re.search(r"\{.*\}", text, flags=re.S)
        if match:
            return json.loads(match.group(0))
        raise ValueError(f"No JSON object found in: {text[:200]}")

    def _split_csv(self, value: str) -> list[str]:
        blocked = {"-", "none", "null", "n/a", "na"}
        return [x.strip() for x in (value or "").split(",") if x.strip() and x.strip().lower() not in blocked]

    def _is_title_generation_task(self, query: str) -> bool:
        q = (query or "").lstrip()
        return q.startswith("### Task:\nGenerate a concise, 3-5 word title") or 'JSON format: { "title":' in q

    def _simple_title_response(self, query: str) -> str:
        # Open WebUI sometimes sends internal title-generation prompts through
        # the selected model. Do not run KB/Web/GIS research for those prompts.
        lower = query.lower()
        if "геофиз" in lower or "бурен" in lower or "скваж" in lower:
            return json.dumps({"title": "🗺️ Георазведочный анализ"}, ensure_ascii=False)
        if "pipeline" in lower or "langgraph" in lower:
            return json.dumps({"title": "🔧 Pipeline Debug"}, ensure_ascii=False)
        return json.dumps({"title": "🧭 Research Chat"}, ensure_ascii=False)

    def _flatten_once(self, value: list[Any]) -> list[Any]:
        out: list[Any] = []
        for item in value:
            if isinstance(item, list):
                out.extend(item)
            else:
                out.append(item)
        return out

    def _short_json(self, data: Any, limit: int = 2000) -> str:
        try:
            text = json.dumps(data, ensure_ascii=False, indent=2)
        except Exception:
            text = str(data)
        return text[:limit]
