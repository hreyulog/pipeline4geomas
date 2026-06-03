"""
title: OWUI Deep Research LangGraph Pipeline
author: ChatGPT
version: 0.1.0
license: MIT
requirements: httpx>=0.27.0, pydantic>=2.0.0, langgraph>=0.2.0

Upload this file to Open WebUI Pipelines. It is a single-file MVP for a
multi-agent research pipeline:

OWUI -> Pipeline -> LangGraph supervisor -> KB / Web / GIS nodes -> synthesis.

The implementation intentionally uses OpenAI-compatible HTTP calls instead of
LangChain model wrappers so it can talk directly to vLLM, OpenRouter, LiteLLM,
or any compatible /v1/chat/completions endpoint.
"""

from __future__ import annotations

import asyncio
import json
import operator
import os
import re
import time
from typing import Any, Dict, List, Optional, TypedDict, Annotated

import httpx
from pydantic import BaseModel, Field


class ResearchState(TypedDict, total=False):
    query: str
    messages: List[Dict[str, Any]]
    user_token: str
    selected_agents: List[str]
    kb_results: Annotated[List[Dict[str, Any]], operator.add]
    web_results: Annotated[List[Dict[str, Any]], operator.add]
    gis_results: Annotated[List[Dict[str, Any]], operator.add]
    agent_notes: Annotated[List[str], operator.add]
    errors: Annotated[List[str], operator.add]
    final_answer: str
    started_at: float
    _event_emitter: Any


class Pipeline:
    class Valves(BaseModel):
        PIPELINE_NAME: str = Field(
            default="OWUI Deep Research LangGraph",
            description="Display name used in logs.",
        )

        LLM_BASE_URL: str = Field(
            default=os.getenv("AGENT_LLM_BASE_URL", os.getenv("VLLM_BASE_URL", "http://host.docker.internal:11436/v1")),
            description="OpenAI-compatible base URL, for example http://host.docker.internal:11436/v1 or https://openrouter.ai/api/v1.",
        )
        LLM_API_KEY: str = Field(
            default=os.getenv("AGENT_LLM_API_KEY", os.getenv("VLLM_API_KEY", "EMPTY")),
            description="API key for the OpenAI-compatible endpoint. Use EMPTY for local vLLM if no auth is configured.",
        )
        LLM_MODEL: str = Field(
            default=os.getenv("AGENT_LLM_MODEL", os.getenv("VLLM_MODEL", "Qwen/Qwen3.5-35B-A3B-GPTQ-Int4")),
            description="Model name passed to /v1/chat/completions.",
        )
        LLM_TEMPERATURE: float = Field(default=0.2, description="Default model temperature.")
        LLM_MAX_TOKENS: int = Field(default=4096, description="Max tokens for synthesis calls.")

        OWUI_BASE_URL: str = Field(
            default=os.getenv("OWUI_BASE_URL", "http://open-webui:3000"),
            description="Base URL of the Open WebUI instance as seen from the Pipelines container/process.",
        )
        OWUI_SERVICE_TOKEN: str = Field(
            default=os.getenv("OWUI_SERVICE_TOKEN", ""),
            description="Optional service token. If empty, the pipeline uses __user__['token'] when OWUI provides it.",
        )
        DEFAULT_KNOWLEDGE_IDS: str = Field(
            default=os.getenv("DEFAULT_KNOWLEDGE_IDS", ""),
            description="Comma-separated knowledge base IDs to search. If empty, the KB agent lists available KBs and searches up to KB_MAX_AUTO_KB knowledge bases.",
        )
        KB_TOP_K: int = Field(default=5, description="Number of chunks requested per KB query.")
        KB_MAX_AUTO_KB: int = Field(default=3, description="When DEFAULT_KNOWLEDGE_IDS is empty, search at most this many visible KBs.")

        ENABLE_KB_AGENT: bool = Field(default=True, description="Enable knowledge-base research node.")
        ENABLE_WEB_AGENT: bool = Field(default=True, description="Enable web-search research node through OWUI web search.")
        ENABLE_GIS_AGENT: bool = Field(default=True, description="Enable GIS research node.")
        AUTO_ROUTE_WITH_LLM: bool = Field(default=True, description="Use LLM router first, then fall back to keyword routing.")

        WEB_SEARCH_ENDPOINT: str = Field(
            default="/api/v1/retrieval/process/web/search",
            description="OWUI web search endpoint.",
        )
        INDEX_WEB_RESULTS: bool = Field(
            default=False,
            description="If true, index found URLs into INDEX_COLLECTION_NAME using /retrieval/process/web?overwrite=false. Keep false for first tests.",
        )
        INDEX_COLLECTION_NAME: str = Field(
            default="pipeline-web-research",
            description="Collection used when INDEX_WEB_RESULTS is enabled.",
        )
        MAX_WEB_URLS_TO_INDEX: int = Field(default=3, description="Max web result URLs to index per request.")

        GIS_BASE_URL: str = Field(
            default=os.getenv("GIS_BASE_URL", "http://host.docker.internal:10002"),
            description="Base URL for arcgis_mcp REST API server.",
        )
        GIS_HEALTH_ENDPOINT: str = Field(
            default="/list_projects",
            description="Initial GIS endpoint used by the MVP GIS node. Replace with a specific endpoint later.",
        )

        REQUEST_TIMEOUT_SECONDS: float = Field(default=120.0, description="HTTP and graph timeout in seconds.")
        SHOW_DEBUG: bool = Field(default=False, description="Append debug notes and errors to final answer.")

    def __init__(self):
        self.name = "OWUI Deep Research LangGraph"
        self.valves = self.Valves()
        self._graph = None

    async def on_startup(self):
        print(f"[pipeline] {self.name} started")

    async def on_shutdown(self):
        print(f"[pipeline] {self.name} stopped")

    async def pipe(
        self,
        body: Any = None,
        __user__: Optional[Dict[str, Any]] = None,
        __event_emitter__=None,
        *args,
        **kwargs,
    ) -> str:
        """
        Preferred OWUI signature:
            async def pipe(self, body: dict, __user__: dict, __event_emitter__=None)

        Also handles the older Pipelines signature best-effort:
            pipe(user_message: str, model_id: str, messages: list, body: dict)
        """
        body, __user__, __event_emitter__ = self._normalize_pipe_args(
            body, __user__, __event_emitter__, args, kwargs
        )

        messages = body.get("messages", []) if isinstance(body, dict) else []
        query = self._latest_user_message(messages) or str(body.get("user_message", ""))
        if not query.strip():
            return "Error: no user message found in request body."

        token = self._resolve_token(__user__)
        await self._emit(__event_emitter__, "🧭 Routing request across research agents...", done=False)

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
            "_event_emitter": __event_emitter__,
        }

        try:
            graph = self._get_graph()
            result = await asyncio.wait_for(
                graph.ainvoke(state, config={"recursion_limit": 20}),
                timeout=self.valves.REQUEST_TIMEOUT_SECONDS,
            )
            await self._emit(__event_emitter__, "✅ Research pipeline finished", done=True)
            return result.get("final_answer") or "No final answer was produced."
        except Exception as exc:
            await self._emit(__event_emitter__, "❌ Research pipeline failed", done=True)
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
                "Missing dependency 'langgraph'. Install pipeline requirements: "
                "pip install 'langgraph>=0.2.0' 'httpx>=0.27.0' 'pydantic>=2.0.0'"
            ) from exc

        async def supervisor_node(state: ResearchState) -> Dict[str, Any]:
            selected = await self._select_agents(state)
            await self._emit(
                state.get("_event_emitter"),
                f"🧭 Selected agents: {', '.join(selected) if selected else 'synthesis only'}",
                done=False,
            )
            return {"selected_agents": selected, "agent_notes": [f"Supervisor selected: {selected}"]}

        def route_from_supervisor(state: ResearchState):
            selected = state.get("selected_agents") or []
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

        async def kb_node(state: ResearchState) -> Dict[str, Any]:
            await self._emit(state.get("_event_emitter"), "📚 Searching Open WebUI knowledge bases...", done=False)
            try:
                results = await self._kb_research(state["query"], state.get("user_token", ""))
                return {"kb_results": results, "agent_notes": [f"KB agent returned {len(results)} item(s)."]}
            except Exception as exc:
                return {"errors": [f"KB agent error: {type(exc).__name__}: {exc}"]}

        async def web_node(state: ResearchState) -> Dict[str, Any]:
            await self._emit(state.get("_event_emitter"), "🌐 Running OWUI web search...", done=False)
            try:
                results = await self._web_research(state["query"], state.get("user_token", ""))
                return {"web_results": results, "agent_notes": [f"Web agent returned {len(results)} item(s)."]}
            except Exception as exc:
                return {"errors": [f"Web agent error: {type(exc).__name__}: {exc}"]}

        async def gis_node(state: ResearchState) -> Dict[str, Any]:
            await self._emit(state.get("_event_emitter"), "🗺️ Querying GIS REST API...", done=False)
            try:
                results = await self._gis_research(state["query"])
                return {"gis_results": results, "agent_notes": [f"GIS agent returned {len(results)} item(s)."]}
            except Exception as exc:
                return {"errors": [f"GIS agent error: {type(exc).__name__}: {exc}"]}

        async def synthesis_node(state: ResearchState) -> Dict[str, Any]:
            await self._emit(state.get("_event_emitter"), "🧩 Synthesizing final answer...", done=False)
            answer = await self._synthesize(state)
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

    async def _select_agents(self, state: ResearchState) -> List[str]:
        query = state["query"]
        enabled = []
        if self.valves.ENABLE_KB_AGENT:
            enabled.append("kb")
        if self.valves.ENABLE_WEB_AGENT:
            enabled.append("web")
        if self.valves.ENABLE_GIS_AGENT:
            enabled.append("gis")

        if not self.valves.AUTO_ROUTE_WITH_LLM:
            return self._heuristic_route(query, enabled)

        prompt = (
            "You are a router for a multi-agent research pipeline. "
            "Return strict JSON only: {\"agents\": [\"kb\", \"web\", \"gis\"]}.\n"
            "Rules:\n"
            "- kb: use for internal/project/document/knowledge-base questions.\n"
            "- web: use for current, external, public, or fact-checking questions.\n"
            "- gis: use for maps, geospatial, ArcGIS, coordinates, layers, projects, geology, or spatial analysis.\n"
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
            data = self._extract_json(raw)
            selected = [a for a in data.get("agents", []) if a in enabled]
            return selected or self._heuristic_route(query, enabled)
        except Exception:
            return self._heuristic_route(query, enabled)

    def _heuristic_route(self, query: str, enabled: List[str]) -> List[str]:
        q = query.lower()
        selected = []
        gis_words = ["gis", "arcgis", "map", "maps", "layer", "layers", "coordinate", "координ", "карта", "слой", "гео", "геолог", "spatial", "polygon", "raster"]
        web_words = ["latest", "current", "today", "news", "web", "internet", "сейчас", "новост", "актуаль", "latest", "2026"]
        kb_words = ["document", "docs", "kb", "knowledge", "internal", "project", "owui", "документ", "база", "знани", "проект"]
        if "gis" in enabled and any(w in q for w in gis_words):
            selected.append("gis")
        if "web" in enabled and any(w in q for w in web_words):
            selected.append("web")
        if "kb" in enabled and (any(w in q for w in kb_words) or not selected):
            selected.append("kb")
        if "web" in enabled and not selected:
            selected.append("web")
        # For research-like prompts, combine KB + web by default.
        if len(query) > 80:
            if "kb" in enabled and "kb" not in selected:
                selected.append("kb")
            if "web" in enabled and "web" not in selected:
                selected.append("web")
        return selected

    async def _kb_research(self, query: str, token: str) -> List[Dict[str, Any]]:
        if not token:
            return [{"source": "Open WebUI KB", "content": "No OWUI token available; cannot query knowledge bases."}]

        kb_ids = self._split_csv(self.valves.DEFAULT_KNOWLEDGE_IDS)
        if not kb_ids:
            kb_ids = await self._list_visible_knowledge_ids(token)
            kb_ids = kb_ids[: max(0, self.valves.KB_MAX_AUTO_KB)]

        if not kb_ids:
            return [{"source": "Open WebUI KB", "content": "No knowledge bases configured or visible to the current user."}]

        async def one(kb_id: str):
            return await self._search_knowledge_base(token, kb_id, query)

        batches = await asyncio.gather(*(one(kb) for kb in kb_ids), return_exceptions=True)
        results: List[Dict[str, Any]] = []
        for kb_id, item in zip(kb_ids, batches):
            if isinstance(item, Exception):
                results.append({"source": f"KB:{kb_id}", "content": f"Search failed: {type(item).__name__}: {item}"})
            else:
                results.extend(item)
        return results[: self.valves.KB_TOP_K * max(1, len(kb_ids))]

    async def _list_visible_knowledge_ids(self, token: str) -> List[str]:
        data = await self._owui_request("GET", "/api/v1/knowledge", token=token)
        items = data.get("data", data) if isinstance(data, dict) else data
        ids = []
        if isinstance(items, list):
            for kb in items:
                if isinstance(kb, dict) and kb.get("id"):
                    ids.append(str(kb["id"]))
        return ids

    async def _search_knowledge_base(self, token: str, kb_id: str, query: str) -> List[Dict[str, Any]]:
        payloads = [
            ("/api/v1/retrieval/query/collection", {"collection_names": [kb_id], "query": query, "k": self.valves.KB_TOP_K}),
            ("/api/v1/retrieval/query/doc", {"collection_name": kb_id, "query": query, "k": self.valves.KB_TOP_K}),
        ]
        last_error = None
        for path, payload in payloads:
            try:
                data = await self._owui_request("POST", path, token=token, json_body=payload)
                chunks = self._normalize_retrieval_results(data)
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
                continue
        if last_error:
            raise last_error
        return []

    def _normalize_retrieval_results(self, data: Any) -> List[Dict[str, Any]]:
        chunks: List[Dict[str, Any]] = []

        def add(content: Any, metadata: Optional[dict] = None, score: Any = None):
            if content is None:
                return
            text = str(content).strip()
            if text:
                chunks.append({"content": text, "metadata": metadata or {}, "score": score})

        if isinstance(data, dict):
            # Common OWUI shapes have documents/metadatas/distances as parallel arrays.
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

    async def _web_research(self, query: str, token: str) -> List[Dict[str, Any]]:
        if not token:
            return [{"source": "OWUI Web Search", "content": "No OWUI token available; cannot call OWUI web search."}]

        data = await self._owui_request(
            "POST",
            self.valves.WEB_SEARCH_ENDPOINT,
            token=token,
            json_body={"queries": [query]},
        )
        results = self._normalize_web_results(data)

        if self.valves.INDEX_WEB_RESULTS:
            urls = [r.get("url") for r in results if r.get("url")]
            await self._index_web_urls(token, urls[: self.valves.MAX_WEB_URLS_TO_INDEX])

        return results or [{"source": "OWUI Web Search", "content": f"Raw response: {self._short_json(data)}"}]

    def _normalize_web_results(self, data: Any) -> List[Dict[str, Any]]:
        candidates: List[Any] = []
        if isinstance(data, dict):
            for key in ("results", "data", "documents", "sources"):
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
                key = url or title + content[:80]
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

    async def _index_web_urls(self, token: str, urls: List[str]) -> None:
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

    async def _gis_research(self, query: str) -> List[Dict[str, Any]]:
        # MVP: verify GIS connectivity and provide project/context data to synthesis.
        # Replace/extend this with specific gis_* endpoint calls as the REST API contract is finalized.
        data = await self._gis_request("POST", self.valves.GIS_HEALTH_ENDPOINT, json_body={})
        prompt = (
            "You are a GIS research agent. Summarize whether the GIS API response is relevant "
            "to the user query. Keep it concise and mention what endpoint was called.\n\n"
            f"User query: {query}\n"
            f"Endpoint: {self.valves.GIS_HEALTH_ENDPOINT}\n"
            f"GIS response JSON: {self._short_json(data, 6000)}"
        )
        summary = await self._chat_completion(
            [{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=800,
        )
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

    def _format_results(self, label: str, results: List[Dict[str, Any]]) -> List[str]:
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
        messages: List[Dict[str, str]],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
        json_mode: bool = False,
    ) -> str:
        base = self.valves.LLM_BASE_URL.rstrip("/")
        headers = {"Content-Type": "application/json"}
        if self.valves.LLM_API_KEY:
            headers["Authorization"] = f"Bearer {self.valves.LLM_API_KEY}"
        payload: Dict[str, Any] = {
            "model": self.valves.LLM_MODEL,
            "messages": messages,
            "temperature": self.valves.LLM_TEMPERATURE if temperature is None else temperature,
            "stream": False,
        }
        if max_tokens:
            payload["max_tokens"] = max_tokens
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        async with httpx.AsyncClient(timeout=self.valves.REQUEST_TIMEOUT_SECONDS) as client:
            resp = await client.post(f"{base}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()

        choice = (data.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content")
        if content is None:
            # Some reasoning models may return null content in probes or tool-call flows.
            content = msg.get("reasoning_content") or choice.get("text") or ""
        return str(content)

    async def _owui_request(
        self,
        method: str,
        path: str,
        token: str,
        json_body: Optional[Dict[str, Any]] = None,
    ) -> Any:
        base = self.valves.OWUI_BASE_URL.rstrip("/")
        url = f"{base}{path if path.startswith('/') else '/' + path}"
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        async with httpx.AsyncClient(timeout=self.valves.REQUEST_TIMEOUT_SECONDS) as client:
            resp = await client.request(method.upper(), url, headers=headers, json=json_body)
            resp.raise_for_status()
            if resp.content:
                return resp.json()
            return {}

    async def _gis_request(
        self,
        method: str,
        path: str,
        json_body: Optional[Dict[str, Any]] = None,
    ) -> Any:
        base = self.valves.GIS_BASE_URL.rstrip("/")
        url = f"{base}{path if path.startswith('/') else '/' + path}"
        async with httpx.AsyncClient(timeout=self.valves.REQUEST_TIMEOUT_SECONDS) as client:
            resp = await client.request(method.upper(), url, json=json_body or {})
            resp.raise_for_status()
            if resp.content:
                return resp.json()
            return {}

    async def _emit(self, event_emitter, description: str, done: bool = False):
        if not event_emitter:
            return
        try:
            await event_emitter({"type": "status", "data": {"description": description, "done": done}})
        except Exception as exc:
            print(f"[pipeline] event emit failed: {exc}")

    def _resolve_token(self, user: Optional[Dict[str, Any]]) -> str:
        if self.valves.OWUI_SERVICE_TOKEN:
            return self.valves.OWUI_SERVICE_TOKEN
        if not user:
            return ""
        return str(user.get("token") or user.get("api_key") or user.get("access_token") or "")

    def _latest_user_message(self, messages: List[Dict[str, Any]]) -> str:
        for m in reversed(messages or []):
            if m.get("role") == "user":
                content = m.get("content", "")
                if isinstance(content, list):
                    # Basic support for multimodal OpenAI content arrays.
                    parts = []
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            parts.append(str(part.get("text", "")))
                    return "\n".join(parts)
                return str(content)
        return ""

    def _extract_json(self, text: str) -> Dict[str, Any]:
        text = text.strip()
        if text.startswith("{"):
            return json.loads(text)
        match = re.search(r"\{.*\}", text, flags=re.S)
        if match:
            return json.loads(match.group(0))
        raise ValueError(f"No JSON object found in: {text[:200]}")

    def _split_csv(self, value: str) -> List[str]:
        return [x.strip() for x in (value or "").split(",") if x.strip()]

    def _flatten_once(self, value: List[Any]) -> List[Any]:
        out: List[Any] = []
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
