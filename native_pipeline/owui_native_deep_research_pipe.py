"""
title: OWUI Native Deep Research Pipe
author: ChatGPT
version: 0.0.2-native-event-emitter-ui-knowledge
license: MIT
requirements: httpx>=0.27.0, pydantic>=2.0.0

Native Open WebUI Pipe Function version.

Where to use:
- Open WebUI -> Workspace/Admin -> Functions -> New Function
- Paste this whole file
- Enable it as a Pipe/custom model

Why this version exists:
- The external ghcr.io/open-webui/pipelines service is called like an
  OpenAI-compatible endpoint and may not receive __event_emitter__.
- Native Open WebUI Functions/Pipes can receive __event_emitter__, so the UI can
  show which agent/tool is running.

Architecture:
User -> Native Pipe -> Supervisor -> KB Agent + Web Agent + GIS Agent -> Synthesis

Knowledge selection:
- Prefer Knowledge selected in the Open WebUI chat/model UI when it is passed via body["files"], __files__, or __metadata__["files"].
- Fall back to DEFAULT_KNOWLEDGE_IDS when UI selection is absent.

This version intentionally avoids LangGraph so it is easier to run inside the
Open WebUI main container. Multi-agent fan-out is implemented with asyncio.gather.
"""

import asyncio
import json
import os
import re
import time
import traceback
from typing import Any, Optional

import httpx
from pydantic import BaseModel, Field


class Pipe:
    class Valves(BaseModel):
        PIPE_NAME: str = Field(default="OWUI Native Deep Research Pipe")

        LLM_BASE_URL: str = Field(
            default=os.getenv("AGENT_LLM_BASE_URL", os.getenv("VLLM_BASE_URL", "http://127.0.0.1:11436/v1")),
            description="OpenAI-compatible base URL, e.g. http://127.0.0.1:11436/v1, http://host.docker.internal:11436/v1, or https://openrouter.ai/api/v1.",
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
            description="Open WebUI base URL as seen from the Pipe. Default is the currently verified OWUI URL.",
        )
        OWUI_SERVICE_TOKEN: str = Field(
            default=os.getenv("OWUI_SERVICE_TOKEN", ""),
            description="Recommended: admin/service API key or JWT for OWUI API calls. If empty, this Pipe tries __user__ token fields.",
        )
        DEFAULT_KNOWLEDGE_IDS: str = Field(
            default=os.getenv("DEFAULT_KNOWLEDGE_IDS", "2a0b4bcd-aa58-452e-a01d-e90cd16a3229"),
            description="Fallback comma-separated retrieval collection / knowledge IDs. UI-selected Knowledge is preferred when available.",
        )
        KB_TOP_K: int = Field(default=5)
        KB_MAX_AUTO_KB: int = Field(default=3)
        PREFER_UI_SELECTED_KNOWLEDGE: bool = Field(
            default=True,
            description="Prefer Knowledge selected in the Open WebUI chat/model UI when body['files'], __files__, or __metadata__['files'] contains collection IDs.",
        )
        FALLBACK_TO_DEFAULT_KNOWLEDGE_IDS: bool = Field(
            default=True,
            description="Use DEFAULT_KNOWLEDGE_IDS when no UI-selected Knowledge IDs are found.",
        )
        OWUI_HYBRID_BM25_WEIGHT: float = Field(default=0.5)

        ENABLE_KB_AGENT: bool = Field(default=True)
        ENABLE_WEB_AGENT: bool = Field(default=True)
        ENABLE_GIS_AGENT: bool = Field(default=True)
        AUTO_ROUTE_WITH_LLM: bool = Field(
            default=False,
            description="Disabled by default because Qwen reasoning mode may return content=null for short JSON router calls.",
        )

        WEB_SEARCH_ENDPOINT: str = Field(default="/api/v1/retrieval/process/web/search")
        GIS_BASE_URL: str = Field(default=os.getenv("GIS_BASE_URL", "http://127.0.0.1:10002"))
        GIS_LIST_PROJECTS_ENDPOINT: str = Field(default="/list_projects")

        REQUEST_TIMEOUT_SECONDS: float = Field(default=120.0)
        SHOW_DEBUG_IN_ANSWER: bool = Field(default=False)
        DEBUG_PRINTS: bool = Field(default=True)
        DEBUG_PRINT_RAW_RESPONSES: bool = Field(default=False)
        ENABLE_UI_STATUS_EVENTS: bool = Field(default=True)
        VERBOSE_UI_TOOL_EVENTS: bool = Field(default=True)
        BYPASS_TITLE_GENERATION_TASKS: bool = Field(default=True)

    def __init__(self):
        self.type = "pipe"
        self.id = "owui-native-deep-research"
        self.name = "OWUI Native Deep Research"
        self.valves = self.Valves()
        self._debug("initialized", {
            "LLM_BASE_URL": self.valves.LLM_BASE_URL,
            "LLM_MODEL": self.valves.LLM_MODEL,
            "OWUI_BASE_URL": self.valves.OWUI_BASE_URL,
            "GIS_BASE_URL": self.valves.GIS_BASE_URL,
            "DEFAULT_KNOWLEDGE_IDS": self.valves.DEFAULT_KNOWLEDGE_IDS,
            "OWUI_SERVICE_TOKEN": self._mask_token(self.valves.OWUI_SERVICE_TOKEN),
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
        **kwargs,
    ) -> str:
        """Native Open WebUI Pipe entrypoint."""
        started = time.time()
        messages = self._extract_messages(body, __messages__)
        query = self._latest_user_message(messages)

        self._debug("native pipe called", {
            "body_keys": list(body.keys()) if isinstance(body, dict) else type(body).__name__,
            "has_user": bool(__user__),
            "has_event_emitter": bool(__event_emitter__),
            "has_metadata": bool(__metadata__),
            "chat_id": self._short_id(__chat_id__ or ((__metadata__ or {}).get("chat_id"))),
            "message_id": self._short_id(__message_id__ or ((__metadata__ or {}).get("message_id"))),
            "messages_count": len(messages),
            "kwargs_keys": list(kwargs.keys()),
            "body_files_count": len(body.get("files", [])) if isinstance(body, dict) and isinstance(body.get("files"), list) else 0,
            "metadata_files_count": len((__metadata__ or {}).get("files", [])) if isinstance((__metadata__ or {}).get("files", []), list) else 0,
            "reserved_files_count": len(__files__ or []),
        })

        if self.valves.BYPASS_TITLE_GENERATION_TASKS and self._is_title_generation_task(query):
            await self._emit(__event_emitter__, "🏷️ Generating chat title", done=False)
            title = self._simple_title_from_prompt(query)
            await self._emit(__event_emitter__, "✅ Title generated", done=True)
            return json.dumps({"title": title}, ensure_ascii=False)

        if not query.strip():
            return "Error: no user message found in request body."

        token = self._resolve_token(__user__)
        selected_knowledge_ids = self._extract_selected_knowledge_ids(body, __metadata__, __files__)
        if selected_knowledge_ids:
            self._debug("selected_knowledge_ids_from_ui", selected_knowledge_ids)
        await self._emit(__event_emitter__, "🧭 Deep Research Pipe started", done=False)
        await self._emit(__event_emitter__, "🧭 Routing request across KB/Web/GIS agents…", done=False)

        selected_agents = await self._select_agents(query, __event_emitter__)
        await self._emit(__event_emitter__, f"🧭 Selected agents: {', '.join(selected_agents) if selected_agents else 'synthesis only'}", done=False)

        tasks = []
        task_names = []
        if "kb" in selected_agents:
            tasks.append(self._run_kb_agent(query, token, selected_knowledge_ids, __event_emitter__))
            task_names.append("kb")
        if "web" in selected_agents:
            tasks.append(self._run_web_agent(query, token, __event_emitter__))
            task_names.append("web")
        if "gis" in selected_agents:
            tasks.append(self._run_gis_agent(query, __event_emitter__))
            task_names.append("gis")

        kb_results: list[dict[str, Any]] = []
        web_results: list[dict[str, Any]] = []
        gis_results: list[dict[str, Any]] = []
        errors: list[str] = []
        notes: list[str] = []

        if tasks:
            raw_results = await asyncio.gather(*tasks, return_exceptions=True)
            for name, result in zip(task_names, raw_results):
                if isinstance(result, Exception):
                    err = f"{name.upper()} agent error: {type(result).__name__}: {result}"
                    errors.append(err)
                    await self._emit(__event_emitter__, f"⚠️ {err}", done=False)
                    self._debug("agent exception", {"agent": name, "error": err, "trace": traceback.format_exc()})
                    continue
                if name == "kb":
                    kb_results = result.get("results", [])
                    notes.extend(result.get("notes", []))
                elif name == "web":
                    web_results = result.get("results", [])
                    notes.extend(result.get("notes", []))
                elif name == "gis":
                    gis_results = result.get("results", [])
                    notes.extend(result.get("notes", []))

        await self._emit(
            __event_emitter__,
            f"🧩 Synthesis Agent started — KB:{len(kb_results)} Web:{len(web_results)} GIS:{len(gis_results)}", 
            done=False,
        )

        answer = await self._synthesize(
            query=query,
            kb_results=kb_results,
            web_results=web_results,
            gis_results=gis_results,
            errors=errors,
            notes=notes,
        )
        elapsed = time.time() - started
        await self._emit(__event_emitter__, f"✅ Deep Research finished in {elapsed:.1f}s", done=True)
        return answer

    async def _select_agents(self, query: str, event_emitter=None) -> list[str]:
        enabled = []
        if self.valves.ENABLE_KB_AGENT:
            enabled.append("kb")
        if self.valves.ENABLE_WEB_AGENT:
            enabled.append("web")
        if self.valves.ENABLE_GIS_AGENT:
            enabled.append("gis")

        if not self.valves.AUTO_ROUTE_WITH_LLM:
            selected = self._heuristic_route(query, enabled)
            self._debug("select_agents:heuristic", selected)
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
                max_tokens=512,
                json_mode=True,
            )
            data = self._extract_json(raw)
            selected = [a for a in data.get("agents", []) if a in enabled]
            return selected or self._heuristic_route(query, enabled)
        except Exception as exc:
            self._debug("select_agents:llm_failed_fallback", f"{type(exc).__name__}: {exc}")
            return self._heuristic_route(query, enabled)

    def _heuristic_route(self, query: str, enabled: list[str]) -> list[str]:
        q = query.lower()
        selected: list[str] = []
        gis_words = [
            "gis", "arcgis", "map", "maps", "layer", "layers", "coordinate",
            "координ", "карта", "слой", "слои", "гео", "геолог", "простран",
            "spatial", "polygon", "raster", "аномал", "скваж", "месторожд", "участок",
        ]
        web_words = ["latest", "current", "today", "news", "web", "internet", "сейчас", "новост", "актуаль", "2026"]
        kb_words = ["document", "docs", "kb", "knowledge", "internal", "project", "owui", "документ", "база", "знани", "проект", "лекын", "тальбей"]
        if "gis" in enabled and any(w in q for w in gis_words):
            selected.append("gis")
        if "kb" in enabled and (any(w in q for w in kb_words) or not selected):
            selected.append("kb")
        if "web" in enabled and (any(w in q for w in web_words) or len(query) > 80):
            selected.append("web")
        if not selected and "kb" in enabled:
            selected.append("kb")
        if not selected and "web" in enabled:
            selected.append("web")
        # Research-style prompts benefit from KB + web when available.
        if len(query) > 80:
            if "kb" in enabled and "kb" not in selected:
                selected.append("kb")
            if "web" in enabled and "web" not in selected:
                selected.append("web")
        return selected

    def _extract_selected_knowledge_ids(
        self,
        body: Any,
        metadata: Optional[dict[str, Any]] = None,
        reserved_files: Optional[list[dict[str, Any]]] = None,
    ) -> list[str]:
        """Best-effort extraction of Knowledge IDs selected in Open WebUI UI.

        In native Open WebUI Pipes, selected files/knowledge can appear in multiple
        places depending on OWUI version and how the user attached them:
        - body["files"]
        - __metadata__["files"]
        - __files__

        Knowledge collections are usually represented as type=collection/knowledge
        with an id/collection_name/collection_id. This function intentionally avoids
        assuming one exact schema and recursively searches common shapes.
        """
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
            if isinstance(value, list):
                for v in value:
                    add_candidate(v)
                return
            if isinstance(value, tuple):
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
                nested = value.get(key)
                if nested is not None:
                    add_candidate(nested)

        for src in sources:
            add_candidate(src)

        return self._dedupe_keep_order(ids)

    async def _run_kb_agent(self, query: str, token: str, ui_knowledge_ids: Optional[list[str]] = None, event_emitter=None) -> dict[str, Any]:
        await self._emit(event_emitter, "📚 KB Agent started", done=False)
        if not token:
            msg = "No OWUI token available; cannot query knowledge bases."
            await self._emit(event_emitter, f"⚠️ KB Agent: {msg}", done=False)
            return {"results": [{"source": "Open WebUI KB", "content": msg}], "notes": [msg]}

        kb_ids: list[str] = []
        ui_knowledge_ids = ui_knowledge_ids or []
        if self.valves.PREFER_UI_SELECTED_KNOWLEDGE and ui_knowledge_ids:
            kb_ids = self._dedupe_keep_order(ui_knowledge_ids)
            await self._emit(
                event_emitter,
                "📚 KB Agent using UI-selected Knowledge: " + ", ".join(self._short_id(x) for x in kb_ids),
                done=False,
            )
        elif self.valves.FALLBACK_TO_DEFAULT_KNOWLEDGE_IDS:
            kb_ids = self._split_csv(self.valves.DEFAULT_KNOWLEDGE_IDS)
            if kb_ids:
                await self._emit(
                    event_emitter,
                    "📚 KB Agent using fallback DEFAULT_KNOWLEDGE_IDS: " + ", ".join(self._short_id(x) for x in kb_ids),
                    done=False,
                )

        if not kb_ids:
            await self._emit(event_emitter, "📚 KB Agent → listing visible knowledge bases", done=False)
            kb_ids = await self._list_visible_knowledge_ids(token)
            kb_ids = kb_ids[: max(0, self.valves.KB_MAX_AUTO_KB)]

        if not kb_ids:
            msg = "No UI-selected Knowledge, no DEFAULT_KNOWLEDGE_IDS fallback, and no visible KB IDs could be auto-listed."
            await self._emit(event_emitter, f"⚠️ KB Agent: {msg}", done=False)
            return {"results": [{"source": "Open WebUI KB", "content": msg}], "notes": [msg]}

        async def one(kb_id: str):
            return await self._search_knowledge_base(token, kb_id, query, event_emitter)

        batches = await asyncio.gather(*(one(kb) for kb in kb_ids), return_exceptions=True)
        results: list[dict[str, Any]] = []
        errors = []
        for kb_id, item in zip(kb_ids, batches):
            if isinstance(item, Exception):
                err = f"KB:{kb_id} search failed: {type(item).__name__}: {item}"
                errors.append(err)
                results.append({"source": f"KB:{kb_id}", "content": err})
                await self._emit(event_emitter, f"⚠️ {err}", done=False)
            else:
                results.extend(item)

        await self._emit(event_emitter, f"✅ KB Agent finished: {len(results)} result(s)", done=False)
        return {"results": results, "notes": [f"KB searched: {kb_ids}", *errors]}

    async def _list_visible_knowledge_ids(self, token: str) -> list[str]:
        # Some deployments return the SPA index.html for /api/v1/knowledge; handle gracefully.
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

    async def _search_knowledge_base(self, token: str, kb_id: str, query: str, event_emitter=None) -> list[dict[str, Any]]:
        payload = {
            "collection_names": [kb_id],
            "query": query,
            "k": self.valves.KB_TOP_K,
            "hybrid_bm25_weight": self.valves.OWUI_HYBRID_BM25_WEIGHT,
        }
        await self._emit(event_emitter, f"📚 KB Agent → query collection {self._short_id(kb_id)}", done=False)
        data = await self._owui_request("POST", "/api/v1/retrieval/query/collection", token=token, json_body=payload)
        chunks = self._normalize_retrieval_results(data)
        await self._emit(event_emitter, f"📚 KB Agent ← {len(chunks)} chunk(s) from {self._short_id(kb_id)}", done=False)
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
        data = await self._owui_request(
            "POST",
            self.valves.WEB_SEARCH_ENDPOINT,
            token=token,
            json_body={"queries": [query]},
        )
        results = self._normalize_web_results(data)
        await self._emit(event_emitter, f"🌐 Web Agent ← {len(results)} source(s)", done=False)
        await self._emit(event_emitter, f"✅ Web Agent finished: {len(results)} source(s)", done=False)
        return {"results": results, "notes": [f"Web search returned {len(results)} source(s)."]}

    def _normalize_web_results(self, data: Any) -> list[dict[str, Any]]:
        candidates: list[Any] = []
        if isinstance(data, dict):
            # OWUI web search often returns {'items': [{'link','title','snippet'}], 'filenames': [...]}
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
                content_lines.append(
                    f"- {p.get('id')}: {p.get('name')} ({p.get('layers_count')} layers, attachments={p.get('has_attachments')})"
                )
        content_lines.append("This is project metadata only; detailed anomaly/well recommendations require querying project layers or analysis endpoints next.")
        result = {"source": f"GIS:{self.valves.GIS_LIST_PROJECTS_ENDPOINT}", "content": "\n".join(content_lines), "metadata": data}
        await self._emit(event_emitter, "✅ GIS Agent finished: 1 result", done=False)
        return {"results": [result], "notes": [f"GIS listed {len(projects)} project(s)."]}

    async def _synthesize(
        self,
        query: str,
        kb_results: list[dict[str, Any]],
        web_results: list[dict[str, Any]],
        gis_results: list[dict[str, Any]],
        errors: list[str],
        notes: list[str],
    ) -> str:
        context_parts = []
        context_parts.extend(self._format_results("Knowledge Base", kb_results))
        context_parts.extend(self._format_results("Web", web_results))
        context_parts.extend(self._format_results("GIS", gis_results))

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
            f"User query:\n{query}\n\n"
            f"Agent results:\n{chr(10).join(context_parts) if context_parts else 'No external agent results.'}\n\n"
            f"Errors, if any:\n{json.dumps(errors, ensure_ascii=False)}"
        )
        answer = await self._chat_completion(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=self.valves.LLM_TEMPERATURE,
            max_tokens=self.valves.LLM_MAX_TOKENS,
        )
        if self.valves.SHOW_DEBUG_IN_ANSWER:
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
            # vLLM Qwen reasoning mode may put text into reasoning/reasoning_content.
            content = msg.get("reasoning_content") or msg.get("reasoning") or choice.get("text") or ""
        return str(content)

    async def _owui_request(self, method: str, path: str, token: str, json_body: Optional[dict[str, Any]] = None) -> Any:
        base = self.valves.OWUI_BASE_URL.rstrip("/")
        url = f"{base}{path if path.startswith('/') else '/' + path}"
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        self._debug("owui_request", {
            "method": method.upper(),
            "url": url,
            "headers": {**headers, "Authorization": self._mask_token(headers.get("Authorization", ""))},
            "json": json_body,
        })
        async with httpx.AsyncClient(timeout=self.valves.REQUEST_TIMEOUT_SECONDS) as client:
            resp = await client.request(method.upper(), url, headers=headers, json=json_body)
            self._debug("owui_response_status", {"status_code": resp.status_code, "url": url, "content_type": resp.headers.get("content-type", "")})
            if self.valves.DEBUG_PRINT_RAW_RESPONSES:
                self._debug("owui_response_text", resp.text[:4000])
            resp.raise_for_status()
            if not resp.content:
                return {}
            content_type = resp.headers.get("content-type", "")
            if "application/json" not in content_type and resp.text.lstrip().startswith("<!doctype html"):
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
            if resp.content:
                return resp.json()
            return {}

    async def _emit(self, event_emitter, description: str, done: bool = False):
        if not self.valves.ENABLE_UI_STATUS_EVENTS:
            return
        if not event_emitter:
            self._debug("event_emitter_missing", description)
            return
        try:
            await event_emitter({
                "type": "status",
                "data": {"description": description, "done": done, "hidden": False},
            })
        except Exception as exc:
            self._debug("event_emit_failed", f"{type(exc).__name__}: {exc}")

    def _resolve_token(self, user: Optional[dict[str, Any]]) -> str:
        if self.valves.OWUI_SERVICE_TOKEN and self.valves.OWUI_SERVICE_TOKEN.strip() != "-":
            return self.valves.OWUI_SERVICE_TOKEN.strip()
        if not user:
            return ""
        for key in ("token", "api_key", "access_token", "id_token"):
            val = user.get(key)
            if val:
                return str(val)
        return ""

    def _extract_messages(self, body: Any, reserved_messages: Optional[list[dict[str, Any]]] = None) -> list[dict[str, Any]]:
        if reserved_messages:
            return reserved_messages
        if isinstance(body, dict):
            return body.get("messages") or []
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

    def _is_title_generation_task(self, query: str) -> bool:
        q = (query or "").strip().lower()
        return q.startswith("### task:\ngenerate a concise") and "json format" in q and "title" in q

    def _simple_title_from_prompt(self, query: str) -> str:
        # Keep deterministic and avoid sending title generation through all agents.
        q = query.lower()
        if any(w in q for w in ["гео", "скваж", "месторожд", "аномал", "gis"]):
            return "🗺️ Георазведочный анализ"
        return "🔎 Research Summary"

    def _extract_json(self, text: str) -> dict[str, Any]:
        text = (text or "").strip()
        if text.startswith("{"):
            return json.loads(text)
        match = re.search(r"\{.*\}", text, flags=re.S)
        if match:
            return json.loads(match.group(0))
        raise ValueError(f"No JSON object found in: {text[:200]}")

    def _split_csv(self, value: str) -> list[str]:
        return self._dedupe_keep_order([x.strip() for x in (value or "").split(",") if x.strip() and x.strip() != "-"])

    def _dedupe_keep_order(self, values: list[str]) -> list[str]:
        seen = set()
        out: list[str] = []
        for value in values or []:
            v = str(value or "").strip()
            if not v or v == "-" or v in seen:
                continue
            seen.add(v)
            out.append(v)
        return out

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

    def _mask_token(self, token: str) -> str:
        token = str(token or "")
        if not token:
            return "<empty>"
        if token.startswith("Bearer "):
            raw = token[len("Bearer "):]
            return "Bearer " + self._mask_token(raw)
        if len(token) <= 12:
            return f"<present:{len(token)} chars>"
        return f"{token[:4]}...{token[-4:]} ({len(token)} chars)"

    def _short_id(self, value: Optional[str]) -> str:
        value = str(value or "")
        if not value:
            return ""
        if len(value) <= 12:
            return value
        return f"{value[:6]}…{value[-6:]}"

    def _debug(self, label: str, data: Any = None):
        if not self.valves.DEBUG_PRINTS:
            return
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        try:
            if data is None:
                print(f"[native-pipe-debug][{ts}] {label}")
            elif isinstance(data, str):
                print(f"[native-pipe-debug][{ts}] {label}: {data}")
            else:
                print(f"[native-pipe-debug][{ts}] {label}: {json.dumps(data, ensure_ascii=False, indent=2)[:8000]}")
        except Exception:
            print(f"[native-pipe-debug][{ts}] {label}: <unprintable>")
