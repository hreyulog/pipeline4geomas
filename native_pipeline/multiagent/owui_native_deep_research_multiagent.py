from __future__ import annotations

import ast
import inspect
import json
import re
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Optional, ClassVar

import httpx
from pydantic import BaseModel, Field

VERSION = "0.9.4-mainagentyulong-openwebui-router"


def truncate_text(value: Any, limit: int = 400) -> str:
    text = str(value or "").replace("\n", " ").strip()
    return text[:limit] + ("…" if len(text) > limit else "")


class Pipe:
    """Clean multi-agent orchestrator.

    The pipe only routes work to three configured OpenWebUI model agents and
    performs final synthesis. It does not expose or simulate KB/GIS/Web tools
    inside specialist wrappers.
    """

    class Valves(BaseModel):
        # Main router / final synthesis LLM. These are deliberately kept from the
        # previous pipe so the router can still use an OpenAI-compatible endpoint.
        LLM_BASE_URL: str = Field(default="http://127.0.0.1:11436/v1")
        LLM_API_KEY: str = Field(default="EMPTY")
        LLM_MODEL: str = Field(default="mainagentyulong")
        LLM_TEMPERATURE: float = Field(default=0.15)

        # The three specialist model configuration items.
        KB_AGENT_MODEL_ID: str = Field(default="skilledagentyulong")
        GIS_AGENT_MODEL_ID: str = Field(default="skilledagent-gis")
        WEB_AGENT_MODEL_ID: str = Field(default="skilledagent-web")

        # OpenWebUI connection. Usually inferred from __request__. Fill these only
        # when inference/user token is unavailable.
        OWUI_BASE_URL: str = Field(default="")
        OWUI_SERVICE_TOKEN: str = Field(default="")

        STREAM_FINAL_ANSWER: bool = Field(default=True)
        DEBUG_PRINTS: bool = Field(default=False)

        _INTERNAL_DEFAULTS: ClassVar[dict[str, Any]] = {
            "LLM_TIMEOUT_SECONDS": 180.0,
            "LLM_MAX_TOKENS": 4096,
            "FINAL_MAX_TOKENS": 4096,
            "MAIN_MAX_ITERATIONS": 4,
            "OPENWEBUI_AGENT_TIMEOUT_SECONDS": 300.0,
            "OPENWEBUI_AGENT_CHAT_ENDPOINTS": "/api/chat/completions,/api/v1/chat/completions,/chat/completions",
            "OPENWEBUI_AGENT_MODEL_ENDPOINTS": "/api/v1/models/model,/api/models/model,/api/v1/models/{model_id},/api/models/{model_id}",
            "OPENWEBUI_DELEGATE_FETCH_MODEL_CONFIG": True,
            "OPENWEBUI_DELEGATE_FULL_CHAT_PAYLOAD": True,
            "AGENT_HISTORY_ENABLED": True,
            "AGENT_HISTORY_MAX_MESSAGES": 16,
            "AGENT_HISTORY_ITEM_MAX_CHARS": 1800,
            "AGENT_HISTORY_CONTEXT_MAX_CHARS": 9000,
            "SPECIALIST_PACKET_RESULT_MAX_CHARS": 12000,
            "FINAL_SYNTHESIS_PACKET_MAX_CHARS": 32000,
            "FINAL_SYNTHESIS_HISTORY_MAX_CHARS": 7000,
            "SOURCE_MAX_ITEMS": 30,
            "SOURCE_MIN_SNIPPET_CHARS": 30,
            "EMIT_OPENWEBUI_CITATION_EVENTS": True,
            "UI_STATUS_MODE": "compact",
            "UI_AGENT_TASK_MAX_CHARS": 320,
            "UI_AGENT_CONSTRAINTS_MAX_CHARS": 180,
            "UI_AGENT_RESULT_MAX_CHARS": 520,
            "UI_ERROR_MAX_CHARS": 900,
            "FINAL_SYNTHESIS_USE_STREAM": False,
            "SHOW_INTERNAL_ERROR_DETAILS": True,
            "MAIN_AGENT_USE_OPENWEBUI": True,
            "MAIN_AGENT_FALLBACK_TO_EXTERNAL_LLM": False,
            "OPENWEBUI_BYPASS_FILTER": False,
            "OPENWEBUI_BYPASS_MODEL_ACCESS_CONTROL": False,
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
        main_mode = "OpenWebUI model" if bool(getattr(self.valves, "MAIN_AGENT_USE_OPENWEBUI", True)) else "OpenAI-compatible endpoint"
        await self._emit(
            __event_emitter__,
            f"🤖 Main agent: {main_mode} | model: {self.valves.LLM_MODEL} | fallback base: {self.valves.LLM_BASE_URL.rstrip('/')}",
            done=False,
        )
        await self._emit(
            __event_emitter__,
            "🧩 OpenWebUI specialist models (own model prompts) | "
            f"KB={self.valves.KB_AGENT_MODEL_ID} | "
            f"GIS={self.valves.GIS_AGENT_MODEL_ID} | "
            f"WEB={self.valves.WEB_AGENT_MODEL_ID}",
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
            "__files__": __files__ or body.get("files", []) or [],
            "__tool_sources__": [],
            "__latest_user_query__": query,
            "__session_key__": session_key,
            "__specialist_packets__": [],
            "__ran_specialists__": {},
        }

        specialist_scope = self._explicit_specialist_scope(query)
        specialist_tools = self._make_specialist_agent_tools(
            extra_params, specialist_scope
        )
        await self._emit(
            __event_emitter__,
            f"🧠 Main agent → {', '.join(sorted(specialist_tools))} | specialists are OpenWebUI model delegates",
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
                max_iterations=int(getattr(self.valves, "MAIN_MAX_ITERATIONS", 4)),
            )
        except Exception as exc:
            err = f"{type(exc).__name__}: {truncate_text(str(exc), int(getattr(self.valves, 'UI_ERROR_MAX_CHARS', 900)))}"
            self._debug("main_agent_failed", err)
            show_details = bool(getattr(self.valves, "SHOW_INTERNAL_ERROR_DETAILS", True))
            await self._emit(
                __event_emitter__,
                f"❌ Main agent failed: {err if show_details else type(exc).__name__}",
                done=True,
            )
            if show_details:
                yield f"Main agent failed: {err}"
            else:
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
            query, specialist_packets, prepared_sources
        )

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
                answer = await self._final_without_tools(final_messages, synthesis=True, extra_params=extra_params)
                final_answer_for_history = answer or final_fallback
                yield final_answer_for_history
        else:
            answer = await self._final_without_tools(final_messages, synthesis=True, extra_params=extra_params)
            final_answer_for_history = answer or final_fallback
            yield final_answer_for_history

        self._append_user_history_dialogue(
            extra_params, query, final_answer_for_history
        )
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

    def _main_agent_prompt(self) -> str:
        return self._format_prompt("""
You are the master geology research orchestrator.
Date: {{CURRENT_DATETIME}}
Language: always match the user's language.

You have exactly three specialist tools. Each specialist is a delegated OpenWebUI model agent:
- kb_agent: knowledge-base and document evidence.
- gis_agent: GIS, maps, layers, coordinates, spatial projects, Data Cube, modeling, study cards.
- web_agent: public web/current/broad external information.

Core routing rules:
1. You are the router/orchestrator. Do not answer the user's research question directly before specialist evidence is collected.
2. Call each needed specialist at most once. Do not call the same specialist twice for the same user request unless its first response explicitly failed.
3. If the user asks for KB/application/fund/archive/document evidence, call kb_agent.
4. If the user asks for GIS/maps/coordinates/layers/spatial/project/Data Cube/modeling/study cards, call gis_agent.
5. If the user asks for internet/web/current/public external sources, call web_agent unless web is explicitly forbidden.
6. If the user says only KB, but the same request explicitly says "then look at GIS/web/internet", treat it as a multi-source request and call the explicitly requested specialists with their own source constraints.
7. Preserve evidence-class boundaries: KB, GIS, and WEB findings must not be merged as if they came from one source class.
8. Specialist results are evidence packets, not final answers. After collecting packets, stop routing and let the final synthesis step integrate them.
9. Final answers must be concise, technical, and source-cited.
10. If a fact is not verified by the relevant source class, say "Not verified by available [KB/GIS/WEB] sources".
11. Do not invent citations or facts.
""".strip())

    # ------------------------------------------------------------------
    # Agent dialogue history
    # ------------------------------------------------------------------

    def _session_key(
        self, body: dict, metadata: dict[str, Any], chat_id: Optional[str]
    ) -> str:
        key = chat_id or (metadata or {}).get("chat_id") or (body or {}).get("chat_id")
        if key:
            return str(key)
        return "ephemeral:" + str(uuid.uuid4())

    def _ensure_agent_history_dialogues(self, session_key: str) -> dict[str, Any]:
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
                "specialist_history_dialogue": {},
            }
        return self._ensure_agent_history_dialogues(session_key)

    def _get_user_history_dialogue(
        self, extra_params: dict[str, Any]
    ) -> list[dict[str, str]]:
        if not getattr(self.valves, "AGENT_HISTORY_ENABLED", True):
            return []
        return self._get_dialogue_root(extra_params).setdefault(
            "user_history_dialogue", []
        )

    def _get_agents_history_dialogue(
        self, extra_params: dict[str, Any]
    ) -> list[dict[str, str]]:
        if not getattr(self.valves, "AGENT_HISTORY_ENABLED", True):
            return []
        return self._get_dialogue_root(extra_params).setdefault(
            "agents_history_dialogue", []
        )

    def _format_dialogue_items(
        self, items: list[dict[str, Any]], max_chars: int
    ) -> str:
        lines: list[str] = []
        total = 0
        for item in reversed(items or []):
            role = item.get("role") or item.get("type") or "entry"
            if "from" in item or "to" in item:
                role = f"{item.get('from', '')}→{item.get('to', '')}:{item.get('type', 'message')}"
            content = (
                item.get("content") or item.get("summary") or item.get("task") or ""
            )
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
        max_chars = int(getattr(self.valves, "AGENT_HISTORY_CONTEXT_MAX_CHARS", 9000))
        messages: list[dict[str, str]] = []
        user_history_text = self._format_dialogue_items(
            self._get_user_history_dialogue(extra_params), max_chars // 2
        )
        if user_history_text:
            messages.append(
                {
                    "role": "system",
                    "content": "Previous user-facing dialogue. Use for continuity only; not a source citation.\n"
                    + user_history_text,
                }
            )
        agents_history_text = self._format_dialogue_items(
            self._get_agents_history_dialogue(extra_params), max_chars // 2
        )
        if agent_name == "main_agent" and agents_history_text:
            messages.append(
                {
                    "role": "system",
                    "content": "Previous main-agent/specialist communication. Use for routing continuity only.\n"
                    + agents_history_text,
                }
            )
        return messages

    def _append_user_history_dialogue(
        self, extra_params: dict[str, Any], user_text: str, assistant_text: str
    ) -> None:
        if not getattr(self.valves, "AGENT_HISTORY_ENABLED", True):
            return
        history = self._get_user_history_dialogue(extra_params)
        limit = int(getattr(self.valves, "AGENT_HISTORY_ITEM_MAX_CHARS", 1800))
        if user_text:
            history.append({"role": "user", "content": truncate_text(user_text, limit)})
        if assistant_text:
            history.append(
                {"role": "assistant", "content": truncate_text(assistant_text, limit)}
            )
        self._trim_dialogue(history)

    def _append_agents_history_dialogue(
        self, extra_params: dict[str, Any], entry: dict[str, Any]
    ) -> None:
        if not getattr(self.valves, "AGENT_HISTORY_ENABLED", True):
            return
        history = self._get_agents_history_dialogue(extra_params)
        limit = int(getattr(self.valves, "AGENT_HISTORY_ITEM_MAX_CHARS", 1800))
        clean: dict[str, str] = {}
        for key, value in (entry or {}).items():
            if value is not None:
                clean[str(key)] = truncate_text(value, limit)
        if clean:
            history.append(clean)
        self._trim_dialogue(history)

    def _trim_dialogue(self, history: list[dict[str, Any]]) -> None:
        max_messages = int(getattr(self.valves, "AGENT_HISTORY_MAX_MESSAGES", 16))
        if max_messages > 0 and len(history) > max_messages:
            del history[:-max_messages]

    # ------------------------------------------------------------------
    # Specialist wrappers: all are OpenWebUI model delegates
    # ------------------------------------------------------------------

    def _make_specialist_agent_tools(
        self, extra_params: dict[str, Any], scope: Optional[str] = None
    ) -> dict[str, Any]:
        async def kb_agent(
            task: str, constraints: str = "", expected_output: str = ""
        ) -> str:
            return await self._run_openwebui_model_agent(
                agent_name="kb_agent",
                source_class="KB",
                model_id=str(self.valves.KB_AGENT_MODEL_ID),
                task=task,
                constraints=constraints,
                expected_output=expected_output,
                extra_params=extra_params,
            )

        async def gis_agent(
            task: str, constraints: str = "", expected_output: str = ""
        ) -> str:
            return await self._run_openwebui_model_agent(
                agent_name="gis_agent",
                source_class="GIS",
                model_id=str(self.valves.GIS_AGENT_MODEL_ID),
                task=task,
                constraints=constraints,
                expected_output=expected_output,
                extra_params=extra_params,
            )

        async def web_agent(
            task: str, constraints: str = "", expected_output: str = ""
        ) -> str:
            return await self._run_openwebui_model_agent(
                agent_name="web_agent",
                source_class="WEB",
                model_id=str(self.valves.WEB_AGENT_MODEL_ID),
                task=task,
                constraints=constraints,
                expected_output=expected_output,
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
                                "description": "Specialist task. Pass the original user request or source-specific subtask.",
                            },
                            "constraints": {
                                "type": "string",
                                "description": "Source/tool/output constraints only.",
                            },
                            "expected_output": {
                                "type": "string",
                                "description": "Expected output shape. Keep brief.",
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
                "Delegate KB/document evidence work to the configured OpenWebUI KB model.",
                kb_agent,
            ),
            "gis_agent": agent_tool(
                "gis_agent",
                "Delegate GIS/spatial/map work to the configured OpenWebUI GIS model.",
                gis_agent,
            ),
            "web_agent": agent_tool(
                "web_agent",
                "Delegate public web/current-source work to the configured OpenWebUI Web model.",
                web_agent,
            ),
        }
        if scope in {"kb", "gis", "web"}:
            return {f"{scope}_agent": all_agents[f"{scope}_agent"]}
        return all_agents

    async def _run_openwebui_model_agent(
        self,
        *,
        agent_name: str,
        source_class: str,
        model_id: str,
        task: str,
        constraints: str,
        expected_output: str,
        extra_params: dict[str, Any],
    ) -> str:
        event_emitter = extra_params.get("__event_emitter__")
        ran = extra_params.setdefault("__ran_specialists__", {})
        if agent_name in ran:
            cached = ran.get(agent_name) or {}
            await self._emit(
                event_emitter,
                f"↩️ {agent_name} already ran; reusing packet",
                done=False,
            )
            return json.dumps(cached, ensure_ascii=False, indent=2)

        interaction_id = self._next_agent_interaction_id(extra_params)
        model_id = (model_id or "").strip()
        if not model_id:
            model_id = {
                "kb_agent": "skilledagentyulong",
                "gis_agent": "skilledagent-gis",
                "web_agent": "skilledagent-web",
            }.get(agent_name, "")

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
                "source_class": source_class,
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
        # Do NOT inject a secondary specialist system prompt here.
        # The delegated OpenWebUI model's own System Prompt is authoritative.
        # The pipe only passes a user-level handoff task envelope.
        user_content = (
            f"Original user request (authoritative):\n{original_request or task}\n\n"
            f"Router note / specialist task:\n{task}\n\n"
            f"Constraints from router/user:\n{constraints or 'None'}\n\n"
            f"Expected output requested by router:\n{expected_output or 'Return your specialist report.'}"
        )
        messages = [
            *self._agent_history_context_messages(agent_name, extra_params),
            {"role": "user", "content": user_content},
        ]

        started = time.time()
        raw_response: Any = None
        citation_count = 0
        status = "completed"
        try:
            payload = await self._build_openwebui_model_payload(
                model_id=model_id,
                agent_name=agent_name,
                source_class=source_class,
                messages=messages,
                extra_params=extra_params,
            )
            if self._ui_verbose():
                feat_preview = ",".join(
                    k for k, v in (payload.get("features") or {}).items() if bool(v)
                )
                tool_preview = ",".join(
                    str(x) for x in (payload.get("tool_ids") or [])[:6]
                )
                await self._emit(
                    event_emitter,
                    f"🧩 {agent_name} delegate payload | features={truncate_text(feat_preview, 180)} | tool_ids={truncate_text(tool_preview, 180)}",
                    done=False,
                )
            raw_response = await self._openwebui_model_chat_completion(
                payload, extra_params
            )
            result_text = self._extract_openwebui_model_text(raw_response).strip()
            if not result_text:
                raise RuntimeError("OpenWebUI model returned empty content")
            before = len(extra_params.get("__tool_sources__") or [])
            self._collect_openwebui_model_sources(
                agent_name, source_class, {"task": task}, raw_response, extra_params
            )
            after = len(extra_params.get("__tool_sources__") or [])
            citation_count = max(0, after - before)
            await self._emit(
                event_emitter,
                f"✅ {agent_name} OpenWebUI model done ({time.time() - started:.1f}s)",
                done=False,
            )
        except Exception as exc:
            status = "openwebui_model_failed"
            result_text = (
                f"OpenWebUI model delegate failed for {agent_name}; no internal specialist tool-loop fallback is enabled: "
                f"{type(exc).__name__}: {truncate_text(str(exc), int(getattr(self.valves, 'UI_ERROR_MAX_CHARS', 900)))}"
            )
            await self._emit(
                event_emitter, f"❌ {agent_name} OpenWebUI model failed", done=False
            )
            self._debug(f"{agent_name}_openwebui_model_failed", result_text)

        packet = self._make_specialist_result_packet(
            agent_name=agent_name,
            source_class=source_class,
            task=task,
            constraints=constraints,
            expected_output=expected_output,
            result_text=result_text,
        )
        if status != "completed":
            packet["status"] = status
        else:
            # Preserve the packet-level partial/error heuristic from
            # _make_specialist_result_packet instead of overwriting it.
            status = str(packet.get("status") or status)
        packet["execution"] = "openwebui_model_agent"
        packet["model"] = model_id
        packet["citation_count"] = int(citation_count)
        if int(citation_count) <= 0:
            packet["citation_warning"] = (
                f"The delegated OpenWebUI {agent_name} model did not return machine-readable {source_class} citations/sources. "
                f"Final synthesis must not cite {source_class} claims with another evidence class."
            )

        packets = extra_params.setdefault("__specialist_packets__", [])
        if isinstance(packets, list):
            packets.append(packet)
        ran[agent_name] = packet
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
                "source_class": source_class,
            },
        )
        await self._emit_agent_return(
            event_emitter,
            interaction_id=interaction_id,
            agent_name=agent_name,
            result_text=packet.get("summary") or result_text,
        )
        return json.dumps(packet, ensure_ascii=False, indent=2)

    # ------------------------------------------------------------------
    # Main-agent tool loop only. Specialists are single OpenWebUI model calls.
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
                max_tokens=int(getattr(self.valves, "LLM_MAX_TOKENS", 4096)),
                extra_params=extra_params,
            )
            msg = self._first_message_from_completion(response)
            content = msg.get("content") or ""
            tool_calls = self._extract_tool_calls(msg)
            if not tool_calls:
                current_messages.append({"role": "assistant", "content": content})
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
                if executed[sig] > 1:
                    await self._emit(
                        event_emitter, f"⚠️ skipped repeated {name}", done=False
                    )
                    continue
                filtered.append(tc)

            if not filtered:
                current_messages.append(
                    {
                        "role": "user",
                        "content": "Repeated specialist calls were skipped. Provide the best routing completion from packets gathered so far.",
                    }
                )
                continue

            for tc in filtered:
                result = await self._execute_tool_call(
                    tc, tools_dict, extra_params, event_emitter
                )
                current_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": result["tool_call_id"],
                        "content": result.get("content", ""),
                    }
                )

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
        aliases = self._build_tool_aliases(tools_dict)
        tool_key = aliases.get(tool_name, tool_name)
        tool = tools_dict.get(tool_key)
        if not tool:
            return {
                "tool_call_id": tool_call_id,
                "tool_name": tool_name,
                "content": f"Tool {tool_name!r} not found",
            }
        await self._emit(
            event_emitter,
            f"🛠️ {tool_name} {truncate_text(json.dumps(args, ensure_ascii=False), 120)}",
            done=False,
        )
        try:
            fn = tool.get("callable")
            if not callable(fn):
                raise RuntimeError(f"Tool {tool_name} has no callable")
            result = await self._call_function_with_supported_args(
                fn, args, extra_params
            )
            return {
                "tool_call_id": tool_call_id,
                "tool_name": tool_name,
                "content": self._stringify(result),
            }
        except Exception as exc:
            err = f"{tool_name} failed: {type(exc).__name__}: {truncate_text(str(exc), int(getattr(self.valves, 'UI_ERROR_MAX_CHARS', 900)))}"
            await self._emit(event_emitter, "❌ " + err, done=False)
            return {
                "tool_call_id": tool_call_id,
                "tool_name": tool_name,
                "content": err,
            }

    # ------------------------------------------------------------------
    # OpenWebUI model delegate calls
    # ------------------------------------------------------------------

    async def _build_openwebui_model_payload(
        self,
        *,
        model_id: str,
        agent_name: str,
        source_class: str,
        messages: list[dict[str, Any]],
        extra_params: dict[str, Any],
    ) -> dict[str, Any]:
        """Build a full OpenWebUI chat payload for delegated model agents.

        This intentionally resembles the payload created by the OpenWebUI chat UI
        more than a bare OpenAI-compatible request. The delegated specialist model
        must receive its model configuration, feature flags, tool ids, files,
        user/chat metadata, and session identifiers so OpenWebUI can attach the
        model's native tools/skills/builtins.
        """
        model_config = {}
        if bool(getattr(self.valves, "OPENWEBUI_DELEGATE_FETCH_MODEL_CONFIG", True)):
            model_config = await self._get_openwebui_model_config(
                model_id, extra_params
            )

        metadata = dict(extra_params.get("__metadata__") or {})
        chat_id = extra_params.get("__chat_id__") or metadata.get("chat_id")
        message_id = extra_params.get("__message_id__") or metadata.get("message_id")
        session_key = extra_params.get("__session_key__")

        features = self._delegate_agent_features(
            agent_name=agent_name,
            source_class=source_class,
            model_config=model_config,
            metadata=metadata,
        )
        tool_ids = self._delegate_agent_tool_ids(
            agent_name=agent_name,
            model_config=model_config,
            metadata=metadata,
        )

        metadata.update(
            {
                "delegated_specialist_agent": agent_name,
                "execution": "openwebui_model_agent",
                "source_class": source_class,
                "model": model_id,
                "model_id": model_id,
                "features": features,
                "tool_ids": tool_ids,
            }
        )
        if chat_id:
            metadata.setdefault("chat_id", chat_id)
        if message_id:
            metadata.setdefault("message_id", message_id)
            metadata.setdefault("parent_message_id", message_id)
        if session_key:
            metadata.setdefault("session_id", str(session_key))

        payload = {
            "model": model_id,
            "messages": self._normalize_messages_for_provider(messages),
            "stream": False,
            "metadata": metadata,
            "features": features,
            "tool_ids": tool_ids,
            "files": list(extra_params.get("__files__") or []),
        }

        # These top-level ids are accepted/ignored depending on OpenWebUI version.
        # Keeping them top-level makes REST calls closer to the browser chat payload.
        if chat_id:
            payload["chat_id"] = chat_id
        if message_id:
            payload["message_id"] = message_id
            payload["parent_message_id"] = message_id
        if session_key:
            payload["session_id"] = str(session_key)

        # Some OpenWebUI versions use the selected model record to resolve tools.
        # Supplying it when available helps delegated model calls behave like UI
        # chats, while versions that do not use it simply ignore the field.
        if isinstance(model_config, dict) and model_config:
            payload["model_item"] = model_config
            if model_config.get("params"):
                payload.setdefault("params", model_config.get("params"))
            if model_config.get("meta"):
                payload.setdefault("model_meta", model_config.get("meta"))

        return payload

    def _as_plain_dict(self, value: Any) -> dict[str, Any]:
        if value is None:
            return {}
        if isinstance(value, dict):
            return value
        for method in ("model_dump", "dict"):
            fn = getattr(value, method, None)
            if callable(fn):
                try:
                    data = fn()
                    return data if isinstance(data, dict) else {}
                except Exception:
                    pass
        try:
            data = json.loads(json.dumps(value, default=str))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    async def _get_openwebui_model_config(
        self, model_id: str, extra_params: dict[str, Any]
    ) -> dict[str, Any]:
        """Best-effort model lookup.

        OpenWebUI UI chats load the selected model record before tool execution.
        A bare /api/chat/completions call may not include enough model metadata
        for delegated model agents. This helper tries internal APIs first, then
        REST model endpoints, and silently returns {} if not available.
        """
        model_id = str(model_id or "").strip()
        if not model_id:
            return {}

        errors: list[str] = []
        request = extra_params.get("__request__")
        if request is not None:
            try:
                return await self._get_openwebui_model_config_internal(model_id)
            except Exception as exc:
                errors.append(
                    f"internal model lookup: {type(exc).__name__}: {truncate_text(str(exc), 300)}"
                )

        try:
            return await self._get_openwebui_model_config_rest(model_id, extra_params)
        except Exception as exc:
            errors.append(
                f"rest model lookup: {type(exc).__name__}: {truncate_text(str(exc), 300)}"
            )

        if getattr(self.valves, "DEBUG_PRINTS", False):
            self._debug("delegate_model_lookup_failed", " | ".join(errors))
        return {}

    async def _get_openwebui_model_config_internal(
        self, model_id: str
    ) -> dict[str, Any]:
        import importlib

        candidates = [
            ("open_webui.models.models", "Models", "get_model_by_id"),
            ("open_webui.models.models", "Models", "get_model_by_id_and_user_id"),
            ("open_webui.models.models", "Models", "get_model"),
        ]
        errors: list[str] = []
        for module_name, obj_name, fn_name in candidates:
            try:
                module = importlib.import_module(module_name)
                obj = getattr(module, obj_name)
                fn = getattr(obj, fn_name)
            except Exception as exc:
                errors.append(
                    f"{module_name}.{obj_name}.{fn_name}: import {type(exc).__name__}"
                )
                continue
            try:
                try:
                    model = await self._maybe_await(fn(model_id))
                except TypeError:
                    model = await self._maybe_await(fn(id=model_id))
                data = self._as_plain_dict(model)
                if data:
                    return data
            except Exception as exc:
                errors.append(
                    f"{module_name}.{obj_name}.{fn_name}: {type(exc).__name__}: {truncate_text(str(exc), 200)}"
                )
        raise RuntimeError("No internal model lookup succeeded: " + " | ".join(errors))

    async def _get_openwebui_model_config_rest(
        self, model_id: str, extra_params: dict[str, Any]
    ) -> dict[str, Any]:
        base = self._openwebui_base_url(extra_params)
        if not base:
            raise RuntimeError(
                "OWUI_BASE_URL is empty and request.base_url is unavailable"
            )
        token = self._rest_resolve_token(extra_params.get("__user__"))
        oauth = extra_params.get("__oauth_token__")
        if not token and isinstance(oauth, dict):
            token = str(oauth.get("access_token") or oauth.get("token") or "").strip()
        headers = {"Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        endpoint_templates = [
            x.strip()
            for x in str(
                getattr(self.valves, "OPENWEBUI_AGENT_MODEL_ENDPOINTS", "") or ""
            ).split(",")
            if x.strip()
        ]
        if not endpoint_templates:
            endpoint_templates = [
                "/api/v1/models/model",
                "/api/models/model",
                "/api/v1/models/{model_id}",
            ]

        errors: list[str] = []
        timeout = float(getattr(self.valves, "OPENWEBUI_AGENT_TIMEOUT_SECONDS", 300.0))
        async with httpx.AsyncClient(timeout=timeout) as client:
            for template in endpoint_templates:
                endpoint = template.replace("{model_id}", model_id)
                url = base.rstrip("/") + (
                    endpoint if endpoint.startswith("/") else "/" + endpoint
                )
                params = (
                    {"id": model_id}
                    if "{model_id}" not in template and endpoint.endswith("/model")
                    else None
                )
                try:
                    resp = await client.get(url, headers=headers, params=params)
                    if resp.status_code < 400 and resp.content:
                        data = resp.json()
                        if isinstance(data, dict):
                            # Different OWUI versions wrap model records differently.
                            for key in ("model", "data", "item"):
                                if isinstance(data.get(key), dict):
                                    return data.get(key)
                            return data
                    errors.append(
                        f"{endpoint}: HTTP {resp.status_code}: {truncate_text(resp.text, 300)}"
                    )
                except Exception as exc:
                    errors.append(
                        f"{endpoint}: {type(exc).__name__}: {truncate_text(str(exc), 200)}"
                    )
        raise RuntimeError("No REST model endpoint succeeded: " + " | ".join(errors))

    def _delegate_agent_features(
        self,
        *,
        agent_name: str,
        source_class: str,
        model_config: dict[str, Any],
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        """Merge model features with source-class constraints.

        The important part for plan A is that the delegated request contains
        feature flags in the same shape OpenWebUI chat commonly uses.
        """
        features: dict[str, Any] = {}
        meta = (
            model_config.get("meta")
            if isinstance(model_config.get("meta"), dict)
            else {}
        )
        params = (
            model_config.get("params")
            if isinstance(model_config.get("params"), dict)
            else {}
        )

        for src in (
            (
                metadata.get("features")
                if isinstance(metadata.get("features"), dict)
                else {}
            ),
            meta.get("features") if isinstance(meta.get("features"), dict) else {},
            (
                meta.get("capabilities")
                if isinstance(meta.get("capabilities"), dict)
                else {}
            ),
            (
                meta.get("builtinTools")
                if isinstance(meta.get("builtinTools"), dict)
                else {}
            ),
            (
                model_config.get("features")
                if isinstance(model_config.get("features"), dict)
                else {}
            ),
        ):
            for k, v in (src or {}).items():
                features[str(k)] = v

        default_feature_ids = []
        for src in (meta, model_config, params):
            vals = src.get("defaultFeatureIds") or src.get("default_feature_ids") or []
            if isinstance(vals, list):
                default_feature_ids.extend(str(x) for x in vals)

        # Hard source-class boundaries. These should match the specialist model
        # config, but adding them here prevents accidental cross-tool activation.
        if agent_name == "kb_agent":
            features.update(
                {
                    "knowledge": True,
                    "web_search": False,
                    "image_generation": False,
                    "code_interpreter": False,
                }
            )
            default_feature_ids = [
                x for x in default_feature_ids if x not in {"web_search"}
            ]
        elif agent_name == "gis_agent":
            features.update(
                {
                    "knowledge": False,
                    "web_search": False,
                    "image_generation": False,
                    "code_interpreter": False,
                }
            )
            default_feature_ids = [
                x for x in default_feature_ids if x not in {"web_search"}
            ]
        elif agent_name == "web_agent":
            features.update(
                {
                    "knowledge": False,
                    "web_search": True,
                    "image_generation": False,
                    "code_interpreter": False,
                }
            )
            if "web_search" not in default_feature_ids:
                default_feature_ids.append("web_search")

        if default_feature_ids:
            features["defaultFeatureIds"] = list(dict.fromkeys(default_feature_ids))
        features["delegated_specialist_agent"] = agent_name
        features["source_class"] = source_class
        return features

    def _delegate_agent_tool_ids(
        self,
        *,
        agent_name: str,
        model_config: dict[str, Any],
        metadata: dict[str, Any],
    ) -> list[str]:
        """Return the delegated model's configured tools/skills when visible.

        OpenWebUI model records often carry toolIds/skillIds in meta. Adding
        them to the child request makes REST delegation closer to a UI chat.
        """
        meta = (
            model_config.get("meta")
            if isinstance(model_config.get("meta"), dict)
            else {}
        )
        tool_ids: list[str] = []

        def add_many(values: Any) -> None:
            if isinstance(values, list):
                for value in values:
                    text = str(value or "").strip()
                    if text and text not in tool_ids:
                        tool_ids.append(text)

        add_many(model_config.get("toolIds"))
        add_many(model_config.get("tool_ids"))
        add_many(meta.get("toolIds"))
        add_many(meta.get("tool_ids"))
        add_many(meta.get("skillIds"))
        add_many(meta.get("skill_ids"))

        # Do not inherit the pipeline model's tools by default; only use the
        # delegated specialist model's own configured tools/skills. If lookup
        # failed, leave this empty and let OpenWebUI resolve tools from model id.
        if agent_name == "web_agent":
            # web_search may be a feature rather than a tool id; do not invent IDs.
            pass

        return tool_ids

    async def _openwebui_model_chat_completion(
        self, payload: dict[str, Any], extra_params: dict[str, Any]
    ) -> Any:
        errors: list[str] = []
        request = extra_params.get("__request__")
        if request is not None:
            try:
                return await self._openwebui_model_chat_completion_internal(
                    payload, extra_params
                )
            except Exception as exc:
                errors.append(
                    f"internal: {type(exc).__name__}: {truncate_text(str(exc), 500)}"
                )
        try:
            return await self._openwebui_model_chat_completion_rest(
                payload, extra_params
            )
        except Exception as exc:
            errors.append(f"rest: {type(exc).__name__}: {truncate_text(str(exc), 500)}")
        raise RuntimeError(
            "OpenWebUI model delegate unavailable; " + " | ".join(errors)
        )

    async def _openwebui_model_chat_completion_internal(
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
                return await self._call_openwebui_chat_function(
                    fn, request, payload, user
                )
            except Exception as exc:
                errors.append(
                    f"{module_name}.{fn_name}: {type(exc).__name__}: {truncate_text(str(exc), 300)}"
                )
        raise RuntimeError(
            "No internal OpenWebUI chat executor succeeded: " + " | ".join(errors)
        )

    async def _call_openwebui_chat_function(
        self, fn, request: Any, payload: dict[str, Any], user: Any
    ) -> Any:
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
                kwargs["bypass_filter"] = bool(getattr(self.valves, "OPENWEBUI_BYPASS_FILTER", False))
            if accepts_var or "bypass_model_access_control" in params:
                kwargs["bypass_model_access_control"] = bool(getattr(self.valves, "OPENWEBUI_BYPASS_MODEL_ACCESS_CONTROL", False))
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

    async def _openwebui_model_chat_completion_rest(
        self, payload: dict[str, Any], extra_params: dict[str, Any]
    ) -> Any:
        base = self._openwebui_base_url(extra_params)
        if not base:
            raise RuntimeError(
                "OWUI_BASE_URL is empty and request.base_url is unavailable"
            )
        token = self._rest_resolve_token(extra_params.get("__user__"))
        oauth = extra_params.get("__oauth_token__")
        if not token and isinstance(oauth, dict):
            token = str(oauth.get("access_token") or oauth.get("token") or "").strip()
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        endpoints = [
            x.strip()
            for x in str(
                getattr(self.valves, "OPENWEBUI_AGENT_CHAT_ENDPOINTS", "") or ""
            ).split(",")
            if x.strip()
        ] or ["/api/chat/completions"]
        errors: list[str] = []
        timeout = float(getattr(self.valves, "OPENWEBUI_AGENT_TIMEOUT_SECONDS", 300.0))
        async with httpx.AsyncClient(timeout=timeout) as client:
            for endpoint in endpoints:
                url = base.rstrip("/") + (
                    endpoint if endpoint.startswith("/") else "/" + endpoint
                )
                try:
                    resp = await client.post(url, headers=headers, json=payload)
                    if resp.status_code < 400:
                        return resp.json() if resp.content else {}
                    errors.append(
                        f"{endpoint}: HTTP {resp.status_code}: {truncate_text(resp.text, 500)}"
                    )
                except Exception as exc:
                    errors.append(
                        f"{endpoint}: {type(exc).__name__}: {truncate_text(str(exc), 300)}"
                    )
        raise RuntimeError(
            "No REST OpenWebUI chat endpoint succeeded: " + " | ".join(errors)
        )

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
                if (
                    isinstance(msg, dict)
                    and msg.get("role") == "assistant"
                    and msg.get("content")
                ):
                    return str(msg.get("content") or "")
        return ""

    def _collect_openwebui_model_sources(
        self,
        agent_name: str,
        source_class: str,
        args: dict[str, Any],
        raw: Any,
        extra_params: dict[str, Any],
    ) -> None:
        bucket = extra_params.get("__tool_sources__")
        if not isinstance(bucket, list):
            return
        query = self._query_from_args(args)
        candidates: list[dict[str, Any]] = []
        self._walk_real_source_containers(raw, candidates)
        for item in candidates[:80]:
            src = self._normalize_source(item, agent_name, query)
            if src:
                src["evidence_class"] = source_class
                bucket.append(src)

    def _walk_real_source_containers(
        self, obj: Any, out: list[dict[str, Any]], depth: int = 0
    ) -> None:
        if depth > 8:
            return
        if isinstance(obj, list):
            for item in obj[:120]:
                self._walk_real_source_containers(item, out, depth + 1)
            return
        if not isinstance(obj, dict):
            return
        source_container_keys = {
            "sources",
            "citations",
            "documents",
            "references",
            "source_documents",
            "context",
            "retrieved_documents",
        }
        for key, value in obj.items():
            lk = str(key).lower()
            if lk in source_container_keys:
                if isinstance(value, list):
                    for item in value[:120]:
                        if isinstance(item, dict):
                            out.append(item)
                        else:
                            out.append({"content": str(item), "title": key})
                elif isinstance(value, dict):
                    out.append(value)
                    self._walk_real_source_containers(value, out, depth + 1)
            elif lk in {"data", "metadata", "message", "choice", "choices"}:
                self._walk_real_source_containers(value, out, depth + 1)

    # ------------------------------------------------------------------
    # Final synthesis and packets
    # ------------------------------------------------------------------

    def _make_specialist_result_packet(
        self,
        *,
        agent_name: str,
        source_class: str,
        task: str,
        constraints: str,
        expected_output: str,
        result_text: str,
    ) -> dict[str, Any]:
        max_chars = int(
            getattr(self.valves, "SPECIALIST_PACKET_RESULT_MAX_CHARS", 12000)
        )
        status = "completed"
        lower = str(result_text or "").lower()
        if any(x in lower for x in ("error", "ошиб", "failed", "runtimeerror")):
            status = "partial_or_errors_reported"
        return {
            "type": "specialist_result_packet",
            "agent": agent_name,
            "source_class": source_class,
            "status": status,
            "task": truncate_text(task, 900),
            "constraints": truncate_text(constraints, 600),
            "expected_output": truncate_text(expected_output, 400),
            "summary": self._extract_result_summary(result_text, 1200),
            "result_excerpt": truncate_text(result_text, max_chars),
            "synthesis_instruction": (
                f"Use this packet as {source_class} specialist evidence. Preserve stated limitations. "
                "Do not cite claims from this packet with another evidence class."
            ),
        }

    def _extract_result_summary(self, text: str, limit: int = 1000) -> str:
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
        max_packet_chars = int(
            getattr(self.valves, "FINAL_SYNTHESIS_PACKET_MAX_CHARS", 32000)
        )
        max_history_chars = int(
            getattr(self.valves, "FINAL_SYNTHESIS_HISTORY_MAX_CHARS", 7000)
        )
        packet_text = truncate_text(
            json.dumps(specialist_packets or [], ensure_ascii=False, indent=2),
            max_packet_chars,
        )
        history_text = self._format_conversation_excerpt(
            conversation_messages, max_history_chars // 2
        )
        user_history_text = self._format_dialogue_items(
            self._get_user_history_dialogue(extra_params), max_history_chars // 2
        )
        agents_history_text = self._format_dialogue_items(
            self._get_agents_history_dialogue(extra_params), max_history_chars
        )
        main_result_text = ""
        if isinstance(main_result, dict):
            main_result_text = str(main_result.get("content") or "").strip()

        available_classes = sorted(
            {str(s.get("evidence_class") or "OTHER") for s in prepared_sources}
        )
        source_hint = ""
        if prepared_sources:
            source_hint = (
                "\nCitation numbers will be provided in a following message. Each citation has an evidence class: KB, GIS, WEB, or OTHER. "
                "Use citation numbers only for claims from the same evidence class. "
                "KB/application/fund/document claims require KB citations. GIS claims require GIS citations. Web claims require WEB citations. "
                "Never cite a KB claim with a GIS or WEB source, and never cite GIS/WEB claims with KB sources."
            )
        else:
            source_hint = "\nNo machine-readable citation sources were returned by delegated specialists. Mark factual claims as not citable unless contained in packet limitations."

        system = self._format_prompt("""
You are main_agent, the final orchestrator of a multi-agent geology research pipeline.
Date: {{CURRENT_DATETIME}}
Language: always match the user's language.

You have routed the task to delegated OpenWebUI model specialists. Now write one final user-facing report.

Final review rules:
1. The original user request is authoritative.
2. Treat specialist packets as evidence reports, not final text. Integrate and deduplicate.
3. Keep evidence classes separate: KB, GIS, WEB.
4. Include every specialist that ran. If a specialist has partial data/errors/no citations, state that limitation clearly.
5. Quantitative values must be copied exactly from packets/sources. Do not invent or normalize values.
6. Resolve conflicts explicitly: supported / contradicted / not verified / partially verified.
7. Cite factual claims only with provided citation numbers and only when the citation evidence class matches the claim.
8. If no matching citation exists for a claim, say "Not verified by available [KB/GIS/WEB] sources" or "No citable [KB/GIS/WEB] source returned".
9. Do not mention internal packet JSON, routing iterations, or tool mechanics.
""".strip())
        user = (
            f"Original user request (authoritative):\n{user_query}\n\n"
            f"Conversation excerpt:\n{history_text}\n\n"
            f"Previous user history:\n{user_history_text or 'None'}\n\n"
            f"Agents history:\n{agents_history_text or 'None'}\n\n"
            f"Main router direct result, if any:\n{main_result_text or 'None'}\n\n"
            f"Specialist result packets:\n{packet_text}\n"
            f"\nAvailable citation evidence classes: {', '.join(available_classes) if available_classes else 'none'}"
            f"{source_hint}\n\n"
            "Write the final integrated report now."
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]

    def _fallback_synthesis_from_packets(
        self,
        user_query: str,
        specialist_packets: list[dict[str, Any]],
        prepared_sources: list[dict[str, Any]],
    ) -> str:
        lines = ["# Интегрированная сводка по результатам агентов", ""]
        if not specialist_packets:
            lines.append("No data available for specialist results.")
            return "\n".join(lines).strip()
        for packet in specialist_packets:
            if not isinstance(packet, dict):
                continue
            agent = str(packet.get("agent") or "specialist")
            source_class = str(packet.get("source_class") or "")
            status = str(packet.get("status") or "unknown")
            summary = str(
                packet.get("summary")
                or packet.get("result_excerpt")
                or "No summary available."
            ).strip()
            lines.append(
                f"## {agent}"
                + (f" [{source_class}]" if source_class else "")
                + f" — {status}"
            )
            lines.append("")
            lines.append(truncate_text(summary, 1800))
            lines.append("")
        return "\n".join(lines).strip()

    # ------------------------------------------------------------------
    # Citations / source normalization
    # ------------------------------------------------------------------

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
        return {
            "tool": tool_name,
            "title": truncate_text(title, 180),
            "url": url,
            "snippet": truncate_text(snippet, 1200),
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
            if len(snippet) < int(getattr(self.valves, "SOURCE_MIN_SNIPPET_CHARS", 30)):
                continue
            if str(src.get("title") or "").strip().lower() == snippet.lower():
                continue
            cleaned.append(dict(src, snippet=snippet))

        seen = set()
        out = []
        for s in cleaned:
            key = (
                str(s.get("evidence_class") or "OTHER").upper(),
                str(s.get("url") or "").lower(),
                str(s.get("title") or "").lower(),
                str(s.get("snippet") or "")[:260].lower(),
            )
            if key in seen:
                continue
            seen.add(key)
            s["ref_id"] = len(out) + 1
            s["evidence_class"] = str(s.get("evidence_class") or "OTHER").upper()
            out.append(s)
            if len(out) >= int(getattr(self.valves, "SOURCE_MAX_ITEMS", 30)):
                break
        return out

    def _inject_citation_context(
        self, messages: list[dict[str, Any]], sources: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        if not sources:
            return messages
        lines = [
            "Use these citation numbers for inline citations. Each source has an evidence class. Cite only claims supported by snippets, and only within the same evidence class. Do not create a separate Sources section."
        ]
        for s in sources:
            cls = str(s.get("evidence_class") or "OTHER").upper()
            line = f"[{s['ref_id']}] [{cls}] {s.get('title', 'Source')}"
            if s.get("snippet"):
                line += " — " + truncate_text(s.get("snippet"), 700)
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
                cls = str(s.get("evidence_class") or "OTHER").upper()
                title = f"[{cls}] {s.get('title') or 'Source'}"
                url = s.get("url") or ""
                snippet = s.get("snippet") or title
                await emitter(
                    {
                        "type": "citation",
                        "data": {
                            "document": [snippet],
                            "metadata": [
                                {
                                    "source": title,
                                    "url": url,
                                    "ref_id": s.get("ref_id"),
                                    "evidence_class": cls,
                                }
                            ],
                            "source": (
                                {"name": title, "url": url} if url else {"name": title}
                            ),
                        },
                    }
                )
            except Exception as exc:
                self._debug("citation_event_failed", f"{type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------
    # OpenAI-compatible router/final calls
    # ------------------------------------------------------------------

    async def _external_chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools_param: list[dict[str, Any]],
        use_tools: bool,
        max_tokens: int,
        extra_params: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Router/final LLM call.

        v0.9.4 default: route the main agent through an OpenWebUI Model id
        (LLM_MODEL=mainagentyulong). This lets the master agent be configured in
        Workspace -> Models while this Pipe still controls orchestration.

        Set MAIN_AGENT_USE_OPENWEBUI=False and MAIN_AGENT_FALLBACK_TO_EXTERNAL_LLM=True
        if you want to use the old direct OpenAI-compatible endpoint instead.
        """
        extra_params = extra_params or {}
        errors: list[str] = []

        if bool(getattr(self.valves, "MAIN_AGENT_USE_OPENWEBUI", True)):
            try:
                return await self._openwebui_main_agent_chat_completion(
                    messages=messages,
                    tools_param=tools_param,
                    use_tools=use_tools,
                    max_tokens=max_tokens,
                    extra_params=extra_params,
                )
            except Exception as exc:
                errors.append(
                    "openwebui main agent: "
                    + f"{type(exc).__name__}: {truncate_text(str(exc), 900)}"
                )
                if not bool(
                    getattr(self.valves, "MAIN_AGENT_FALLBACK_TO_EXTERNAL_LLM", False)
                ):
                    raise RuntimeError("Main agent OpenWebUI call failed; " + " | ".join(errors))

        try:
            return await self._external_openai_chat_completion(
                messages=messages,
                tools_param=tools_param,
                use_tools=use_tools,
                max_tokens=max_tokens,
            )
        except Exception as exc:
            errors.append(
                "external openai-compatible: "
                + f"{type(exc).__name__}: {truncate_text(str(exc), 900)}"
            )
            raise RuntimeError("Main agent LLM call failed; " + " | ".join(errors))

    async def _openwebui_main_agent_chat_completion(
        self,
        *,
        messages: list[dict[str, Any]],
        tools_param: list[dict[str, Any]],
        use_tools: bool,
        max_tokens: int,
        extra_params: dict[str, Any],
    ) -> dict[str, Any]:
        metadata = dict(extra_params.get("__metadata__") or {})
        chat_id = extra_params.get("__chat_id__") or metadata.get("chat_id")
        message_id = extra_params.get("__message_id__") or metadata.get("message_id")
        session_key = extra_params.get("__session_key__")

        metadata.update(
            {
                "main_agent_model": self.valves.LLM_MODEL,
                "execution": "openwebui_main_agent_router",
                "pipe_version": VERSION,
            }
        )
        if chat_id:
            metadata.setdefault("chat_id", chat_id)
        if message_id:
            metadata.setdefault("message_id", message_id)
            metadata.setdefault("parent_message_id", message_id)
        if session_key:
            metadata.setdefault("session_id", str(session_key))

        payload: dict[str, Any] = {
            "model": self.valves.LLM_MODEL,
            "messages": self._normalize_messages_for_provider(messages),
            "stream": False,
            "metadata": metadata,
            "files": list(extra_params.get("__files__") or []),
            "temperature": float(self.valves.LLM_TEMPERATURE),
            "max_tokens": int(max_tokens),
        }
        if chat_id:
            payload["chat_id"] = chat_id
        if message_id:
            payload["message_id"] = message_id
            payload["parent_message_id"] = message_id
        if session_key:
            payload["session_id"] = str(session_key)
        if use_tools and tools_param:
            payload["tools"] = tools_param
            payload["tool_choice"] = "auto"

        # Best effort: attach the Workspace Model record if OpenWebUI can return it.
        # This helps model-level params / metadata / tool configuration behave closer
        # to a normal OpenWebUI chat with model id `mainagentyulong`.
        try:
            model_config = await self._get_openwebui_model_config(
                str(self.valves.LLM_MODEL), extra_params
            )
            if isinstance(model_config, dict) and model_config:
                payload["model_item"] = model_config
                if model_config.get("params"):
                    payload.setdefault("params", model_config.get("params"))
                if model_config.get("meta"):
                    payload.setdefault("model_meta", model_config.get("meta"))
        except Exception as exc:
            self._debug(
                "main_agent_model_config_lookup_failed",
                f"{type(exc).__name__}: {truncate_text(str(exc), 300)}",
            )

        raw = await self._openwebui_model_chat_completion(payload, extra_params)
        if not isinstance(raw, dict):
            # The rest of the pipe expects an OpenAI-like dict. Wrap plain text.
            return {
                "choices": [
                    {"message": {"role": "assistant", "content": str(raw or "")}}
                ]
            }
        return raw

    async def _external_openai_chat_completion(
        self,
        messages: list[dict[str, Any]],
        tools_param: list[dict[str, Any]],
        use_tools: bool,
        max_tokens: int,
    ) -> dict[str, Any]:
        url = self.valves.LLM_BASE_URL.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.valves.LLM_API_KEY:
            headers["Authorization"] = f"Bearer {self.valves.LLM_API_KEY}"
        payload: dict[str, Any] = {
            "model": self.valves.LLM_MODEL,
            "messages": self._normalize_messages_for_provider(messages),
            "temperature": float(self.valves.LLM_TEMPERATURE),
            "max_tokens": int(max_tokens),
            "stream": False,
        }
        if use_tools and tools_param:
            payload["tools"] = tools_param
            payload["tool_choice"] = "auto"
        timeout = float(getattr(self.valves, "LLM_TIMEOUT_SECONDS", 180.0))
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"LLM HTTP {resp.status_code}: {truncate_text(resp.text, 1200)}"
                )
            return resp.json()

    async def _final_without_tools(
        self,
        messages: list[dict[str, Any]],
        synthesis: bool = False,
        extra_params: Optional[dict[str, Any]] = None,
    ) -> str:
        response = await self._external_chat_completion(
            messages=messages,
            tools_param=[],
            use_tools=False,
            max_tokens=int(getattr(self.valves, "FINAL_MAX_TOKENS", 4096)),
            extra_params=extra_params,
        )
        msg = self._first_message_from_completion(response)
        return str(msg.get("content") or "").strip()

    async def _final_without_tools_stream(
        self,
        messages: list[dict[str, Any]],
        synthesis: bool = False,
        extra_params: Optional[dict[str, Any]] = None,
    ):
        # Keep a non-streaming implementation for reliability; the caller can still yield the final text.
        yield await self._final_without_tools(
            messages, synthesis=synthesis, extra_params=extra_params
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_messages_for_agent(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        return self._strip_tool_messages(messages or [])

    def _strip_tool_messages(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Return only plain OpenAI-compatible conversation history.

        OpenWebUI stores rich message objects in chat history (id, parentId,
        childrenIds, statusHistory, output, timestamps, model info, etc.).
        Those fields are useful for the UI but many OpenAI-compatible model
        servers reject them with HTTP 400. The first turn has no assistant
        history, so it can work; the second turn includes the previous rich
        assistant message and can fail unless we sanitize it here.
        """
        out: list[dict[str, Any]] = []
        for m in messages or []:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "").strip()
            if role in {"tool", "function"}:
                continue
            if role not in {"system", "user", "assistant"}:
                continue

            clean: dict[str, Any] = {
                "role": role,
                "content": self._message_content_to_text(m.get("content")),
            }
            name = m.get("name")
            if isinstance(name, str) and name.strip():
                clean["name"] = name.strip()
            out.append(clean)
        return out

    def _normalize_messages_for_provider(
        self, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Normalize messages before sending them to OpenAI-compatible APIs.

        This is intentionally strict: only provider-supported fields are kept.
        It still preserves assistant tool_calls and tool_call_id for the live
        router loop, while dropping OpenWebUI UI/history metadata.

        Some OpenAI-compatible backends, including the one shown in your logs,
        reject any system message that is not the single first message with:
        "System message must be at the beginning."  The pipe may create extra
        system messages for continuity/history, so this method merges every
        system message into one first system message and removes all later
        system messages.
        """
        system_parts: list[str] = []
        non_system: list[dict[str, Any]] = []
        for m in messages or []:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "").strip()
            if role not in {"system", "user", "assistant", "tool"}:
                continue

            content = self._message_content_to_text(m.get("content"))
            if role == "system":
                if content.strip():
                    system_parts.append(content.strip())
                continue

            clean: dict[str, Any] = {"role": role, "content": content}
            name = m.get("name")
            if isinstance(name, str) and name.strip():
                clean["name"] = name.strip()
            if role == "assistant" and isinstance(m.get("tool_calls"), list):
                clean["tool_calls"] = m.get("tool_calls")
            if role == "tool" and m.get("tool_call_id"):
                clean["tool_call_id"] = str(m.get("tool_call_id"))
            non_system.append(clean)

        out: list[dict[str, Any]] = []
        if system_parts:
            out.append({"role": "system", "content": "\n\n".join(system_parts)})
        out.extend(non_system)
        return out

    def _message_content_to_text(self, content: Any) -> str:
        """Convert OpenWebUI/OpenAI multimodal content into safe text."""
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict):
                    if item.get("text") is not None:
                        parts.append(str(item.get("text") or ""))
                    elif item.get("content") is not None:
                        parts.append(self._message_content_to_text(item.get("content")))
                    else:
                        try:
                            parts.append(json.dumps(item, ensure_ascii=False, default=str))
                        except Exception:
                            parts.append(str(item))
                else:
                    parts.append(str(item))
            return "\n".join(part for part in parts if part)
        try:
            return json.dumps(content, ensure_ascii=False, default=str)
        except Exception:
            return str(content)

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
            out.append(
                {
                    "type": "function",
                    "function": {
                        "name": exposed_name,
                        "description": str(spec.get("description") or name),
                        "parameters": params,
                    },
                }
            )
        return out

    def _build_tool_aliases(self, tools_dict: dict[str, Any]) -> dict[str, str]:
        aliases: dict[str, str] = {}
        for key, tool in (tools_dict or {}).items():
            aliases[str(key)] = str(key)
            spec = tool.get("spec") if isinstance(tool, dict) else None
            if isinstance(spec, dict) and spec.get("name"):
                aliases[str(spec.get("name"))] = str(key)
        return aliases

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
        return q in {"title", "generate title", "создай название", "название"}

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
                "сайт",
                "сети",
                "онлайн",
                "в интернете",
                "网上",
                "网络",
            ]
        )
        # Only lock to a scope when the user explicitly asks for only one source class.
        if has_only and has_kb and not has_gis and not has_web:
            return "kb"
        if has_only and has_gis and not has_kb and not has_web:
            return "gis"
        if has_only and has_web and not has_kb and not has_gis:
            return "web"
        return None

    def _summarize_tool_names(self, names: list[str]) -> str:
        counts: dict[str, int] = {}
        for n in names:
            counts[n] = counts.get(n, 0) + 1
        return ", ".join(f"{k}×{v}" if v > 1 else k for k, v in counts.items())

    def _query_from_args(self, args: dict[str, Any]) -> str:
        for k in ["query", "q", "search_query", "text", "prompt", "task"]:
            if k in (args or {}):
                return str(args.get(k) or "")
        return ""

    def _format_conversation_excerpt(
        self, messages: list[dict[str, Any]], max_chars: int
    ) -> str:
        lines = []
        total = 0
        for m in reversed(messages or []):
            if not isinstance(m, dict):
                continue
            role = m.get("role", "message")
            content = str(m.get("content") or "")
            line = f"{role}: {content}"
            if total + len(line) > max_chars:
                break
            lines.append(line)
            total += len(line)
        lines.reverse()
        return "\n".join(lines)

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

    def _user_obj(self, user: Optional[dict[str, Any]]) -> Any:
        if not isinstance(user, dict):
            return user
        try:
            from open_webui.models.users import UserModel

            return UserModel(**user)
        except Exception:
            return user

    def _ui_verbose(self) -> bool:
        return (
            str(getattr(self.valves, "UI_STATUS_MODE", "compact") or "compact").lower()
            == "verbose"
        )

    async def _emit(self, emitter, description: str, done: bool = False) -> None:
        if not emitter:
            return
        try:
            await emitter(
                {"type": "status", "data": {"description": description, "done": done}}
            )
        except Exception:
            pass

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
        task_text = truncate_text(
            task, int(getattr(self.valves, "UI_AGENT_TASK_MAX_CHARS", 320))
        )
        parts = [
            f"📨 #{interaction_id} main_agent → {agent_name}",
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
        await self._emit(emitter, " | ".join(parts), done=False)

    async def _emit_agent_return(
        self, emitter, *, interaction_id: int, agent_name: str, result_text: str
    ) -> None:
        summary = self._summarize_agent_result_for_ui(result_text)
        await self._emit(
            emitter,
            f"📤 #{interaction_id} {agent_name} → main_agent | result: {summary}",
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
            if line.startswith("#") or line.lower().startswith(
                ("вывод", "итог", "summary", "result", "conclusion")
            ):
                selected.append(line.lstrip("# ").strip())
            if len(selected) >= 3:
                break
        if not selected:
            for line in lines:
                if set(line.replace(" ", "")) <= {"|", "-", ":"}:
                    continue
                selected.append(line)
                if len(selected) >= 2:
                    break
        return truncate_text(
            " / ".join(selected) if selected else raw,
            int(getattr(self.valves, "UI_AGENT_RESULT_MAX_CHARS", 520)),
        )

    def _next_agent_interaction_id(self, extra_params: dict[str, Any]) -> int:
        value = int(extra_params.get("__agent_interaction_counter__") or 0) + 1
        extra_params["__agent_interaction_counter__"] = value
        return value

    def _debug(self, label: str, data: Any) -> None:
        if getattr(self.valves, "DEBUG_PRINTS", False):
            print(f"[DEBUG:{label}] {data}")
