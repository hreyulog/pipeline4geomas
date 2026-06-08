"""
OpenWebUI native delegate tools for a 4-agent setup.

Attach this Tool ONLY to the main OpenWebUI model, e.g. `mainagentyulong`.
Do NOT attach this delegate Tool to the specialist models, otherwise the
specialists may recursively call each other.

Architecture:
    mainagentyulong
      -> call_kb_agent(...)  -> skilledagentyulong
      -> call_gis_agent(...) -> gisagentyulong
      -> call_web_agent(...) -> webagentyulong

This version invokes delegated specialists through OpenWebUI's native internal
chat executor and, when possible, uses a streaming child run so OpenWebUI can
finish the child model's own tool loop before this parent tool returns.

It also detects the common failure mode where a child model prints an
unexecuted tool-call JSON block instead of completing the tool call, and retries
the child run with an explicit continuation instruction.
"""

from __future__ import annotations

import ast
import inspect
import json
import re
import time
import uuid
from typing import Any, Optional, ClassVar

import httpx
from pydantic import BaseModel, Field


VERSION = "1.4.1-native-delegate-strict-wait-stream-fix"


def _truncate(value: Any, limit: int = 4000) -> str:
    text = str(value or "").strip()
    if len(text) <= limit:
        return text
    return text[:limit] + "…"


class Tools:
    class Valves(BaseModel):
        """Runtime settings shown in OpenWebUI Tool settings."""

        KB_AGENT_MODEL_ID: str = Field(
            default="skilledagentyulong",
            description="OpenWebUI model id for the KB/document specialist.",
        )
        GIS_AGENT_MODEL_ID: str = Field(
            default="gisagentyulong",
            description="OpenWebUI model id for the GIS/spatial specialist.",
        )
        WEB_AGENT_MODEL_ID: str = Field(
            default="webagentyulong",
            description="OpenWebUI model id for the public web specialist.",
        )

        # Usually leave these empty. The tool will infer OpenWebUI base URL and
        # current user token from the runtime request when possible.
        OWUI_BASE_URL: str = Field(
            default="",
            description="Optional OpenWebUI base URL for REST fallback, e.g. http://127.0.0.1:8080",
        )
        OWUI_SERVICE_TOKEN: str = Field(
            default="",
            description="Optional service token for REST fallback/model lookup.",
        )

        # Internal native invocation is the important part. REST is a fallback.
        USE_INTERNAL_OPENWEBUI_EXECUTOR: bool = Field(
            default=True,
            description="Call OpenWebUI internal chat executor first. This is needed for native model tools/knowledge.",
        )
        FETCH_MODEL_CONFIG: bool = Field(
            default=True,
            description="Fetch delegated model config and pass model_item/features/tool_ids in the child request.",
        )
        PASS_PARENT_CHAT_IDS: bool = Field(
            default=True,
            description="Pass parent chat/message/session metadata to child request. Disable only if it causes persistence issues.",
        )

        # Do not bypass access control by default. Only turn on for trusted local
        # admin deployments where internal calls fail due to OpenWebUI access checks.
        BYPASS_FILTER: bool = Field(default=False)
        BYPASS_MODEL_ACCESS_CONTROL: bool = Field(default=False)

        REQUEST_TIMEOUT_SECONDS: float = Field(default=300.0)
        RESULT_MAX_CHARS: int = Field(default=24000)
        ERROR_MAX_CHARS: int = Field(default=1800)
        DEBUG: bool = Field(default=False)

        # Nested child-agent waiting. Direct OpenWebUI chats usually use the
        # streaming runner; using stream=True here gives the child model the best
        # chance to complete its own native tool loop before returning.
        CHILD_INTERNAL_STREAM: bool = Field(
            default=True,
            description="Use stream=True for internal child model calls so OpenWebUI can run child tool loops.",
        )
        CHILD_REST_STREAM: bool = Field(
            default=False,
            description="REST fallback streaming is disabled by default because many OpenAI-compatible endpoints do not stream OpenWebUI tool events.",
        )
        NESTED_MAX_ROUNDS: int = Field(
            default=4,
            description="Maximum continuation rounds if a child model returns an uneexecuted tool-call JSON/text block.",
        )
        RETRY_ON_UNEXECUTED_TOOL_CALL_TEXT: bool = Field(
            default=True,
            description="Retry the delegated child model when it prints a tool_call JSON instead of returning the final report.",
        )
        REQUIRE_VERIFIABLE_TOOL_RESULTS: bool = Field(
            default=True,
            description=(
                "If a child agent claims it used native tools/search/knowledge but returns no "
                "tool-result/source metadata, mark the delegate result as failed instead of completed."
            ),
        )
        STREAM_EVENT_MAX_ITEMS: int = Field(default=240)

        _INTERNAL_DEFAULTS: ClassVar[dict[str, Any]] = {
            "MODEL_ENDPOINTS": "/api/v1/models/model,/api/models/model,/api/v1/models/{model_id},/api/models/{model_id}",
            "CHAT_ENDPOINTS": "/api/chat/completions,/api/v1/chat/completions,/chat/completions",
        }

        def __getattr__(self, name: str) -> Any:
            if name in self.__class__._INTERNAL_DEFAULTS:
                return self.__class__._INTERNAL_DEFAULTS[name]
            raise AttributeError(name)

    def __init__(self):
        self.valves = self.Valves()

    # ---------------------------------------------------------------------
    # Public tools exposed to mainagentyulong
    # ---------------------------------------------------------------------

    async def call_kb_agent(
        self,
        task: str,
        query: str = "",
        constraints: str = "",
        expected_output: str = "",
        __request__=None,
        __user__: Optional[dict[str, Any]] = None,
        __event_emitter__=None,
        __metadata__: Optional[dict[str, Any]] = None,
        __files__: Optional[list[dict[str, Any]]] = None,
        __oauth_token__: Optional[dict[str, Any]] = None,
        __model__: Optional[dict[str, Any]] = None,
        __chat_id__: Optional[str] = None,
        __message_id__: Optional[str] = None,
        **kwargs,
    ) -> str:
        """Delegate a task to the KB/document specialist model.

        Use this when the user asks about internal knowledge bases, documents,
        license applications, archive/fund materials, reports, uploaded files,
        or document evidence. Do not use it for GIS-only or public-web-only work.
        """
        return await self._delegate_to_model(
            agent_name="kb_agent",
            source_class="KB",
            model_id=str(self.valves.KB_AGENT_MODEL_ID),
            task=task,
            extra_args=self._normalize_extra_args(query=query, kwargs=kwargs),
            constraints=constraints,
            expected_output=expected_output,
            __request__=__request__,
            __user__=__user__,
            __event_emitter__=__event_emitter__,
            __metadata__=__metadata__,
            __files__=__files__,
            __oauth_token__=__oauth_token__,
            __model__=__model__,
            __chat_id__=__chat_id__,
            __message_id__=__message_id__,
        )

    async def call_gis_agent(
        self,
        task: str,
        query: str = "",
        constraints: str = "",
        expected_output: str = "",
        __request__=None,
        __user__: Optional[dict[str, Any]] = None,
        __event_emitter__=None,
        __metadata__: Optional[dict[str, Any]] = None,
        __files__: Optional[list[dict[str, Any]]] = None,
        __oauth_token__: Optional[dict[str, Any]] = None,
        __model__: Optional[dict[str, Any]] = None,
        __chat_id__: Optional[str] = None,
        __message_id__: Optional[str] = None,
        **kwargs,
    ) -> str:
        """Delegate a task to the GIS/spatial specialist model.

        Use this for GIS projects, maps, coordinates, layers, geometries,
        spatial metadata, map links, Data Cube, boundaries, project inventories,
        and spatial analysis. Do not use it for document-only or web-only work.
        """
        return await self._delegate_to_model(
            agent_name="gis_agent",
            source_class="GIS",
            model_id=str(self.valves.GIS_AGENT_MODEL_ID),
            task=task,
            extra_args=self._normalize_extra_args(query=query, kwargs=kwargs),
            constraints=constraints,
            expected_output=expected_output,
            __request__=__request__,
            __user__=__user__,
            __event_emitter__=__event_emitter__,
            __metadata__=__metadata__,
            __files__=__files__,
            __oauth_token__=__oauth_token__,
            __model__=__model__,
            __chat_id__=__chat_id__,
            __message_id__=__message_id__,
        )

    async def call_web_agent(
        self,
        task: str,
        query: str = "",
        constraints: str = "",
        expected_output: str = "",
        __request__=None,
        __user__: Optional[dict[str, Any]] = None,
        __event_emitter__=None,
        __metadata__: Optional[dict[str, Any]] = None,
        __files__: Optional[list[dict[str, Any]]] = None,
        __oauth_token__: Optional[dict[str, Any]] = None,
        __model__: Optional[dict[str, Any]] = None,
        __chat_id__: Optional[str] = None,
        __message_id__: Optional[str] = None,
        **kwargs,
    ) -> str:
        """Delegate a task to the public web/current-source specialist model.

        Use this for public internet, official public registries, current facts,
        company/public websites, external reports, and online sources. Do not use
        it for internal KB-only or GIS-only work.
        """
        return await self._delegate_to_model(
            agent_name="web_agent",
            source_class="WEB",
            model_id=str(self.valves.WEB_AGENT_MODEL_ID),
            task=task,
            extra_args=self._normalize_extra_args(query=query, kwargs=kwargs),
            constraints=constraints,
            expected_output=expected_output,
            __request__=__request__,
            __user__=__user__,
            __event_emitter__=__event_emitter__,
            __metadata__=__metadata__,
            __files__=__files__,
            __oauth_token__=__oauth_token__,
            __model__=__model__,
            __chat_id__=__chat_id__,
            __message_id__=__message_id__,
        )

    # ---------------------------------------------------------------------
    # Delegation core
    # ---------------------------------------------------------------------

    async def _delegate_to_model(
        self,
        *,
        agent_name: str,
        source_class: str,
        model_id: str,
        task: str,
        extra_args: Optional[dict[str, Any]],
        constraints: str,
        expected_output: str,
        __request__,
        __user__,
        __event_emitter__,
        __metadata__,
        __files__,
        __oauth_token__,
        __model__,
        __chat_id__,
        __message_id__,
    ) -> str:
        started = time.time()
        model_id = (model_id or "").strip()
        if not model_id:
            return self._error_packet(agent_name, source_class, model_id, task, "Empty delegated model_id")

        await self._emit(
            __event_emitter__,
            f"🤖 {agent_name} → OpenWebUI native model `{model_id}`",
            done=False,
        )

        try:
            payload = await self._build_child_payload(
                agent_name=agent_name,
                source_class=source_class,
                model_id=model_id,
                task=task,
                extra_args=extra_args,
                constraints=constraints,
                expected_output=expected_output,
                __request__=__request__,
                __user__=__user__,
                __metadata__=__metadata__,
                __files__=__files__,
                __model__=__model__,
                __chat_id__=__chat_id__,
                __message_id__=__message_id__,
            )
            raw = await self._run_child_until_final(
                payload=payload,
                agent_name=agent_name,
                __request__=__request__,
                __user__=__user__,
                __oauth_token__=__oauth_token__,
                __event_emitter__=__event_emitter__,
            )
            text = self._extract_assistant_text(raw).strip()
            if not text:
                text = _truncate(json.dumps(self._to_plain(raw), ensure_ascii=False), self.valves.RESULT_MAX_CHARS)
            text = self._strip_empty_reasoning_blocks(text).strip()
            sources = self._extract_source_preview(raw)
            elapsed = round(time.time() - started, 1)

            raw_plain = self._to_plain(raw)
            delegate_error = ""
            if isinstance(raw_plain, dict):
                delegate_error = str(raw_plain.get("delegate_error") or raw_plain.get("error") or "").strip()
            status = "failed" if delegate_error else "completed"

            if status == "completed":
                await self._emit(__event_emitter__, f"✅ {agent_name} completed in {elapsed}s", done=False)
            else:
                await self._emit(
                    __event_emitter__,
                    f"⚠️ {agent_name} returned without verified native tool results: {delegate_error}",
                    done=False,
                )

            result = {
                "type": "specialist_agent_result",
                "agent": agent_name,
                "source_class": source_class,
                "model": model_id,
                "status": status,
                "task": _truncate(task, 1800),
                "constraints": _truncate(constraints, 1200),
                "expected_output": _truncate(expected_output, 1200),
                "result": _truncate(text, int(self.valves.RESULT_MAX_CHARS)),
                "elapsed_seconds": elapsed,
                "native_openwebui_delegate": True,
                "source_preview": sources[:12],
                "citation_note": (
                    f"Use this as {source_class} specialist output only. Do not cite {source_class} claims with another source class. "
                    "If no source metadata/citations are present, state that no citable source was returned."
                ),
            }
            if delegate_error:
                result["delegate_error"] = _truncate(delegate_error, int(self.valves.ERROR_MAX_CHARS))
            return json.dumps(result, ensure_ascii=False, indent=2)
        except Exception as exc:
            err = f"{type(exc).__name__}: {_truncate(str(exc), int(self.valves.ERROR_MAX_CHARS))}"
            await self._emit(__event_emitter__, f"❌ {agent_name} failed: {err}", done=False)
            self._debug(f"{agent_name}_failed", err)
            return self._error_packet(agent_name, source_class, model_id, task, err)

    async def _build_child_payload(
        self,
        *,
        agent_name: str,
        source_class: str,
        model_id: str,
        task: str,
        extra_args: Optional[dict[str, Any]],
        constraints: str,
        expected_output: str,
        __request__,
        __user__,
        __metadata__,
        __files__,
        __model__,
        __chat_id__,
        __message_id__,
    ) -> dict[str, Any]:
        model_config: dict[str, Any] = {}
        if bool(self.valves.FETCH_MODEL_CONFIG):
            model_config = await self._get_model_config(model_id, __request__, __user__)

        metadata = dict(__metadata__ or {})
        metadata.update(
            {
                "delegated_specialist_agent": agent_name,
                "source_class": source_class,
                "delegate_tool_version": VERSION,
                "model": model_id,
                "model_id": model_id,
                "parent_model": self._model_id_from_current(__model__),
                "delegate_request_id": str(uuid.uuid4()),
            }
        )

        chat_id = __chat_id__ or metadata.get("chat_id")
        parent_message_id = __message_id__ or metadata.get("message_id") or metadata.get("parent_message_id")
        child_message_id = str(uuid.uuid4())
        if bool(self.valves.PASS_PARENT_CHAT_IDS):
            if chat_id:
                metadata.setdefault("chat_id", chat_id)
            if parent_message_id:
                metadata["parent_message_id"] = str(parent_message_id)
            # Never reuse the parent message_id for the delegated child run. Reusing
            # it can make OpenWebUI mix parent/child message state or tool events.
            metadata["message_id"] = child_message_id
            metadata["child_message_id"] = child_message_id
            metadata.setdefault("session_id", str(chat_id or parent_message_id or uuid.uuid4()))

        user_content = self._build_child_user_content(
            agent_name=agent_name,
            source_class=source_class,
            task=task,
            extra_args=extra_args,
            constraints=constraints,
            expected_output=expected_output,
        )

        payload: dict[str, Any] = {
            "model": model_id,
            "messages": [{"role": "user", "content": user_content}],
            "stream": bool(self.valves.CHILD_INTERNAL_STREAM),
            "metadata": metadata,
            "features": self._delegate_features(agent_name, source_class, model_config, metadata),
            "tool_ids": self._delegate_tool_ids(model_config),
            "files": list(__files__ or []),
        }

        if bool(self.valves.PASS_PARENT_CHAT_IDS):
            if chat_id:
                payload["chat_id"] = chat_id
            payload["message_id"] = child_message_id
            if parent_message_id:
                payload["parent_message_id"] = str(parent_message_id)
            if metadata.get("session_id"):
                payload["session_id"] = metadata.get("session_id")

        if isinstance(model_config, dict) and model_config:
            payload["model_item"] = model_config
            if isinstance(model_config.get("params"), dict):
                payload.setdefault("params", model_config.get("params"))
            if isinstance(model_config.get("meta"), dict):
                payload.setdefault("model_meta", model_config.get("meta"))

        return payload

    def _build_child_user_content(
        self,
        *,
        agent_name: str,
        source_class: str,
        task: str,
        extra_args: Optional[dict[str, Any]],
        constraints: str,
        expected_output: str,
    ) -> str:
        guard = {
            "kb_agent": (
                "You are being called as the KB/document specialist. Use your own OpenWebUI model configuration, "
                "including your own System Prompt, Knowledge, and knowledge tools. Use only KB/document evidence. "
                "Do not use GIS or public web sources unless your own model instructions explicitly require reporting limitations."
            ),
            "gis_agent": (
                "You are being called as the GIS/spatial specialist. Use your own OpenWebUI model configuration, "
                "including your own System Prompt and GIS/spatial tools. Use only GIS/spatial evidence. "
                "Do not use KB or public web sources unless your own model instructions explicitly require reporting limitations."
            ),
            "web_agent": (
                "You are being called as the WEB/public-source specialist. Use your own OpenWebUI model configuration, "
                "including your own System Prompt and web/search tools. Use only public web/current external evidence. "
                "Do not use KB or GIS sources unless your own model instructions explicitly require reporting limitations."
            ),
        }.get(agent_name, "Use your own OpenWebUI model configuration and specialist tools.")

        extra_section = ""
        if extra_args:
            extra_section = (
                "Structured extra arguments from main agent/tool call:\n"
                f"{json.dumps(self._to_plain(extra_args), ensure_ascii=False, indent=2)}\n\n"
            )

        return (
            f"{guard}\n\n"
            f"Source class: {source_class}\n\n"
            f"Task from main agent:\n{task or ''}\n\n"
            f"{extra_section}"
            f"Constraints from main agent/user:\n{constraints or 'None'}\n\n"
            f"Expected output:\n{expected_output or 'Return a concise specialist report with sources/citations/metadata if available.'}\n\n"
            "Important: Return your specialist report. If your native tools/knowledge return source metadata, include file names, knowledge names, URLs, layer/project ids, or other citation metadata. "
            "If no citable source is returned, say so explicitly."
        )

    # ---------------------------------------------------------------------
    # OpenWebUI native chat executor
    # ---------------------------------------------------------------------

    async def _run_child_until_final(
        self,
        *,
        payload: dict[str, Any],
        agent_name: str,
        __request__,
        __user__,
        __oauth_token__,
        __event_emitter__,
    ) -> Any:
        """Run the child agent and wait for a final report.

        OpenWebUI direct UI chats typically run a streaming tool loop. When a
        specialist is called from inside another Tool, some OpenWebUI versions
        may return the child's first tool-call request instead of completing the
        child's native tools. We therefore:
          1. Prefer stream=True internal execution.
          2. Consume the whole child stream before returning.
          3. Detect printed/uneexecuted tool-call JSON blocks and retry with a
             continuation instruction instead of returning the half-finished text
             to the main agent.
        """
        working_payload = dict(payload or {})
        working_payload["messages"] = list((payload or {}).get("messages") or [])
        max_rounds = max(1, int(getattr(self.valves, "NESTED_MAX_ROUNDS", 4) or 4))
        last_raw: Any = None

        for round_idx in range(1, max_rounds + 1):
            if round_idx > 1:
                await self._emit(
                    __event_emitter__,
                    f"↪️ {agent_name} continuing nested tool run {round_idx}/{max_rounds}",
                    done=False,
                )

            raw = await self._run_child_openwebui_chat(
                payload=working_payload,
                __request__=__request__,
                __user__=__user__,
                __oauth_token__=__oauth_token__,
            )
            raw = await self._normalize_possible_response(raw)
            last_raw = raw
            text = self._extract_assistant_text(raw).strip()
            raw_plain_for_stream = self._to_plain(raw)
            if (
                isinstance(raw_plain_for_stream, dict)
                and raw_plain_for_stream.get("stream_collected")
                and not text
            ):
                return self._child_delegate_failure(
                    agent_name,
                    "child_stream_no_final_content",
                    text,
                    raw,
                    round_idx,
                    max_rounds,
                )
            unfinished_reason = "unexecuted_tool_call_text" if self._looks_like_unexecuted_tool_call_text(text) else ""
            evidence_reason = ""
            if not unfinished_reason:
                evidence_reason = self._tool_evidence_failure_reason(agent_name, raw, text)

            # Good final answer: return only when it does not look like a printed
            # tool call and, if strict evidence checking is enabled, it has enough
            # native tool/source evidence for any claimed tool usage.
            if not unfinished_reason and not evidence_reason:
                return raw

            reason = unfinished_reason or evidence_reason
            if not bool(getattr(self.valves, "RETRY_ON_UNEXECUTED_TOOL_CALL_TEXT", True)):
                return self._child_delegate_failure(agent_name, reason, text, raw, round_idx, max_rounds)
            if round_idx >= max_rounds:
                return self._child_delegate_failure(agent_name, reason, text, raw, round_idx, max_rounds)

            # Continue the child conversation. This does not execute arbitrary
            # tools itself; it gives OpenWebUI's native child model another chance
            # to run its bound tools through the streaming executor. This catches
            # model/tool configurations that printed tool-call JSON or described
            # tool usage without returning real tool-result/source metadata.
            working_payload["messages"].append({"role": "assistant", "content": text})
            working_payload["messages"].append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous message is not acceptable for this delegated specialist task. Reason: {reason}. "
                        "Do not print tool-call JSON, tool plans, or an invented report. Continue the same task now. "
                        "Use your configured OpenWebUI native tools/knowledge/search/GIS capabilities if they are actually available, "
                        "wait for their real results, and return only the final specialist report with source metadata such as file_id, "
                        "knowledge_name, URL, project_id, layer_id, or citations. If the native tool runner is unavailable in this "
                        "delegated environment, state that explicitly and do not claim that any search or lookup was completed."
                    ),
                }
            )

        return self._child_delegate_failure(
            agent_name,
            "child_tool_loop_not_completed",
            self._extract_assistant_text(last_raw).strip() if last_raw is not None else "",
            last_raw if last_raw is not None else {},
            max_rounds,
            max_rounds,
        )

    def _looks_like_unexecuted_tool_call_text(self, text: str) -> bool:
        t = str(text or "").strip()
        if not t:
            return False
        low = t.lower()
        # Code blocks or JSON blobs that ask to call a tool, but do not contain
        # actual tool output/source metadata.
        patterns = [
            r'"type"\s*:\s*"tool_call"',
            r'"tool_calls"\s*:',
            r'"function_call"\s*:',
            r"'type'\s*:\s*'tool_call'",
            r"'tool_calls'\s*:",
            r"<tool_call\b",
            r'```json\s*\{\s*"type"\s*:\s*"tool_call"',
            r'"name"\s*:\s*"(?:search_knowledge_files|query_knowledge_files|web_search|search_web|search_projects|list_layers)',
            r'\b(?:search_knowledge_files|query_knowledge_files|web_search|search_web|search_projects|list_layers|list_projects|get_project|get_layer)\s*\(',
        ]
        if any(re.search(p, t, flags=re.IGNORECASE | re.DOTALL) for p in patterns):
            # If it also contains clear report structure plus source metadata, it
            # may simply be documenting what was done. Treat as unfinished only
            # when source metadata is absent or the message is very short.
            has_source_meta = any(x in low for x in ["file_id", "knowledge_name", "source:", "filename:", "url:"])
            has_report = any(x in low for x in ["specialist report", "отчет", "report", "conclusion", "вывод"])
            return (not has_source_meta) or (len(t) < 2500 and not has_report)
        return False

    def _child_delegate_failure(
        self,
        agent_name: str,
        reason: str,
        text: str,
        raw: Any,
        round_idx: int,
        max_rounds: int,
    ) -> dict[str, Any]:
        return {
            "content": (
                f"{agent_name} did not return a verified final specialist report. "
                f"Reason: {reason}. Rounds attempted: {round_idx}/{max_rounds}. "
                "The child model may have printed or described tool usage without OpenWebUI returning real tool results."
            ),
            "status": "failed",
            "delegate_error": reason,
            "rounds_attempted": round_idx,
            "max_rounds": max_rounds,
            "raw_child_text": _truncate(text, int(self.valves.ERROR_MAX_CHARS)),
            "raw_child_response_preview": _truncate(json.dumps(self._to_plain(raw), ensure_ascii=False), 4000),
        }

    def _tool_evidence_failure_reason(self, agent_name: str, raw: Any, text: str) -> str:
        if not bool(getattr(self.valves, "REQUIRE_VERIFIABLE_TOOL_RESULTS", True)):
            return ""
        if self._has_native_tool_or_source_evidence(raw):
            return ""
        if not self._claims_completed_tool_use(text):
            return ""
        if self._states_no_results_without_specific_claims(text):
            return ""
        return "child_claimed_tool_use_without_verifiable_tool_or_source_metadata"

    def _has_native_tool_or_source_evidence(self, raw: Any) -> bool:
        if self._has_real_source_metadata(raw):
            return True
        found = False

        def walk(obj: Any, depth: int = 0) -> None:
            nonlocal found
            if found or depth > 8:
                return
            if isinstance(obj, list):
                for item in obj[:300]:
                    walk(item, depth + 1)
                return
            if not isinstance(obj, dict):
                return
            typ = str(obj.get("type") or obj.get("event") or "").lower()
            role = str(obj.get("role") or "").lower()
            if typ in {
                "tool_result", "tool_response", "tool_output", "tool", "citation", "source", "sources",
                "chat:completion:tool", "chat:completion:tool_result",
            }:
                found = True
                return
            if role == "tool" and (obj.get("content") or obj.get("result")):
                found = True
                return
            if obj.get("tool_call_id") and (obj.get("content") or obj.get("result")):
                found = True
                return
            for key in ("tool_results", "tool_outputs", "tool_result", "sources", "citations", "documents", "retrieved_documents", "source_documents"):
                if obj.get(key):
                    found = True
                    return
            for value in obj.values():
                walk(value, depth + 1)

        walk(self._to_plain(raw))
        return found

    def _has_real_source_metadata(self, raw: Any) -> bool:
        return bool(self._extract_source_preview(raw))

    def _claims_completed_tool_use(self, text: str) -> bool:
        t = str(text or "").lower()
        markers = [
            "search_knowledge_files", "query_knowledge_files", "web_search", "search_web",
            "search_projects", "list_layers", "project search", "layer metadata",
            "tool:", "tools used", "gis endpoints/tools used", "search queries used",
            "knowledge base file search", "content query", "result: ✓", "files identified",
            "источники проверены", "инструменты", "поисковые запросы", "данные извлечены",
        ]
        return any(m in t for m in markers)

    def _states_no_results_without_specific_claims(self, text: str) -> bool:
        t = str(text or "").lower()
        no_result_markers = [
            "no citable source returned", "no source metadata", "no gis project found", "no gis layers found",
            "no spatial data returned", "no verifiable public information", "no data found",
            "not verified by available", "не найден", "не обнаружено", "данные не найдены",
            "нет подтвержден", "нет данных", "не верифицирован",
        ]
        return any(m in t for m in no_result_markers) and not self._asserts_specific_external_facts(text)

    def _asserts_specific_external_facts(self, text: str) -> bool:
        t = str(text or "")
        low = t.lower()
        if re.search(r"\b[\w\- .()А-Яа-я]+\.(?:pdf|docx|xlsx|xls|csv|shp|geojson|gpkg)\b", t, flags=re.IGNORECASE):
            return True
        if any(m in low for m in ["**file:**", "knowledge base:", "**knowledge base:**", "источник:", "база знаний", "source 1:"]):
            return True
        if re.search(r"\d{1,3}°\s*\d{0,2}", t):
            return True
        if re.search(r"\b\d+(?:[,.]\d+)?\s*(?:га|км²|км2|km2|ha|тонн|тыс\.\s*т|г/т|%)\b", low):
            return True
        return False

    def _is_assistant_message_event(self, event: Any) -> bool:
        if not isinstance(event, dict):
            return False
        choices = event.get("choices")
        if isinstance(choices, list) and choices:
            return True
        if event.get("role") == "assistant":
            return True
        et = str(event.get("type") or "").lower()
        if et in {"message", "chat:message"}:
            data = event.get("data")
            if isinstance(data, dict):
                return data.get("role") in {None, "assistant"}
            return True
        return False

    def _normalize_extra_args(self, query: str = "", kwargs: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
        out: dict[str, Any] = {}
        if str(query or "").strip():
            out["query"] = str(query).strip()
        for key, value in (kwargs or {}).items():
            if str(key).startswith("__"):
                continue
            if key == "kwargs":
                parsed = self._parse_extra_kwargs_value(value)
                if isinstance(parsed, dict):
                    for pk, pv in parsed.items():
                        if not str(pk).startswith("__") and pv not in (None, ""):
                            out[str(pk)] = pv
                elif parsed not in (None, ""):
                    out["kwargs"] = parsed
            elif value not in (None, ""):
                out[str(key)] = value
        return out or None

    def _parse_extra_kwargs_value(self, value: Any) -> Any:
        if isinstance(value, dict):
            return value
        if not isinstance(value, str):
            return value
        text = value.strip()
        if not text:
            return ""
        try:
            return json.loads(text)
        except Exception:
            return value

    async def _run_child_openwebui_chat(
        self,
        *,
        payload: dict[str, Any],
        __request__,
        __user__,
        __oauth_token__,
    ) -> Any:
        errors: list[str] = []
        if bool(self.valves.USE_INTERNAL_OPENWEBUI_EXECUTOR) and __request__ is not None:
            try:
                return await self._run_internal_chat_executor(payload, __request__, __user__)
            except Exception as exc:
                errors.append(f"internal: {type(exc).__name__}: {_truncate(str(exc), 700)}")
                self._debug("internal_chat_failed", errors[-1])

        try:
            return await self._run_rest_chat_completion(payload, __request__, __user__, __oauth_token__)
        except Exception as exc:
            errors.append(f"rest: {type(exc).__name__}: {_truncate(str(exc), 700)}")

        raise RuntimeError("OpenWebUI child model delegate failed; " + " | ".join(errors))

    async def _run_internal_chat_executor(self, payload: dict[str, Any], request: Any, user: Any) -> Any:
        import importlib

        candidates = [
            ("open_webui.utils.chat", "generate_chat_completion"),
            ("open_webui.utils.chat", "chat_completion"),
            ("open_webui.routers.openai", "generate_chat_completion"),
            ("open_webui.routers.openai", "chat_completion"),
        ]
        errors: list[str] = []
        user_obj = self._user_obj(user)
        for module_name, fn_name in candidates:
            try:
                module = importlib.import_module(module_name)
                fn = getattr(module, fn_name)
            except Exception as exc:
                errors.append(f"{module_name}.{fn_name}: import {type(exc).__name__}")
                continue
            try:
                raw = await self._call_chat_fn(fn, request, payload, user_obj)
                return await self._normalize_possible_response(raw)
            except Exception as exc:
                errors.append(f"{module_name}.{fn_name}: {type(exc).__name__}: {_truncate(str(exc), 500)}")
        raise RuntimeError("No internal OpenWebUI chat executor succeeded: " + " | ".join(errors))

    async def _call_chat_fn(self, fn, request: Any, payload: dict[str, Any], user: Any) -> Any:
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
                kwargs["bypass_filter"] = bool(self.valves.BYPASS_FILTER)
            if accepts_var or "bypass_model_access_control" in params:
                kwargs["bypass_model_access_control"] = bool(self.valves.BYPASS_MODEL_ACCESS_CONTROL)
            if accepts_var or "skip_files" in params:
                kwargs["skip_files"] = False
            if any(k in kwargs for k in ("form_data", "body", "payload", "data")):
                return await self._maybe_await(fn(**kwargs))

        # Fallback call shapes for older/newer OpenWebUI versions.
        try:
            return await self._maybe_await(fn(request, payload, user))
        except TypeError:
            return await self._maybe_await(fn(payload))

    async def _run_rest_chat_completion(self, payload: dict[str, Any], request: Any, user: Any, oauth: Any) -> Any:
        base = self._openwebui_base_url(request)
        if not base:
            raise RuntimeError("OWUI_BASE_URL is empty and request.base_url is unavailable")

        token = self._resolve_token(user, oauth)
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"

        endpoints = [
            x.strip()
            for x in str(getattr(self.valves, "CHAT_ENDPOINTS", "") or "").split(",")
            if x.strip()
        ] or ["/api/chat/completions"]
        # REST fallback is forced to non-streaming here because this method reads
        # resp.json(). OpenWebUI's nested native tool loop is more reliable through
        # the internal executor; enabling REST SSE without parsing would make the
        # fallback fail or return partial text.
        payload = dict(payload)
        payload["stream"] = False
        timeout = float(self.valves.REQUEST_TIMEOUT_SECONDS)
        errors: list[str] = []
        async with httpx.AsyncClient(timeout=timeout) as client:
            for endpoint in endpoints:
                url = base.rstrip("/") + (endpoint if endpoint.startswith("/") else "/" + endpoint)
                try:
                    resp = await client.post(url, headers=headers, json=payload)
                    if resp.status_code < 400:
                        return resp.json() if resp.content else {}
                    errors.append(f"{endpoint}: HTTP {resp.status_code}: {_truncate(resp.text, 800)}")
                except Exception as exc:
                    errors.append(f"{endpoint}: {type(exc).__name__}: {_truncate(str(exc), 500)}")
        raise RuntimeError("No REST chat endpoint succeeded: " + " | ".join(errors))

    # ---------------------------------------------------------------------
    # Model config lookup
    # ---------------------------------------------------------------------

    async def _get_model_config(self, model_id: str, request: Any, user: Any) -> dict[str, Any]:
        errors: list[str] = []
        if request is not None:
            try:
                return await self._get_model_config_internal(model_id, user)
            except Exception as exc:
                errors.append(f"internal model lookup: {type(exc).__name__}: {_truncate(str(exc), 500)}")
                self._debug("internal_model_lookup_failed", errors[-1])
        try:
            return await self._get_model_config_rest(model_id, request, user)
        except Exception as exc:
            errors.append(f"rest model lookup: {type(exc).__name__}: {_truncate(str(exc), 500)}")
            self._debug("rest_model_lookup_failed", errors[-1])
        return {}

    async def _get_model_config_internal(self, model_id: str, user: Any) -> dict[str, Any]:
        import importlib

        candidates = [
            ("open_webui.models.models", "Models", "get_model_by_id_and_user_id"),
            ("open_webui.models.models", "Models", "get_model_by_id"),
            ("open_webui.models.models", "Models", "get_model"),
        ]
        errors: list[str] = []
        user_id = self._user_id(user)
        for module_name, obj_name, fn_name in candidates:
            try:
                module = importlib.import_module(module_name)
                obj = getattr(module, obj_name)
                fn = getattr(obj, fn_name)
            except Exception as exc:
                errors.append(f"{module_name}.{obj_name}.{fn_name}: import {type(exc).__name__}")
                continue
            try:
                model = await self._call_model_lookup_fn(fn, model_id, user_id)
                data = self._as_plain_dict(model)
                if data:
                    return data
            except Exception as exc:
                errors.append(f"{module_name}.{obj_name}.{fn_name}: {type(exc).__name__}: {_truncate(str(exc), 300)}")
        raise RuntimeError("No internal model lookup succeeded: " + " | ".join(errors))

    async def _call_model_lookup_fn(self, fn, model_id: str, user_id: str) -> Any:
        try:
            sig = inspect.signature(fn)
        except Exception:
            sig = None
        if sig:
            params = sig.parameters
            names = set(params.keys())
            kwargs: dict[str, Any] = {}
            if "id" in names:
                kwargs["id"] = model_id
            elif "model_id" in names:
                kwargs["model_id"] = model_id
            if "user_id" in names and user_id:
                kwargs["user_id"] = user_id
            if kwargs:
                try:
                    return await self._maybe_await(fn(**kwargs))
                except TypeError:
                    pass
        # common positional fallbacks
        if user_id:
            try:
                return await self._maybe_await(fn(model_id, user_id))
            except TypeError:
                pass
        return await self._maybe_await(fn(model_id))

    async def _get_model_config_rest(self, model_id: str, request: Any, user: Any) -> dict[str, Any]:
        base = self._openwebui_base_url(request)
        if not base:
            raise RuntimeError("OWUI_BASE_URL is empty and request.base_url is unavailable")
        token = self._resolve_token(user, None)
        headers = {"Accept": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        endpoints = [
            x.strip()
            for x in str(getattr(self.valves, "MODEL_ENDPOINTS", "") or "").split(",")
            if x.strip()
        ]
        errors: list[str] = []
        timeout = float(self.valves.REQUEST_TIMEOUT_SECONDS)
        async with httpx.AsyncClient(timeout=timeout) as client:
            for template in endpoints:
                endpoint = template.replace("{model_id}", model_id)
                url = base.rstrip("/") + (endpoint if endpoint.startswith("/") else "/" + endpoint)
                params = {"id": model_id} if "{model_id}" not in template and endpoint.endswith("/model") else None
                try:
                    resp = await client.get(url, headers=headers, params=params)
                    if resp.status_code < 400 and resp.content:
                        data = resp.json()
                        if isinstance(data, dict):
                            for key in ("model", "data", "item"):
                                if isinstance(data.get(key), dict):
                                    return data[key]
                            return data
                    errors.append(f"{endpoint}: HTTP {resp.status_code}: {_truncate(resp.text, 500)}")
                except Exception as exc:
                    errors.append(f"{endpoint}: {type(exc).__name__}: {_truncate(str(exc), 300)}")
        raise RuntimeError("No REST model endpoint succeeded: " + " | ".join(errors))

    # ---------------------------------------------------------------------
    # Payload helpers
    # ---------------------------------------------------------------------

    def _delegate_features(
        self,
        agent_name: str,
        source_class: str,
        model_config: dict[str, Any],
        metadata: dict[str, Any],
    ) -> dict[str, Any]:
        features: dict[str, Any] = {}
        meta = model_config.get("meta") if isinstance(model_config.get("meta"), dict) else {}
        params = model_config.get("params") if isinstance(model_config.get("params"), dict) else {}

        for src in (
            metadata.get("features") if isinstance(metadata.get("features"), dict) else {},
            meta.get("features") if isinstance(meta.get("features"), dict) else {},
            meta.get("capabilities") if isinstance(meta.get("capabilities"), dict) else {},
            meta.get("builtinTools") if isinstance(meta.get("builtinTools"), dict) else {},
            model_config.get("features") if isinstance(model_config.get("features"), dict) else {},
        ):
            for k, v in (src or {}).items():
                features[str(k)] = v

        default_feature_ids: list[str] = []
        for src in (meta, model_config, params):
            vals = src.get("defaultFeatureIds") or src.get("default_feature_ids") or []
            if isinstance(vals, list):
                default_feature_ids.extend(str(x) for x in vals if x)

        # Encourage correct native feature activation, while preserving the child
        # model's own tools/knowledge config.
        if agent_name == "kb_agent":
            features.update({"knowledge": True, "web_search": False})
            if "knowledge" not in default_feature_ids:
                default_feature_ids.append("knowledge")
            default_feature_ids = [x for x in default_feature_ids if x != "web_search"]
        elif agent_name == "gis_agent":
            features.update({"web_search": False})
            default_feature_ids = [x for x in default_feature_ids if x != "web_search"]
        elif agent_name == "web_agent":
            features.update({"web_search": True})
            if "web_search" not in default_feature_ids:
                default_feature_ids.append("web_search")

        if default_feature_ids:
            features["defaultFeatureIds"] = list(dict.fromkeys(default_feature_ids))
        features["delegated_specialist_agent"] = agent_name
        features["source_class"] = source_class
        return features

    def _delegate_tool_ids(self, model_config: dict[str, Any]) -> list[str]:
        meta = model_config.get("meta") if isinstance(model_config.get("meta"), dict) else {}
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
        return tool_ids

    # ---------------------------------------------------------------------
    # Response/source extraction
    # ---------------------------------------------------------------------

    def _extract_assistant_text(self, raw: Any) -> str:
        raw = self._to_plain(raw)
        if raw is None:
            return ""
        if isinstance(raw, str):
            return raw
        if not isinstance(raw, dict):
            return str(raw)

        choices = raw.get("choices") or []
        if isinstance(choices, list) and choices:
            msg = (choices[0] or {}).get("message") or {}
            if isinstance(msg, dict):
                content = msg.get("content")
                text = self._content_to_text(content)
                if text:
                    return text
            if (choices[0] or {}).get("text"):
                return str((choices[0] or {}).get("text") or "")

        output = raw.get("output") or []
        if isinstance(output, list):
            # Prefer the final assistant message item.
            for item in reversed(output):
                if not isinstance(item, dict):
                    continue
                if item.get("type") == "message" or item.get("role") == "assistant":
                    text = self._content_to_text(item.get("content"))
                    if text:
                        return text

        messages = raw.get("messages") or []
        if isinstance(messages, list):
            for msg in reversed(messages):
                if isinstance(msg, dict) and msg.get("role") == "assistant":
                    text = self._content_to_text(msg.get("content"))
                    if text:
                        return text

        for key in ("content", "text", "response", "answer", "result"):
            if raw.get(key):
                text = self._content_to_text(raw.get(key))
                if text:
                    return text
        return ""

    def _content_to_text(self, content: Any) -> str:
        if content is None:
            return ""
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    if item.get("type") in {"text", "output_text", "input_text"} and item.get("text"):
                        parts.append(str(item.get("text") or ""))
                    elif item.get("content"):
                        parts.append(self._content_to_text(item.get("content")))
            return "\n".join(x for x in parts if x)
        if isinstance(content, dict):
            if content.get("text"):
                return str(content.get("text") or "")
            if content.get("content"):
                return self._content_to_text(content.get("content"))
        return str(content)

    def _strip_empty_reasoning_blocks(self, text: str) -> str:
        # Avoid feeding main agent giant OpenWebUI details/reasoning blocks if they leak into content.
        # Keep normal markdown/result text.
        text = re.sub(r"<details\s+type=\"reasoning\".*?</details>\s*", "", text, flags=re.DOTALL | re.IGNORECASE)
        return text.strip()

    def _extract_source_preview(self, raw: Any) -> list[dict[str, str]]:
        raw = self._to_plain(raw)
        candidates: list[dict[str, Any]] = []
        self._walk_sources(raw, candidates)
        out: list[dict[str, str]] = []
        seen = set()
        for item in candidates[:80]:
            src = self._normalize_source_item(item)
            if not src:
                continue
            key = (src.get("source", "").lower(), src.get("file_id", ""), src.get("url", ""), src.get("snippet", "")[:120])
            if key in seen:
                continue
            seen.add(key)
            out.append(src)
            if len(out) >= 20:
                break
        return out

    def _walk_sources(self, obj: Any, out: list[dict[str, Any]], depth: int = 0) -> None:
        if depth > 8:
            return
        if isinstance(obj, list):
            for item in obj[:200]:
                self._walk_sources(item, out, depth + 1)
            return
        if not isinstance(obj, dict):
            return

        # Direct source-like object. A plain assistant/message ``content`` field
        # is not evidence. Require a real source identity such as filename, URL,
        # file/document/knowledge id, title/name, etc.
        source_identity_keys = {
            "source", "filename", "file_name", "document_name", "title", "name",
            "file_id", "document_id", "knowledge_id", "url", "link", "href", "source_url",
            "knowledge_name", "collection_name", "project_id", "layer_id",
        }
        if any(k in obj for k in source_identity_keys):
            out.append(obj)

        for key, value in obj.items():
            lk = str(key).lower()
            if lk in {"sources", "citations", "documents", "references", "source_documents", "retrieved_documents", "context"}:
                self._walk_sources(value, out, depth + 1)
            elif lk in {"data", "metadata", "message", "messages", "choices", "output", "content"}:
                self._walk_sources(value, out, depth + 1)

    def _normalize_source_item(self, item: dict[str, Any]) -> Optional[dict[str, str]]:
        meta = item.get("metadata") if isinstance(item.get("metadata"), dict) else {}

        def first(*keys: str) -> str:
            for k in keys:
                if item.get(k):
                    return str(item.get(k))
                if meta.get(k):
                    return str(meta.get(k))
            return ""

        source = first("source", "filename", "file_name", "document_name", "title", "name")
        url = first("url", "link", "href", "source_url")
        file_id = first("file_id", "document_id", "knowledge_id", "id")
        snippet = first("content", "page_content", "text", "snippet", "description")
        knowledge_name = first("knowledge_name", "collection_name")
        # Do not turn answer text/snippets into fake sources. At least one source
        # identity field must be present.
        if not (source or url or file_id or knowledge_name):
            return None
        return {
            "source": _truncate(source or url or file_id or knowledge_name, 220),
            "knowledge_name": _truncate(knowledge_name, 220),
            "file_id": _truncate(file_id, 120),
            "url": _truncate(url, 500),
            "snippet": _truncate(re.sub(r"\s+", " ", snippet).strip(), 900),
        }

    # ---------------------------------------------------------------------
    # Generic helpers
    # ---------------------------------------------------------------------

    async def _emit(self, emitter, description: str, done: bool = False) -> None:
        if not emitter:
            return
        try:
            await emitter({"type": "status", "data": {"description": description, "done": done}})
        except Exception:
            pass

    def _debug(self, label: str, data: Any) -> None:
        if bool(self.valves.DEBUG):
            print(f"[delegate-tools:{label}] {data}")

    def _error_packet(self, agent_name: str, source_class: str, model_id: str, task: str, error: str) -> str:
        return json.dumps(
            {
                "type": "specialist_agent_result",
                "agent": agent_name,
                "source_class": source_class,
                "model": model_id,
                "status": "failed",
                "task": _truncate(task, 1800),
                "error": _truncate(error, int(self.valves.ERROR_MAX_CHARS)),
                "native_openwebui_delegate": True,
            },
            ensure_ascii=False,
            indent=2,
        )

    async def _maybe_await(self, value: Any) -> Any:
        if hasattr(value, "__await__"):
            return await value
        return value

    async def _normalize_possible_response(self, value: Any) -> Any:
        value = await self._maybe_await(value)

        # Async generator / streaming response from OpenWebUI's internal runner.
        if hasattr(value, "__aiter__"):
            return await self._consume_async_stream(value)

        # Starlette StreamingResponse-like objects.
        body_iterator = getattr(value, "body_iterator", None)
        if body_iterator is not None:
            return await self._consume_async_stream(body_iterator)

        # Starlette/FastAPI Response-like objects.
        body = getattr(value, "body", None)
        if body is not None:
            try:
                if isinstance(body, bytes):
                    body = body.decode("utf-8", errors="replace")
                # Some responses are SSE text even though they are in body.
                if isinstance(body, str) and ("data:" in body or body.strip().startswith("{")):
                    parsed = self._parse_sse_or_json_text(body)
                    if parsed:
                        return self._events_to_response(parsed)
                return json.loads(body)
            except Exception:
                return body

        return self._to_plain(value)

    async def _consume_async_stream(self, stream: Any) -> dict[str, Any]:
        events: list[Any] = []
        content_parts: list[str] = []
        last_message_text = ""
        source_like: list[Any] = []

        async for chunk in stream:
            for event in self._parse_stream_chunk(chunk):
                events.append(event)
                text = self._extract_stream_text_delta(event)
                if text:
                    content_parts.append(text)
                if self._is_assistant_message_event(event):
                    msg_text = self._extract_assistant_text(event)
                    if msg_text:
                        last_message_text = msg_text
                # Keep source/citation-like events for preview extraction.
                if isinstance(event, dict):
                    et = str(event.get("type") or "").lower()
                    if et in {"citation", "source", "sources"} or any(k in event for k in ("sources", "citations", "documents")):
                        source_like.append(event)

        joined = "".join(content_parts).strip()
        final_text = last_message_text.strip() or joined
        max_items = int(getattr(self.valves, "STREAM_EVENT_MAX_ITEMS", 240) or 240)
        return {
            "content": final_text,
            "stream_events": self._to_plain(events[-max_items:]),
            "sources": self._to_plain(source_like[-80:]),
            "stream_collected": True,
        }

    def _parse_stream_chunk(self, chunk: Any) -> list[Any]:
        # IMPORTANT: do not call _to_plain() before checking bytes. _to_plain()
        # stringifies bytes as "b'data: ...'", which breaks SSE parsing and leaks
        # raw stream frames into the final answer.
        if isinstance(chunk, dict):
            return [chunk]
        if isinstance(chunk, (bytes, bytearray, memoryview)):
            return self._parse_sse_or_json_text(bytes(chunk).decode("utf-8", errors="replace"))
        if isinstance(chunk, str):
            return self._parse_sse_or_json_text(chunk)
        if isinstance(chunk, (list, tuple)):
            out: list[Any] = []
            for item in chunk:
                out.extend(self._parse_stream_chunk(item))
            return out

        plain = self._to_plain(chunk)
        if isinstance(plain, dict):
            return [plain]
        if isinstance(plain, (bytes, bytearray, memoryview)):
            return self._parse_sse_or_json_text(bytes(plain).decode("utf-8", errors="replace"))
        if isinstance(plain, str):
            return self._parse_sse_or_json_text(plain)
        return [plain]

    def _parse_sse_or_json_text(self, text: str) -> list[Any]:
        out: list[Any] = []
        raw = self._normalize_stream_text(str(text or ""))
        if not raw.strip():
            return out

        stripped = raw.strip()
        if stripped.startswith("{") or stripped.startswith("["):
            try:
                parsed = json.loads(stripped)
                return parsed if isinstance(parsed, list) else [parsed]
            except Exception:
                pass

        # OpenAI/OpenWebUI SSE style: data: {...}\n\n
        # Some servers concatenate SSE events without a blank line. Insert a split
        # point before every subsequent "data:" line so each JSON object is parsed
        # independently.
        raw = re.sub(r"\n(?=data:\s*)", "\n\n", raw)
        for part in re.split(r"\n\n+", raw):
            part = part.strip()
            if not part:
                continue
            lines = [ln.strip() for ln in part.splitlines() if ln.strip()]
            data_lines: list[str] = []
            for ln in lines:
                if ln.startswith("data:"):
                    data_lines.append(ln[5:].strip())
                elif ln.startswith(":") or ln.startswith("event:") or ln.startswith("id:"):
                    continue
                else:
                    data_lines.append(ln)
            data = "\n".join(data_lines).strip()
            if not data or data == "[DONE]":
                continue
            try:
                out.append(json.loads(data))
            except Exception:
                # A plain text streaming chunk. Keep it as content, but do not keep
                # Python bytes repr wrappers if they appear.
                out.append({"content": self._normalize_stream_text(data)})
        return out

    def _normalize_stream_text(self, text: str) -> str:
        """Decode accidental Python bytes reprs such as b'data: {...}\\n'.

        OpenWebUI/Starlette async streams often yield bytes. If bytes are passed
        through a generic serializer first, they become strings like
        ``b'data: {...}\\n'``. This helper unwraps those chunks back to normal SSE
        text so the parser sees real ``data:`` lines.
        """
        raw = str(text or "")
        if "b'" not in raw and 'b"' not in raw:
            return raw

        parts: list[str] = []
        matches = list(re.finditer(r'''b([\'"])(.*?)(?<!\\)\1''', raw, flags=re.DOTALL))
        if not matches:
            return raw

        non_ws = re.sub(r"\s+", "", raw)
        covered = "".join(m.group(0) for m in matches)
        covered_non_ws = re.sub(r"\s+", "", covered)
        # Only rewrite when the string is mostly a concatenation of bytes reprs;
        # avoid damaging legitimate text that happens to contain b'...'.
        if covered_non_ws and len(covered_non_ws) < max(8, int(len(non_ws) * 0.6)):
            return raw

        for m in matches:
            literal = m.group(0)
            try:
                value = ast.literal_eval(literal)
                if isinstance(value, (bytes, bytearray)):
                    parts.append(bytes(value).decode("utf-8", errors="replace"))
                else:
                    parts.append(str(value))
            except Exception:
                parts.append(literal)
        return "".join(parts) if parts else raw

    def _events_to_response(self, events: list[Any]) -> dict[str, Any]:
        content_parts: list[str] = []
        last_message_text = ""
        for event in events:
            text = self._extract_stream_text_delta(event)
            if text:
                content_parts.append(text)
            if self._is_assistant_message_event(event):
                msg_text = self._extract_assistant_text(event)
                if msg_text:
                    last_message_text = msg_text
        return {
            "content": last_message_text.strip() or "".join(content_parts).strip(),
            "stream_events": self._to_plain(events[-int(getattr(self.valves, "STREAM_EVENT_MAX_ITEMS", 240) or 240):]),
            "stream_collected": True,
        }

    def _extract_stream_text_delta(self, event: Any) -> str:
        if isinstance(event, str):
            return event
        if not isinstance(event, dict):
            return ""
        # OpenAI chat streaming chunks.
        choices = event.get("choices") or []
        if isinstance(choices, list) and choices:
            choice = choices[0] or {}
            delta = choice.get("delta") or {}
            if isinstance(delta, dict):
                if delta.get("content"):
                    return self._content_to_text(delta.get("content"))
                # Reasoning deltas should not be returned to the parent agent as
                # final specialist output.
                if delta.get("reasoning_content") or delta.get("reasoning"):
                    return ""
            msg = choice.get("message") or {}
            if isinstance(msg, dict) and msg.get("content"):
                return self._content_to_text(msg.get("content"))
        # OpenWebUI event shapes.
        if event.get("type") in {"message", "chat:message", "content", "text"}:
            return self._content_to_text(event.get("content") or event.get("data") or event.get("text"))
        if isinstance(event.get("data"), dict):
            data = event.get("data") or {}
            if data.get("content"):
                return self._content_to_text(data.get("content"))
            if data.get("text"):
                return str(data.get("text") or "")
        if event.get("content") and not event.get("type"):
            return self._content_to_text(event.get("content"))
        return ""

    def _to_plain(self, value: Any) -> Any:
        if isinstance(value, (bytes, bytearray, memoryview)):
            return bytes(value).decode("utf-8", errors="replace")
        if value is None or isinstance(value, (str, int, float, bool, list, dict)):
            if isinstance(value, list):
                return [self._to_plain(v) for v in value]
            if isinstance(value, dict):
                return {str(k): self._to_plain(v) for k, v in value.items()}
            return value
        for method in ("model_dump", "dict"):
            fn = getattr(value, method, None)
            if callable(fn):
                try:
                    return self._to_plain(fn())
                except Exception:
                    pass
        try:
            return json.loads(json.dumps(value, default=str))
        except Exception:
            return str(value)

    def _as_plain_dict(self, value: Any) -> dict[str, Any]:
        data = self._to_plain(value)
        return data if isinstance(data, dict) else {}

    def _openwebui_base_url(self, request: Any) -> str:
        configured = str(self.valves.OWUI_BASE_URL or "").strip()
        if configured:
            return configured.rstrip("/")
        try:
            return str(request.base_url).rstrip("/")
        except Exception:
            return ""

    def _resolve_token(self, user: Any, oauth: Any) -> str:
        if self.valves.OWUI_SERVICE_TOKEN:
            return str(self.valves.OWUI_SERVICE_TOKEN).strip()
        if isinstance(user, dict):
            token = user.get("token") or user.get("api_key") or user.get("access_token") or ""
            if token:
                return str(token).strip()
        if isinstance(oauth, dict):
            token = oauth.get("access_token") or oauth.get("token") or ""
            if token:
                return str(token).strip()
        return ""

    def _user_id(self, user: Any) -> str:
        if isinstance(user, dict):
            return str(user.get("id") or user.get("user_id") or "").strip()
        return str(getattr(user, "id", "") or getattr(user, "user_id", "") or "").strip()

    def _user_obj(self, user: Any) -> Any:
        if not isinstance(user, dict):
            return user
        try:
            from open_webui.models.users import UserModel

            return UserModel(**user)
        except Exception:
            return user

    def _model_id_from_current(self, model: Any) -> str:
        if isinstance(model, dict):
            return str(model.get("id") or model.get("model") or "")
        return str(getattr(model, "id", "") or getattr(model, "model", "") or "")
