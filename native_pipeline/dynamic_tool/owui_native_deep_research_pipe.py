"""
title: OWUI Native Deep Research Pipe
version: 0.1.4-query-planner-hyde
license: MIT
required_open_webui_version: 0.7.0
requirements: pydantic>=2.0.0, httpx>=0.27.0

Native Open WebUI Pipe that runs a pure native function-calling tool loop.

v0.1.4 changes:
- Adds a pipeline-side query planner/HYDE step before the native tool loop.
- Shows explicit query arguments in UI status for knowledge/web/GIS search tools.
- Auto-fills or rewrites generic/empty tool query arguments with the formulated standalone query.

v0.1.3 changes:
- Detects XML/textual <tool_call> blocks emitted during final-answer mode and executes them as real tool calls instead of leaking them to the user.
- Strengthens final-answer prompts to forbid pseudo-tool-call markup.
- If the model still emits pseudo-tool-call text after retry, strips it from the final answer and explains the limitation.

v0.1.2 changes:
- Makes builtin Open WebUI knowledge tools the primary knowledge-search mechanism.
- Does not rely on chat-attached Knowledge/files; attached files are ignored by default.
- Defaults to builtin knowledge tools only, so the agent searches through tool calls instead of OWUI pre-RAG attachment injection.

v0.1.1 changes:
- Adds guardrails for repeated tool calls and non-informative tool results.
- Automatically synthesizes after an informative tool round instead of letting the model loop forever.
- Truncates large tool results before sending them back to the model.
- Sanitizes pathological repeated-token final answers.

v0.1.0 changes:
- Restores external OpenAI-compatible LLM configuration via LLM_BASE_URL / LLM_API_KEY / LLM_MODEL.
- Keeps pure native tool loop and dynamic OWUI tool loading.
- Does not use Open WebUI generate_chat_completion(), so it no longer fails with "Model not found" when the raw vLLM model is not registered as an OWUI model.

v0.0.8 changes:
- Removed the hardcoded KB-first / Web follow-up / GIS-only routing flow.
- Loads tools available to the current chat from Open WebUI metadata/tool_ids and builtin tools.
- Passes tools directly to the underlying model using native function calling.
- The model decides whether to call tools or answer directly. Simple requests should not call tools.
- Tool calls and results are shown through __event_emitter__ status events.

Important:
- Native Function Calling must be enabled for the underlying model.
- Set DEFAULT_MODEL to the real LLM model ID. Do not point it at this Pipe model itself.
"""

import asyncio
import ast
import json
import logging
import re
import time
import traceback
import uuid

import httpx
from collections.abc import Mapping, Sequence
from typing import Any, Callable, Optional, Literal

from pydantic import BaseModel, Field
from starlette.responses import JSONResponse, Response

log = logging.getLogger(__name__)


BUILTIN_TOOL_CATEGORIES: dict[str, set[str]] = {
    "time": {"get_current_timestamp", "calculate_timestamp"},
    "web": {"search_web", "fetch_url"},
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
    "code_interpreter": {"execute_code"},
    "calendar": {"search_calendar_events", "create_calendar_event", "update_calendar_event", "delete_calendar_event"},
    "tasks": {"create_tasks", "update_task"},
    "automations": {"create_automation", "update_automation", "list_automations", "toggle_automation", "delete_automation"},
    "image": {"generate_image", "edit_image"},
}


CITATION_TOOLS: set[str] = {
    "search_web",
    "fetch_url",
    "view_file",
    "view_knowledge_file",
    "query_knowledge_bases",
    "search_knowledge_bases",
    "query_knowledge_files",
    "search_knowledge_files",
}


async def maybe_await(value: Any) -> Any:
    if hasattr(value, "__await__"):
        return await value
    return value


def truncate_text(value: Any, limit: int = 4000) -> str:
    text = value if isinstance(value, str) else str(value)
    if len(text) <= limit:
        return text
    return text[: max(0, limit - 20)] + "...[truncated]"


def decode_response_body(response: Response, limit: int = 1024) -> str:
    body = getattr(response, "body", None)
    if body is None:
        return ""
    if isinstance(body, (bytes, bytearray)):
        text = bytes(body).decode("utf-8", errors="replace")
    else:
        text = str(body)
    return truncate_text(text.strip(), limit)


def format_chat_completion_error(response: Any) -> Optional[str]:
    if isinstance(response, dict):
        return None
    if isinstance(response, JSONResponse):
        status = getattr(response, "status_code", "unknown")
        try:
            payload = json.loads(bytes(response.body).decode("utf-8"))
        except Exception:
            return f"API error (status {status}): failed to parse JSONResponse"
        if isinstance(payload, dict):
            err = payload.get("error") or payload.get("message") or payload.get("detail")
            return f"API error (status {status}): {truncate_text(err, 1024)}"
        return f"API error (status {status}): {truncate_text(payload, 1024)}"
    if isinstance(response, Response):
        status = getattr(response, "status_code", "unknown")
        body = decode_response_body(response)
        return f"API error (status {status}, {type(response).__name__}): {body or 'empty body'}"
    return f"Unexpected response type: {type(response).__name__}"


class Pipe:
    class Valves(BaseModel):
        PIPE_NAME: str = Field(default="OWUI Native Deep Research")

        LLM_BASE_URL: str = Field(
            default="http://127.0.0.1:11436/v1",
            description="OpenAI-compatible LLM base URL, for example http://127.0.0.1:11436/v1.",
        )
        LLM_API_KEY: str = Field(
            default="EMPTY",
            description="API key for the OpenAI-compatible LLM endpoint. Use EMPTY for local vLLM without auth.",
        )
        LLM_MODEL: str = Field(
            default="Qwen/Qwen3.5-35B-A3B-GPTQ-Int4",
            description="Raw model name sent to the external /v1/chat/completions endpoint. Must support native function calling/tool calls.",
        )
        LLM_TIMEOUT_SECONDS: float = Field(default=180.0)

        # Kept only for migration from v0.0.8. Not used by v0.1.0.
        DEFAULT_MODEL: str = Field(
            default="",
            description="Deprecated in v0.1.0. Use LLM_MODEL instead.",
        )
        MAX_ITERATIONS: int = Field(default=5, description="Maximum native tool-call iterations. Lower default prevents long repeated tool loops.")
        LLM_TEMPERATURE: float = Field(default=0.15)
        LLM_MAX_TOKENS: int = Field(default=2048)
        FINAL_MAX_TOKENS: int = Field(default=2048, description="Max tokens for the final no-tools answer.")
        HANDLE_TEXTUAL_TOOL_CALLS_IN_FINAL: bool = Field(
            default=True,
            description="If the model emits <tool_call>...</tool_call> text in final mode, execute it as a real tool call and retry final synthesis.",
        )
        MAX_TEXTUAL_TOOL_CALL_ROUNDS: int = Field(
            default=2,
            description="Maximum recovery rounds for textual/pseudo tool calls emitted as normal text.",
        )
        STRIP_TEXTUAL_TOOL_CALLS_IF_UNRESOLVED: bool = Field(
            default=True,
            description="If textual tool calls still appear after recovery, strip them before returning the answer.",
        )
        TOOL_RESULT_MAX_CHARS: int = Field(default=12000, description="Max chars per tool result passed back to the LLM.")
        MAX_SAME_TOOL_SIGNATURE_CALLS: int = Field(default=1, description="Skip exact repeated tool calls after this many executions.")
        MAX_CONSECUTIVE_UNINFORMATIVE_ROUNDS: int = Field(default=1, description="Stop if tool rounds keep returning empty/low-value results.")
        FORCE_FINAL_AFTER_INFORMATIVE_ROUND: bool = Field(default=True, description="After a round returns useful tool results, synthesize final answer without letting the model repeatedly call the same tools.")
        MIN_INFORMATIVE_TOOL_CHARS: int = Field(default=200, description="Tool result length threshold for considering a round informative.")
        REMOVE_PATHOLOGICAL_REPETITION: bool = Field(default=True, description="Cut off pathological repeated words/phrases in final output.")

        ENABLE_QUERY_PLANNER: bool = Field(
            default=True,
            description="Before the tool loop, formulate a standalone research query and optional HyDE paragraph from chat history.",
        )
        QUERY_PLANNER_MAX_TOKENS: int = Field(default=768)
        QUERY_PLAN_HISTORY_MESSAGES: int = Field(default=12)
        SHOW_FORMULATED_QUERY_IN_STATUS: bool = Field(default=True)
        SHOW_TOOL_QUERY_IN_STATUS: bool = Field(default=True)
        TOOL_QUERY_STATUS_MAX_CHARS: int = Field(default=260)
        REWRITE_EMPTY_TOOL_QUERIES: bool = Field(default=True)
        REWRITE_GENERIC_TOOL_QUERIES: bool = Field(
            default=True,
            description="Replace generic tool queries like 'поищи в базе' with the formulated standalone query.",
        )
        USE_HYDE_IN_KNOWLEDGE_PROMPT: bool = Field(
            default=True,
            description="Include a HyDE-style hypothetical answer in the tool-loop prompt for semantic retrieval guidance.",
        )

        SYSTEM_PROMPT: str = Field(
            default=(
                "You are OWUI Native Deep Research, a tool-using research assistant inside Open WebUI.\n\n"
                "You receive the full chat history and a dynamic set of available Open WebUI builtin tools.\n"
                "Do not rely on chat-attached Knowledge/files or pre-injected RAG context. If internal/fund/knowledge-base data is needed, use the builtin knowledge tools directly.\n"
                "Prefer knowledge tools such as list_knowledge_bases, query_knowledge_bases, search_knowledge_files, query_knowledge_files, view_knowledge_file. Use them autonomously and stop once enough evidence is gathered.\n"
                "When calling search/query tools, always pass an explicit domain query. Do not call tools with vague instructions like 'search the database' or 'поищи в базе'. If a Search Plan is provided, use its standalone_query, focused_queries, or HyDE text as tool arguments.\n"
                "For simple greetings, translations, rewrites, or general questions that do not require internal/external data, answer directly without calling tools.\n"
                "Do not ask the user for confirmation before using tools.\n"
                "Use only current tool results and chat context for source-grounded claims. Distinguish current tool results from prior chat context.\n"
                "If tool results are insufficient or access to knowledge bases appears limited, say so explicitly.\n"
                "When using sources returned by tools, include a short Sources section with links or tool/source names when available.\n"
                "Answer in the same language as the user unless asked otherwise."
            ),
            description="System prompt for the native tool loop.",
        )

        AVAILABLE_TOOL_IDS: str = Field(
            default="",
            description="Comma-separated regular tool IDs. Empty means use tools enabled in the chat UI via metadata['tool_ids']; ignored when ENABLE_REGULAR_TOOLS=False.",
        )
        EXCLUDED_TOOL_IDS: str = Field(
            default="",
            description="Comma-separated tool IDs to exclude. This Pipe excludes its own tool ID automatically when available.",
        )

        # Defaults for agentic knowledge-search mode. We intentionally do not use
        # chat-attached Knowledge/files as the search mechanism. The model gets
        # builtin knowledge tools and decides when to call them.
        ENABLE_REGULAR_TOOLS: bool = Field(default=False, description="Load user-selected regular tools from metadata['tool_ids']. Default false for builtin-knowledge-only mode.")
        ENABLE_BUILTIN_TOOLS: bool = Field(default=True)
        ENABLE_DIRECT_TOOL_SERVERS: bool = Field(default=False, description="Load direct tool servers from the request. Default false for cleaner builtin-knowledge mode.")
        BUILTIN_KNOWLEDGE_TOOLS_ONLY: bool = Field(default=True, description="If true, expose only builtin knowledge tools to the LLM. Turn off to also expose enabled builtin web/time/etc. tools.")
        IGNORE_ATTACHED_CHAT_FILES: bool = Field(default=True, description="If true, do not pass chat-attached files/knowledge to tools; forces agentic search via builtin knowledge tools.")

        ENABLE_TIME_TOOLS: bool = Field(default=False)
        ENABLE_WEB_TOOLS: bool = Field(default=False)
        ENABLE_KNOWLEDGE_TOOLS: bool = Field(default=True)
        ENABLE_CHAT_TOOLS: bool = Field(default=False)
        ENABLE_MEMORY_TOOLS: bool = Field(default=False)
        ENABLE_NOTES_TOOLS: bool = Field(default=False)
        ENABLE_CODE_INTERPRETER_TOOLS: bool = Field(default=False)
        ENABLE_CALENDAR_TOOLS: bool = Field(default=False)
        ENABLE_TASK_TOOLS: bool = Field(default=False)
        ENABLE_AUTOMATION_TOOLS: bool = Field(default=False)
        ENABLE_IMAGE_TOOLS: bool = Field(default=False)

        APPLY_INLET_FILTERS: bool = Field(default=True)
        STREAM_FINAL_WITHOUT_TOOLS: bool = Field(
            default=False,
            description="Experimental. If true, final no-tool answer may be streamed only after the tool loop ends. Default false for compatibility.",
        )
        SEND_EARLY_KEEPALIVE_TOKEN: bool = Field(default=True)
        ENABLE_UI_STATUS_EVENTS: bool = Field(default=True)
        VERBOSE_TOOL_STATUS: bool = Field(default=True)
        SHOW_TOOL_RESULTS_IN_STATUS: bool = Field(default=False, description="Avoid enabling for large results; status UI may get noisy.")
        DEBUG: bool = Field(default=True)
        DEBUG_PRINT_AVAILABLE_TOOLS: bool = Field(default=True)
        BYPASS_TITLE_GENERATION_TASKS: bool = Field(default=True)

    def __init__(self):
        self.type = "pipe"
        self.id = "owui-native-deep-research"
        self.name = "OWUI Native Deep Research"
        self.valves = self.Valves()
        self._debug("initialized", {"version": "0.1.4", "LLM_BASE_URL": self.valves.LLM_BASE_URL, "LLM_MODEL": self.valves.LLM_MODEL, "builtin_knowledge_only": self.valves.BUILTIN_KNOWLEDGE_TOOLS_ONLY})

    def pipes(self):
        return [{"id": self.id, "name": self.name}]

    async def pipe(
        self,
        body: dict,
        __user__: Optional[dict[str, Any]] = None,
        __event_emitter__: Optional[Callable[[dict], Any]] = None,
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
        """Native Open WebUI Pipe entrypoint. Uses only native dynamic tool loop."""
        started = time.time()
        body = body or {}
        metadata = __metadata__ or (body.get("metadata", {}) if isinstance(body, dict) else {}) or {}
        messages = self._extract_messages(body, __messages__)
        query = self._latest_user_message(messages)

        self._debug("pipe called", {
            "body_keys": list(body.keys()) if isinstance(body, dict) else type(body).__name__,
            "messages_count": len(messages),
            "query_preview": truncate_text(query, 240),
            "has_request": bool(__request__),
            "has_event_emitter": bool(__event_emitter__),
            "metadata_tool_ids_count": len(metadata.get("tool_ids", [])) if isinstance(metadata.get("tool_ids"), list) else 0,
            "body_files_count": len(body.get("files", [])) if isinstance(body, dict) and isinstance(body.get("files"), list) else 0,
            "reserved_files_count": len(__files__) if isinstance(__files__, list) else 0,
            "ignore_attached_chat_files": self.valves.IGNORE_ATTACHED_CHAT_FILES,
            "kwargs_keys": list(kwargs.keys()),
        })

        if self.valves.BYPASS_TITLE_GENERATION_TASKS and self._is_title_generation_task(query):
            title = self._simple_title_from_prompt(query)
            yield json.dumps({"title": title}, ensure_ascii=False)
            return

        if not query.strip():
            yield "Error: no user message found in request body."
            return

        if self.valves.SEND_EARLY_KEEPALIVE_TOKEN:
            yield "\u200b"
            await asyncio.sleep(0)

        await self._emit(__event_emitter__, "🧭 Native tool loop started", done=False)

        if __request__ is None:
            await self._emit(__event_emitter__, "⚠️ __request__ is missing; cannot load OWUI tools", done=False)
            yield "Native tool loop error: __request__ is missing. This Pipe must run as a native Open WebUI Function/Pipe."
            return

        model_id = self.valves.LLM_MODEL.strip()
        if not model_id:
            yield "Native tool loop error: no LLM_MODEL configured."
            return

        # For tool loading, Open WebUI utilities may want model metadata. We do not use
        # Open WebUI's generate_chat_completion(), so the raw model does not need to be
        # registered in request.app.state.MODELS.
        model_payload = __model__ if isinstance(__model__, dict) else {}
        await self._emit(
            __event_emitter__,
            f"🤖 LLM endpoint: {self.valves.LLM_BASE_URL.rstrip('/')} | model: {model_id}",
            done=False,
        )

        if self.valves.IGNORE_ATTACHED_CHAT_FILES and ((isinstance(__files__, list) and __files__) or (isinstance(body, dict) and body.get("files"))):
            await self._emit(__event_emitter__, "ℹ️ Chat-attached files/Knowledge detected but ignored; using builtin knowledge tools instead", done=False)

        extra_params = {
            "__user__": __user__,
            "__event_emitter__": __event_emitter__,
            "__event_call__": __event_call__,
            "__request__": __request__,
            "__model__": model_payload,
            "__metadata__": metadata,
            "__chat_id__": __chat_id__ or metadata.get("chat_id"),
            "__message_id__": __message_id__ or metadata.get("message_id"),
            "__oauth_token__": __oauth_token__,
            "__messages__": messages,
            "__files__": [] if self.valves.IGNORE_ATTACHED_CHAT_FILES else ((__files__ or body.get("files", [])) if isinstance(body, dict) else (__files__ or [])),
        }

        tools_dict = await self._load_tools(
            request=__request__,
            user=__user__,
            model=model_payload,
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
        if self.valves.BUILTIN_KNOWLEDGE_TOOLS_ONLY:
            await self._emit(__event_emitter__, "📚 Knowledge mode: builtin knowledge tools only; chat attachments are ignored", done=False)

        if not tool_names:
            await self._emit(__event_emitter__, "ℹ️ No tools loaded; answering directly with the underlying model", done=False)

        search_plan = await self._maybe_formulate_search_plan(
            query=query,
            messages=messages,
            tool_names=tool_names,
            event_emitter=__event_emitter__,
        )
        extra_params["__search_plan__"] = search_plan

        try:
            answer = await self._run_native_tool_loop(
                request=__request__,
                user=__user__,
                model_id=model_id,
                messages=messages,
                tools_dict=tools_dict,
                extra_params=extra_params,
                event_emitter=__event_emitter__,
            )
        except Exception as exc:
            self._debug("native loop failed", {"error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()})
            await self._emit(__event_emitter__, f"❌ Native tool loop failed: {type(exc).__name__}: {exc}", done=True)
            yield f"Native tool loop failed: {type(exc).__name__}: {exc}"
            return

        answer = self._sanitize_final_answer(answer or "No response produced.")
        yield answer
        elapsed = time.time() - started
        await self._emit(__event_emitter__, f"✅ Native tool loop finished in {elapsed:.1f}s", done=True)

    async def _run_native_tool_loop(
        self,
        *,
        request: Any,
        user: Optional[dict[str, Any]],
        model_id: str,
        messages: list[dict[str, Any]],
        tools_dict: dict[str, Any],
        extra_params: dict[str, Any],
        event_emitter: Optional[Callable[[dict], Any]],
    ) -> str:
        """Run an OpenAI-compatible native tool loop against LLM_BASE_URL.

        v0.1.1 intentionally keeps the native tool loop, but adds guardrails:
        - skip exact repeated tool calls;
        - stop after useful tool evidence is collected;
        - stop after non-informative rounds;
        - synthesize a final answer without tools once enough evidence exists.
        """
        current_messages = self._build_agent_messages(messages, search_plan=extra_params.get("__search_plan__"))
        tools_param = self._build_openai_tools_param(tools_dict)

        wrapped = self._append_direct_tool_server_prompts({"messages": current_messages}, extra_params)
        current_messages = wrapped.get("messages", current_messages)

        executed_signatures: dict[str, int] = {}
        informative_result_seen = False
        consecutive_uninformative_rounds = 0

        for iteration in range(1, max(1, self.valves.MAX_ITERATIONS) + 1):
            await self._emit(event_emitter, f"🔁 Tool loop iteration {iteration}/{self.valves.MAX_ITERATIONS}", done=False)

            response = await self._external_chat_completion(
                messages=current_messages,
                tools_param=tools_param,
                use_tools=bool(tools_param),
                max_tokens=self.valves.LLM_MAX_TOKENS,
            )

            message = self._first_message_from_completion(response)
            if not isinstance(message, Mapping):
                return f"Malformed model response from external LLM: {truncate_text(response, 1200)}"

            content = message.get("content") or ""
            tool_calls = message.get("tool_calls") or []

            if not tool_calls:
                if content:
                    return self._sanitize_final_answer(content)
                reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
                self._debug("no_tool_calls_empty_content", {"reasoning_preview": truncate_text(reasoning, 500)})
                final_messages = current_messages + [
                    {"role": "assistant", "content": ""},
                    {"role": "user", "content": "Provide your final answer now, based on the conversation and any tool results so far. Do not call tools. Put the final answer in message.content."},
                ]
                return self._sanitize_final_answer(await self._final_without_tools(final_messages, tools_dict=tools_dict, extra_params=extra_params, event_emitter=event_emitter))

            if not isinstance(tool_calls, Sequence) or isinstance(tool_calls, (str, bytes)):
                return f"Malformed model response: tool_calls is {type(tool_calls).__name__}. Content: {content}"

            normalized_tool_calls = self._normalize_tool_calls(tool_calls)
            if not normalized_tool_calls:
                return content or "Model returned malformed tool calls and no final content."

            # Drop exact repeated tool calls. This prevents loops like
            # search_knowledge_files/query_knowledge_files repeated for many minutes.
            filtered_tool_calls: list[dict[str, Any]] = []
            skipped_repeats: list[str] = []
            for tc in normalized_tool_calls:
                sig = self._tool_call_signature(tc)
                count = executed_signatures.get(sig, 0)
                if count >= max(0, self.valves.MAX_SAME_TOOL_SIGNATURE_CALLS):
                    skipped_repeats.append(((tc.get("function") or {}).get("name") or "unknown"))
                    continue
                executed_signatures[sig] = count + 1
                filtered_tool_calls.append(tc)

            if skipped_repeats:
                await self._emit(
                    event_emitter,
                    f"⏭️ Skipped repeated tool call(s): {', '.join(skipped_repeats[:4])}{'…' if len(skipped_repeats) > 4 else ''}",
                    done=False,
                )

            if not filtered_tool_calls:
                await self._emit(event_emitter, "🛑 No new tool calls left; generating final answer", done=False)
                current_messages.append({
                    "role": "user",
                    "content": "You attempted to repeat tool calls that were already executed. Stop using tools and provide a concise final answer from the evidence gathered so far.",
                })
                return self._sanitize_final_answer(await self._final_without_tools(current_messages, tools_dict=tools_dict, extra_params=extra_params, event_emitter=event_emitter))

            current_messages.append({
                "role": "assistant",
                "content": content,
                "tool_calls": filtered_tool_calls,
            })

            names = [((tc.get("function") or {}).get("name") or "unknown") for tc in filtered_tool_calls]
            await self._emit(event_emitter, f"🧰 Tool calls: {', '.join(names)}", done=False)

            round_informative = False
            round_total_chars = 0
            for tool_call in filtered_tool_calls:
                result = await self._execute_tool_call(tool_call, tools_dict, {**extra_params, "__messages__": current_messages}, event_emitter)
                result_content = self._compact_tool_result_for_llm(result.get("content", ""))
                round_total_chars += len(result_content or "")
                if self._tool_result_is_informative(result_content):
                    round_informative = True
                current_messages.append({
                    "role": "tool",
                    "tool_call_id": result["tool_call_id"],
                    "content": result_content,
                })

            if round_informative:
                informative_result_seen = True
                consecutive_uninformative_rounds = 0
            else:
                consecutive_uninformative_rounds += 1

            self._debug("tool_round_summary", {
                "iteration": iteration,
                "round_informative": round_informative,
                "round_total_chars": round_total_chars,
                "consecutive_uninformative_rounds": consecutive_uninformative_rounds,
            })

            # The common research pattern is: one round of knowledge/web tools is enough
            # to synthesize. Letting Qwen keep calling the same tools can cause very long
            # loops and pathological repetition.
            if informative_result_seen and self.valves.FORCE_FINAL_AFTER_INFORMATIVE_ROUND:
                await self._emit(event_emitter, "🧩 Tool evidence collected; generating final answer", done=False)
                current_messages.append({
                    "role": "user",
                    "content": (
                        "You have collected current tool evidence. Now provide the final answer. "
                        "Do not call any more tools. Be concise, cite the most relevant sources by name, "
                        "and avoid repeating words or phrases."
                    ),
                })
                return self._sanitize_final_answer(await self._final_without_tools(current_messages, tools_dict=tools_dict, extra_params=extra_params, event_emitter=event_emitter))

            if consecutive_uninformative_rounds > max(0, self.valves.MAX_CONSECUTIVE_UNINFORMATIVE_ROUNDS):
                await self._emit(event_emitter, "🛑 Tool results are not adding new information; generating final answer", done=False)
                current_messages.append({
                    "role": "user",
                    "content": "Tool results did not add useful evidence. Stop using tools and answer with what is known, including limitations.",
                })
                return self._sanitize_final_answer(await self._final_without_tools(current_messages, tools_dict=tools_dict, extra_params=extra_params, event_emitter=event_emitter))

        await self._emit(event_emitter, f"⚠️ Max tool iterations reached ({self.valves.MAX_ITERATIONS}); generating final answer", done=False)
        current_messages.append({
            "role": "user",
            "content": "Maximum tool iterations reached. Provide the best final answer from the tool results so far. Do not call tools. Avoid repetition.",
        })
        return self._sanitize_final_answer(await self._final_without_tools(current_messages, tools_dict=tools_dict, extra_params=extra_params, event_emitter=event_emitter))

    async def _final_without_tools(
        self,
        messages: list[dict[str, Any]],
        *,
        tools_dict: Optional[dict[str, Any]] = None,
        extra_params: Optional[dict[str, Any]] = None,
        event_emitter: Optional[Callable[[dict], Any]] = None,
    ) -> str:
        """Ask the model for a final answer without exposing tools.

        Some tool-tuned models, especially when they previously used tools, may still
        emit textual pseudo tool calls such as:

            <tool_call><function=query_knowledge_bases>...</function></tool_call>

        because they want one more search step. In native OWUI Pipe mode that text
        would otherwise leak to the user. We recover by parsing those pseudo calls,
        executing them through the same OWUI tools, appending their results, and then
        asking again for a final answer with stricter instructions.
        """
        working_messages = list(messages or [])
        extra_params = extra_params or {}
        tools_dict = tools_dict or {}
        max_rounds = max(0, int(self.valves.MAX_TEXTUAL_TOOL_CALL_ROUNDS))

        for textual_round in range(max_rounds + 1):
            prompt = self._final_no_tool_prompt(textual_round)
            request_messages = working_messages + [{"role": "user", "content": prompt}]
            response = await self._external_chat_completion(
                messages=request_messages,
                tools_param=None,
                use_tools=False,
                max_tokens=self.valves.FINAL_MAX_TOKENS,
            )
            message = self._first_message_from_completion(response)
            if not isinstance(message, Mapping):
                return ""

            content = message.get("content") or ""
            reasoning = message.get("reasoning") or message.get("reasoning_content") or ""
            if not content and reasoning:
                content = ""

            textual_calls = self._extract_textual_tool_calls(content) if content else []
            if (
                textual_calls
                and self.valves.HANDLE_TEXTUAL_TOOL_CALLS_IN_FINAL
                and tools_dict
                and textual_round < max_rounds
            ):
                callable_calls = [tc for tc in textual_calls if ((tc.get("function") or {}).get("name") in tools_dict)]
                if callable_calls:
                    await self._emit(
                        event_emitter,
                        f"🧰 Recovered textual tool call(s) from final answer: {', '.join(((tc.get('function') or {}).get('name') or 'unknown') for tc in callable_calls)}",
                        done=False,
                    )
                    # Preserve any useful prose before the pseudo tool_call, but do not
                    # keep the raw XML markup in the model context.
                    stripped_content = self._strip_textual_tool_call_blocks(content).strip()
                    if stripped_content:
                        working_messages.append({"role": "assistant", "content": stripped_content})
                    else:
                        working_messages.append({"role": "assistant", "content": "I need one more tool result before finalizing."})

                    for tool_call in callable_calls:
                        result = await self._execute_tool_call(
                            tool_call,
                            tools_dict,
                            {**extra_params, "__messages__": working_messages},
                            event_emitter,
                        )
                        result_content = self._compact_tool_result_for_llm(result.get("content", ""))
                        working_messages.append({
                            "role": "tool",
                            "tool_call_id": result["tool_call_id"],
                            "content": result_content,
                        })
                    continue

            if textual_calls and self.valves.STRIP_TEXTUAL_TOOL_CALLS_IF_UNRESOLVED:
                cleaned = self._strip_textual_tool_call_blocks(content).strip()
                if cleaned:
                    return cleaned + "\n\n[Примечание: модель попыталась вывести служебный tool_call как текст; этот блок был удалён.]"
                return "Не удалось сформировать финальный ответ: модель вывела служебный tool_call вместо текста ответа."

            return content or ""

        return ""

    def _final_no_tool_prompt(self, textual_round: int = 0) -> str:
        base = (
            "Provide the FINAL answer now, based only on the conversation and the tool results already present above. "
            "Do not call any more tools. Do not propose another search step. "
            "Do not output XML/JSON/tool markup. Never write <tool_call>, <function=...>, <parameter>, or any pseudo tool-call text. "
            "Put only the final user-facing answer in natural language. "
            "If the available evidence is incomplete, state the limitation explicitly and answer with what is known."
        )
        if textual_round:
            base += " Previous attempt incorrectly produced a textual tool call. This time, write only the final answer."
        return base

    def _extract_textual_tool_calls(self, text: str) -> list[dict[str, Any]]:
        if not isinstance(text, str) or "<tool_call" not in text:
            return []
        calls: list[dict[str, Any]] = []
        blocks = re.findall(r"<tool_call[^>]*>(.*?)</tool_call>", text, flags=re.DOTALL | re.IGNORECASE)
        for block in blocks:
            m = re.search(r"<function=([^>]+)>(.*?)</function>", block, flags=re.DOTALL | re.IGNORECASE)
            if not m:
                m = re.search(r"<function[^>]*name=[\"']?([^\"'>\s]+)[\"']?[^>]*>(.*?)</function>", block, flags=re.DOTALL | re.IGNORECASE)
            if not m:
                continue
            name = m.group(1).strip()
            body = m.group(2) or ""
            params: dict[str, Any] = {}
            for pm in re.finditer(r"<parameter=([^>]+)>(.*?)</parameter>", body, flags=re.DOTALL | re.IGNORECASE):
                key = pm.group(1).strip()
                raw_value = (pm.group(2) or "").strip()
                params[key] = self._coerce_textual_tool_value(raw_value)
            for pm in re.finditer(r"<parameter[^>]*name=[\"']?([^\"'>\s]+)[\"']?[^>]*>(.*?)</parameter>", body, flags=re.DOTALL | re.IGNORECASE):
                key = pm.group(1).strip()
                raw_value = (pm.group(2) or "").strip()
                params[key] = self._coerce_textual_tool_value(raw_value)
            calls.append({
                "id": str(uuid.uuid4()),
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(params, ensure_ascii=False)},
            })
        return calls

    def _coerce_textual_tool_value(self, value: str) -> Any:
        if not isinstance(value, str):
            return value
        v = value.strip()
        if re.fullmatch(r"-?\d+", v):
            try:
                return int(v)
            except Exception:
                return v
        if re.fullmatch(r"-?\d+\.\d+", v):
            try:
                return float(v)
            except Exception:
                return v
        if v.lower() in {"true", "false"}:
            return v.lower() == "true"
        try:
            parsed = json.loads(v)
            return parsed
        except Exception:
            return v

    def _strip_textual_tool_call_blocks(self, text: str) -> str:
        if not isinstance(text, str):
            return ""
        return re.sub(r"<tool_call[^>]*>.*?</tool_call>", "", text, flags=re.DOTALL | re.IGNORECASE)

    async def _maybe_formulate_search_plan(
        self,
        *,
        query: str,
        messages: list[dict[str, Any]],
        tool_names: list[str],
        event_emitter: Optional[Callable[[dict], Any]],
    ) -> dict[str, Any]:
        if not self.valves.ENABLE_QUERY_PLANNER:
            return {}
        if not tool_names:
            return {}
        if self._looks_like_simple_direct_question(query):
            return {}

        fallback = self._fallback_search_plan(query, messages)
        try:
            recent_history = self._compact_recent_history(messages, self.valves.QUERY_PLAN_HISTORY_MESSAGES, 12000)
            planner_prompt = (
                "You are a query planner for an Open WebUI native tool-using agent.\n"
                "Your job is to convert the latest user request and chat history into explicit tool-search queries.\n"
                "Return STRICT JSON only with this schema:\n"
                "{\n"
                "  \"standalone_query\": \"a complete domain-specific query, not a command like 'search in DB'\",\n"
                "  \"focused_queries\": [\"2-5 focused search queries for knowledge-base retrieval\"],\n"
                "  \"hyde\": \"a short hypothetical paragraph that would appear in a relevant document; include key entities and expected evidence terms\",\n"
                "  \"reason\": \"brief reason for the formulation\"\n"
                "}\n"
                "Keep the language of the user. Do not invent final facts; the HyDE paragraph is only for retrieval guidance.\n"
                "Available tools: " + ", ".join(tool_names[:30]) + "\n\n"
                "Recent chat history:\n" + recent_history + "\n\n"
                "Latest user request:\n" + query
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
            msg = self._first_message_from_completion(response)
            raw = (msg.get("content") or "").strip() if isinstance(msg, Mapping) else ""
            parsed = self._extract_json_object(raw)
            plan = self._normalize_search_plan(parsed, fallback)
        except Exception as exc:
            self._debug("query_planner:fallback", {"error": f"{type(exc).__name__}: {exc}"})
            plan = fallback

        if self.valves.SHOW_FORMULATED_QUERY_IN_STATUS and plan:
            sq = plan.get("standalone_query") or ""
            await self._emit(event_emitter, f"🔎 Formulated search query: {truncate_text(sq, 220)}", done=False)
            if self.valves.USE_HYDE_IN_KNOWLEDGE_PROMPT and plan.get("hyde"):
                await self._emit(event_emitter, f"🧪 HyDE retrieval hint: {truncate_text(plan.get('hyde'), 220)}", done=False)
        self._debug("query_planner:plan", plan)
        return plan

    def _fallback_search_plan(self, query: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
        standalone = self._infer_standalone_query(query, messages)
        focused = [standalone]
        # Add a few Russian geology-oriented expansions when relevant, without hardcoding routing.
        qlow = standalone.lower()
        if any(x in qlow for x in ["лекын", "талбей", "талб", "месторожд", "площад"]):
            focused.extend([
                "Лекын-Талбейская площадь геологическое строение литология структуры геохимические аномалии",
                "Лекын-Тальбейское месторождение фланги критерии выделения перспективных участков",
                "Лекын-Тальбейская площадь фондовые данные поисковые признаки критерии оруденение",
            ])
        deduped=[]
        for item in focused:
            item=(item or "").strip()
            if item and item not in deduped:
                deduped.append(item)
        hyde = (
            f"Релевантный фондовый геологический документ по запросу '{standalone}' может содержать описание объекта, "
            "литологические и структурные критерии, геохимические аномалии, поисковые признаки, результаты съемок, "
            "названия участков, разломов, рудных зон и рекомендации по дальнейшим работам."
        )
        return {"standalone_query": standalone, "focused_queries": deduped[:5], "hyde": hyde, "reason": "fallback heuristic"}

    def _infer_standalone_query(self, query: str, messages: list[dict[str, Any]]) -> str:
        q = (query or "").strip()
        qlow = q.lower()
        generic_patterns = [
            r"^поищи(\s+.*)?$", r"^найди(\s+.*)?$", r"^проверь(\s+.*)?$",
            r"^search(\s+.*)?$", r"^look\s+up(\s+.*)?$",
        ]
        is_generic = len(q) < 40 and any(re.search(p, qlow) for p in generic_patterns)
        if not is_generic:
            return q
        # Use the most recent substantive user message before the current generic command.
        for msg in reversed(messages[:-1] if messages else []):
            if isinstance(msg, dict) and msg.get("role") == "user":
                prev = str(msg.get("content") or "").strip()
                if prev and len(prev) > 40 and not any(re.search(p, prev.lower()) for p in generic_patterns):
                    return prev
        return q

    def _normalize_search_plan(self, parsed: Any, fallback: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(parsed, dict):
            return fallback
        standalone = str(parsed.get("standalone_query") or fallback.get("standalone_query") or "").strip()
        focused_raw = parsed.get("focused_queries") or parsed.get("queries") or []
        focused: list[str] = []
        if isinstance(focused_raw, str):
            focused_raw = [focused_raw]
        if isinstance(focused_raw, list):
            for x in focused_raw:
                sx = str(x or "").strip()
                if sx and sx not in focused:
                    focused.append(sx)
        if standalone and standalone not in focused:
            focused.insert(0, standalone)
        if not focused:
            focused = list(fallback.get("focused_queries") or [standalone])
        hyde = str(parsed.get("hyde") or fallback.get("hyde") or "").strip()
        reason = str(parsed.get("reason") or "").strip()
        return {"standalone_query": standalone, "focused_queries": focused[:6], "hyde": hyde, "reason": reason}

    def _extract_json_object(self, text: str) -> Any:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("empty planner response")
        t = text.strip()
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

    def _compact_recent_history(self, messages: list[dict[str, Any]], max_messages: int, max_chars: int) -> str:
        selected = [m for m in (messages or []) if isinstance(m, dict) and m.get("role") in {"user", "assistant"}]
        selected = selected[-max(1, max_messages):]
        parts=[]
        for m in selected:
            content = m.get("content", "")
            if isinstance(content, list):
                content = " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict) and p.get("type") == "text")
            parts.append(f"{m.get('role')}: {truncate_text(str(content), 1200)}")
        text="\n".join(parts)
        return text[-max_chars:]

    def _looks_like_simple_direct_question(self, query: str) -> bool:
        q=(query or "").strip().lower()
        if not q:
            return True
        simple = {"привет", "здравствуй", "здравствуйте", "спасибо", "ок", "hello", "hi"}
        if q in simple:
            return True
        if len(q) < 60 and not any(w in q for w in ["поищи", "база", "знани", "фонд", "web", "интернет", "gis", "гис", "исслед", "анализ"]):
            return True
        return False

    def _format_search_plan_for_prompt(self, plan: dict[str, Any]) -> str:
        if not isinstance(plan, dict) or not plan:
            return ""
        lines = [
            "<search_plan>",
            "Use this pipeline-formulated search plan when deciding tool calls.",
            f"standalone_query: {plan.get('standalone_query', '')}",
        ]
        focused = plan.get("focused_queries") or []
        if focused:
            lines.append("focused_queries:")
            for i, q in enumerate(focused, 1):
                lines.append(f"  {i}. {q}")
        if self.valves.USE_HYDE_IN_KNOWLEDGE_PROMPT and plan.get("hyde"):
            lines.append("hyde_for_semantic_retrieval:")
            lines.append(str(plan.get("hyde")))
        lines.append("Instruction: for search_*/query_* tools, pass an explicit query argument based on standalone_query/focused_queries/HyDE. Never use vague commands as query arguments.")
        lines.append("</search_plan>")
        return "\n".join(lines)

    def _preferred_planned_query_for_tool(self, tool_name: str, extra_params: dict[str, Any]) -> str:
        plan = (extra_params or {}).get("__search_plan__") or {}
        if not isinstance(plan, dict):
            return ""
        focused = plan.get("focused_queries") or []
        if isinstance(focused, list) and focused:
            # For knowledge semantic retrieval, HyDE can be more useful after the direct query.
            if self.valves.USE_HYDE_IN_KNOWLEDGE_PROMPT and "knowledge" in tool_name and plan.get("hyde"):
                return str(focused[0]) + "\n\nHYDE: " + str(plan.get("hyde"))
            return str(focused[0])
        return str(plan.get("standalone_query") or "")

    def _enrich_tool_args_with_search_plan(self, tool_name: str, args: dict[str, Any], tool: dict[str, Any], extra_params: dict[str, Any]) -> dict[str, Any]:
        args = dict(args or {})
        if not (self.valves.REWRITE_EMPTY_TOOL_QUERIES or self.valves.REWRITE_GENERIC_TOOL_QUERIES):
            return args
        spec = tool.get("spec") or {}
        props = ((spec.get("parameters") or {}).get("properties") or {}) if isinstance(spec, dict) else {}
        preferred = self._preferred_planned_query_for_tool(tool_name, extra_params).strip()
        if not preferred:
            return args
        candidate_keys = ["query", "queries", "q", "search_query", "text", "prompt"]
        for key in candidate_keys:
            if props and key not in props and key not in args:
                continue
            if key in {"queries"}:
                current = args.get(key)
                current_text = " ".join(map(str, current)) if isinstance(current, list) else str(current or "")
                should_rewrite = (not current_text.strip() and self.valves.REWRITE_EMPTY_TOOL_QUERIES) or (self._is_generic_tool_query(current_text) and self.valves.REWRITE_GENERIC_TOOL_QUERIES)
                if should_rewrite:
                    args[key] = [preferred]
                return args
            current = str(args.get(key) or "")
            should_rewrite = (not current.strip() and self.valves.REWRITE_EMPTY_TOOL_QUERIES) or (self._is_generic_tool_query(current) and self.valves.REWRITE_GENERIC_TOOL_QUERIES)
            if should_rewrite:
                args[key] = preferred
            if key in args:
                return args
        # If no common query key exists but spec accepts query, add it.
        if (not props or "query" in props) and "query" not in args:
            args["query"] = preferred
        return args

    def _is_generic_tool_query(self, value: str) -> bool:
        text = (value or "").strip().lower()
        if not text:
            return True
        if len(text) < 18 and any(w in text for w in ["поищи", "найди", "база", "web", "интернет", "gis", "search"]):
            return True
        generic_exact = {
            "поищи в базе", "поищи в базе знаний", "поищи в фондовых данных", "поищи в интернете", "поищи на gis",
            "search knowledge", "search web", "search database", "find in knowledge base",
        }
        return text in generic_exact

    def _format_running_tool_status(self, tool_name: str, args: dict[str, Any]) -> str:
        if not self.valves.SHOW_TOOL_QUERY_IN_STATUS:
            return f"🛠️ Running tool: {tool_name}"
        query = self._extract_query_preview_from_args(args)
        if query:
            return f"🛠️ Running tool: {tool_name} — query: {truncate_text(query, self.valves.TOOL_QUERY_STATUS_MAX_CHARS)}"
        arg_preview = self._compact_args_preview(args)
        if arg_preview:
            return f"🛠️ Running tool: {tool_name} — args: {arg_preview}"
        return f"🛠️ Running tool: {tool_name}"

    def _extract_query_preview_from_args(self, args: dict[str, Any]) -> str:
        for key in ["query", "queries", "q", "search_query", "text", "prompt"]:
            if key not in (args or {}):
                continue
            val = args.get(key)
            if isinstance(val, list):
                return "; ".join(str(x) for x in val[:3] if x)
            if isinstance(val, dict):
                return json.dumps(val, ensure_ascii=False)[: self.valves.TOOL_QUERY_STATUS_MAX_CHARS]
            return str(val or "").strip()
        return ""

    def _compact_args_preview(self, args: dict[str, Any]) -> str:
        if not args:
            return ""
        safe = {}
        for k, v in args.items():
            if any(secret in k.lower() for secret in ["token", "key", "password", "secret"]):
                safe[k] = "<redacted>"
            else:
                safe[k] = v
        try:
            return truncate_text(json.dumps(safe, ensure_ascii=False), self.valves.TOOL_QUERY_STATUS_MAX_CHARS)
        except Exception:
            return truncate_text(str(safe), self.valves.TOOL_QUERY_STATUS_MAX_CHARS)

    async def _external_chat_completion(
        self,
        *,
        messages: list[dict[str, Any]],
        tools_param: Optional[list[dict[str, Any]]] = None,
        use_tools: bool = True,
        max_tokens: Optional[int] = None,
    ) -> dict[str, Any]:
        base_url = (self.valves.LLM_BASE_URL or "").strip().rstrip("/")
        if not base_url:
            raise RuntimeError("LLM_BASE_URL is empty")
        url = f"{base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        api_key = (self.valves.LLM_API_KEY or "").strip()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload: dict[str, Any] = {
            "model": self.valves.LLM_MODEL.strip(),
            "messages": messages,
            "stream": False,
            "temperature": self.valves.LLM_TEMPERATURE,
            "max_tokens": max_tokens or self.valves.LLM_MAX_TOKENS,
            "frequency_penalty": 0.2,
            "presence_penalty": 0.0,
        }
        if use_tools and tools_param:
            payload["tools"] = tools_param
            payload["tool_choice"] = "auto"

        self._debug("external_llm_request", {
            "url": url,
            "model": payload.get("model"),
            "tools_count": len(tools_param or []) if use_tools else 0,
            "messages_count": len(messages),
        })
        async with httpx.AsyncClient(timeout=self.valves.LLM_TIMEOUT_SECONDS) as client:
            resp = await client.post(url, headers=headers, json=payload)
            text = resp.text
            if resp.status_code >= 400:
                raise RuntimeError(f"LLM HTTP {resp.status_code}: {truncate_text(text, 1200)}")
            try:
                return resp.json()
            except Exception as exc:
                raise RuntimeError(f"LLM returned non-JSON response: {truncate_text(text, 1200)}") from exc

    def _first_message_from_completion(self, response: dict[str, Any]) -> dict[str, Any]:
        choices = response.get("choices") or []
        if not choices:
            return {}
        choice = choices[0] or {}
        message = choice.get("message") or {}
        if isinstance(message, dict):
            return message
        return {}

    def _build_agent_messages(self, messages: list[dict[str, Any]], search_plan: Optional[dict[str, Any]] = None) -> list[dict[str, Any]]:
        cleaned: list[dict[str, Any]] = []
        system_parts: list[str] = [self.valves.SYSTEM_PROMPT.strip()]
        if isinstance(search_plan, dict) and search_plan:
            system_parts.append(self._format_search_plan_for_prompt(search_plan))
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            content = msg.get("content", "")
            if role == "system":
                if isinstance(content, str) and content.strip():
                    system_parts.append(content.strip())
                continue
            if role in {"user", "assistant", "tool"}:
                # Preserve normal chat history. Drop OpenWebUI output metadata.
                item = {"role": role, "content": content}
                if role == "tool" and msg.get("tool_call_id"):
                    item["tool_call_id"] = msg.get("tool_call_id")
                cleaned.append(item)
        return [{"role": "system", "content": "\n\n".join(p for p in system_parts if p)}] + cleaned

    def _build_openai_tools_param(self, tools_dict: dict[str, Any]) -> list[dict[str, Any]]:
        tools_param = []
        for name, tool in (tools_dict or {}).items():
            if not isinstance(tool, dict):
                continue
            spec = tool.get("spec") or {}
            if not isinstance(spec, dict):
                continue
            spec = dict(spec)
            spec.setdefault("name", name)
            tools_param.append({"type": "function", "function": spec})
        return tools_param

    async def _load_tools(
        self,
        *,
        request: Any,
        user: Optional[dict[str, Any]],
        model: Optional[dict[str, Any]],
        metadata: dict[str, Any],
        extra_params: dict[str, Any],
        self_tool_id: Optional[str],
        event_emitter: Optional[Callable[[dict], Any]],
    ) -> dict[str, Any]:
        tools_dict: dict[str, Any] = {}
        metadata = dict(metadata or {})
        if self.valves.IGNORE_ATTACHED_CHAT_FILES:
            metadata.pop("files", None)
            metadata.pop("file_ids", None)
            metadata.pop("knowledge", None)
            metadata.pop("knowledge_ids", None)

        available_tool_ids = []
        if self.valves.AVAILABLE_TOOL_IDS.strip():
            available_tool_ids = [x.strip() for x in self.valves.AVAILABLE_TOOL_IDS.split(",") if x.strip()]
            self._debug("tools:using_valve_available_tool_ids", available_tool_ids)
        elif isinstance(metadata.get("tool_ids"), list):
            available_tool_ids = [str(x).strip() for x in metadata.get("tool_ids", []) if str(x).strip()]
            self._debug("tools:using_metadata_tool_ids", available_tool_ids)

        excluded = {x.strip() for x in self.valves.EXCLUDED_TOOL_IDS.split(",") if x.strip()}
        if self_tool_id:
            excluded.add(self_tool_id)
        # Also exclude common ids/names for this Pipe to avoid accidental recursion.
        excluded.update({self.id, f"multi_agent_pipeline.{self.id}", "owui-native-deep-research"})
        regular_tool_ids = [tid for tid in available_tool_ids if tid not in excluded and not tid.startswith("builtin:")]

        if self.valves.ENABLE_REGULAR_TOOLS and regular_tool_ids:
            try:
                from open_webui.utils.tools import get_tools
                loaded = await maybe_await(get_tools(request=request, tool_ids=regular_tool_ids, user=self._normalize_user_for_openwebui(user), extra_params=extra_params))
                if isinstance(loaded, dict):
                    tools_dict.update(loaded)
                    self._debug("tools:regular_loaded", sorted(loaded.keys()))
            except Exception as exc:
                self._debug("tools:regular_failed", f"{type(exc).__name__}: {exc}")
                await self._emit(event_emitter, f"⚠️ Could not load regular OWUI tools: {exc}", done=False)

        if self.valves.ENABLE_DIRECT_TOOL_SERVERS:
            direct_tools = await self._load_direct_tool_servers(request=request, metadata=metadata, extra_params=extra_params, event_emitter=event_emitter)
            if direct_tools:
                tools_dict.update({k: v for k, v in direct_tools.items() if k not in tools_dict})

        if self.valves.ENABLE_BUILTIN_TOOLS:
            try:
                from open_webui.utils.tools import get_builtin_tools
                features = metadata.get("features", {}) if isinstance(metadata.get("features", {}), dict) else {}
                builtin_extra_params = {
                    "__user__": user,
                    "__event_emitter__": event_emitter,
                    "__event_call__": extra_params.get("__event_call__"),
                    "__metadata__": metadata,
                    "__chat_id__": extra_params.get("__chat_id__"),
                    "__message_id__": extra_params.get("__message_id__"),
                    "__oauth_token__": extra_params.get("__oauth_token__"),
                }
                builtins = await maybe_await(get_builtin_tools(request=request, extra_params=builtin_extra_params, features=features, model=model or {}))
                disabled = self._disabled_builtin_tool_names()
                loaded_names = []
                knowledge_names = BUILTIN_TOOL_CATEGORIES.get("knowledge", set())
                if isinstance(builtins, dict):
                    for name, tool in builtins.items():
                        if self.valves.BUILTIN_KNOWLEDGE_TOOLS_ONLY and name not in knowledge_names:
                            continue
                        if name in disabled:
                            continue
                        if name not in tools_dict:
                            tools_dict[name] = tool
                            loaded_names.append(name)
                self._debug("tools:builtin_loaded", loaded_names)
            except Exception as exc:
                self._debug("tools:builtin_failed", f"{type(exc).__name__}: {exc}")
                await self._emit(event_emitter, f"⚠️ Could not load builtin OWUI tools: {exc}", done=False)

        if self.valves.DEBUG_PRINT_AVAILABLE_TOOLS:
            summary = {name: {"tool_id": (tool or {}).get("tool_id"), "type": (tool or {}).get("type"), "direct": bool((tool or {}).get("direct")), "spec": ((tool or {}).get("spec") or {}).get("name")} for name, tool in tools_dict.items() if isinstance(tool, dict)}
            self._debug("tools:loaded_summary", summary)
        return tools_dict

    async def _load_direct_tool_servers(self, *, request: Any, metadata: dict[str, Any], extra_params: dict[str, Any], event_emitter: Optional[Callable[[dict], Any]]) -> dict[str, Any]:
        # Minimal support for Open WebUI direct tool servers from request body / metadata.tool_servers.
        servers = []
        try:
            if request is not None and callable(getattr(request, "body", None)):
                raw = await request.body()
                if raw:
                    body = json.loads(raw)
                    if isinstance(body, dict):
                        servers = body.get("tool_servers") or ((body.get("metadata") or {}).get("tool_servers") if isinstance(body.get("metadata"), dict) else []) or []
        except Exception:
            servers = []
        if not servers and isinstance(metadata.get("tool_servers"), list):
            servers = metadata.get("tool_servers") or []
        if not isinstance(servers, list):
            return {}
        direct_tools = {}
        prompts: list[str] = []
        for server in servers:
            if not isinstance(server, dict):
                continue
            specs = server.get("specs") or []
            server_payload = {k: v for k, v in server.items() if k != "specs"}
            sp = server_payload.get("system_prompt")
            if isinstance(sp, str) and sp.strip() and sp.strip() not in prompts:
                prompts.append(sp.strip())
            if not isinstance(specs, list):
                continue
            for spec in specs:
                if not isinstance(spec, dict):
                    continue
                name = spec.get("name")
                if isinstance(name, str) and name:
                    direct_tools[name] = {"spec": spec, "direct": True, "server": server_payload, "type": "direct"}
        if prompts:
            extra_params["__direct_tool_server_system_prompts__"] = prompts
        self._debug("tools:direct_loaded", sorted(direct_tools.keys()))
        return direct_tools

    async def _execute_tool_call(self, tool_call: dict[str, Any], tools_dict: dict[str, Any], extra_params: dict[str, Any], event_emitter: Optional[Callable[[dict], Any]]) -> dict[str, str]:
        tool_call_id = str(tool_call.get("id") or uuid.uuid4())
        func = tool_call.get("function") if isinstance(tool_call, dict) else None
        if not isinstance(func, Mapping):
            return {"tool_call_id": tool_call_id, "content": "Malformed tool call: missing function"}
        tool_name = str(func.get("name") or "")
        raw_args = func.get("arguments", "{}")
        args = self._parse_tool_args(raw_args)
        tool = tools_dict.get(tool_name)
        if not tool:
            return {"tool_call_id": tool_call_id, "content": f"Tool '{tool_name}' not found"}

        try:
            spec = tool.get("spec") or {}
            props = ((spec.get("parameters") or {}).get("properties") or {}) if isinstance(spec, dict) else {}
            if props:
                args = {k: v for k, v in args.items() if k in props}
            args = self._enrich_tool_args_with_search_plan(tool_name, args, tool, extra_params)

            await self._emit(event_emitter, self._format_running_tool_status(tool_name, args), done=False)
            self._debug("tool:call", {"name": tool_name, "args": args})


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
                    fn = await maybe_await(get_updated_tool_function(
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
                result = await maybe_await(fn(**args))

            result = await self._process_tool_result(tool_name, tool, result, args, extra_params, event_emitter)
            preview = truncate_text(result.replace("\n", " "), 280)
            if self.valves.SHOW_TOOL_RESULTS_IN_STATUS:
                await self._emit(event_emitter, f"✅ Tool result {tool_name}: {preview}", done=False)
            else:
                await self._emit(event_emitter, f"✅ Tool finished: {tool_name}", done=False)
            return {"tool_call_id": tool_call_id, "content": result}
        except Exception as exc:
            self._debug("tool:error", {"name": tool_name, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()})
            await self._emit(event_emitter, f"⚠️ Tool error {tool_name}: {exc}", done=False)
            return {"tool_call_id": tool_call_id, "content": f"Error executing {tool_name}: {exc}"}

    async def _process_tool_result(self, tool_name: str, tool: dict[str, Any], result: Any, args: dict[str, Any], extra_params: dict[str, Any], event_emitter: Optional[Callable[[dict], Any]]) -> str:
        # Use Open WebUI's result processor when available so files/embeds/citations are handled correctly.
        processed = result
        files = []
        embeds = []
        try:
            from open_webui.utils.middleware import process_tool_result
            processed, files, embeds = await maybe_await(process_tool_result(
                extra_params.get("__request__"),
                tool_name,
                result,
                tool.get("type", ""),
                direct_tool=bool(tool.get("direct")),
                metadata=extra_params.get("__metadata__") or {},
                user=self._normalize_user_for_openwebui(extra_params.get("__user__")),
            ))
        except Exception:
            processed = result

        if event_emitter and files:
            await self._emit_raw(event_emitter, {"type": "files", "data": {"files": files}})
        if event_emitter and embeds:
            await self._emit_raw(event_emitter, {"type": "embeds", "data": {"embeds": embeds}})

        text = self._stringify_tool_result(processed)

        if event_emitter and tool_name in CITATION_TOOLS:
            try:
                from open_webui.utils.middleware import get_citation_source_from_tool_result
                citation_sources = get_citation_source_from_tool_result(
                    tool_name=tool_name,
                    tool_params=args,
                    tool_result=text,
                    tool_id=tool.get("tool_id", ""),
                )
                for source in citation_sources:
                    await self._emit_raw(event_emitter, {"type": "source", "data": source})
            except Exception as exc:
                self._debug("tool:citation_failed", {"tool": tool_name, "error": str(exc)})
        return self._compact_tool_result_for_llm(text)

    def _compact_tool_result_for_llm(self, text: Any) -> str:
        text = self._stringify_tool_result(text)
        if not text:
            return ""
        # Avoid sending giant citation/tool payloads back into the LLM.
        limit = max(1000, int(self.valves.TOOL_RESULT_MAX_CHARS))
        if len(text) <= limit:
            return text
        return text[:limit] + "\n...[tool result truncated]"

    def _tool_result_is_informative(self, text: Any) -> bool:
        text = self._stringify_tool_result(text).strip()
        if not text or text in {"[]", "{}", "null", "None"}:
            return False
        if text.startswith("Error executing") or text.startswith("Tool '"):
            return False
        return len(text) >= max(1, int(self.valves.MIN_INFORMATIVE_TOOL_CHARS))

    def _tool_call_signature(self, tool_call: dict[str, Any]) -> str:
        func = tool_call.get("function") if isinstance(tool_call, dict) else None
        if not isinstance(func, Mapping):
            return str(uuid.uuid4())
        name = str(func.get("name") or "")
        args = self._parse_tool_args(func.get("arguments", "{}"))
        try:
            args_text = json.dumps(args, ensure_ascii=False, sort_keys=True)
        except Exception:
            args_text = str(args)
        return f"{name}:{args_text}"

    def _sanitize_final_answer(self, text: Any) -> str:
        text = self._stringify_tool_result(text)
        if self.valves.STRIP_TEXTUAL_TOOL_CALLS_IF_UNRESOLVED and isinstance(text, str) and "<tool_call" in text:
            stripped = self._strip_textual_tool_call_blocks(text).strip()
            text = stripped or "Не удалось сформировать финальный ответ: модель вывела служебный tool_call вместо текста ответа."
        if not self.valves.REMOVE_PATHOLOGICAL_REPETITION or not text:
            return text
        # Cut off obvious consecutive repeated words, e.g. "эпидот-эпидот-эпидот...".
        pattern = re.compile(r"\b([\wА-Яа-яЁё-]{4,})\b(?:[\s,;:\-–—()]*\1\b){8,}", flags=re.IGNORECASE)
        m = pattern.search(text)
        if m:
            cut = text[:m.start()].rstrip()
            if cut:
                return cut + "\n\n[Ответ был обрезан: обнаружено патологическое повторение текста.]"
        # Also collapse very long repeated short phrases.
        phrase_pattern = re.compile(r"(.{20,120}?)(?:\s*\1){5,}", flags=re.DOTALL)
        m = phrase_pattern.search(text)
        if m:
            cut = text[:m.start()].rstrip()
            if cut:
                return cut + "\n\n[Ответ был обрезан: обнаружено повторение фразы.]"
        return text

    def _stringify_tool_result(self, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, tuple):
            value = value[0] if value else ""
        try:
            return json.dumps(value, ensure_ascii=False, default=str)
        except Exception:
            return str(value)

    def _normalize_tool_calls(self, tool_calls: Any) -> list[dict[str, Any]]:
        if not isinstance(tool_calls, Sequence) or isinstance(tool_calls, (str, bytes)):
            return []
        normalized = []
        for tc in tool_calls:
            if not isinstance(tc, Mapping):
                continue
            func = tc.get("function")
            if not isinstance(func, Mapping):
                continue
            args = func.get("arguments", "{}")
            if not isinstance(args, str):
                try:
                    args = json.dumps(args, ensure_ascii=False)
                except Exception:
                    args = str(args)
            normalized.append({**tc, "function": {**func, "arguments": args}})
        return normalized

    def _parse_tool_args(self, raw: Any) -> dict[str, Any]:
        if isinstance(raw, dict):
            return raw
        if not isinstance(raw, str):
            return {}
        try:
            value = json.loads(raw or "{}")
        except Exception:
            try:
                value = ast.literal_eval(raw or "{}")
            except Exception:
                value = {}
        return value if isinstance(value, dict) else {}

    async def _apply_inlet_filters_if_enabled(self, request: Any, model_id: str, form_data: dict[str, Any], extra_params: dict[str, Any]) -> dict[str, Any]:
        if not self.valves.APPLY_INLET_FILTERS:
            return form_data
        try:
            from open_webui.models.functions import Functions
            from open_webui.utils.filter import get_sorted_filter_ids, process_filter_functions
            model = {}
            try:
                model = request.app.state.MODELS.get(model_id, {})
            except Exception:
                model = {}
            filter_ids = await maybe_await(get_sorted_filter_ids(request, model, form_data.get("metadata", {}).get("filter_ids", [])))
            filter_functions = []
            for fid in filter_ids:
                fn = await maybe_await(Functions.get_function_by_id(fid))
                if fn:
                    filter_functions.append(fn)
            if filter_functions:
                local_extra = dict(extra_params or {})
                if isinstance(local_extra.get("__user__"), dict):
                    local_extra["__user__"] = dict(local_extra["__user__"])
                form_data, _ = await process_filter_functions(request=request, filter_functions=filter_functions, filter_type="inlet", form_data=form_data, extra_params=local_extra)
        except Exception as exc:
            self._debug("inlet_filters_failed", f"{type(exc).__name__}: {exc}")
        return form_data

    def _append_direct_tool_server_prompts(self, form_data: dict[str, Any], extra_params: dict[str, Any]) -> dict[str, Any]:
        prompts = extra_params.get("__direct_tool_server_system_prompts__") or []
        prompts = [p.strip() for p in prompts if isinstance(p, str) and p.strip()]
        if not prompts:
            return form_data
        combined = "\n\n".join(prompts)
        messages = list(form_data.get("messages", []))
        if messages and messages[0].get("role") == "system":
            messages[0] = {**messages[0], "content": f"{messages[0].get('content', '')}\n\n{combined}"}
        else:
            messages.insert(0, {"role": "system", "content": combined})
        form_data["messages"] = messages
        return form_data

    def _disabled_builtin_tool_names(self) -> set[str]:
        disabled: set[str] = set()
        if not self.valves.ENABLE_TIME_TOOLS:
            disabled |= BUILTIN_TOOL_CATEGORIES["time"]
        if not self.valves.ENABLE_WEB_TOOLS:
            disabled |= BUILTIN_TOOL_CATEGORIES["web"]
        if not self.valves.ENABLE_KNOWLEDGE_TOOLS:
            disabled |= BUILTIN_TOOL_CATEGORIES["knowledge"]
        if not self.valves.ENABLE_CHAT_TOOLS:
            disabled |= BUILTIN_TOOL_CATEGORIES["chat"]
        if not self.valves.ENABLE_MEMORY_TOOLS:
            disabled |= BUILTIN_TOOL_CATEGORIES["memory"]
        if not self.valves.ENABLE_NOTES_TOOLS:
            disabled |= BUILTIN_TOOL_CATEGORIES["notes"]
        if not self.valves.ENABLE_CODE_INTERPRETER_TOOLS:
            disabled |= BUILTIN_TOOL_CATEGORIES["code_interpreter"]
        if not self.valves.ENABLE_CALENDAR_TOOLS:
            disabled |= BUILTIN_TOOL_CATEGORIES["calendar"]
        if not self.valves.ENABLE_TASK_TOOLS:
            disabled |= BUILTIN_TOOL_CATEGORIES["tasks"]
        if not self.valves.ENABLE_AUTOMATION_TOOLS:
            disabled |= BUILTIN_TOOL_CATEGORIES["automations"]
        if not self.valves.ENABLE_IMAGE_TOOLS:
            disabled |= BUILTIN_TOOL_CATEGORIES["image"]
        return disabled

    def _resolve_model_id(self, body: dict[str, Any], metadata: dict[str, Any], model: Optional[dict[str, Any]]) -> str:
        model_id = (self.valves.DEFAULT_MODEL or "").strip()
        if not model_id:
            m = metadata.get("model")
            if isinstance(m, dict):
                model_id = str(m.get("id") or "")
            elif isinstance(m, str):
                model_id = m
        if not model_id and isinstance(model, dict):
            model_id = str(model.get("id") or "")
        if not model_id and isinstance(body, dict):
            model_id = str(body.get("model") or "")
        # Avoid accidental recursion into this Pipe model.
        if model_id in {self.id, f"multi_agent_pipeline.{self.id}"} or model_id.endswith(self.id):
            fallback = (self.valves.DEFAULT_MODEL or "").strip()
            if fallback and fallback != model_id:
                model_id = fallback
        return model_id

    def _resolve_model_payload(self, request: Any, model_id: str, model: Optional[dict[str, Any]]) -> dict[str, Any]:
        resolved = model or {}
        try:
            if request is not None and hasattr(request, "app") and model_id:
                resolved = request.app.state.MODELS.get(model_id, resolved) or resolved
        except Exception:
            pass
        return resolved if isinstance(resolved, dict) else {}

    def _normalize_user_for_openwebui(self, user: Any) -> Any:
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

    def _extract_messages(self, body: dict[str, Any], reserved_messages: Optional[list[dict[str, Any]]]) -> list[dict[str, Any]]:
        if reserved_messages:
            return [m for m in reserved_messages if isinstance(m, dict)]
        if isinstance(body, dict) and isinstance(body.get("messages"), list):
            return [m for m in body.get("messages", []) if isinstance(m, dict)]
        return []

    def _latest_user_message(self, messages: list[dict[str, Any]]) -> str:
        for msg in reversed(messages or []):
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, str):
                    return content
                if isinstance(content, list):
                    parts = []
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            parts.append(str(part.get("text", "")))
                    return "\n".join(parts)
                return str(content)
        return ""

    def _is_title_generation_task(self, text: str) -> bool:
        if not isinstance(text, str):
            return False
        t = text.lower()
        return "generate a concise" in t and "title" in t and "chat history" in t

    def _simple_title_from_prompt(self, text: str) -> str:
        if "гео" in text.lower() or "gis" in text.lower() or "месторожд" in text.lower():
            return "🗺️ Георазведочный анализ"
        return "💬 Chat Summary"

    async def _emit(self, event_emitter: Optional[Callable[[dict], Any]], description: str, done: bool = False):
        if not self.valves.ENABLE_UI_STATUS_EVENTS or not callable(event_emitter):
            return
        await self._emit_raw(event_emitter, {"type": "status", "data": {"description": description, "done": done}})

    async def _emit_raw(self, event_emitter: Optional[Callable[[dict], Any]], event: dict[str, Any]):
        if not callable(event_emitter):
            return
        try:
            await event_emitter(event)
        except Exception as exc:
            self._debug("event_emit_failed", f"{type(exc).__name__}: {exc}")

    def _debug(self, label: str, payload: Any):
        if not getattr(self, "valves", None) or not self.valves.DEBUG:
            return
        try:
            if isinstance(payload, (dict, list)):
                text = json.dumps(payload, ensure_ascii=False, default=str, indent=2)
            else:
                text = str(payload)
            print(f"[native-tool-loop][{time.strftime('%Y-%m-%d %H:%M:%S')}] {label}: {text}", flush=True)
        except Exception:
            print(f"[native-tool-loop] {label}: {payload}", flush=True)
