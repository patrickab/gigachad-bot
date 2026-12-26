"""Bind Gigachad's built-in tools to the generic one-call runtime."""

from __future__ import annotations

import asyncio
from dataclasses import replace
import re
from typing import TYPE_CHECKING, Any

from lib.assistant.non_user_prompts import SYS_DIAGRAM_MERMAID, SYS_OCR_TEXT_EXTRACTION, SYS_STUDY_MINDMAP
from lib.assistant.research import run_deep_research
from lib.assistant.sandbox_plot import create_sandbox_plot
from lib.assistant.sandbox_service import PROMPT_MAX_LEN, WORKSPACE_AGENT_SCOPE
from lib.assistant.tool_context import ToolContext
from lib.assistant.toolcalling import Stage, ToolCatalog, ToolDefinition, ToolOutcome, sandbox_unavailable, stream_tool_turn
from lib.assistant.web_search import SEARCH_PROFILES, brave_sources, evidence_prompt, source_label
from lib.model_access import completions

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator


TOOL_GUIDANCE = (
    "Call tools yourself when a request needs them; never ask permission and never claim you cannot "
    "browse. A short, vague, or nonsense message is not automatically a lookup request — respond "
    "normally, or ask what the user means, instead of guessing at what it 'means' via search."
)


def _single_text_parameter(name: str, description: str, *, max_length: int | None = None) -> dict[str, Any]:
    value: dict[str, Any] = {"type": "string", "minLength": 1, "description": description}
    if max_length is not None:
        value["maxLength"] = max_length
    return {
        "type": "object",
        "additionalProperties": False,
        "required": [name],
        "properties": {name: value},
    }


_NO_ARGUMENTS: dict[str, Any] = {"type": "object", "additionalProperties": False, "properties": {}}

_WEB_SEARCH_PARAMETERS: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["query"],
    "properties": {
        "query": {
            "type": "string",
            "minLength": 1,
            "description": "One precise, concise, self-contained search-engine query. Keep every domain filter, date, "
            "language and recency constraint of the user's request.",
        },
        "complexity": {
            "type": "string",
            "enum": list(SEARCH_PROFILES),
            "description": "How deep to search. easy: one stable fact or a narrow definition. medium (default): an "
            "explanation, comparison or current claim requiring several sources. complex: multi-part, contested, "
            "technical or time-sensitive research.",
        },
    },
}
# Longer queries are cut off before they reach Brave.
_SEARCH_QUERY_MAX_LENGTH = 600


async def _web_search(args: dict[str, Any], context: ToolContext, stage: Stage) -> ToolOutcome:
    search_query = args["query"][:_SEARCH_QUERY_MAX_LENGTH]
    # Domain scoping is a plain keyword prefix on the query.
    domain = context.opts.search_domain.strip()
    if domain:
        search_query = f"{domain} {search_query}"
    stage("Searching sources")
    sources = await brave_sources(search_query, args.get("complexity", "medium"))
    if not sources:
        return ToolOutcome(
            content="The web search returned no usable source content. Say so instead of guessing.",
            summary="No usable sources",
            error="Brave found no usable source content for this query.",
            detail={"search_query": search_query},
        )
    return ToolOutcome(
        content="\n\n".join(filter(None, [context.opts.search_system_instructions.strip(), evidence_prompt(sources)])),
        summary=f"{len(sources)} sources",
        sources=sources,
        detail={"search_query": search_query},
    )


async def _deep_research(args: dict[str, Any], context: ToolContext, stage: Stage) -> ToolOutcome:
    stage("Researching sources")
    report, urls, costs = await run_deep_research(
        args["query"],
        fast_model=context.opts.research_fast_model,
        smart_model=context.opts.research_smart_model,
        strategic_model=context.opts.research_strategic_model,
        depth=context.opts.research_depth,
        breadth=context.opts.research_breadth,
        reasoning_effort=context.opts.research_reasoning,
        report_type=context.opts.research_report_type,
        fallback_model=context.model,
    )
    return ToolOutcome(
        content=report or "Deep research produced no report. Say so instead of guessing.",
        summary=f"{len(urls)} sources",
        # Research returns bare URLs, so sources carry no title or content.
        sources=[{"label": source_label(url, set()), "url": url, "title": "", "content": ""} for url in urls],
        detail={"costs": costs, "report": report},
    )


async def _sandbox_plot(_args: dict[str, Any], context: ToolContext, stage: Stage) -> ToolOutcome:
    stage("Generating chart")
    if context.sandbox_service is None:
        return sandbox_unavailable("sandbox plot")
    return await create_sandbox_plot(context, context.sandbox_service)


async def _workspace_agent(args: dict[str, Any], context: ToolContext, stage: Stage) -> ToolOutcome:
    if context.sandbox_service is None:
        return sandbox_unavailable("workspace agent")
    stage("Running workspace agent")
    result = await context.sandbox_service.invoke(
        chat_id=context.chat_id,
        tool_call_id=context.tool_call_id,
        prompt=args["prompt"],
        prompt_images=context.prompt_images,
        scope=WORKSPACE_AGENT_SCOPE,
    )
    return ToolOutcome(content=result.summary, summary=result.summary, sandbox=result.chat_payload(), error=result.error)


# Whole-reply fenced block, capturing the body without the fence lines.
_FENCED_CODE = re.compile(r"```[^\n]*\n(?P<body>.*?)\n?```", re.DOTALL)


async def _transcript_completion(context: ToolContext, instruction: str, system_prompt: str) -> str:
    """Run one completion over the whole conversation so far and return the stripped reply."""
    transcript = "\n".join(
        f"[{message.get('role', 'user')}]: {message.get('content', '')}"
        for message in (*context.history, {"role": "user", "content": context.user_msg})
    )
    messages = completions.build_messages(f"{instruction}\n\n<transcript>\n{transcript}\n</transcript>", system_prompt=system_prompt)
    text = await asyncio.to_thread(completions.text, context.model, messages)
    return text.strip()


async def _diagram(_args: dict[str, Any], context: ToolContext, stage: Stage) -> ToolOutcome:
    stage("Creating diagram")
    content = await _transcript_completion(context, "Create a Mermaid diagram from this conversation.", SYS_DIAGRAM_MERMAID)
    # Strip a Markdown fence if the model wrapped the source despite the prompt.
    if match := _FENCED_CODE.fullmatch(content):
        content = match.group("body").strip()
    if not content:
        raise ValueError("The diagram generator returned no Mermaid source.")
    # Tells the model not to repeat the diagram it can't see, since the UI renders `detail["mermaid"]`.
    seen = (
        "The Mermaid diagram rendered above this response and the user can already see it. Do not create, "
        "return, or repeat Mermaid or any other diagram.\n\n"
        f"```mermaid\n{content}\n```"
    )
    return ToolOutcome(content=seen, summary="Diagram ready", detail={"mermaid": content})


async def _mindmap(_args: dict[str, Any], context: ToolContext, stage: Stage) -> ToolOutcome:
    stage("Creating mind map")
    mindmap = await _transcript_completion(context, "Produce a mind map from this conversation.", SYS_STUDY_MINDMAP)
    return ToolOutcome(content=mindmap, summary="Mind map ready", detail={"mindmap": mindmap})


async def _latex_ocr(_args: dict[str, Any], context: ToolContext, stage: Stage) -> ToolOutcome:
    if context.img is None:
        return ToolOutcome(
            content="LaTeX OCR needs an attached image.",
            summary="No image attached",
            error="Attach an image before requesting LaTeX OCR.",
        )
    stage("Extracting text and LaTeX")
    messages = completions.build_messages(
        "Extract all text and LaTeX from this image.", system_prompt=SYS_OCR_TEXT_EXTRACTION, img=context.img
    )
    text = await asyncio.to_thread(completions.text, context.vision_model or context.model, messages)
    text = text.strip()
    return ToolOutcome(content=text, summary="Text extracted", detail={"text": text})


BUILTIN_TOOLS: ToolCatalog[ToolContext] = ToolCatalog(
    (
        ToolDefinition(
            "web_search",
            "Search the live web and return labelled source evidence. Use for current events, fast-moving "
            "facts, specific documentation, and any claim that should be cited. Do not use this to guess "
            "at the meaning of a short, vague, or one-word message like a greeting or test message — only "
            "search when the user's request clearly needs outside information.",
            _WEB_SEARCH_PARAMETERS,
            _web_search,
        ),
        ToolDefinition(
            "deep_research",
            "Run a multi-step research agent that browses many sources and writes a cited report. Takes "
            "minutes. Use only for broad or multi-part investigations, never for a single fact.",
            _single_text_parameter("query", "The research question, stated as a full topic rather than keywords."),
            _deep_research,
        ),
        ToolDefinition(
            "sandbox_plot",
            "Create or revise an interactive Plotly chart in a persistent, chat-scoped sandbox workspace. "
            "Use when the user asks for a chart, graph, or visual data analysis. Takes no arguments: the "
            "conversation already carries the request.",
            _NO_ARGUMENTS,
            _sandbox_plot,
        ),
        ToolDefinition(
            "diagram",
            "Create a Mermaid diagram directly in the chat. Use whenever the user asks for a diagram, "
            "flowchart, sequence diagram, process map, architecture diagram, or visual relationship map. "
            "It may also be used whenever a diagram would significantly reduce the text needed to answer "
            "the user's request. Takes no arguments because the conversation already supplies the request.",
            _NO_ARGUMENTS,
            _diagram,
        ),
        ToolDefinition(
            "mindmap",
            "Create a visual mind map of the current conversation when the user asks to organize, map, or visualize its ideas. "
            "Takes no arguments because the conversation already supplies the material.",
            _NO_ARGUMENTS,
            _mindmap,
            # The mind map card is the whole reply, so no answer round follows.
            answers=False,
        ),
        ToolDefinition(
            "latex_ocr",
            "Extract exact Markdown text and LaTeX from the attached image. Use only when an image is attached and the user "
            "asks to transcribe, read, or extract equations from it. Takes no arguments.",
            _NO_ARGUMENTS,
            _latex_ocr,
        ),
        ToolDefinition(
            "workspace_agent",
            "Perform work in this chat's persistent code workspace: write and edit files, run code, "
            "and produce charts, tables, or other rich artifacts. The workspace persists between calls "
            "within this chat. Give one clear natural-language instruction describing the work to do.",
            _single_text_parameter("prompt", "Describe the work to perform in the chat workspace.", max_length=PROMPT_MAX_LEN),
            _workspace_agent,
        ),
    )
)


def stream_chat_with_tools(
    context: ToolContext,
    *,
    system_prompt: str,
    enabled: list[str],
    **kwargs: Any,  # noqa: ANN401 - completion options pass through to the provider
) -> AsyncGenerator[tuple[str, Any], None]:
    """Stream one optional tool call and the answer, each call bound to *context* with its id."""
    return stream_tool_turn(
        model=context.model,
        user_msg=context.user_msg,
        history=list(context.history),
        system_prompt=system_prompt,
        img=context.img,
        enabled=enabled,
        catalog=BUILTIN_TOOLS,
        context_for_call=lambda tool_call_id: replace(context, tool_call_id=tool_call_id),
        guidance=TOOL_GUIDANCE,
        **kwargs,
    )
