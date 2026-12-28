// pi-ai results -> completions and completion chunks.
// - Consumes a finished `AssistantMessage` or a pi-ai event stream.
// - Provides `toCompletion` and `toChunks` (deltas, signed `thinking_blocks`, usage chunk).
// - `toChunks` never throws: a failure is its last value, a `StreamFailure`.
import type { AssistantMessage, AssistantMessageEvent, ThinkingContent, Usage } from "@earendil-works/pi-ai";
import type { Completion, CompletionChunk, FinishReason, StreamFailure, ThinkingBlock, TokenUsage, ToolCall } from "../contract";

type ChunkDelta = CompletionChunk["choices"][number]["delta"];

const finishReason = (reason: AssistantMessage["stopReason"]): FinishReason =>
  reason === "toolUse" ? "tool_calls" : reason === "length" ? "length" : "stop";

function tokenUsage(usage: Usage): TokenUsage {
  const prompt = usage.input + usage.cacheRead + usage.cacheWrite;
  return {
    prompt_tokens: prompt,
    completion_tokens: usage.output,
    total_tokens: prompt + usage.output,
    prompt_tokens_details: { cached_tokens: usage.cacheRead, cache_creation_tokens: usage.cacheWrite },
    completion_tokens_details: usage.reasoning === undefined ? undefined : { reasoning_tokens: usage.reasoning },
    cost_usd: usage.cost.total,
  };
}

/** A signed (or redacted) thinking block in LiteLLM's shape; unsigned thinking has no block. */
function thinkingBlock(block: ThinkingContent): ThinkingBlock | undefined {
  if (block.redacted) return { type: "redacted_thinking", data: block.thinkingSignature };
  if (!block.thinkingSignature) return undefined;
  return { type: "thinking", thinking: block.thinking, signature: block.thinkingSignature };
}

/** The non-stream completion for a finished message. */
export function toCompletion(message: AssistantMessage, id: string, modelId: string): Completion {
  const text = message.content.flatMap((block) => (block.type === "text" ? [block.text] : [])).join("");
  const reasoning = message.content.flatMap((block) => (block.type === "thinking" ? [block.thinking] : [])).join("");
  const calls = message.content.flatMap((block): ToolCall[] =>
    block.type === "toolCall"
      ? [{ id: block.id, type: "function", function: { name: block.name, arguments: JSON.stringify(block.arguments) } }]
      : [],
  );
  const blocks = message.content.flatMap((block) => (block.type === "thinking" ? (thinkingBlock(block) ?? []) : []));
  return {
    id,
    object: "chat.completion",
    created: Math.floor(message.timestamp / 1000),
    model: modelId,
    choices: [
      {
        index: 0,
        message: {
          role: "assistant",
          content: text || null,
          ...(calls.length ? { tool_calls: calls } : {}),
          ...(reasoning ? { reasoning_content: reasoning } : {}),
          ...(blocks.length ? { thinking_blocks: blocks } : {}),
        },
        finish_reason: finishReason(message.stopReason),
      },
    ],
    usage: tokenUsage(message.usage),
  };
}

/** The chunks of a pi-ai event stream. */
export async function* toChunks(
  events: AsyncIterable<AssistantMessageEvent>,
  id: string,
  modelId: string,
  includeUsage: boolean,
): AsyncGenerator<CompletionChunk | StreamFailure> {
  const envelope = { id, object: "chat.completion.chunk" as const, created: Math.floor(Date.now() / 1000), model: modelId };
  const chunk = (delta: ChunkDelta, finish: FinishReason | null = null): CompletionChunk => ({
    ...envelope,
    choices: [{ index: 0, delta, finish_reason: finish }],
  });
  // reasoning_content "" keeps LiteLLM from dropping a blocks-only chunk as empty (is_chunk_non_empty).
  const thinkingChunk = (block: ThinkingBlock) => chunk({ reasoning_content: "", thinking_blocks: [block] });
  const toolIndex = new Map<number, number>(); // pi contentIndex -> OpenAI tool_calls index
  const sentThinking = new Set<number>(); // contentIndex of thinking blocks already sent with their signature
  try {
    for await (const event of events) {
      switch (event.type) {
        case "start":
          yield chunk({ role: "assistant", content: "" });
          break;
        case "text_delta":
          yield chunk({ content: event.delta });
          break;
        case "thinking_delta":
          yield chunk({ reasoning_content: event.delta });
          break;
        case "thinking_end": {
          const block = event.partial.content[event.contentIndex];
          const signed = block?.type === "thinking" ? thinkingBlock(block) : undefined;
          if (signed) {
            sentThinking.add(event.contentIndex);
            yield thinkingChunk(signed);
          }
          break;
        }
        case "toolcall_start": {
          const call = event.partial.content[event.contentIndex];
          if (call?.type !== "toolCall") break;
          const index = toolIndex.size;
          toolIndex.set(event.contentIndex, index);
          yield chunk({ tool_calls: [{ index, id: call.id, type: "function", function: { name: call.name, arguments: "" } }] });
          break;
        }
        case "toolcall_delta":
          yield chunk({ tool_calls: [{ index: toolIndex.get(event.contentIndex)!, function: { arguments: event.delta } }] });
          break;
        case "done":
          // Signatures some providers only settle on the final message.
          for (const [index, block] of event.message.content.entries()) {
            const signed = block.type === "thinking" && !sentThinking.has(index) ? thinkingBlock(block) : undefined;
            if (signed) yield thinkingChunk(signed);
          }
          yield chunk({}, finishReason(event.message.stopReason));
          if (includeUsage) yield { ...envelope, choices: [], usage: tokenUsage(event.message.usage) };
          return;
        case "error":
          yield { error: { message: event.error.errorMessage ?? event.reason, type: event.reason } };
          return;
      }
    }
  } catch (error) {
    yield { error: { message: String(error), type: "gateway_error" } };
  }
}
