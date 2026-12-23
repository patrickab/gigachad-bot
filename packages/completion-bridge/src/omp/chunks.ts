// Reads the OMP gateway's SSE answer into plain chunk values.
// - The gateway writes one JSON value per `data:` line, `: keepalive` comments between them and `[DONE]` after a complete answer.
// - Iterating never throws: whatever ends the answer early becomes one last `StreamFailure`.
import type { CompletionChunk, StreamFailure } from "../contract";

const DATA_FIELD = "data:";
const END_MARKER = "[DONE]";

async function* dataLines(body: ReadableStream<Uint8Array>): AsyncGenerator<string> {
  const decoder = new TextDecoder();
  let unfinishedLine = "";
  for await (const bytes of body) {
    const lines = (unfinishedLine + decoder.decode(bytes, { stream: true })).split("\n");
    unfinishedLine = lines.pop() ?? "";
    for (const line of lines) {
      if (line.startsWith(DATA_FIELD)) yield line.slice(DATA_FIELD.length).trim();
    }
  }
}

/** The answer's values in order, unchanged; an abort through `signal` ends them without a failure. */
export async function* readChunks(
  body: ReadableStream<Uint8Array>,
  signal: AbortSignal,
): AsyncGenerator<CompletionChunk | StreamFailure> {
  let failureMessage = "the OMP gateway ended the stream before the answer was complete";
  try {
    for await (const data of dataLines(body)) {
      if (data === END_MARKER) return;
      const value: CompletionChunk | StreamFailure = JSON.parse(data);
      yield value;
      if ("error" in value) return;
    }
  } catch (error) {
    failureMessage = String(error);
  }
  if (!signal.aborted) yield { error: { message: failureMessage, type: "gateway_error" } };
}
