// The stream of a t3 session's browser (`browser`, capability `browser`): the fork's preview stream WebSocket.
// - The agent's browser is the server-runtime preview tab of the session's thread, opened by the agent through the
//   fork's browser MCP tools (the reserved MCP entry `agentDefinition.ts` adds for the built-in tool `browser`)
// - Reads the thread first: an unknown thread rejects `not_found` there, and its harness must declare `browser`
// - No server-runtime tab in `preview.list` rejects `not_found`; desktop tabs belong to a desktop client
// - The stream is authorised by a media WebSocket ticket in its query, not by the bearer token: every call mints a
//   fresh one (valid 5 minutes for connecting), so a consumer calls again for each new connection
// - The stream URL is built on the URL the ticket was minted at: the same server serves the stream
// - Declares its capabilities in `CAPABILITIES` and, per bare harness, those not proven in
//   `UNPROVEN_CAPABILITIES_BY_HARNESS`: Codex's bare launch does not connect the browser entry
// Works with `engine.ts` (delegates here), `agentDefinition.ts` (the browser tool), `wire.ts` (RPC and HTTP).
import { EngineError, type Capability, type SessionId } from "harness-bridge";

import { translatingWireErrors } from "./errors";
import { requireSessionCapability, type HarnessCapabilities, UnprovenCapabilitiesByHarness } from "./turnControl";
import type { Wire } from "./wire";

export const CAPABILITIES: ReadonlySet<Capability> = new Set(["browser"]);
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness = { "codex-bare": ["browser"] };

const MEDIA_TICKET_PATH = "/api/auth/websocket-ticket/media";
const STREAM_PATH = "/api/preview-stream/ws";

/** A preview tab as `preview.list` answers it, as far as it is read here. */
type T3PreviewSession = { threadId: string; tabId: string; runtime?: "desktop" | "server" };

export async function browser(
  wire: Wire,
  capabilitiesOf: HarnessCapabilities,
  id: SessionId,
): Promise<{ streamUrl: string }> {
  await requireSessionCapability(wire, capabilitiesOf, id, "browser");
  const { sessions } = await translatingWireErrors(
    wire.call<{ sessions: T3PreviewSession[] }>("preview.list", { threadId: id }),
  );
  const serverTab = sessions.find((session) => session.runtime === "server");
  if (serverTab === undefined) throw new EngineError("not_found", `No browser runs for session ${id}`);

  const { ticket, mintedAt } = await mintMediaTicket(wire);
  const streamUrl = new URL(STREAM_PATH, mintedAt);
  streamUrl.protocol = streamUrl.protocol === "https:" ? "wss:" : "ws:";
  streamUrl.searchParams.set("threadId", serverTab.threadId);
  streamUrl.searchParams.set("tabId", serverTab.tabId);
  streamUrl.searchParams.set("wsTicket", ticket);
  return { streamUrl: streamUrl.href };
}

/** A fresh media ticket and the URL of the server that minted it. */
async function mintMediaTicket(wire: Wire): Promise<{ ticket: string; mintedAt: string }> {
  const response = await translatingWireErrors(wire.http(MEDIA_TICKET_PATH, { method: "POST" }));
  if (!response.ok) throw new EngineError("unavailable", `Minting a stream ticket answered ${response.status}`);
  const { ticket } = (await response.json()) as { ticket: string };
  return { ticket, mintedAt: response.url };
}
