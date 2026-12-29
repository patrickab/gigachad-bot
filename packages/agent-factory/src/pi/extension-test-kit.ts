/**
 * The stand-in for Pi that the factory's extension (`index.ts`) is loaded into: the members of Pi's API and context the
 * extension calls, with answers that do nothing.
 *
 * - `loadExtension` loads the extension for one session and answers how to act on it as Pi does: events, tool calls and
 *   commands. A test passes the members it records or answers itself in `api` and `context`
 * - The type checker compares every member here with Pi's own types. It cannot see one the extension newly calls: that call
 *   fails as "not a function", and adding the member to `PiApi` or `PiContext` then gives it to every test
 * - It ends no session: a test that starts one emits `session_shutdown`
 * - Free of the test runner and of other kits, as `scripts/tool-sizes.ts` uses it too
 */
import type { ExtensionAPI, ExtensionContext, RegisteredCommand, ToolDefinition } from "@earendil-works/pi-coding-agent";
import factory from "./index.ts";

/** A message the extension sends: always text. */
export type SentMessage = { customType: string; content: string; display?: boolean; details?: unknown };

type UsedApiMember = "registerCommand" | "registerMessageRenderer" | "registerEntryRenderer" | "registerShortcut" | "registerTool" | "on" | "appendEntry" | "sendUserMessage" | "setModel";
type PiApi = Pick<ExtensionAPI, UsedApiMember> & { sendMessage(message: SentMessage, options?: { triggerTurn?: boolean }): void };

/** The session's entries are any objects: tests write only the fields their case reads. */
interface PiSessionManager {
  getSessionId(): string;
  getSessionFile(): string | undefined;
  getBranch(): object[];
  getEntries(): object[];
}

type UsedContextMember = "cwd" | "mode" | "hasUI" | "isIdle" | "abort" | "hasPendingMessages" | "model";
type PiContext = Pick<ExtensionContext, UsedContextMember> & {
  ui: Pick<ExtensionContext["ui"], "notify" | "setStatus" | "setWidget">;
  modelRegistry: Pick<ExtensionContext["modelRegistry"], "find" | "hasConfiguredAuth">;
  sessionManager: PiSessionManager;
};

/** What a test reads of a tool's answer. */
type ToolAnswer = { isError?: boolean; terminate?: boolean; content: { text: string }[] };

type Handler = (event: object, ctx: ExtensionContext) => unknown;

interface StandInSession {
  cwd: string;
  sessionId: string;
  sessionFile?: string;
  /** The entries of the session's branch, read anew at each of the extension's looks. */
  entries: () => object[];
  api?: Partial<PiApi>;
  context?: Partial<Omit<PiContext, "ui" | "sessionManager">> & { ui?: Partial<PiContext["ui"]> };
}

const ignore = () => undefined;

/** The factory's extension in a session of its own. */
export function loadExtension({ cwd, sessionId, sessionFile, entries, api, context }: StandInSession) {
  const handlers = new Map<string, Handler>();
  const tools = new Map<string, ToolDefinition>();
  const commands = new Map<string, Pick<RegisteredCommand, "handler">>();

  const pi: PiApi = {
    registerCommand: (name, options) => void commands.set(name, options),
    registerMessageRenderer: ignore,
    registerEntryRenderer: ignore,
    registerShortcut: ignore,
    registerTool: (tool) => void tools.set(tool.name, tool as unknown as ToolDefinition),
    on: (event: string, handler: unknown) => {
      handlers.set(event, handler as Handler);
      return () => void handlers.delete(event);
    },
    appendEntry: ignore,
    sendUserMessage: ignore,
    sendMessage: ignore,
    setModel: async () => true,
    ...api,
  };
  const sessionManager: PiSessionManager = {
    getSessionId: () => sessionId,
    getSessionFile: () => sessionFile,
    getBranch: entries,
    getEntries: entries,
  };
  const members: PiContext = {
    cwd,
    mode: "print",
    hasUI: false,
    isIdle: () => true,
    abort: ignore,
    hasPendingMessages: () => false,
    model: undefined,
    modelRegistry: { find: ignore, hasConfiguredAuth: () => true },
    sessionManager,
    ...context,
    ui: { notify: ignore, setStatus: ignore, setWidget: ignore, ...context?.ui },
  };
  const ctx = members as ExtensionContext;
  factory(pi as ExtensionAPI);

  return {
    /** The registered tools by name, each as last registered. */
    tools,
    /** The session's own, for a test that answers a look differently from then on. */
    sessionManager,
    /** Runs the extension's handler of a Pi event and answers what it returned. */
    emit: (event: string, payload: object = {}): unknown => handlers.get(event)?.(payload, ctx),
    /** The model's call of a tool, as Pi runs it in this session. */
    callTool: (name: string, params: object) => tools.get(name)!.execute("call", params as never, undefined, undefined, ctx as never) as Promise<ToolAnswer>,
    /** The user's `/<name> <args>`. */
    runCommand: (name: string, args: string) => commands.get(name)!.handler(args, ctx as never),
  };
}
