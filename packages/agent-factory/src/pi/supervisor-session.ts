/**
 * A session that holds no task (`pi/index.ts` chooses it): the notifier, the waves widget above the editor, the
 * brainstorm tools of a factory session, the `spawn_subagent` tool, the read-only `map_read`, `factory_message` and the supervisor's commands
 * (`/factory` models, show, waves; `/factory-defaults`). All of its state is this session's: none is shared with the task's kind.
 * - `end` when the session gets a task: its notifier stops and the widget goes, a task's own session delivers nothing
 * - An engine session (RPC mode) records that this process delivers its notices while work it started is open
 *   (`recordDelivery`): once the process is gone the tool server delivers them. A terminal session is served by its own
 *   process only, so it drops a record left for its id
 * - What brings most of the factory with it is imported when first needed, as every session of the user pays for this
 *   module's imports: the widget's rows with the first look that has something to draw, the detail window and the
 *   brainstorm's tool with their first use
 * - The widget only in the interactive terminal UI: not in RPC, JSON or print mode, whose looks build no tree for it
 * - The spinner redraws the widget every `SPINNER_FRAME_MS`: a frame only draws, its rows are built once a second per look
 * - A notice reaches the model as its brief only (a hidden message); the whole notice is a custom entry, which Pi
 *   shows and never sends to the model: a report costs no context
 * - A pool message counts as delivered once the stored session holds it (`session-messages.ts`)
 * - Each distinct error of the notifier is shown to the user once per session start: a failing look repeats every minute
 */
import type { AgentSettledEvent, BeforeAgentStartEvent, BeforeAgentStartEventResult, ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { truncateToWidth, type TuiMouseEvent } from "@earendil-works/pi-tui";
import { primaryOf } from "../actions/action.ts";
import { dropDeliveryRecord, readDeliveryRecord, recordDelivery } from "../agents/tool-server.ts";
import { modelsCommand } from "../base/models.ts";
import { cardsToRule, clicked, dragged, initialWidgetState, MIN_WIDGET_LINES, scrolled, SPINNER_FRAME_MS, widgetLines, windowed, type WidgetCanvas, type WidgetLine, type WidgetState, type WidgetTone, type WidgetView } from "../views/session-widget.ts";
import { errorText, FactoryError } from "../base/util.ts";
import type { TreeInput } from "../views/view-rows.ts";
import { brainstormSession } from "../plan/brainstorm.ts";
import { recordToolFailures } from "./tool-failures.ts";
import { defaultsCommand } from "./defaults-command.ts";
import { registerPoolTool } from "./pool-tool.ts";
import { toolError } from "../actions/factory-call.ts";
import { startNotifier, type Notifier } from "../actions/notifier.ts";
import type { ScoutTracker } from "../actions/spawn-subagent-tool.ts";
import { registerSpawnSubagentTool } from "./spawn-subagent-tool.ts";
import { SPAWN_SUBAGENT_TOOL_NAME } from "../agents/subagents.ts";
import { createSessionMessages, type SessionMessages } from "./session-messages.ts";
import { NOTICE_TYPE } from "./cards-tui.ts";
import type { DetailTarget } from "./task-detail-tui.ts";

/** Key of the widget above the editor that lists the session's waves. */
const WAVES_WIDGET = "factory-waves";
/** Terminal rows the widget never takes by dragging: left to Pi's editor and transcript. */
const ROWS_LEFT_TO_PI = 8;
/** The `/factory` verbs of a supervisor; every other verb is the task session's. */
export const SUPERVISOR_VERBS: readonly string[] = ["models", "show", "waves"];

/** The primary checkout of `cwd`'s repository; undefined outside a repository. */
async function sessionRepo(cwd: string): Promise<string | undefined> {
  try {
    return await primaryOf(cwd, undefined);
  } catch (error) {
    if (error instanceof FactoryError && error.code === "not_found") return undefined;
    throw error;
  }
}

/** The current second's start, ISO: open work's times advance by exactly one second from one to the next. */
function currentSecond(): string {
  return new Date(Math.floor(Date.now() / 1000) * 1000).toISOString();
}

/** The timestamp of the last assistant message of a session branch, null when there is none. */
function lastAssistantTimestamp(entries: Iterable<{ type: string; timestamp: string }>): string | null {
  let timestamp: string | null = null;
  for (const entry of entries) {
    const { message } = entry as { message?: { role?: unknown } };
    if (entry.type === "message" && message?.role === "assistant") timestamp = entry.timestamp;
  }
  return timestamp;
}

/** Whether `input` gives the widget no row: no work, no agent, no brainstorm and no workspace. */
function isTreeInputEmpty({ waves, ended, unknown, plans, others, workspaces, brainstorm }: TreeInput): boolean {
  return brainstorm === null && [waves, ended, unknown, plans, others, workspaces].every((rows) => rows.length === 0);
}

/** Registers the brainstorm tool once the session opened its brainstorm. */
async function offerBrainstorm(pi: ExtensionAPI, session: string): Promise<void> {
  if (brainstormSession(session) === null) return;
  const { registerBrainstormTools } = await import("./brainstorm-session.ts");
  await registerBrainstormTools(pi, session);
}

/**
 * Holds the name `map_read` until the user asks for the factory: Pi shows a hidden tool to no model and lets nobody call
 * it. The real one (`registerSupervisorMapRead`) replaces it; its schema would load the repository map's package here.
 */
function registerHiddenMapRead(pi: ExtensionAPI): void {
  pi.registerTool({
    name: "map_read",
    label: "Map read",
    description: "Joins the session once the user asks for the factory",
    parameters: { type: "object", properties: {} },
    exposure: "hidden",
    execute: async () => ({ ...toolError("map_read: not offered in this session") }),
  });
}

/** Shows each distinct error of the session's looks once, on stderr without a UI. */
function lookErrorReporter(ctx: ExtensionContext): (error: unknown) => void {
  // Read now: Pi's context throws on every access once the session is replaced, which is one of the errors to show.
  const { hasUI, ui } = ctx;
  const shown = new Set<string>();
  return (error) => {
    const message = errorText(error);
    if (shown.has(message)) return;
    shown.add(message);
    const text = `factory: notices may be late: ${message}`;
    if (hasUI) ui.notify(text, "error");
    else console.error(text);
  };
}

/** The supervisor session's part of the extension: `pi/index.ts` runs its hooks while the session holds no task. */
export interface SupervisorSession {
  /** `/factory` with one of `SUPERVISOR_VERBS`; `rest` is what follows the verb. */
  command(verb: string, rest: string, ctx: ExtensionContext): Promise<void>;
  sessionStart(ctx: ExtensionContext): Promise<void>;
  turnEnd(ctx: ExtensionContext): Promise<void>;
  settled(event: AgentSettledEvent): void;
  beforeAgentStart(event: BeforeAgentStartEvent, ctx: ExtensionContext): Promise<BeforeAgentStartEventResult | undefined>;
  /** The session got a task: no more notices, no widget. */
  end(): void;
  /** Resolves when the notifier's `stop` has: Pi waits, so a running look can give back the notices it claimed. */
  shutdown(): Promise<void>;
}

/** The supervisor session of `pi`; `scouts` is the extension's scout tracker. */
export function createSupervisorSession(pi: ExtensionAPI, scouts: Pick<ScoutTracker, "call" | "waiting">): SupervisorSession {
  // A coder starts no subagent: it reads its files and the map, and asks.
  const subagentToolFault = registerSpawnSubagentTool(pi, scouts);
  // A later task session's map tools replace this one by name. The supervisor's `map_read` and `factory_message` wait
  // hidden until the user asks for the factory, like the `factory` tool.
  registerHiddenMapRead(pi);
  registerPoolTool(pi, { exposure: "hidden" });
  recordToolFailures(pi, async () => ({ role: "supervisor", plan: null }));
  pi.registerCommand("factory-defaults", {
    description: "The repository's model tiers and the tier of each role, and where each comes from",
    handler: (_args, ctx) => defaultsCommand(ctx),
  });

  /**
   * The session's waves widget: the notifier's last look (undefined: none had something to draw), the context of the session it shows in, what the user set
   * by mouse, and the timer that turns the marks of what is working.
   */
  const widget: { input: TreeInput | undefined; state: WidgetState; ctx: ExtensionContext | undefined; spin: ReturnType<typeof setInterval> | undefined } = {
    input: undefined,
    state: initialWidgetState(),
    ctx: undefined,
    spin: undefined,
  };
  let notifier: Notifier | undefined;
  /** The pool messages on their way into the session the notifier serves. */
  let messages: SessionMessages | undefined;
  /** The engine session whose delivery record this process keeps; undefined outside the engine. */
  let engineSession: string | undefined;
  /** What builds the widget's rows. */
  let rowViews: typeof import("../views/view-rows.ts") | undefined;
  let built: { input: TreeInput; now: string; rows: Pick<WidgetView, "tree" | "agents"> } | undefined;

  /** The widget's tree and agents table, built again only for a new look or a new second. */
  const widgetRows = ({ factoryTree, agentTable }: NonNullable<typeof rowViews>, input: TreeInput): Pick<WidgetView, "tree" | "agents"> => {
    const now = currentSecond();
    if (built?.input !== input || built.now !== now) {
      built = { input, now, rows: { tree: factoryTree(input, now), agents: agentTable(input, now) } };
    }
    return built.rows;
  };

  const hideWidget = () => {
    clearInterval(widget.spin);
    widget.spin = undefined;
    widget.ctx?.ui.setWidget(WAVES_WIDGET, undefined);
  };
  const showWidget = () => {
    const { ctx, input } = widget;
    if (ctx === undefined || input === undefined || rowViews === undefined) return;
    const rulings = cardsToRule(ctx.sessionManager.getBranch());
    const views = rowViews;
    const allLines = (canvas: WidgetCanvas) => widgetLines({ ...widgetRows(views, input), rulings }, widget.state, canvas);
    if (allLines({ width: 0, frame: 0, paint: (_tone, text) => text }).length === 0) return hideWidget();
    clearInterval(widget.spin);
    widget.spin = undefined;
    ctx.ui.setWidget(WAVES_WIDGET, (tui, theme) => {
      const paint = (tone: WidgetTone, text: string) => (tone === "title" ? theme.fg("accent", theme.bold(text)) : theme.fg(tone === "cost" ? "warning" : tone, text));
      let total = 0;
      let drawn: WidgetLine[] = [];
      let drag: { lines: number; screenY: number } | undefined;
      // One timer, of the newest component: it redraws only while a drawn line shows the mark of something working.
      clearInterval(widget.spin);
      widget.spin = setInterval(() => {
        if (drawn.some((line) => line.isWorking)) tui.requestRender();
      }, SPINNER_FRAME_MS);
      widget.spin.unref?.();
      const openDetail = (target: DetailTarget) => {
        const targets = drawn.flatMap((line) => line.clicks.flatMap(({ click }) => (click.kind === "detail" ? [{ ...click.detail, name: click.name }] : [])));
        const show = async () => (await import("./task-detail-tui.ts")).showDetail(ctx, target, targets);
        void show().catch((error) => ctx.ui.notify(`factory: ${errorText(error)}`, "error"));
      };
      return {
        render(width: number) {
          const lines = allLines({ width, frame: Math.floor(Date.now() / SPINNER_FRAME_MS), paint });
          total = lines.length;
          drawn = windowed(lines, widget.state);
          // The module counts code points; a wide character takes two columns, so pi-tui cuts every line to the width.
          return drawn.map((line) => truncateToWidth(line.text, width));
        },
        // Fullscreen mode only: Pi routes no mouse event otherwise.
        handleMouse(event: TuiMouseEvent) {
          if (event.type === "wheel") {
            widget.state = scrolled(widget.state, event.wheelDelta ?? 0, total);
            return { handled: true, render: true };
          }
          if (event.button !== "left" && event.type !== "drag") return undefined;
          if (event.type === "press" && event.y === 0) {
            drag = { lines: drawn.length, screenY: event.screenY };
            return { handled: true, capture: true };
          }
          if (event.type === "drag" && drag !== undefined) {
            const maxLines = Math.max(MIN_WIDGET_LINES, tui.terminal.rows - ROWS_LEFT_TO_PI);
            widget.state = dragged(widget.state, drag, event.screenY, maxLines);
            return { handled: true, render: true };
          }
          if (event.type === "release") drag = undefined;
          if (event.type !== "click") return undefined;
          drag = undefined;
          const range = drawn[event.y]?.clicks.find(({ from, to }) => event.x >= from && event.x < to);
          if (range === undefined) return undefined;
          const { click } = range;
          if (click.kind === "detail") openDetail({ ...click.detail, name: click.name });
          else widget.state = clicked(widget.state, click);
          return { handled: true, render: true };
        },
        invalidate: () => undefined,
      };
    });
  };

  /** Draws a look of the session in `ctx`; one without anything to draw loads nothing. */
  const drawLook = async (input: TreeInput, ctx: ExtensionContext): Promise<void> => {
    const hasNothingToDraw = isTreeInputEmpty(input) && cardsToRule(ctx.sessionManager.getBranch()) === 0;
    if (rowViews === undefined && hasNothingToDraw) return;
    rowViews ??= await import("../views/view-rows.ts");
    // Another session may have come while the import ran.
    if (widget.ctx !== ctx) return;
    widget.input = input;
    showWidget();
  };

  const reportError = (error: unknown) => console.error(`factory notices: ${errorText(error)}`);

  /** Resolves when the notifier has given back what it could not deliver. */
  const stopNotifier = async (): Promise<void> => {
    const stopped = notifier?.stop();
    notifier = undefined;
    // After the stop began: its notifier reports no failure of these any more.
    messages?.end();
    messages = undefined;
    await stopped;
  };

  const stopNotices = () => {
    void stopNotifier();
    hideWidget();
    widget.ctx = undefined;
  };

  const end = () => {
    stopNotices();
    if (engineSession !== undefined) dropDeliveryRecord(engineSession).catch(reportError);
    engineSession = undefined;
  };

  /** Takes the delivery back from the tool server, which served the session while it had no process. */
  const takeOverDelivery = async (session: string, mode: ExtensionContext["mode"]) => {
    if (mode === "tui") await dropDeliveryRecord(session);
    if (mode === "rpc" && (await readDeliveryRecord(session)) !== null) await recordDelivery(session);
  };

  return {
    end,

    async command(verb, rest, ctx) {
      if (verb === "models") {
        await modelsCommand(rest, ctx).catch((error) => ctx.ui.notify(`factory: ${errorText(error)}`, "error"));
        return;
      }
      if (verb === "show") {
        const show = async () => {
          const { detailTarget, showDetail } = await import("./task-detail-tui.ts");
          await showDetail(ctx, detailTarget(rest));
        };
        await show().catch((error) => ctx.ui.notify(`factory: ${errorText(error)}`, "error"));
        return;
      }
      widget.state = clicked(widget.state, { kind: "depth" });
      showWidget();
    },

    async sessionStart(ctx) {
      if (subagentToolFault !== null) {
        const text = `factory: no ${SPAWN_SUBAGENT_TOOL_NAME} tool: ${subagentToolFault.message}`;
        if (ctx.hasUI) ctx.ui.notify(text, "error");
        else console.error(text);
      }
      // Resolved before the old notifier stops: no await between its stop and the new one's start.
      const repo = await sessionRepo(ctx.cwd);
      const session = ctx.sessionManager.getSessionId();
      // Not awaited: it may start the tool server.
      takeOverDelivery(session, ctx.mode).catch(reportError);
      stopNotices();
      engineSession = ctx.mode === "rpc" ? session : undefined;
      widget.input = undefined;
      widget.state = initialWidgetState();
      const isWidgetShown = ctx.mode === "tui";
      if (isWidgetShown) widget.ctx = ctx;
      const sessionMessages = createSessionMessages(pi, ctx);
      messages = sessionMessages;
      notifier = startNotifier({
        origin: session,
        repo,
        lastTurnAt: lastAssistantTimestamp(ctx.sessionManager.getBranch()),
        send: (text, notice, startsTurn) => {
          if (notice.claim !== undefined) return sessionMessages.add(text, notice, startsTurn);
          // The whole notice is a transcript entry, never sent to the model; the hidden message carries the brief.
          pi.appendEntry(NOTICE_TYPE, { key: notice.key, card: notice.card, text: notice.text, brief: text });
          pi.sendMessage({ customType: NOTICE_TYPE, content: text, display: false, details: { key: notice.key, card: notice.card } }, { triggerTurn: startsTurn });
        },
        skipScout: (id) => scouts.waiting.has(id),
        onError: lookErrorReporter(ctx),
        // A session that gets its task stops this notifier (`end`).
        isTaskSession: () => false,
        onOpenWork: (hasOpenWork) => {
          if (engineSession === undefined) return;
          (hasOpenWork ? recordDelivery(engineSession) : dropDeliveryRecord(engineSession)).catch(reportError);
        },
        onWaves: isWidgetShown
          ? (input) => void drawLook(input, ctx).catch(reportError)
          : undefined,
      });
      await offerBrainstorm(pi, ctx.sessionManager.getSessionId());
    },

    // A decision taken in a turn settles a card: the count follows without waiting for the notifier's next look.
    async turnEnd(ctx) {
      showWidget();
      // The turn that called brainstorm.open ends before the next model request: its tools arrive here.
      await offerBrainstorm(pi, ctx.sessionManager.getSessionId());
    },

    settled(event) {
      messages?.settled(event);
    },

    async beforeAgentStart(event, ctx) {
      if (event.messageType !== "user") return;
      const session = ctx.sessionManager.getSessionId();
      if (brainstormSession(session) === null) return;
      const { brainstormDiffMessage } = await import("../actions/brainstorm-session.ts");
      const message = await brainstormDiffMessage(session, ctx.sessionManager.getBranch());
      return message && { message };
    },

    async shutdown() {
      const stopped = stopNotifier();
      clearInterval(widget.spin);
      widget.ctx = undefined;
      await stopped;
    },
  };
}
