/**
 * A session that holds no task (`pi/index.ts` chooses it): the notifier, the waves widget above the editor, the
 * brainstorm tools of a factory session, the `scout` tool, the read-only `map_read` and the supervisor's commands (`/factory` models, show,
 * waves; `/factory-defaults`). All of its state is this session's: none is shared with the task's kind.
 * - `end` when the session gets a task: its notifier stops and the widget goes, a task's own session delivers nothing
<<<<<<< 7abb0ca97e66861c0fe322ae7eaa724ebb9f1d1c
 * - An engine session (RPC mode) records that this process delivers its notices while work it started is open
 *   (`recordDelivery`): once the process is gone the tool server delivers them. A terminal session is served by its own
 *   process only, so it drops a record left for its id
 * - The widget only in the interactive terminal UI: not in RPC, JSON or print mode
=======
 * - The widget only in the interactive terminal UI: not in RPC, JSON or print mode, whose looks build no tree for it
>>>>>>> cc1da16fef5ab2ff1b9f3251efc6d5b0b6f0a7f7
 * - The spinner redraws the widget every `SPINNER_FRAME_MS`: a frame only draws, its rows are built once a second per look
 * - A notice reaches the model as its brief only (a hidden message); the whole notice is a custom entry, which Pi
 *   shows and never sends to the model: a report costs no context
 * - Each distinct error of the notifier is shown to the user once per session start: a failing look repeats every minute
 */
import type { BeforeAgentStartEvent, BeforeAgentStartEventResult, ExtensionAPI, ExtensionContext } from "@earendil-works/pi-coding-agent";
import { truncateToWidth, type TuiMouseEvent } from "@earendil-works/pi-tui";
import { primaryOf } from "../actions/action.ts";
import { dropDeliveryRecord, readDeliveryRecord, recordDelivery } from "../agents/tool-server.ts";
import { modelsCommand } from "../base/models.ts";
import { cardsToRule, clicked, dragged, initialWidgetState, MIN_WIDGET_LINES, scrolled, SPINNER_FRAME_MS, widgetLines, windowed, type WidgetCanvas, type WidgetLine, type WidgetState, type WidgetTone, type WidgetView } from "../views/session-widget.ts";
import { recordToolFailures } from "../stats/tool-failures.ts";
import { errorText, FactoryError } from "../base/util.ts";
import { agentTable, factoryTree, LISTED_WINDOW, type TreeInput } from "../views/view-rows.ts";
import { isFactoryPi } from "./agent-values.ts";
import { brainstormDiffMessage, registerBrainstormTools } from "./brainstorm-session.ts";
import { defaultsCommand } from "./defaults-command.ts";
import { registerSupervisorMapRead } from "./map-tools.ts";
import { startNotifier, type Notifier } from "./notifier.ts";
import { registerScoutTool, type ScoutTracker } from "./scout-tool.ts";
import { NOTICE_TYPE } from "./cards-tui.ts";
import { detailTarget, showDetail, type DetailTarget } from "./task-detail-tui.ts";

/** Key of the widget above the editor that lists the session's waves. */
const WAVES_WIDGET = "factory-waves";
/** Terminal rows the widget never takes by dragging: left to Pi's editor and transcript. */
const ROWS_LEFT_TO_PI = 8;
/** The tree input before any wave, plan agent or agent exists. */
const EMPTY_TREE_INPUT: TreeInput = { waves: [], ended: [], unknown: [], plans: [], maps: {}, planIdentities: {}, others: [], brainstorm: null, workspaces: [], window: LISTED_WINDOW, at: new Date(0).toISOString() };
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
  beforeAgentStart(event: BeforeAgentStartEvent, ctx: ExtensionContext): Promise<BeforeAgentStartEventResult | undefined>;
  /** The session got a task: no more notices, no widget. */
  end(): void;
  /** Resolves when the notifier's `stop` has: Pi waits, so a running look can give back the notices it claimed. */
  shutdown(): Promise<void>;
}

/** The supervisor session of `pi`; `scouts` is the extension's scout tracker. */
export function createSupervisorSession(pi: ExtensionAPI, scouts: ScoutTracker): SupervisorSession {
  // A coder has no scout: it reads its files and the map, and asks. A factory pi's scout is the role children's.
  if (!isFactoryPi()) registerScoutTool(pi, scouts);
  // A factory pi registers its role's map tools; a later task session's map tools replace this one by name.
  // The supervisor's `map_read` waits hidden until the user asks for the factory, like the `factory` tool.
  if (!isFactoryPi()) registerSupervisorMapRead(pi, "hidden");
  // Inside a factory pi this module is the coder kinds' variant: factory-agent.ts records their failures.
  if (!isFactoryPi()) recordToolFailures(pi, async () => ({ role: "supervisor", plan: null }));
  pi.registerCommand("factory-defaults", {
    description: "The repository's model tiers and the tier of each role, and where each comes from",
    handler: (_args, ctx) => defaultsCommand(ctx),
  });

  /**
   * The session's waves widget: the notifier's last look, the context of the session it shows in, what the user set
   * by mouse, and the timer that turns the marks of what is working.
   */
  const widget: { input: TreeInput; state: WidgetState; ctx: ExtensionContext | undefined; spin: ReturnType<typeof setInterval> | undefined } = {
    input: EMPTY_TREE_INPUT,
    state: initialWidgetState(),
    ctx: undefined,
    spin: undefined,
  };
  let notifier: Notifier | undefined;
  /** The engine session whose delivery record this process keeps; undefined outside the engine. */
  let engineSession: string | undefined;
  let built: { input: TreeInput; now: string; rows: Pick<WidgetView, "tree" | "agents"> } | undefined;

  /** The widget's tree and agents table, built again only for a new look or a new second. */
  const widgetRows = (): Pick<WidgetView, "tree" | "agents"> => {
    const { input } = widget;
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
    const { ctx } = widget;
    if (ctx === undefined) return;
    const rulings = cardsToRule(ctx.sessionManager.getBranch());
    const allLines = (canvas: WidgetCanvas) => widgetLines({ ...widgetRows(), rulings }, widget.state, canvas);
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
        void showDetail(ctx, target, targets).catch((error) => ctx.ui.notify(`factory: ${errorText(error)}`, "error"));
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

<<<<<<< 7abb0ca97e66861c0fe322ae7eaa724ebb9f1d1c
  const reportError = (error: unknown) => console.error(`factory notices: ${errorText(error)}`);

  const stopNotices = () => {
    notifier?.stop();
=======
  const end = () => {
    void notifier?.stop();
>>>>>>> cc1da16fef5ab2ff1b9f3251efc6d5b0b6f0a7f7
    notifier = undefined;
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
        await showDetail(ctx, detailTarget(rest)).catch((error) => ctx.ui.notify(`factory: ${errorText(error)}`, "error"));
        return;
      }
      widget.state = clicked(widget.state, { kind: "depth" });
      showWidget();
    },

    async sessionStart(ctx) {
      // Resolved before the old notifier stops: no await between its stop and the new one's start.
      const repo = await sessionRepo(ctx.cwd);
      const session = ctx.sessionManager.getSessionId();
      // Not awaited: it may start the tool server.
      takeOverDelivery(session, ctx.mode).catch(reportError);
      stopNotices();
      engineSession = ctx.mode === "rpc" ? session : undefined;
      widget.input = EMPTY_TREE_INPUT;
      widget.state = initialWidgetState();
      const isWidgetShown = ctx.mode === "tui";
      if (isWidgetShown) widget.ctx = ctx;
      notifier = startNotifier({
        origin: session,
        repo,
        lastTurnAt: lastAssistantTimestamp(ctx.sessionManager.getBranch()),
        send: (text, notice, startsTurn) => {
          // The whole notice is a transcript entry, never sent to the model; the hidden message carries the brief.
          pi.appendEntry(NOTICE_TYPE, { key: notice.key, card: notice.card, text: notice.text, brief: text });
          pi.sendMessage({ customType: NOTICE_TYPE, content: text, display: false, details: { key: notice.key, card: notice.card } }, { triggerTurn: startsTurn });
        },
        skipScout: (id) => scouts.waiting.has(id),
        onError: lookErrorReporter(ctx),
        // A session that gets its task stops this notifier (`end`).
        isTaskSession: () => false,
<<<<<<< 7abb0ca97e66861c0fe322ae7eaa724ebb9f1d1c
        onOpenWork: (hasOpenWork) => {
          if (engineSession === undefined) return;
          (hasOpenWork ? recordDelivery(engineSession) : dropDeliveryRecord(engineSession)).catch(reportError);
        },
        onWaves: (input) => {
          widget.input = input;
          showWidget();
        },
=======
        onWaves: isWidgetShown
          ? (input) => {
              widget.input = input;
              showWidget();
            }
          : undefined,
>>>>>>> cc1da16fef5ab2ff1b9f3251efc6d5b0b6f0a7f7
      });
      await registerBrainstormTools(pi, ctx.sessionManager.getSessionId());
    },

    // A decision taken in a turn settles a card: the count follows without waiting for the notifier's next look.
    async turnEnd(ctx) {
      showWidget();
      // The turn that called brainstorm.open ends before the next model request: its tools arrive here.
      await registerBrainstormTools(pi, ctx.sessionManager.getSessionId());
    },

    async beforeAgentStart(event, ctx) {
      if (event.messageType !== "user") return;
      const message = await brainstormDiffMessage(ctx.sessionManager.getSessionId(), ctx.sessionManager.getBranch());
      return message && { message };
    },

    async shutdown() {
      const stopped = notifier?.stop();
      notifier = undefined;
      clearInterval(widget.spin);
      widget.ctx = undefined;
      await stopped;
    },
  };
}
