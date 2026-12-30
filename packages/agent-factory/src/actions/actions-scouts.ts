/**
 * The scouts namespace: `scouts.start` and `scouts.get` over the scout domain (`scouts.ts`), and the notice of an ended scout.
 * - The supervisor's notice carries only the report's head (RESULT, ANSWERS; section names from `prompts.ts`, MEMORY among the later ones),
 *   a report in a form of its caller's whole; `scouts.get` and a waited `scouts.start` answer the whole report
 * - `wait` on either action is the same wait (`waitForScout`): one process holds it until the scout ended. An ended scout's
 *   report answered to the session that started it claims its notice (`claimWaitedNotice`), so it is not delivered again
 * - `scouts.start` finds the scout's caller, plan and wave overrides (`scoutCallerOf`, `wave/scout-caller.ts`) and hands them to `sendScout`
 * - A call names its type of agent; the entry of `SUBAGENTS` (`agents/subagents.ts`) says what else the type takes, checked by `subagentParams`
 * - A scout starts no scout: its id is in `AGENT_VALUE.scoutId`, where the command line puts it for a scout on Pi (`cli.ts`)
 */
import { bool, opt, str } from "harness-bridge/schema";
import { action, namespace, primaryOf, repoPath, type ActionContext } from "./action.ts";
import { FINAL_SCOUT_STATES } from "../answers.ts";
import type { FactoryCard } from "../base/card.ts";
import { notice, scoutCard, scoutEndTitle } from "../views/cards.ts";
import { requireReads } from "../agents/reads.ts";
import { claimNotices } from "../notify/notified.ts";
import { scoutNoticeKey, type Notice } from "../notify/notify.ts";
import { SCOUT_MEMORY_SECTION, SCOUT_REPORT_HEAD_COUNT, SCOUT_REPORT_SECTIONS } from "../agents/prompts.ts";
import { describeSubagentsOrFault, SUBAGENT_START_PARAMS } from "../agents/subagents.ts";
import { realPath, scoutDirOf, scoutView, sendScout, subagentParams, waitForScout, type ScoutView } from "../agents/scouts.ts";
import { scoutCallerOf } from "../wave/scout-caller.ts";
import { FactoryError, nonEmpty, short } from "../base/util.ts";
import { AGENT_VALUE } from "../base/agent-values.ts";

function startTitle({ scout, timedOut, joined }: { scout: ScoutView; timedOut: boolean; joined: boolean }): string {
  const id = short(scout.id);
  const outcome = scout.report !== null ? `scout ${id} reported` : timedOut ? `scout ${id}: the wait ended before the report` : `started scout ${id}`;
  if (!joined) return outcome;
  const starter = scout.caller.id === null ? scout.caller.kind : `${scout.caller.kind} ${short(scout.caller.id)}`;
  return `joined scout ${id}: it runs already, started by ${starter}; your questions are not asked, it answers its own below${scout.report !== null || timedOut ? ` (${outcome})` : ""}`;
}

/** The scout's card; a start also names the paths of its `reads` that do not exist. */
function startCard(result: { scout: ScoutView; timedOut: boolean; joined: boolean; newPaths: string[] }): FactoryCard {
  const card = scoutCard(result.scout, startTitle(result));
  if (result.newPaths.length === 0) return card;
  const newPathsRow = { label: "new paths", text: `${result.newPaths.join(", ")}: do not exist yet, counted as new` };
  return { ...card, rows: [...(card.rows ?? []), newPathsRow] };
}

const sectionNames = (sections: readonly { name: string }[]) => new Set(sections.map(({ name }) => name));
/** A section name as a model may write it: bare, or with markdown heading or emphasis marks. */
const sectionNameOf = (line: string): string => line.trim().replace(/^[#*\s]+|[*\s:]+$/g, "");
const HEAD_SECTIONS = sectionNames(SCOUT_REPORT_SECTIONS.slice(0, SCOUT_REPORT_HEAD_COUNT));
const LATER_SECTIONS = sectionNames([...SCOUT_REPORT_SECTIONS.slice(SCOUT_REPORT_HEAD_COUNT), { name: SCOUT_MEMORY_SECTION }]);

/** The report up to its first later section (RESULT, ANSWERS); whole when no head section comes before one. */
function reportHead(report: string): string {
  const lines = report.split("\n");
  const firstLater = lines.findIndex((line) => LATER_SECTIONS.has(sectionNameOf(line)));
  if (firstLater === -1) return report;
  const hasHead = lines.slice(0, firstLater).some((line) => HEAD_SECTIONS.has(sectionNameOf(line)));
  return hasHead ? lines.slice(0, firstLater).join("\n").trimEnd() : report;
}

/** The supervisor's notice of an ended scout: the report as text, one with the usual sections cut to its head; its `report` row names the file. */
function scoutNotice(scout: ScoutView): Notice | null {
  if (scout.caller.kind !== "session" || scout.caller.id === null) return null;
  const ended = FINAL_SCOUT_STATES.includes(scout.state);
  if (!ended && !scout.interrupted) return null;
  const title = scoutEndTitle(scout);
  // A form of the caller's has no later sections: a line of it that reads like one is part of the answer.
  const isCut = scout.report !== null && scout.form === undefined;
  const shown = isCut ? { ...scout, report: reportHead(scout.report!) } : scout;
  // The report shown is the answer the supervisor started the scout for: it reaches the model whole.
  return notice(scoutNoticeKey(scout.id), scout.caller.id, title, () => scoutCard(shown, title), { withText: true });
}

/** Claims the notice of a waited scout when the call answers its report to the session the notice is for. */
async function claimWaitedNotice(scout: ScoutView, { origin, signal }: ActionContext): Promise<void> {
  const dueNotice = scoutNotice(scout);
  if (dueNotice === null || dueNotice.origin !== origin || signal?.aborted) return;
  await claimNotices([dueNotice]);
}

export const SCOUTS = namespace({
  name: "scouts",
  actions: {
    "scouts.start": action({
      summary: "Send a read-only agent (a scout) that does one task and returns one report",
      help: () => [
        describeSubagentsOrFault(),
        "Rules:",
        "- It runs in the caller's working directory (or `params.repo`) on the `tier` you give, else on that of its type's role: small by default",
        "- The supervisor's notice of a scout carries RESULT and ANSWERS, the report file the rest; a report in its `params.form` it carries whole",
        "- At most four scouts of one caller run at once; more queue",
        "- A task an agent of the same repository and type is already working on is joined, whoever started it: the answer is that agent, and your `params.questions` are not asked",
        "- `params.wait: true`: answers once the scout reported, after 15 minutes at the latest with what it wrote so far; else answers at once and the scout reports back when done",
        "- `answer`: the agent also hands over a value of that contract, answered as `scout.answer`; a running agent is joined only when it was asked for the same",
        "- Answers `{scout, timedOut, joined, newPaths}`: `scout` with id, state, report and answer (once done), the map entries it wrote (directories and files) and `contextHandle`; `newPaths`: those of `params.reads` that do not exist, which count as new",
        "- Refused: invalid for an unknown type or answer, an empty task, a parameter the type does not take or a wrong value of one, a blank or repeated path in `params.reads`; refused when a scout starts a scout, or when the directory has no commit",
      ].join("\n"),
      params: {
        ...SUBAGENT_START_PARAMS,
        answer: opt(str({ description: "The name of a contract in AGENT_CONTRACTS: the agent hands over a value of its schema beside the report" })),
      },
      mutates: true,
      run: async ({ type, tier, answer, ...call }, context) => {
        const { cwd, env, origin, signal } = context;
        if (process.env[AGENT_VALUE.scoutId] !== undefined) throw new FactoryError("refused", "a scout starts no scout");
        const task = nonEmpty(call.task)?.trim();
        if (task === undefined) throw new FactoryError("invalid", "scouts.start: task must be a text that is not empty");
        const { wait, repo: givenRepo, reads = [], ...otherParams } = subagentParams(type, call.params);
        requireReads(reads, "params.reads");
        const params = reads.length === 0 ? otherParams : { ...otherParams, reads };
        const dir = realPath(givenRepo === undefined ? (cwd ?? process.cwd()) : repoPath(givenRepo, cwd));
        const { caller, plan, waveOverrides } = await scoutCallerOf(dir, origin);
        const repo = await primaryOf(dir, undefined);
        const sent = await sendScout({ type, task, params, answer, caller, plan, repo, waveOverrides, dir, tier }, env);
        const { joined, newPaths } = sent;
        if (wait !== true) return { scout: await scoutView(sent.dir), timedOut: false, joined, newPaths };
        const waited = await waitForScout(sent.dir, signal);
        await claimWaitedNotice(waited.scout, context);
        return { ...waited, joined, newPaths };
      },
      view: startCard,
    }),
    "scouts.get": action({
      summary: "One scout with its state and report",
      help: [
        "- Answers `{scout}`: caller, concern, questions, state, usage, report (once done), `answer` (the value of the contract named as `answer` at the start, else null), the map entries it wrote (directories and files), `contextHandle` for contexts.get",
        "- `wait: true`: answers once the scout ended or was interrupted, after 15 minutes at the latest with what it wrote so far; else answers at once",
      ].join("\n"),
      params: {
        id: str({ description: "The scout's id or a unique prefix of it" }),
        wait: opt(bool({ description: "true: answer once the scout ended (15 minutes at the latest); default: answer at once" })),
      },
      mutates: false,
      run: async (params, context) => {
        const dir = await scoutDirOf(params.id);
        if (params.wait !== true) return { scout: await scoutView(dir) };
        const { scout } = await waitForScout(dir, context.signal);
        await claimWaitedNotice(scout, context);
        return { scout };
      },
      view: (result) => scoutCard(result.scout, `scout ${short(result.scout.id)}`),
    }),
  },
  notices: (items) => (items as readonly ScoutView[]).flatMap((scout) => scoutNotice(scout) ?? []),
});
