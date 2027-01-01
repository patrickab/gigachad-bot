/**
 * The brainstorm namespace: the views' access to the repository's brainstorm (`brainstorm.ts`) as the human role
 * `user`, and the notice of a plan's ended architect turn.
 * - `brainstorm.get` reads every log and their relation graph, `brainstorm.details` what its slim answer leaves out, `brainstorm.call` runs one of the user's generated tools
 *   as the calling session (its records belong to that session) through `Log.perform` (`performUserCall`, `plan-approval.ts`), which then runs the approval of a written plan or
 *   specification; links it changed take effect in the same call (`withLinksChanged`, `link-changes.ts`)
 * - `brainstorm.get`, `brainstorm.details` and `brainstorm.call` have no view: an agent is never offered them; the call writes under the user's name
 * - `brainstorm.call` loads the approval's modules itself: `brainstorm.get` starts a process each time and needs none of them
 * - `brainstorm.open` marks the calling session as a factory session of the repository's brainstorm (creating the store);
 *   it has a view, so the supervisor's `factory` tool offers it
 */
import { arr, bool, num, oneOf, opt, str } from "harness-bridge/schema";
import { action, namespace, primaryOf, REPO } from "./action.ts";
import { ANSWER_VERSIONS, BRAINSTORM_RECORDS, type BrainstormAnswer, type BrainstormDetails, type BrainstormSlimAnswer, type PlanView } from "../answers.ts";
import { lookBrainstorm, markBrainstormSession, recordDataSchema, requireBrainstorm, USER_OPS, type Brainstorm } from "../plan/brainstorm.ts";
import { lineNotice, notice } from "../views/cards.ts";
import { card } from "../base/card.ts";
import type { Notice } from "../notify/notify.ts";
import { FactoryError } from "../base/util.ts";
import { brainstormAnswer } from "../views/brainstorm-answer.ts";
import { planDetails, slimAnswer } from "../views/brainstorm-settled.ts";

async function brainstormOf(repoParam: string | undefined, cwd: string | undefined): Promise<Brainstorm> {
  return requireBrainstorm(await primaryOf(repoParam as string, cwd));
}

/**
 * The notice of a plan's ended latest architect turn, to the session it ran for; none while it runs. A done turn's one
 * line grows by its proposals and goal conflicts, whole; a conflict needs an answer, as the owner decides it.
 */
function architectNotice(view: PlanView): Notice[] {
  const turn = view.architect?.turns.at(-1);
  if (turn === undefined || turn.origin === null || turn.state === "running") return [];
  const key = `architect:${view.plan}:${turn.id}`;
  if (turn.state === "done") {
    const title = `the architect of ${view.plan} wrote the contracts`;
    const contractRows = turn.specifications.map(({ specification, provides, consumes }) => ({ label: specification, text: `provides ${provides.join(", ") || "none"} · consumes ${consumes.join(", ") || "none"}` }));
    const contracts = contractRows.length > 0 ? { rows: contractRows } : {};
    const { proposals, goalConflicts } = turn;
    if (proposals.length === 0 && goalConflicts.length === 0) return [lineNotice(key, turn.origin, title, () => card("action", "quiet", title, contracts))];

    const needsAnswer = goalConflicts.length > 0;
    const text = [
      ...proposals.map((proposal) => `proposal: ${proposal}`),
      ...goalConflicts.map(({ goals, conflict }) => `goal conflict (${goals.join(", ")}): ${conflict}`),
      ...(needsAnswer ? ["The owner decides a goal conflict: put it to the owner."] : []),
    ].join("\n");
    return [{ ...notice(key, turn.origin, title, () => card("action", needsAnswer ? "attention" : "quiet", title, { ...contracts, text }), { withText: true }), needsAnswer }];
  }
  const title = `the architect of ${view.plan} ${turn.state}`;
  const next = { label: "next", text: "write the plan record or one of its specifications (brainstorm) to retry" };
  const error = turn.error ?? "the runner ended during the turn";
  return [{ ...notice(key, turn.origin, title, () => card("action", "attention", title, { text: error, rows: [next] }), { withText: true }), needsAnswer: true }];
}

const OPENED_TEXT = [
  "The brainstorm is open for this session.",
  "Its one tool `brainstorm` ({record, op, id?, based_on_seq?, reason?, data?}) arrives with the next turn.",
  "Every user turn brings the brainstorm's changes since the last.",
].join(" ");


export const BRAINSTORM = namespace({
  name: "brainstorm",
  actions: {
    "brainstorm.get": action({
      summary: "Read the repository's brainstorm as the user sees it",
      help: [
        "- Answers `{version, repo, store, logs, graph, work}`; `version`: the answer's shape version, raised on a break (absent counts as 1):",
        "  - `logs`: per record (idea, question, decision, plan, specification, point, feedback) its last `seq` and live `items`, highest priority first",
        "  - `graph`: `{nodes: {kind, id, title, state, status, cost, from, missing}[], roots}`: records, plus the waves and tasks of the plans they reached",
        "    - `status`: a question's `open` or `answered` (while a live decision closes it); a parked plan's `parked`; any other plan's from its stores (`factory_plans`): `planned` names none, `landed` all landed, else `building`; else derived for the node's subtree: `parked`, `open`, `decided`, `planned`, `building` or `landed`",
        "    - `state`: a wave's stage, a task's state, an agent's status; null for a record. `missing`: linked ids that name no node",
        "  - `work`: `{nodes: {kind, id, title, state, why, progress, parent, after, actions}[]}`: the plans, their waves and those waves' tasks as work to follow; ids as in `graph`",
        "    - `state`: `draft` (a plan not approved), `parked` (such a plan set aside), `waiting` (goes on by itself once the `after` that hold it back are fulfilled), `ready`, `running`, `done`, `cancelled` or `stuck` (does not go on by itself); `why`: what it waits for or needs",
        "    - `after`: `{id, reason, fulfilled}[]`, what it waits for: of a task tasks of its wave; of a wave the waves its goals link to, also of other plans; of a plan the plans its goals link to, before it can land. `fulfilled`: it no longer holds back the next step",
        "    - `actions`: what `brainstorm.call` takes for the plan now: `approve`, `withdraw`, `park`, `unpark` (an edit of `parked`)",
        "- With `foldEnded` it leaves out what hangs under ended plans (`work` state `done` or `cancelled`), which `brainstorm.details` answers: their waves, tasks, agents, points and feedback. Their specifications stay whole",
        "  - With `foldSpecificationTexts` too, those specifications come without the fields `today`, `requirements` and `constraints`, which `brainstorm.details` answers; without `foldEnded` it changes nothing",
        "  - A wave or task that a node outside its plan's part names in `after` stays in `work`, with its wave",
        "  - `settledPlans` comes with it: per ended plan `{key, span, tasksDone, tasksTotal, openPoints, tokens, cost}`; `key` changes whenever what was left out under the plan does",
        "- Refused (`not_found`) when the repository has no brainstorm store",
      ].join("\n"),
      params: {
        repo: REPO,
        foldEnded: opt(bool({ description: "true: without what hangs under ended plans" })),
        foldSpecificationTexts: opt(bool({ description: "true, beside foldEnded: also without the long texts of ended plans' specifications" })),
      },
      mutates: false,
      run: async ({ repo, foldEnded, foldSpecificationTexts }, { cwd }): Promise<BrainstormAnswer | BrainstormSlimAnswer> => {
        const answer = await brainstormAnswer(await lookBrainstorm(await brainstormOf(repo, cwd)));
        return foldEnded ? slimAnswer(answer, { foldSpecificationTexts }) : answer;
      },
    }),
    "brainstorm.details": action({
      summary: "Read what `brainstorm.get` with `foldEnded` leaves out under ended plans",
      help: [
        "- Answers `{version, plans}`, by the ids asked for; an id that is unknown, or no ended plan, is left out",
        "  - `plans`: per ended plan `{key, part: {graphNodes, workNodes, points, feedback, specifications}}`, each list in the order of the whole `brainstorm.get`, the specifications as whole items; `key` as in its `settledPlans`",
        "- Refused (`not_found`) when the repository has no brainstorm store",
      ].join("\n"),
      params: {
        repo: REPO,
        plans: arr(str(), { description: "Record ids of ended plans, `plan-<n>`" }),
      },
      mutates: false,
      run: async ({ repo, plans }, { cwd }): Promise<BrainstormDetails> => {
        const answer = await brainstormAnswer(await lookBrainstorm(await brainstormOf(repo, cwd)));
        return {
          version: ANSWER_VERSIONS["brainstorm.details"],
          plans: planDetails(answer, plans),
        };
      },
    }),
    "brainstorm.call": action({
      summary: "Add, edit or purge one item of the repository's brainstorm as the user",
      help: [
        "- `id` is the brainstorm item id `<record>-<n>` (e.g. `idea-3`), not a task, wave or scout",
        "- Ops: `add` takes `data`; `edit` takes `id`, `based_on_seq` (the item's seq you last saw) and `data` (only the fields to change); `purge` takes `id`",
        "- `purge` deletes every line of the item from its log, leaving only a purge line: no data of it stays, its id is not reused. A plan's specifications go with it, except those another plan's goal links to",
        "- `reason`: optional on every op, stored on the log line",
        "- Runs as the calling session (`origin`): an added record belongs to it, an edit makes it the owner of a record without one; only the owner's turn diffs show a record's changes",
        "- `data` fields per record (every record also has `from`: an array of ids `<record>-<n>` of live items of any of the seven records it comes from; `priority`: a number, higher first, default 0):",
        "  - idea: `title` (one line), `text`, `parked` (`yes` or `no`), `priority`",
        "  - question: `title`, `text`; it is answered while a live decision's `from` names it",
        "  - decision: `title`, `text`, `priority`; answers the questions its `from` names",
        "  - plan: `plan_name` (its store name after `<repository's dir name>/`), `approved` `yes` or `no`, `architect` `yes` (the architect writes the contracts between its specifications before their waves start) or `no` (default), `priority`; `parked` `yes` sets an unapproved plan aside, so it no longer waits for the owner, `no` (default) takes it up again; `commit_title` (one line) and `commit_body` (2 to 5 sentences): the message of the commit that lands the plan, given together",
        "    - A plan's architect hands its message over; without an architect, or when the plan changed since, its supervisor writes it here, also once the plan started. The last write holds. The plan does not land without one, and lands by itself after it was written",
        "  - specification: `plan_name`, `title` (a conventional commit title: its wave's), `repo` (absolute path; empty: this one), `today`, `requirements`, `constraints` (each an array of single-line strings, e.g. `[\"first line\", \"second line\"]`), `priority`; `after`: its links, the goals (specifications) whose result it needs, also of other plans, an array of `<specification id>` or `<specification id>: <reason>` lines, each goal once; an edit replaces the whole list. Its `from` is origin only and orders nothing",
        "  - point: an open point of a plan's merged wave, written by the factory: `key`, `kind`, `state` (`open`, `closed`, `dropped`), `text`, `file`, `line`, `waveId`, `wave`, `task`, `why`; `from` is its plan record",
        "  - feedback: no new ones, agents report findings; what cost an agent of a plan's wave runtime or context: `kind`, `what`, `cost`, `suggestion`, `task`, `wave`; `from` is its plan record",
        "- Approving a plan (`approved` `yes`) starts it in this call, whatever its goals link to: a plan waits for no other plan, its waves wait for the goals they link to. `approved` `no` withdraws the approval of a plan whose start was refused",
        "  - The approval stores the branch the plan starts from and lands on in this repository as the plan's `target`, which no op may set: the one the calling session's workspace lands on, else the one checked out; approving again before the start stores it anew. In another repository it is the branch checked out at the start",
        "- Another `plan_name` for a plan that has not started renames it and moves all its specifications to that name in the same write: do not edit them yourself. While a started plan has the old name too, the specifications stay with that one",
        "- After a write of a plan or specification its approved plan starts, or goes on starting: a plan store per repository of its specifications and a wave per specification; only one that links to a goal of another repository gets its wave once that goal's merged",
        "- What a link holds back, inside a plan and across plans alike: the wave starts once the linked goal's wave is built (all its tasks merged into its branch), merges once that one merged, and the plan lands once its target holds the linked goals of other plans. A linked goal of another repository must have merged for each of these",
        "  - A linked goal without a wave, with a cancelled one or deleted holds back too: the wave keeps its work and waits; for a cancelled or deleted one its supervisor is told once",
        "  - Changed links take effect in this call: waves and landings that nothing holds back any more go on. A wave that has started works on under a new link; it merges once that is fulfilled",
        "  - A link removed from a wave that has merged into its plan takes no code back: what it took from the other plan's wave lands with its own plan; `notes` and a note to the wave's supervisor say so",
        "  - A newly declared wave gets one quiet plan note naming the specifications of its plan and repository that have a wave but no path of links to or from its own (direct or through others): their waves may change the same code side by side, and a link in `after` orders them",
        "- After a write the waves of edited specifications get the new goal and title (`waves.update`); a started wave's orchestrator takes it as a goal change",
        "- Answers `{item, started, notes}`: the item after the op (`null` after purge); `started`: `{declared: wave tags, updated: tags of waves whose goal changed, waiting: specification ids}` after a plan or specification write; null after any other write. `notes`: one sentence per removed link whose code still lands with the plan",
        "- Refused:",
        "  - an unknown record or op, `edit`/`purge` without `id`, `edit` without `based_on_seq`, a field the record does not have",
        "  - a field value of the wrong format (e.g. one string for a lines field): the message names the field and one valid call",
        "  - a `commit_title` or `commit_body` no commit may carry, or one of them while the other is empty: nothing is written, the message names each fault",
        "  - a ref or `from` id that names no live item of its log",
        "  - a call without a calling session; an edit or purge of a record of another brainstorm session, except the purge of an idea or a plan or an edit of its `parked` alone (the record keeps its session)",
        "  - `parked` `yes` on an approved plan (withdraw the approval first) or a started one (`plans.stop` first), and `approved` `yes` on a parked plan (unpark it first): nothing is written",
        "  - a stale edit (the item changed after `based_on_seq`): nothing is written, the message shows the item's changes since",
        "  - an edit of a specification whose wave reviews, merges or merged: nothing is written; add a new specification for the change. Its `after` alone stays editable until its plan has landed",
        "  - a specification's `after` or `plan_name`, or the rename of a plan, that leaves a malformed line, a goal named twice, the goal itself, an id of no live specification, or a loop of goals or of plans waiting for each other: nothing is written. So a goal that links to a deleted goal cannot be moved, nor its plan renamed, until that link is removed",
        "  - another `plan_name` for a specification that has a wave, unless that wave is cancelled: nothing is written",
        "  - a plan's `after`, which older plans linked by: links stand on the specifications",
        "  - `approved` `no` or another `plan_name` on a plan that has started (its `factory_plans` names a store): nothing is written",
        "  - another `plan_name` that a started plan already has: nothing is written",
        "  - `purge` of a plan that has started and is still running or stuck; a landed, cancelled or stopped (`plans.stop`) one can be deleted",
        "  - after the write, when the approved plan cannot start: no specification, an open question on its ideas, a link to no live record, a title that is no conventional commit title, goals that wait for each other, a repository that is no git repository, a reserved plan name, a foreign store or a branch of that name, or no committed factory.yaml on the branch the plan lands on; the item stays written",
      ].join("\n"),
      params: {
        repo: REPO,
        record: oneOf(BRAINSTORM_RECORDS),
        op: oneOf(USER_OPS),
        id: opt(str({ description: "The brainstorm item id `<record>-<n>` (edit, purge)" })),
        based_on_seq: opt(num({ description: "The item's seq you last saw (edit)" })),
        data: opt(recordDataSchema("The record's field values (add; edit: only those to change); lines fields (`today`, `requirements`, `constraints`, `from`, `after`) are arrays of single-line strings")),
        reason: opt(str({ description: "Why the change is made, stored on the log line" })),
      },
      mutates: true,
      run: async (params, { cwd, origin, env }) => {
        if (!origin) throw new FactoryError("invalid", "brainstorm.call needs the calling session (origin): every record belongs to the brainstorm session it is written from");
        const { repo } = await brainstormOf(params.repo, cwd);
        const { record, op, id, based_on_seq, data, reason } = params;
        const { sessionBrainstorm } = await import("./brainstorm-session.ts");
        const { withLinksChanged } = await import("../plan/link-changes.ts");
        const { performUserCall } = await import("../plan/plan-approval.ts");
        const brainstorm = sessionBrainstorm(repo, origin);
        const context = { origin, env };
        const write = () => performUserCall(brainstorm, record, { op, id, based_on_seq, data, reason }, context);
        const { answer, notes } = await withLinksChanged(brainstorm, context, write);
        return { ...answer, notes };
      },
    }),
    "brainstorm.open": action({
      summary: "Open the repository's brainstorm for this session",
      help: [
        "- Creates the brainstorm store when missing and marks the calling session as a brainstorm session: it gets the `brainstorm` tool with its next turn and each user turn the brainstorm's changes",
        "- Answers `{repo, store, seqs}`: `seqs` the last seq per record",
        "- Refused without a calling session",
      ].join("\n"),
      params: { repo: REPO },
      mutates: true,
      run: async ({ repo: repoParam }, { cwd, origin }) => {
        if (!origin) throw new FactoryError("invalid", "brainstorm.open needs the calling session");
        return markBrainstormSession(origin, await primaryOf(repoParam as string, cwd));
      },
      view: (result) =>
        card("brainstorm", "quiet", "brainstorm open", {
          rows: [
            { label: "store", text: result.store },
            { label: "seqs", text: Object.entries(result.seqs).map(([name, seq]) => `${name} ${seq}`).join(", ") },
          ],
          text: OPENED_TEXT,
        }),
    }),
  },
  notices: (items) => (items as readonly PlanView[]).flatMap(architectNotice),
});
