/**
 * The workspaces namespace (contract `workspaces`): an outside agent's long-lived worktree, opened, read, synced,
 * landed, reviewed, renamed, given its commit message and released over the CLI and the supervisor's `factory` tool.
 * - Every call that acts on a workspace moves its `lastActiveAt` first. `get` and `list` write nothing themselves: open
 *   pages read again on every change under the factory home, so a read that writes would cause the next one
 * - A `landing` or `reviewing` record read by get or list has its job resumed first (`resumeWorkspaceJob`):
 *   that is how a job survives a restart
 * - The steps live in `src/workspace/`: the record and its open and release in `workspaces.ts`, one module per job
 */
import { bool, opt, str } from "@earendil-works/pi-schema";
import { ANSWER_VERSIONS, type WorkspacesListAnswer } from "../answers.ts";
import { short } from "../base/util.ts";
import { targetMoved } from "../central/central.ts";
import { CHANGELOG_FORMAT, COMMIT_BODY_MAX_CHARS, COMMIT_BODY_MAX_LINES, COMMIT_TITLE_MAX_CHARS } from "../task/commitmsg.ts";
import { workspaceCard, workspaceSyncCard, workspacesCard } from "../views/cards.ts";
import { resumeWorkspaceJob, startLand } from "../workspace/workspace-land.ts";
import { startReview } from "../workspace/workspace-review.ts";
import { syncWorkspace } from "../workspace/workspace-sync.ts";
import {
  findWorkspace,
  listWorkspaces,
  openWorkspace,
  releaseWorkspace,
  renameCentralBranch,
  storeChangelog,
  storeCommitMessage,
  updateWorkspace,
  workspaceView,
  type WorkspaceRecord,
  workspaceTargets,
} from "../workspace/workspaces.ts";
import { action, namespace, primaryOf, REPO } from "./action.ts";

const WORKSPACE_ID = str({ description: "The workspace id or a unique prefix of it" });
const OWNER = str({ description: "An opaque handle of the caller (e.g. a thread id); the factory never interprets it" });

/** The workspace `id` names, its `lastActiveAt` moved to now. */
async function touchWorkspace(id: string): Promise<WorkspaceRecord> {
  const { id: exactId } = await findWorkspace(id);
  return updateWorkspace(exactId, (record) => ({ ...record, lastActiveAt: new Date().toISOString() }));
}

export const WORKSPACES = namespace({
  name: "workspaces",
  toolBlurb:
    "A workspace is a long-lived worktree an outside agent works in: workspaces.sync brings its target in at the agent's turn boundary, workspaces.land lands it through the gates.",
  actions: {
    "workspaces.open": action({
      summary: "Open a workspace: a worktree on a branch forked from its target branch, in a pi-slot of its own",
      help: [
        "- `repo`: a path inside a repository registered with repos.add; `owner`: an opaque handle the factory only stores and filters by",
        "- `target`: the local branch it forks from and lands on (workspaces.targets lists them), default the repository's default branch. Landing on any other branch neither pushes nor runs `hooks.after_land`",
        "- `from`: a released workspace to go on with, on its branch (on a fresh one from it while another worktree has it checked out)",
        "- Answers the WorkspaceView in state open; its `path` is the worktree the outside agent works in",
        "- not_found: the repository is not registered or `from` unknown; refused: `from` is not released; busy: no free pi-slot within the machine's cap (open again later)",
      ].join("\n"),
      params: { repo: REPO, title: str({ description: "A short title of the workspace's work" }), owner: opt(OWNER), target: opt(str({ description: "The local branch to fork from and land on" })), from: opt(WORKSPACE_ID) },
      mutates: true,
      run: async (params, { cwd }) => {
        const repo = await primaryOf(params.repo, cwd);
        return workspaceView(await openWorkspace({ repo, title: params.title, owner: params.owner, target: params.target, from: params.from }));
      },
      view: (workspace) => workspaceCard(workspace, `workspace ${short(workspace.id)} opened`),
    }),
    "workspaces.targets": action({
      summary: "List the branches a workspace can fork from and land on",
      help: [
        "- `branches`: the local branches with a factory.yaml, the last committed first, without those of running tasks and workspaces",
        "- `current`: the branch the primary checkout is on, else the default branch; null when neither can be a target",
        "- not_found: the repository is not registered",
      ].join("\n"),
      params: { repo: REPO },
      mutates: false,
      run: async (params, { cwd }) => workspaceTargets(await primaryOf(params.repo, cwd)),
    }),
    "workspaces.get": action({
      summary: "Show one workspace",
      help: "- Answers its WorkspaceView; a land or review interrupted by a restart starts again first",
      params: { id: WORKSPACE_ID },
      mutates: true,
      run: async (params, { env }) => {
        const record = await findWorkspace(params.id);
        await resumeWorkspaceJob(record, env ?? process.env);
        return workspaceView(await findWorkspace(record.id));
      },
      view: (workspace) => workspaceCard(workspace, `workspace ${short(workspace.id)} ${workspace.state}`),
    }),
    "workspaces.list": action({
      summary: "List the workspaces that hold a worktree, all or a repository's or an owner's",
      help: [
        "- Answers `{version, workspaces}`: released and landed workspaces left out; `version` is workspaces.get's",
      ].join("\n"),
      params: { repo: opt(REPO), owner: opt(OWNER) },
      mutates: true,
      run: async (params, { cwd, env }): Promise<WorkspacesListAnswer> => {
        const repo = params.repo === undefined ? undefined : await primaryOf(params.repo, cwd);
        const records = await listWorkspaces({ repo, owner: params.owner });
        for (const record of records) await resumeWorkspaceJob(record, env ?? process.env);
        const workspaces = await Promise.all(records.map(async (record) => workspaceView(await findWorkspace(record.id))));
        return { version: ANSWER_VERSIONS["workspaces.get"], workspaces };
      },
      view: (answer) => workspacesCard(answer),
    }),
    "workspaces.sync": action({
      summary: "Merge the target's green commits into the workspace's central worktree",
      help: [
        "- Call it at the agent's turn boundary, never while its tool runs. A session with the factory's Pi extension is also synced without it: at its steps, and at rest once the target moved",
        "- A merge, never a rebase; uncommitted work kept; a file both sides changed holds conflict markers, listed in `conflict` (state conflict)",
        "- Answers `{merged, base, conflict, reinstalled}`: reinstalled, the package directories whose lockfile changed",
        "- Refused for a released or landing workspace",
      ].join("\n"),
      params: { id: WORKSPACE_ID },
      mutates: true,
      run: async (params, { env }) => syncWorkspace((await touchWorkspace(params.id)).id, env ?? process.env),
      view: (sync, params) => workspaceSyncCard(sync, params.id),
    }),
    "workspaces.targetMoved": action({
      summary: "Bring every worktree that lands on a branch up to it",
      help: [
        "- For a branch moved by anyone but the factory (a commit, a pull): its own landings and passed proofs do this by themselves",
        "- Runs in the background: plans, waves and resting workspaces get the green tip merged in; a tip without a proof gets one, whose passing end syncs them",
        "- Answers `{repo, target}`",
      ].join("\n"),
      params: { repo: REPO, target: str({ description: "The branch that moved" }) },
      mutates: true,
      run: async (params, { cwd, env }) => {
        const repo = await primaryOf(params.repo, cwd);
        await targetMoved(repo, params.target, env);
        return { repo, target: params.target };
      },
    }),
    "workspaces.land": action({
      summary: "Land the workspace's work on its target: gates for their repairs, commit, sync, blocking gates, one fast-forward, after_land, then release",
      help: [
        "- Answers the WorkspaceView in state landing at once; tasks.wait {workspaces} waits for the outcome in `lastLand`",
        "- Landed: state landed and the workspace released, `lastLand.detail` only when the branch stays with work edited meanwhile; uncommitted changes to protected paths refuse it; refused: state open again, the worktree as before but for the repairs of `gates`, `lastLand.reason` conflict, gates, empty, moved or failed with its detail",
        "- Commits the message workspaces.commitMessage stored; without one the committer writes it from the diff",
        "- `skipGates`: land at once, without any gate and ahead of the merge queue; merges at their gates bring the moved target in and run them again. A conflict still refuses",
        "- Refused unless the workspace is open; busy, with nothing changed: a session's turn runs in the worktree, the caller's own included. Try again once it ended",
        "- From state landing until the folder is freed no turn begins in the worktree: a run that starts there is ended. After a landing that failed turns begin again",
      ].join("\n"),
      params: { id: WORKSPACE_ID, skipGates: opt(bool({ description: "true: land at once without running any gate. Only when the user asked for it. Default: the gates decide" })) },
      mutates: true,
      run: async (params, { env }) => workspaceView(await startLand((await touchWorkspace(params.id)).id, env ?? process.env, { skipsGates: params.skipGates })),
      view: (workspace) => workspaceCard(workspace, `workspace ${short(workspace.id)} lands`),
    }),
    "workspaces.review": action({
      summary: "Have the factory reviewer judge the workspace's diff against its base",
      help: [
        "- Answers the WorkspaceView with review.state running at once; the verdict and findings appear in `review` (tasks.wait {workspaces})",
        "- `brief`: what the user wanted and which choices were deliberate; the reviewer reads it as intent, never as proof that the code is right, and `review.brief` keeps it. Absent or blank: the reviewer is told there is none",
        "- While the worktree and the target are as the last review approved them, no new one runs: the answer is the open workspace with that approval",
        "- Judges correctness and robustness, no UI: it opens no preview, the user checks that",
        "- Read-only: the reviewer never edits the worktree",
      ].join("\n"),
      params: { id: WORKSPACE_ID, brief: opt(str({ description: "What the user wanted and which choices were deliberate, for the reviewer" })) },
      mutates: true,
      run: async (params, { env }) => workspaceView(await startReview((await touchWorkspace(params.id)).id, params.brief, env ?? process.env)),
      view: (workspace) => workspaceCard(workspace, `workspace ${short(workspace.id)} ${workspace.state === "reviewing" ? "under review" : "is still approved"}`),
    }),
    "workspaces.rename": action({
      summary: "Rename the workspace's central branch so it says what the work is about",
      help: [
        "- `branch`: the new name, a valid branch name that does not exist yet; the worktree follows the rename",
        "- Answers the WorkspaceView with the new `branch`; the same name answers unchanged",
        "- Refused while it lands or is reviewed, and once it ended",
      ].join("\n"),
      params: { id: WORKSPACE_ID, branch: str({ description: "The new branch name" }) },
      mutates: true,
      run: async (params) => workspaceView(await renameCentralBranch((await touchWorkspace(params.id)).id, params.branch.trim())),
      view: (workspace) => workspaceCard(workspace, `workspace ${short(workspace.id)} renamed to ${workspace.branch}`),
    }),
    "workspaces.changelog": action({
      summary: "Store the changelog entry of the workspace's landing, or the thread that did the work and can write it",
      help: [
        "- Answers the WorkspaceView; a later call replaces what it passes, a refused landing keeps it",
        "- What the landing still misses, message or entry, `thread` is asked for outside its conversation while its context is cached; else the committer writes it from the diff",
        "- The entry is recorded only when the workspace lands on the repository's default branch",
        "- Refused while it lands and once it ended; invalid: an empty or overlong entry, neither `text` nor `thread`",
      ].join("\n"),
      params: { id: WORKSPACE_ID, text: opt(str({ description: `The entry, as markdown:\n${CHANGELOG_FORMAT}` })), thread: opt(str({ description: "The engine thread that did the work" })) },
      mutates: true,
      run: async (params) => workspaceView(await storeChangelog((await touchWorkspace(params.id)).id, params)),
      view: (workspace) => workspaceCard(workspace, `workspace ${short(workspace.id)} has its changelog entry`),
    }),
    "workspaces.commitMessage": action({
      summary: "Store the commit message the user agreed to: the workspace's landing commits exactly it",
      help: [
        "- `message`: the title on the first line, then optionally a blank line and the body; any wording, no conventional commit title needed",
        "- Answers the WorkspaceView with `commitMessage`; a later call replaces it, a refused landing keeps it",
        `- invalid: no title, no blank line before the body, a control character but the newline, a title over ${COMMIT_TITLE_MAX_CHARS} characters, a body over ${COMMIT_BODY_MAX_LINES} lines or ${COMMIT_BODY_MAX_CHARS} characters`,
        "- Refused while it lands and once it ended",
      ].join("\n"),
      params: { id: WORKSPACE_ID, message: str({ description: "The commit message: title, then optionally a blank line and the body" }) },
      mutates: true,
      run: async (params) => workspaceView(await storeCommitMessage((await touchWorkspace(params.id)).id, params.message)),
      view: (workspace) => workspaceCard(workspace, `workspace ${short(workspace.id)} has its commit message`),
    }),
    "workspaces.release": action({
      summary: "Release a workspace: its open work committed to its branch, its pi-slot freed",
      help: [
        "- The branch is kept while it holds commits its target lacks; idempotent: a released workspace answers the same",
        "- Answers the WorkspaceView in state released (landed for one that landed), path null",
        "- Refused while it lands; busy, with nothing changed: a session's turn runs in the worktree, the caller's own included. Try again once it ended",
      ].join("\n"),
      params: { id: WORKSPACE_ID },
      mutates: true,
      run: async (params) => workspaceView(await releaseWorkspace((await touchWorkspace(params.id)).id)),
      view: (workspace) => workspaceCard(workspace, `workspace ${short(workspace.id)} ${workspace.state}`),
    }),
  },
});
