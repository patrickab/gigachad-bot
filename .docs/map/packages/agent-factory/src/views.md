# `packages/agent-factory/src/views`

Turns the factory's recorded state into what people and agents see: answers, cards, the work tree and agents table.

The Pi terminal panel, the chat bot and the agents themselves all report on the same factory work; building the work tree, the agents table and the cards of tasks, waves and scouts here once keeps them in agreement, so a surface does not have to derive them itself. The factory's commands, its notices to supervising sessions and its Pi connection call in here. A card is the structured summary of one thing or event, such as a task, a wave (a group of tasks built, reviewed and merged together) or a workspace.

For the overview of work, `tree-input.ts` first reads the records of waves, plans, tasks, scouts and workspaces, `view-rows.ts` turns them into nested rows and a table of raw numbers without any I/O, and `session-widget.ts` lays these out as the panel's lines. The wave listing in `wave-answers.ts` reads its listed waves itself and passes them through the same input and rows; it joins in the brainstorm answer when it lists for a session that has a brainstorm and is not asked to be brief, and a caller that names parts of the listing gets only those, the others not computed. Cards take a separate path: `cards.ts` builds those of tasks, waves, scouts, gate proofs and workspaces and `plan-card.ts` that of a plan's landing, while many commands and some notices fill the shared card model of the base layer themselves. `cards.ts` derives the agent's text from a card, in which `agent-view.ts` shortens full uuids and replaces absolute paths; a path under a home stays readable as `~/…`, and `repos.*` answers, the log and report files a card names and the file a notice points to keep their other paths and whole uuids. The surface holds the panel's state; `view-rows.ts` keeps only the brainstorm's built row for as long as the input it came from lives. A card that cannot be built becomes a quiet one with a fallback title instead of failing the action.

## Boundaries

- Cards, rows, panel layout, detail pages and text cleaning do no I/O: records are read only by the tree input and the answer and plan card builders
- Cards never import Pi: the terminal and the chat bot both render them
- The Pi panel computes no rows itself: it adds colours, formatting, the animation frame and stored panel state. Surfaces draw the factory's cards as given, but the card of a brainstorm's changes is built by Pi and by the chat bot, each in its own way

## Where to change

- Show a new kind of work or a new number in both the wave listing and the Pi panel: `packages/agent-factory/src/views/session-widget.ts`, `packages/agent-factory/src/views/tree-input.ts`, `packages/agent-factory/src/views/view-rows.ts`
- Change what a notice tells the supervising session, or how much of it reaches the agent's context: `packages/agent-factory/src/views/cards.ts`
- Change the hint an agent gets after a failed factory call: `packages/agent-factory/src/views/agent-view.ts`
- Change which notices count as waiting for the user's ruling: `packages/agent-factory/src/views/session-widget.ts`
- Add, remove or retype a field of a published answer, with its sample and shape check: `packages/agent-factory/src/views/brainstorm-answer.ts`, `packages/agent-factory/src/views/plan-answer.ts`, `packages/agent-factory/src/views/view-fixtures.ts`, `packages/agent-factory/src/views/wave-answers.ts`

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                                      | Description |
| --------------------------------------------------------- | --- |
| [`agent-view.ts`](views/agent-view.ts.md)                 | Cleans paths and long ids out of text shown to agents and words factory errors with a way out. |
| [`brainstorm-answer.ts`](views/brainstorm-answer.ts.md)   | Builds the brainstorm answer: its records, what each led to as a graph, and the state of its plans, waves and tasks. |
| [`brainstorm-settled.ts`](views/brainstorm-settled.ts.md) | Splits the settled part off a `brainstorm.get` answer, so that a reader who polls gets it once: the waves, tasks,… |
| [`cards.ts`](views/cards.ts.md)                           | Builds the cards of tasks, waves and other factory events, and the text and notices an agent reads from them. |
| [`plan-answer.ts`](views/plan-answer.ts.md)               | Builds the answer to "show me this plan": where it stands, its waves, tasks and what each specification cost. |
| [`plan-card.ts`](views/plan-card.ts.md)                   | Builds the short card that tells the supervisor a plan has landed on its target branch. |
| [`session-widget.ts`](views/session-widget.ts.md)         | Lays out the factory panel above the Pi editor: tree of work, agents table, clicks, sorting and scrolling. |
| [`task-detail.ts`](views/task-detail.ts.md)               | Writes the readable markdown page of one task, or of a wave's orchestrator or reviewer, or a plan's architect. |
| [`tree-input.ts`](views/tree-input.ts.md)                 | Gathers from the factory's state everything the work tree and agents table show, and what notifications judge. |
| [`view-fixtures.ts`](views/view-fixtures.ts.md)           | Ready-made example data for the factory's tests, and the sample answers that guard its published answer format. |
| [`view-rows.ts`](views/view-rows.ts.md)                   | Turns the factory's state into the work tree (now, plans, history) and agents table of the wave listing and Pi panel. |
| [`wave-answers.ts`](views/wave-answers.ts.md)             | Builds the answers to "list the waves" and "show this wave", with plans, agents, tree and brainstorm joined in. |

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/base/`](base.md)
- [`packages/agent-factory/src/central-worktree/`](central-worktree.md)
- [`packages/agent-factory/src/notify/`](notify.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/stats/`](stats.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/wave/`](wave.md)
- [`packages/agent-factory/src/wave-graph/`](wave-graph.md)
- [`packages/agent-factory/src/workspace/`](workspace.md)

## Imported by

- [`packages/agent-factory/scripts/`](../scripts.md)
- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/notify/`](notify.md)
- [`packages/agent-factory/src/pi/`](pi.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/stats/`](stats.md)
- [`packages/agent-factory/src/wave/`](wave.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`notice`](views/cards.ts.md#interface-notice) | function | ×7 | ×22 | The notice `key` to `origin` of the card `build` makes; a card that cannot be built is a quiet one titled `title`. | `packages/agent-factory/src/views/cards.ts:746-749` |
| [`lineNotice`](views/cards.ts.md#interface-lineNotice) | function | ×4 | ×9 | `notice`, its text one line (`cardLine`): for a notice that only informs, details stay with `waves.get`. | `packages/agent-factory/src/views/cards.ts:752-756` |
| [`TreeInput`](views/view-rows.ts.md#interface-TreeInput) | type | ×3 | ×5 | What `factoryTree` and `agentTable` are built from: state files only. `ended`: the folds of the session's ended waves… | `packages/agent-factory/src/views/view-rows.ts:497-509` |
| [`decision`](views/cards.ts.md#interface-decision) | function | ×3 | ×13 | A supervisor's action on a card's subject as a decision: no findings, `text` what was sent or changed, `rows` (given)… | `packages/agent-factory/src/views/cards.ts:585-588` |
| [`factoryToolError`](views/agent-view.ts.md#interface-factoryToolError) | function | ×3 | ×4 | A failed tool call as the agent's one line; an error that is not a `FactoryError` is `failed`. | `packages/agent-factory/src/views/agent-view.ts:68-71` |
| [`agentError`](views/agent-view.ts.md#interface-agentError) | function | ×2 | ×2 | An error as one line: `code: message · next: the way out`. | `packages/agent-factory/src/views/agent-view.ts:63-65` |
| [`fenced`](views/cards.ts.md#interface-fenced) | function | ×2 | ×3 | `text` as a fenced block (output, logs): code, never markdown. | `packages/agent-factory/src/views/cards.ts:39-42` |
| [`landPlanStore`](views/plan-card.ts.md#interface-landPlanStore) | constant | ×2 | ×2 | Lands one store of a plan (`finishPlan`), with the plan's report and landing card. | `packages/agent-factory/src/views/plan-card.ts:24` |
| [`planAnswer`](views/plan-answer.ts.md#interface-planAnswer) | function | ×2 | ×2 | The plan's standing, its specifications with their state and every wave of the plan with its tasks, computed from the… | `packages/agent-factory/src/views/plan-answer.ts:89-108` |
| [`planMarkdown`](views/plan-answer.ts.md#interface-planMarkdown) | function | ×2 | ×2 | The plan as one markdown document: per specification what was asked, then where it stands. | `packages/agent-factory/src/views/plan-answer.ts:119-130` |
| [`planStageText`](views/plan-answer.ts.md#interface-planStageText) | function | ×2 | ×3 | The plan's stage in one line, alike in `plans.get`, `plans.report` and `run/report.md`. | `packages/agent-factory/src/views/plan-answer.ts:64-68` |
| [`present`](views/cards.ts.md#interface-present) | function | ×2 | ×2 | The card `build` makes (the first of several: the others are its subjects, `tasks.wait`'s) and the agent's text of… | `packages/agent-factory/src/views/cards.ts:668-679` |
| [`proofCard`](views/cards.ts.md#interface-proofCard) | function | ×2 | ×3 | A gate proof: id, state, branch and commit, each step; the failing step's tail as text. | `packages/agent-factory/src/views/cards.ts:375-390` |
| [`scoutCard`](views/cards.ts.md#interface-scoutCard) | function | ×2 | ×4 |  | `packages/agent-factory/src/views/cards.ts:287-301` |
| [`scoutEndTitle`](views/cards.ts.md#interface-scoutEndTitle) | function | ×2 | ×2 | `scout &lt;id> reported`, or how it ended. | `packages/agent-factory/src/views/cards.ts:283-285` |
| [`standingText`](views/plan-answer.ts.md#interface-standingText) | function | ×2 | ×2 | A plan's state and its reason in one line, alike in the cards of `plans.get` and `waves.list`. | `packages/agent-factory/src/views/plan-answer.ts:23-25` |
| [`taskCard`](views/cards.ts.md#interface-taskCard) | function | ×2 | ×8 |  | `packages/agent-factory/src/views/cards.ts:79-105` |
| [`waveCard`](views/cards.ts.md#interface-waveCard) | function | ×2 | ×12 | A wave: tag, id, stage, cost, progress, its tasks, every fact of its stage; the open findings. | `packages/agent-factory/src/views/cards.ts:237-279` |
| [`waveState`](views/cards.ts.md#interface-waveState) | function | ×2 | ×2 |  | `packages/agent-factory/src/views/cards.ts:107-110` |
| [`workspaceCard`](views/cards.ts.md#interface-workspaceCard) | function | ×2 | ×9 | A workspace: its branch and worktree, conflict, last land, review with its brief, agreed commit message and what to do… | `packages/agent-factory/src/views/cards.ts:331-352` |
| [`AnswerShapes`](views/view-fixtures.ts.md#interface-AnswerShapes) | type | ×1 | ×1 | The shape file `answer-shapes.json`: one shape per action. | `packages/agent-factory/src/views/view-fixtures.ts:623` |
| [`Keeps`](views/cards.ts.md#interface-Keeps) | type | ×1 | ×1 | What the agent's text keeps unscrubbed: besides the files of log and report rows, `paths` (`scrub`'s `keepPaths`) or… | `packages/agent-factory/src/views/cards.ts:660` |
| [`LISTED_WINDOW`](views/view-rows.ts.md#interface-LISTED_WINDOW) | constant | ×1 | ×1 | The agents window of a listing without `all`: its waves' window. | `packages/agent-factory/src/views/view-rows.ts:52` |
| [`MIN_WIDGET_LINES`](views/session-widget.ts.md#interface-MIN_WIDGET_LINES) | constant | ×1 | ×1 | The header line and one more. | `packages/agent-factory/src/views/session-widget.ts:521` |
| [`RATE_DECIMALS`](views/cards.ts.md#interface-RATE_DECIMALS) | constant | ×1 | ×2 |  | `packages/agent-factory/src/views/cards.ts:440` |
| [`SPINNER_FRAME_MS`](views/session-widget.ts.md#interface-SPINNER_FRAME_MS) | constant | ×1 | ×2 | Milliseconds a frame of `SPINNER` stays. | `packages/agent-factory/src/views/session-widget.ts:91` |
| [`TreeWave`](views/view-rows.ts.md#interface-TreeWave) | type | ×1 | ×1 | A wave for the tree: its view with its agents and runs and when it began and ended. | `packages/agent-factory/src/views/view-rows.ts:42` |
| [`WidgetCanvas`](views/session-widget.ts.md#interface-WidgetCanvas) | interface | ×1 | ×1 |  | `packages/agent-factory/src/views/session-widget.ts:146-151` |
| [`WidgetLine`](views/session-widget.ts.md#interface-WidgetLine) | interface | ×1 | ×1 |  | `packages/agent-factory/src/views/session-widget.ts:132-139` |
| [`WidgetState`](views/session-widget.ts.md#interface-WidgetState) | interface | ×1 | ×1 | What the user set by mouse; the surface keeps one per Pi session. | `packages/agent-factory/src/views/session-widget.ts:109-118` |
| [`WidgetTone`](views/session-widget.ts.md#interface-WidgetTone) | type | ×1 | ×1 |  | `packages/agent-factory/src/views/session-widget.ts:21` |
| [`WidgetView`](views/session-widget.ts.md#interface-WidgetView) | interface | ×1 | ×2 |  | `packages/agent-factory/src/views/session-widget.ts:140-145` |
| [`agentTable`](views/view-rows.ts.md#interface-agentTable) | function | ×1 | ×1 | The agents of `input.window`: every agent of the listed waves, and each plan agent and agent outside a wave that is… | `packages/agent-factory/src/views/view-rows.ts:591-599` |
| [`answerSamples`](views/view-fixtures.ts.md#interface-answerSamples) | function | ×1 | ×1 | One full answer of each published action, over one fixture brainstorm, plan, waves and workspaces. | `packages/agent-factory/src/views/view-fixtures.ts:608-618` |
| [`architectDetail`](views/task-detail.ts.md#interface-architectDetail) | function | ×1 | ×1 |  | `packages/agent-factory/src/views/task-detail.ts:55-70` |
| [`blockedTasksCard`](views/cards.ts.md#interface-blockedTasksCard) | function | ×1 | ×1 | Several tasks blocked by one cause (`failureExcerpt`'s first two lines of each): one card naming each and its log. | `packages/agent-factory/src/views/cards.ts:161-173` |
| [`brainstormAnswer`](views/brainstorm-answer.ts.md#interface-brainstormAnswer) | function | ×1 | ×1 |  | `packages/agent-factory/src/views/brainstorm-answer.ts:131-178` |
| [`cardsToRule`](views/session-widget.ts.md#interface-cardsToRule) | function | ×1 | ×1 | The count of a session branch's cards waiting for a ruling: per subject the latest `factory-notice`, when its card's… | `packages/agent-factory/src/views/session-widget.ts:41-61` |
| [`changeRow`](views/cards.ts.md#interface-changeRow) | function | ×1 | ×1 | The row naming a changed part: added, removed or changed, by path and section. | `packages/agent-factory/src/views/cards.ts:567-570` |
| [`clicked`](views/session-widget.ts.md#interface-clicked) | function | ×1 | ×2 | The state after `click`; `detail` leaves it as it is. | `packages/agent-factory/src/views/session-widget.ts:156-172` |
| [`contractCard`](views/cards.ts.md#interface-contractCard) | function | ×1 | ×2 | `contracts.apply` changed a contract the wave's done tasks worked by. | `packages/agent-factory/src/views/cards.ts:575-582` |
| [`dragged`](views/session-widget.ts.md#interface-dragged) | function | ×1 | ×1 | The state while the upper edge is dragged to the screen row `screenY`; `from` is where the button went down. | `packages/agent-factory/src/views/session-widget.ts:543-546` |
| [`factoryTree`](views/view-rows.ts.md#interface-factoryTree) | function | ×1 | ×1 | `now`: ISO time, the end of everything still open. | `packages/agent-factory/src/views/view-rows.ts:547-585` |
| [`failureExcerpt`](views/cards.ts.md#interface-failureExcerpt) | function | ×1 | ×1 | The first lines of a task's failure (`&lt;argv> (exit N)` and its output), at most `FAILURE_EXCERPT_LINES`: the failed… | `packages/agent-factory/src/views/cards.ts:141-145` |
| [`initialWidgetState`](views/session-widget.ts.md#interface-initialWidgetState) | function | ×1 | ×2 | Depth `default`, nothing toggled, sorted by `started` ascending, height null, scroll 0. | `packages/agent-factory/src/views/session-widget.ts:121-123` |
| [`listWaveAnswer`](views/wave-answers.ts.md#interface-listWaveAnswer) | function | ×1 | ×1 | `waves.list`'s answer: the full one, or with `listing.parts` only the parts it names, any other absent. | `packages/agent-factory/src/views/wave-answers.ts:68` |
| [`noticeInputs`](views/tree-input.ts.md#interface-noticeInputs) | function | ×1 | ×1 | What notifications (`notify.ts`) judge for the Pi session `origin` of the repository `repo` (null: none), and with… | `packages/agent-factory/src/views/tree-input.ts:142-169` |
| [`orchestratorDetail`](views/task-detail.ts.md#interface-orchestratorDetail) | function | ×1 | ×2 |  | `packages/agent-factory/src/views/task-detail.ts:38-44` |
| [`planStageFields`](views/plan-answer.ts.md#interface-planStageFields) | function | ×1 | ×1 |  | `packages/agent-factory/src/views/plan-answer.ts:59-61` |
| [`planWaves`](views/plan-answer.ts.md#interface-planWaves) | function | ×1 | ×1 | The plan of the store `store` and its waves, oldest first; `not_found` when the store is no plan, saying what an… | `packages/agent-factory/src/views/plan-answer.ts:47-57` |
| [`promotionCard`](views/cards.ts.md#interface-promotionCard) | function | ×1 | ×1 | A promotion just started. | `packages/agent-factory/src/views/cards.ts:426-430` |
| [`regeneratedShapes`](views/view-fixtures.ts.md#interface-regeneratedShapes) | function | ×1 | ×1 | The shape file after regenerating it from the samples' shapes (contract `answer-version`): | `packages/agent-factory/src/views/view-fixtures.ts:654-662` |
| [`releaseCard`](views/cards.ts.md#interface-releaseCard) | function | ×1 | ×1 | The release the factory runs against master: what waits, what runs, the last promotion. | `packages/agent-factory/src/views/cards.ts:403-416` |
| [`reviewerDetail`](views/task-detail.ts.md#interface-reviewerDetail) | function | ×1 | ×1 |  | `packages/agent-factory/src/views/task-detail.ts:46-53` |
| [`row`](views/cards.ts.md#interface-row) | constant | ×1 | ×2 |  | `packages/agent-factory/src/views/cards.ts:44` |
| [`sampleShapes`](views/view-fixtures.ts.md#interface-sampleShapes) | function | ×1 | ×1 | The shape of each published sample, as JSON carries it; a `workspaces.get` view carries no version of its own. | `packages/agent-factory/src/views/view-fixtures.ts:642-646` |
| [`scrolled`](views/session-widget.ts.md#interface-scrolled) | function | ×1 | ×1 | The state after the wheel moved `delta` lines over `total` lines. | `packages/agent-factory/src/views/session-widget.ts:536-540` |
| [`scrub`](views/agent-view.ts.md#interface-scrub) | function | ×1 | ×1 | A home directory as `~`, any other absolute path as `&lt;path>`, a uuid (task, wave, session) as its short id. With… | `packages/agent-factory/src/views/agent-view.ts:23-27` |
| [`servedSpecifications`](views/plan-answer.ts.md#interface-servedSpecifications) | function | ×1 | ×1 | The ids of `served` that are specifications of the plan: an id removed from the brainstorm since serves none. | `packages/agent-factory/src/views/plan-answer.ts:71-74` |
| [`specificationState`](views/plan-answer.ts.md#interface-specificationState) | function | ×1 | ×1 | A wave counts whole in every specification it serves, so their costs need not add up to the plan's total. | `packages/agent-factory/src/views/plan-answer.ts:77-80` |
| [`splitSettled`](views/brainstorm-settled.ts.md#interface-splitSettled) | function | ×1 | ×1 | `held`: the key of the settled part the caller holds, empty for none. | `packages/agent-factory/src/views/brainstorm-settled.ts:20-40` |
| [`surroundingsText`](views/plan-answer.ts.md#interface-surroundingsText) | function | ×1 | ×1 | The waves of the plan of `fold` and those linked to it through the chain, a line each, grouped by their relation to it;… | `packages/agent-factory/src/views/plan-answer.ts:159-189` |
| [`taskDetail`](views/task-detail.ts.md#interface-taskDetail) | function | ×1 | ×1 |  | `packages/agent-factory/src/views/task-detail.ts:24-30` |
| [`taskNoticeCard`](views/cards.ts.md#interface-taskNoticeCard) | function | ×1 | ×1 | A task's notice: its card, a blocked one's failure cut to its first error lines and the file that holds it whole. | `packages/agent-factory/src/views/cards.ts:153-158` |
| [`taskState`](views/cards.ts.md#interface-taskState) | function | ×1 | ×2 |  | `packages/agent-factory/src/views/cards.ts:69-71` |
| [`waveDetail`](views/wave-answers.ts.md#interface-waveDetail) | function | ×1 | ×1 | `waves.get`'s answer: the wave's view with its contracts, findings, task reviews and each task's request and files, its… | `packages/agent-factory/src/views/wave-answers.ts:34-44` |
| [`waveFindings`](views/wave-answers.ts.md#interface-waveFindings) | function | ×1 | ×1 | The findings reported for a wave, out of the log of its repository. `repo` is the wave's primary checkout: its folder… | `packages/agent-factory/src/views/wave-answers.ts:26-31` |
| [`waveNoticeCard`](views/cards.ts.md#interface-waveNoticeCard) | function | ×1 | ×3 | A wave as a notice shows it: one status row (its tasks by state), only the tasks named by `changed` (their keys;… | `packages/agent-factory/src/views/cards.ts:208-234` |
| [`waveTableCard`](views/cards.ts.md#interface-waveTableCard) | function | ×1 | ×1 | A wave's table: one CSV line per agent, then the sums by role; the flow and the estimate note as rows. | `packages/agent-factory/src/views/cards.ts:539-564` |
| [`widgetLines`](views/session-widget.ts.md#interface-widgetLines) | function | ×1 | ×1 | Every line of the widget, top to bottom. None when every group and the table have no rows and `rulings` is 0. | `packages/agent-factory/src/views/session-widget.ts:360-432` |
| [`windowed`](views/session-widget.ts.md#interface-windowed) | function | ×1 | ×1 | The lines drawn: all when `height` is null or holds them; else the first line, then `height - 1` lines from `1 +… | `packages/agent-factory/src/views/session-widget.ts:529-533` |
| [`workspaceSyncCard`](views/cards.ts.md#interface-workspaceSyncCard) | function | ×1 | ×1 | A workspace's sync: what merged, the conflict it left, the packages reinstalled. | `packages/agent-factory/src/views/cards.ts:362-372` |
| [`workspacesCard`](views/cards.ts.md#interface-workspacesCard) | function | ×1 | ×1 | The workspaces that hold a worktree, one row each. | `packages/agent-factory/src/views/cards.ts:355-359` |

**`notice`** · `packages/agent-factory/src/views/cards.ts:746-749` · function · ×7 files · ×22 uses

```ts
export function notice(key: string, origin: string, title: string, build: () => FactoryCard, options: BriefOptions = {}): Notice
```

The notice `key` to `origin` of the card `build` makes; a card that cannot be built is a quiet one titled `title`.

**`lineNotice`** · `packages/agent-factory/src/views/cards.ts:752-756` · function · ×4 files · ×9 uses

```ts
export function lineNotice(key: string, origin: string, title: string, build: () => FactoryCard): Notice
```

`notice`, its text one line (`cardLine`): for a notice that only informs, details stay with `waves.get`.

**`TreeInput`** · `packages/agent-factory/src/views/view-rows.ts:497-509` · type · ×3 files · ×5 uses

```ts
export type TreeInput
```

What `factoryTree` and `agentTable` are built from: state files only. `ended`: the folds of the session's ended waves
left out of `waves`; `unknown`: those of them whose record could not be read or computed; `maps`, `planIdentities`:
by plan store, every store of `waves`, `ended` and `plans` has its identity; `others`: the agents outside the waves and plans (`sessionAgents`);
`workspaces`: the open workspaces of the listing; `window`: which agents the table's rows are; `at`: ISO, when it was read.

**`decision`** · `packages/agent-factory/src/views/cards.ts:585-588` · function · ×3 files · ×13 uses

```ts
export function decision(subject: FactoryCard, title: string, text?: string, rows?: CardRow[]): FactoryCard
```

A supervisor's action on a card's subject as a decision: no findings, `text` what was sent or changed, `rows` (given) instead of the subject's.

**`factoryToolError`** · `packages/agent-factory/src/views/agent-view.ts:68-71` · function · ×3 files · ×4 uses

```ts
export function factoryToolError(error: unknown): string
```

A failed tool call as the agent's one line; an error that is not a `FactoryError` is `failed`.

**`agentError`** · `packages/agent-factory/src/views/agent-view.ts:63-65` · function · ×2 files · ×2 uses

```ts
export function agentError(error: { code: string; message: string; detail?: { force?: boolean } }): string
```

An error as one line: `code: message · next: the way out`.

**`fenced`** · `packages/agent-factory/src/views/cards.ts:39-42` · function · ×2 files · ×3 uses

```ts
export function fenced(text: string | null | undefined, lang = ""): string | undefined
```

`text` as a fenced block (output, logs): code, never markdown.

**`landPlanStore`** · `packages/agent-factory/src/views/plan-card.ts:24` · constant · ×2 files · ×2 uses

```ts
export const landPlanStore: LandPlanStore
```

Lands one store of a plan (`finishPlan`), with the plan's report and landing card.

**`planAnswer`** · `packages/agent-factory/src/views/plan-answer.ts:89-108` · function · ×2 files · ×2 uses

```ts
export async function planAnswer(store: string): Promise<PlanAnswer>
```

The plan's standing, its specifications with their state and every wave of the plan with its tasks, computed from the waves' logs.

**`planMarkdown`** · `packages/agent-factory/src/views/plan-answer.ts:119-130` · function · ×2 files · ×2 uses

```ts
export function planMarkdown(state: PlanAnswer): string
```

The plan as one markdown document: per specification what was asked, then where it stands.

**`planStageText`** · `packages/agent-factory/src/views/plan-answer.ts:64-68` · function · ×2 files · ×3 uses

```ts
export function planStageText({ stage, landed, landingFailure }: PlanStageFields): string
```

The plan's stage in one line, alike in `plans.get`, `plans.report` and `run/report.md`.

**`present`** · `packages/agent-factory/src/views/cards.ts:668-679` · function · ×2 files · ×2 uses

```ts
export function present(build: () => FactoryCard | FactoryCard[], fallback: string, keeps: Keeps = "files", sent: unknown[] = []): { card: FactoryCard; text: string }
```

The card `build` makes (the first of several: the others are its subjects, `tasks.wait`'s) and the agent's text of
them, scrubbed but for what `keeps` names. A build that throws is a quiet card titled `fallback`, and that its text.
The text leaves out the card's text and rows that are one of `sent` (the request or message the agent sent): the card
shows it to people, the agent holds it already.

**`proofCard`** · `packages/agent-factory/src/views/cards.ts:375-390` · function · ×2 files · ×3 uses

```ts
export function proofCard(proof: ProofView, title: string, tone: CardTone = "quiet"): FactoryCard
```

A gate proof: id, state, branch and commit, each step; the failing step's tail as text.

**`scoutCard`** · `packages/agent-factory/src/views/cards.ts:287-301` · function · ×2 files · ×4 uses

```ts
export function scoutCard(scout: ScoutView, title: string, tone: CardTone = "quiet"): FactoryCard
```

**`scoutEndTitle`** · `packages/agent-factory/src/views/cards.ts:283-285` · function · ×2 files · ×2 uses

```ts
export function scoutEndTitle(scout: ScoutView): string
```

`scout <id> reported`, or how it ended.

**`standingText`** · `packages/agent-factory/src/views/plan-answer.ts:23-25` · function · ×2 files · ×2 uses

```ts
export function standingText({ state, why }: Pick<WorkNode, "state" | "why">): string
```

A plan's state and its reason in one line, alike in the cards of `plans.get` and `waves.list`.

**`taskCard`** · `packages/agent-factory/src/views/cards.ts:79-105` · function · ×2 files · ×8 uses

```ts
export function taskCard(task: TaskView, title: string, tone: CardTone = "quiet", kind: CardKind = "task"): FactoryCard
```

**`waveCard`** · `packages/agent-factory/src/views/cards.ts:237-279` · function · ×2 files · ×12 uses

```ts
export function waveCard(view: WaveView, title: string, tone: CardTone = "quiet", kind: CardKind = "wave"): FactoryCard
```

A wave: tag, id, stage, cost, progress, its tasks, every fact of its stage; the open findings.

**`waveState`** · `packages/agent-factory/src/views/cards.ts:107-110` · function · ×2 files · ×2 uses

```ts
export function waveState(view: WaveView): string
```

**`workspaceCard`** · `packages/agent-factory/src/views/cards.ts:331-352` · function · ×2 files · ×9 uses

```ts
export function workspaceCard(workspace: WorkspaceView, title: string): FactoryCard
```

A workspace: its branch and worktree, conflict, last land, review with its brief, agreed commit message and what to do next.

**`AnswerShapes`** · `packages/agent-factory/src/views/view-fixtures.ts:623` · type · ×1 files · ×1 uses

```ts
export type AnswerShapes
```

The shape file `answer-shapes.json`: one shape per action.

**`Keeps`** · `packages/agent-factory/src/views/cards.ts:660` · type · ×1 files · ×1 uses

```ts
export type Keeps
```

What the agent's text keeps unscrubbed: besides the files of log and report rows, `paths` (`scrub`'s `keepPaths`) or
`everything`, for a view that holds another sender's words and scrubs the rest itself.

**`LISTED_WINDOW`** · `packages/agent-factory/src/views/view-rows.ts:52` · constant · ×1 files · ×1 uses

```ts
export const LISTED_WINDOW: Window
```

The agents window of a listing without `all`: its waves' window.

**`MIN_WIDGET_LINES`** · `packages/agent-factory/src/views/session-widget.ts:521` · constant · ×1 files · ×1 uses

```ts
export const MIN_WIDGET_LINES
```

The header line and one more.

**`RATE_DECIMALS`** · `packages/agent-factory/src/views/cards.ts:440` · constant · ×1 files · ×2 uses

```ts
export const RATE_DECIMALS
```

**`SPINNER_FRAME_MS`** · `packages/agent-factory/src/views/session-widget.ts:91` · constant · ×1 files · ×2 uses

```ts
export const SPINNER_FRAME_MS
```

Milliseconds a frame of `SPINNER` stays.

**`TreeWave`** · `packages/agent-factory/src/views/view-rows.ts:42` · type · ×1 files · ×1 uses

```ts
export type TreeWave
```

A wave for the tree: its view with its agents and runs and when it began and ended.

**`WidgetCanvas`** · `packages/agent-factory/src/views/session-widget.ts:146-151` · interface · ×1 files · ×1 uses

```ts
export interface WidgetCanvas
```

**`WidgetLine`** · `packages/agent-factory/src/views/session-widget.ts:132-139` · interface · ×1 files · ×1 uses

```ts
export interface WidgetLine
```

**`WidgetState`** · `packages/agent-factory/src/views/session-widget.ts:109-118` · interface · ×1 files · ×1 uses

```ts
export interface WidgetState
```

What the user set by mouse; the surface keeps one per Pi session.

**`WidgetTone`** · `packages/agent-factory/src/views/session-widget.ts:21` · type · ×1 files · ×1 uses

```ts
export type WidgetTone
```

**`WidgetView`** · `packages/agent-factory/src/views/session-widget.ts:140-145` · interface · ×1 files · ×2 uses

```ts
export interface WidgetView
```

**`agentTable`** · `packages/agent-factory/src/views/view-rows.ts:591-599` · function · ×1 files · ×1 uses

```ts
export function agentTable(read: RunsInput, now: string): AgentTable
```

The agents of `input.window`: every agent of the listed waves, and each plan agent and agent outside a wave that is
active or started within the window before `now` (all of them for window `all`). `now`: ISO time.

**`answerSamples`** · `packages/agent-factory/src/views/view-fixtures.ts:608-618` · function · ×1 files · ×1 uses

```ts
export function answerSamples(): AnswerSamples
```

One full answer of each published action, over one fixture brainstorm, plan, waves and workspaces.

**`architectDetail`** · `packages/agent-factory/src/views/task-detail.ts:55-70` · function · ×1 files · ×1 uses

```ts
export function architectDetail(store: string, events: readonly ArchitectEvent[]): string
```

**`blockedTasksCard`** · `packages/agent-factory/src/views/cards.ts:161-173` · function · ×1 files · ×1 uses

```ts
export function blockedTasksCard(tasks: readonly TaskView[], title: string): FactoryCard
```

Several tasks blocked by one cause (`failureExcerpt`'s first two lines of each): one card naming each and its log.

**`brainstormAnswer`** · `packages/agent-factory/src/views/brainstorm-answer.ts:131-178` · function · ×1 files · ×1 uses

```ts
export async function brainstormAnswer(look: BrainstormLook): Promise<BrainstormAnswer>
```

**`cardsToRule`** · `packages/agent-factory/src/views/session-widget.ts:41-61` · function · ×1 files · ×1 uses

```ts
export function cardsToRule(branch: Iterable<unknown>): number
```

The count of a session branch's cards waiting for a ruling: per subject the latest `factory-notice`, when its card's
tone is `attention` (a quiet contract, reviewer note or fix-task notice replaces none) and no `factory` tool result after it carries a decision card that answers that subject.

**`changeRow`** · `packages/agent-factory/src/views/cards.ts:567-570` · function · ×1 files · ×1 uses

```ts
export function changeRow(change: ContractChange): CardRow
```

The row naming a changed part: added, removed or changed, by path and section.

**`clicked`** · `packages/agent-factory/src/views/session-widget.ts:156-172` · function · ×1 files · ×2 uses

```ts
export function clicked(state: WidgetState, click: WidgetClick): WidgetState
```

The state after `click`; `detail` leaves it as it is.

**`contractCard`** · `packages/agent-factory/src/views/cards.ts:575-582` · function · ×1 files · ×2 uses

```ts
export function contractCard(view: WaveView, name: string, changes: readonly ContractChange[], done: readonly string[]): FactoryCard
```

`contracts.apply` changed a contract the wave's done tasks worked by.

**`dragged`** · `packages/agent-factory/src/views/session-widget.ts:543-546` · function · ×1 files · ×1 uses

```ts
export function dragged(state: WidgetState, from: { lines: number; screenY: number }, screenY: number, maxLines: number): WidgetState
```

The state while the upper edge is dragged to the screen row `screenY`; `from` is where the button went down.

**`factoryTree`** · `packages/agent-factory/src/views/view-rows.ts:547-585` · function · ×1 files · ×1 uses

```ts
export function factoryTree(read: TreeInput, now: string): FactoryTree
```

`now`: ISO time, the end of everything still open.

**`failureExcerpt`** · `packages/agent-factory/src/views/cards.ts:141-145` · function · ×1 files · ×1 uses

```ts
export function failureExcerpt(failure: string): string[]
```

The first lines of a task's failure (`<argv> (exit N)` and its output), at most `FAILURE_EXCERPT_LINES`: the failed
step, then the output from its first error line on (from its start when no line names one). Its first two lines are
the failure's cause (`notify.ts` groups blocks by them).

**`initialWidgetState`** · `packages/agent-factory/src/views/session-widget.ts:121-123` · function · ×1 files · ×2 uses

```ts
export function initialWidgetState(): WidgetState
```

Depth `default`, nothing toggled, sorted by `started` ascending, height null, scroll 0.

**`listWaveAnswer`** · `packages/agent-factory/src/views/wave-answers.ts:68` · function · ×1 files · ×1 uses

```ts
export function listWaveAnswer(listing: Omit<WaveListing, "parts">): Promise<WavesListAnswer>
```

`waves.list`'s answer: the full one, or with `listing.parts` only the parts it names, any other absent.

**`noticeInputs`** · `packages/agent-factory/src/views/tree-input.ts:142-169` · function · ×1 files · ×1 uses

```ts
export async function noticeInputs(
  origin: string,
  skip: { tasks?: ReadonlySet<string>; waves?: ReadonlySet<string>; peers?: ReadonlySet<string> } = {},
  repo: string | null = null,
  hasTree = false,
): Promise<{ tasks: TaskView[]; waves: WaveLook[]; tree: TreeInput | null; settled: string[]; peers: { tasks: TaskView[]; waves: WaveFile[] } }>
```

What notifications (`notify.ts`) judge for the Pi session `origin` of the repository `repo` (null: none), and with
`hasTree` its tree's input as `waves.list {origin}` builds it (`treeInput`). Its own work is what it started and declared, and the
origin-less plan waves of `repo` with their tasks (`reportsTo`). Only those records and the peers' are read; the ids in
`skip` not even those (the notifier's finished, delivered ones), but for the session's tasks outside waves when
the tree shows their agents.
- `tasks`, `waves`: the views of its tasks and the looks of its waves in `listReadableWaves()`'s default scope, a wave with
  whether it builds stuck and its log
- `tree`: those looks; a final wave out of the scope comes as its kept fold; null without `hasTree`. `settled`: the waves in `skip.waves` still
  in the scope, whose looks the caller keeps and adds to the tree
- `peers`: the other sessions' work on the repositories of its own, the tasks in `skip.peers` (final when read before) left out

**`orchestratorDetail`** · `packages/agent-factory/src/views/task-detail.ts:38-44` · function · ×1 files · ×2 uses

```ts
export function orchestratorDetail(view: OrchestratorView): string
```

**`planStageFields`** · `packages/agent-factory/src/views/plan-answer.ts:59-61` · function · ×1 files · ×1 uses

```ts
export function planStageFields({ stage, landed, landingFailure, minorsWaves }: PlanState): PlanStageFields
```

**`planWaves`** · `packages/agent-factory/src/views/plan-answer.ts:47-57` · function · ×1 files · ×1 uses

```ts
export async function planWaves(action: string, store: string): Promise<{ plan: PlanState; waves: WaveFile[] }>
```

The plan of the store `store` and its waves, oldest first; `not_found` when the store is no plan, saying what an approved one waits for.

**`promotionCard`** · `packages/agent-factory/src/views/cards.ts:426-430` · function · ×1 files · ×1 uses

```ts
export function promotionCard(promotion: Promotion): FactoryCard
```

A promotion just started.

**`regeneratedShapes`** · `packages/agent-factory/src/views/view-fixtures.ts:654-662` · function · ×1 files · ×1 uses

```ts
export function regeneratedShapes(committed: AnswerShapes, fresh: AnswerShapes): AnswerShapes
```

The shape file after regenerating it from the samples' shapes (contract `answer-version`):
- Same version: the committed paths stay as they are, so a removed or retyped path keeps failing the check; new paths are added
- Raised version, or an action not committed yet: the samples' shape replaces the entry
- Lowered version: refused

**`releaseCard`** · `packages/agent-factory/src/views/cards.ts:403-416` · function · ×1 files · ×1 uses

```ts
export function releaseCard(status: ReleaseStatus): FactoryCard
```

The release the factory runs against master: what waits, what runs, the last promotion.

**`reviewerDetail`** · `packages/agent-factory/src/views/task-detail.ts:46-53` · function · ×1 files · ×1 uses

```ts
export function reviewerDetail(wave: Pick<WaveView, "tag" | "reviews"> & { taskReviews: readonly WaveTaskReview[] }): string
```

**`row`** · `packages/agent-factory/src/views/cards.ts:44` · constant · ×1 files · ×2 uses

```ts
export const row
```

**`sampleShapes`** · `packages/agent-factory/src/views/view-fixtures.ts:642-646` · function · ×1 files · ×1 uses

```ts
export function sampleShapes(samples: AnswerSamples): AnswerShapes
```

The shape of each published sample, as JSON carries it; a `workspaces.get` view carries no version of its own.

**`scrolled`** · `packages/agent-factory/src/views/session-widget.ts:536-540` · function · ×1 files · ×1 uses

```ts
export function scrolled(state: WidgetState, delta: number, total: number): WidgetState
```

The state after the wheel moved `delta` lines over `total` lines.

**`scrub`** · `packages/agent-factory/src/views/agent-view.ts:23-27` · function · ×1 files · ×1 uses

```ts
export function scrub(text: string, keepPaths = false): string
```

A home directory as `~`, any other absolute path as `<path>`, a uuid (task, wave, session) as its short id. With
`keepPaths` (the `repos.*` answers, whose repository paths are the handles an agent passes back, and the file a notice
points to) only a path's home goes: a uuid inside it stays full.

**`servedSpecifications`** · `packages/agent-factory/src/views/plan-answer.ts:71-74` · function · ×1 files · ×1 uses

```ts
export function servedSpecifications(served: string[] | undefined, specifications: readonly { id: string }[]): string[]
```

The ids of `served` that are specifications of the plan: an id removed from the brainstorm since serves none.

**`specificationState`** · `packages/agent-factory/src/views/plan-answer.ts:77-80` · function · ×1 files · ×1 uses

```ts
export function specificationState(specification: PlanSpecification, waves: readonly { tag: string; cost: number | null; specifications: string[] }[]): SpecificationState
```

A wave counts whole in every specification it serves, so their costs need not add up to the plan's total.

**`splitSettled`** · `packages/agent-factory/src/views/brainstorm-settled.ts:20-40` · function · ×1 files · ×1 uses

```ts
export function splitSettled(answer: BrainstormAnswer, held: string): BrainstormSplitAnswer
```

`held`: the key of the settled part the caller holds, empty for none.

**`surroundingsText`** · `packages/agent-factory/src/views/plan-answer.ts:159-189` · function · ×1 files · ×1 uses

```ts
export async function surroundingsText(fold: WaveFold & { plan: string }): Promise<string | null>
```

The waves of the plan of `fold` and those linked to it through the chain, a line each, grouped by their relation to it;
its own goals, cancelled waves without a goal and all texts are left out. Null for a store of no plan.

**`taskDetail`** · `packages/agent-factory/src/views/task-detail.ts:24-30` · function · ×1 files · ×1 uses

```ts
export function taskDetail(view: TaskView, entries: readonly TimelineEntry[], name?: string): string
```

**`taskNoticeCard`** · `packages/agent-factory/src/views/cards.ts:153-158` · function · ×1 files · ×1 uses

```ts
export function taskNoticeCard(task: TaskView, title: string): FactoryCard
```

A task's notice: its card, a blocked one's failure cut to its first error lines and the file that holds it whole.

**`taskState`** · `packages/agent-factory/src/views/cards.ts:69-71` · function · ×1 files · ×2 uses

```ts
export function taskState(task: Pick<TaskView, "interrupted" | "state">): string
```

**`waveDetail`** · `packages/agent-factory/src/views/wave-answers.ts:34-44` · function · ×1 files · ×1 uses

```ts
export async function waveDetail(id: string)
```

`waves.get`'s answer: the wave's view with its contracts, findings, task reviews and each task's request and files, its agents and what their numbers could not know.

**`waveFindings`** · `packages/agent-factory/src/views/wave-answers.ts:26-31` · function · ×1 files · ×1 uses

```ts
export async function waveFindings({ id, repo }: { id: string; repo: string }): Promise<WaveFinding[]>
```

The findings reported for a wave, out of the log of its repository. `repo` is the wave's primary checkout: its folder
name is the log's, without asking git, so a wave whose repository is gone still shows.

**`waveNoticeCard`** · `packages/agent-factory/src/views/cards.ts:208-234` · function · ×1 files · ×3 uses

```ts
export function waveNoticeCard(view: WaveView, title: string, tone: CardTone, changed?: ReadonlySet<string>): FactoryCard
```

A wave as a notice shows it: one status row (its tasks by state), only the tasks named by `changed` (their keys;
undefined: every started task), its scouts by id and state, and the facts of its stage. The whole view stays with
`waves.get` (`waveCard`).

**`waveTableCard`** · `packages/agent-factory/src/views/cards.ts:539-564` · function · ×1 files · ×1 uses

```ts
export function waveTableCard(table: WaveTable): FactoryCard
```

A wave's table: one CSV line per agent, then the sums by role; the flow and the estimate note as rows.

**`widgetLines`** · `packages/agent-factory/src/views/session-widget.ts:360-432` · function · ×1 files · ×1 uses

```ts
export function widgetLines(view: WidgetView, state: WidgetState, canvas: WidgetCanvas): WidgetLine[]
```

Every line of the widget, top to bottom. None when every group and the table have no rows and `rulings` is 0.

**`windowed`** · `packages/agent-factory/src/views/session-widget.ts:529-533` · function · ×1 files · ×1 uses

```ts
export function windowed(lines: readonly WidgetLine[], state: Pick<WidgetState, "height" | "scroll">): WidgetLine[]
```

The lines drawn: all when `height` is null or holds them; else the first line, then `height - 1` lines from `1 + scroll` on.

**`workspaceSyncCard`** · `packages/agent-factory/src/views/cards.ts:362-372` · function · ×1 files · ×1 uses

```ts
export function workspaceSyncCard(sync: WorkspaceSync, id: string): FactoryCard
```

A workspace's sync: what merged, the conflict it left, the packages reinstalled.

**`workspacesCard`** · `packages/agent-factory/src/views/cards.ts:355-359` · function · ×1 files · ×1 uses

```ts
export function workspacesCard({ workspaces }: WorkspacesListAnswer): FactoryCard
```

The workspaces that hold a worktree, one row each.
