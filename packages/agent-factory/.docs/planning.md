# How planning works

How the factory turns approved plans into landed code: what waits for what, what goes on by itself, and who decides.
This document is the one home of these rules. Read it before you plan work with the factory, or change `src/wave-graph/`, `src/plan/`, or how waves start, sync, merge and land.

- **Parameters and refusals of an action**: its own help (`factory actions <name>`)
- **When a link is worth its cost**: [`protocol/goal-links.md`](../protocol/goal-links.md), which every planning agent reads
- **Everything beside planning** (single tasks, workspaces, gates, state on disk): [README](../README.md)

## Big picture

```mermaid
flowchart TB
  subgraph search["Plan 'search'"]
    A["Goal: index<br/>built by a wave"]
    B["Goal: search page<br/>built by a wave"]
    PA["Plan's central branch"]
    A -- merges --> PA
    B -- merges --> PA
  end
  subgraph reports["Plan 'reports'"]
    C["Goal: report builder<br/>built by a wave"]
    PC["Plan's central branch"]
    C -- merges --> PC
  end
  T["Target branch, e.g. master"]
  B -. "needs the result of" .-> A
  C -. "needs the result of" .-> A
  PA -- lands as a whole --> T
  PC -- lands as a whole --> T
```

- A repository has a **brainstorm**: a shared record of ideas, questions, decisions, plans and specifications
- A **specification** says what one piece of work must achieve. In planning it is called a **goal**
- A **plan** is a named group of goals. Its **owner**, the person the work is for, approves it, and it reaches the target as a whole
- A **wave** builds one goal, as a rule: a group of **tasks** that run in parallel, each done by a coding agent (**coder**) in a folder of its own
- A **central branch** collects work until it is complete:
  - Each task merges into its wave's central branch, each wave into its plan's, each plan into the **target**, the branch the plan was approved for
  - A plan with goals in several repositories has a central branch in each
- A **link** says that one goal needs the result of another. All goals and links of the open plans form one graph
- An agent **session** that looks after a plan for the owner is its **supervisor**
  - It is the session that recorded the plan, also when another one approves it: notices and questions of its waves go there. Once that session was deleted, the one that approves or changes the plan takes over: all questions and the notices of new waves go there, those of waves already declared do not

Two ideas explain most rules below:

- **Work starts early, but lands complete.** A wave may build on code that is not finished; it is reviewed and merged only once that code is
- **Waves wait, plans do not.** Every approved plan starts at once, so whatever in it needs nothing from others runs at once

## Links

A link from goal A to goal B means: A needs the *result* of B. A's wave is the **dependent**, B's the **upstream**.

- **Where it stands**: in the field `after` of A's specification, and nowhere else. A wave has the links of the goals it serves
  - An optional reason is for people; it decides nothing
  - `from` of a specification names where it comes from and orders nothing. A record of an older release without `after` is the exception: there the goals of its own plan in `from` count as links
- **Between goals, not waves**: a goal can be linked before it has a wave, and a new wave for a cancelled one is the upstream at once
  - A goal's wave is the newest one serving it that is not cancelled, else the cancelled one
- **The same inside a plan and across plans** of one brainstorm: there is no second kind of link
- **Waves without a goal** (e.g. declared without a plan) name the waves they come after in their own `after`, and only waves of the same plan on the same target. So no loop between plans escapes the check of the goals' links. A plan's fix wave names none

### What a link holds back

| Step of the dependent | Upstream in the same repository | In another repository |
|---|---|---|
| its wave starts | **built**: all its tasks have merged into its central branch | merged into its plan |
| its wave is reviewed and merges | merged into its plan | merged into its plan |
| its plan lands | same plan: merged into it; other plan: the landing plan's target holds the merge | merged into its plan |

- **Start on "built"**: the code is there, only its review and full tests are missing. Waiting for those would cost time in every link of a chain
  - Built counts from the first time on: a fix after the upstream's review does not stop a dependent that has started
- **Merge on "merged"**: nobody then reviews or merges work on code that may still change
- **Land on "held by the target"**: the dependent's branch contains the upstream's commits. Landed earlier, it would bring part of an unfinished plan onto the target
  - As the other plan lands as a whole too, **one link across plans makes a whole plan wait for a whole other plan**
- **Another repository** has no common history to merge: the wave gets the merged commit as a fixed, read-only copy (`.deps/`). So it is not even declared before that commit exists
- **No link holds back the start of a plan**: a plan with one linked goal would else keep its other goals idle. Linked plans can all be approved right away, in any order

### Links that are refused

A write that would leave one of these is refused, naming every fault, whoever writes it:

- a malformed line, a goal that does not exist, a goal linked twice or to itself
- goals that would wait for each other in a loop
- **plans** that would wait for each other, even when their goals form no loop: each lands as a whole, so neither could ever land

Only faults that involve a changed goal count: an old fault elsewhere blocks nobody.

## A wave from start to merge

```mermaid
sequenceDiagram
  participant S as Supervisor
  participant F as Factory
  participant O as Orchestrator
  participant C as Coders
  participant R as Reviewer
  F->>F: every upstream built: cut the wave's branch, bring their code in
  F->>O: the goal
  O->>F: contracts and tasks
  par each task
    F->>C: start
    C->>F: checked commit, merged into the wave's branch
  end
  Note over F: all tasks merged: the wave is built,<br/>waves that wait for it may start
  F->>F: wait until every upstream merged, bring in their last commits and the target
  loop until approved
    F->>R: the wave's own change
    alt findings that block, fewer than 3 fix tasks so far
      R->>F: rejected
      F->>C: one fix task
    else 3 fix tasks used up
      F->>O: rule on it, at most twice
      O-->>S: then the supervisor decides
    end
  end
  F->>F: full test suite, once
  F->>F: merge into the plan's branch
```

Stages: `queued` → `orchestrating` → `building` → `reviewing` → `merging` → `merged`; or `cancelled`, or `blocked` with a reason: `conflict`, `gates` and `rejected` are explained below, `dirty`, `infra` and `review_failed` mean a broken environment or run ([runbook, "Failures"](../../../.docs/agent-factory.md#failures)). "Built" is no stage: a built wave that waits for an upstream still reads `building` and says what it waits for.

- **Start**: a wave without links starts with its plan, one with links once each upstream is built
  - Its branch is cut from its plan's branch, and the upstreams' branches are merged in before its first task starts
  - No task starts on a commit that is not known to pass the full checks: one that no wave or plan landing produced is tested first (a **gate proof**; gates are the checks in `factory.yaml`). The orchestrator may plan meanwhile. If the proof fails, the wave is `blocked` (`gates`) until the branch is proven again: by `waves.retry`, or by the factory itself once the tip of the plan's branch or of the repository's target passed a proof after the block. A plan's fix waves ([conflict](#conflicts), [landing stop](#landing)) start without a proof, which the branch they repair could not pass
  - A commit is **known red** when a gate failed its latest ended proof and no proof of it passed or runs. A wave that starts on one is `blocked` (`gates`) at once, also before its orchestrator plans. Automatic starts, automatic retries and `plans.finish` use that record; `gates.prove` and `waves.retry` prove the commit again. A failed environment says nothing about a commit, so a wave's start proves it again by itself
  - The commit a wave landed needs no proof, until a gate fails on it
- **Orchestrator**: the agent that cuts the goal into tasks and settles their interfaces. Its brief lists the waves of the plan and those linked to it, so that it builds on what they agree. A wave declared with ready tasks and no goal has none
- **Review**: one look at the wave as a whole
  - It covers the wave's own change, not what the plan or an upstream brought in, but how the wave resolved conflicts with that
  - Findings `critical` and `high` reject. The factory turns them into one fix task by itself, up to 3 per wave (`REVIEWER_FIX_CAP`); the wave builds and is reviewed again
  - A finding that was rejected with a reason and that the reviewer keeps open is ruled on by the orchestrator first, once: waived it is closed, and with no rejecting finding left the review counts as an approval; upheld it goes into the fix task with the ruling. A task's own review works the same
  - Once the fix tasks are used up the wave is `blocked`, reason `rejected`. Its orchestrator rules first, at most twice per wave, counted together with failed suites; then, or without an orchestrator, the supervisor adds a task or cancels
  - When a wave needs no final review, what else it checks and who fixes medium findings: [runbook, "Review"](../../../.docs/agent-factory.md#review)
- **Full suite** (`merge_gates`): after the approval, never before a review. At the merge it runs again only if the plan's branch moved. If it fails, the wave is `blocked`, reason `gates`: its orchestrator rules, or it is tried again once the target passes
- **Message**: once a goal's wave passed the review, its orchestrator writes the title and sentences of its commit; without them the wave blocks before its merge ([commit messages](../README.md#commit-messages))
- **Merge**, also when the wave changed nothing, since dependents wait for it
  - A wave of a plan: a merge commit on the plan's branch that keeps the wave's commits
  - A wave without a plan: one commit on the target ([what a landing leaves](central-worktree.md#what-a-landing-leaves-on-a-target))
  - The wave's commits are never rewritten, because dependents hold them: when the change arrives a second time through the target, the factory's git knows them as merged and nothing conflicts
- A wave never waits silently: its view names what it waits for, and whatever needs the supervisor is told as a notice

## Keeping branches up to date

A **sync** merges what is new in the branches a branch builds on:

```
target ──> plan's branch ──> wave's branch ──> each task's folder
                                  ^
        built upstream waves ─────┘   (its "sources")
```

A task never merges the target itself, so its diff shows only its own work.

- **By itself**: when a branch moves, one background run brings it to every plan, wave and workspace (the branch and folder of a chat that edits code itself) that builds on it, then to what builds on those, each after everything it builds on
  - One branch that fails or conflicts keeps no other waiting. A lost run is made up for: a wave looks at its upstreams itself before a task starts, before its review and before its merge
- **What is merged**: of the repository's target only a tip that passed the full checks; the branches of plans and upstream waves as they are, since waiting for their checks would undo the early start. A review, a merge and a landing bring the target in as it is, as the full checks follow
- **Upstreams of other plans** arrive like those of the own plan. An open upstream hands in its branch, a merged one its own last commit, never the rest of its plan
  - Work that an older release copied or squashed instead of merging comes through the target only. A landing's [clean history](central-worktree.md#what-a-landing-leaves-on-a-target) is no such case: the factory's git takes the landed commits for merged
- **When**: a plan until it landed; a wave while it builds, also after a rejection. During a review the branch stands still, so that the reviewer judges a fixed state
- **Who hears of it**: a wave's orchestrator, when the change touches files of its unfinished tasks. Coders get the new code between two steps of their work, never while a tool runs
  - It is woken only when a conflict is predicted, or when the wave stands still for any cause, for example a stopped task or tasks that can never start: then once per standstill, with the reason; any other sync comes with its next turn and holds nothing back
- **Nothing else moves a wave's branch**: only its own tasks and these syncs. `tasks.start` refuses it as a target

Code: `src/central-worktree/sync.ts`, the waves' side in `src/wave/wave-sync.ts` and `wave-queue.ts`.

### Conflicts

A conflict merges nothing, leaves the branch clean for everybody else, and becomes work at once:

| Conflict of | Becomes | Meanwhile |
|---|---|---|
| a wave with its plan's branch or an upstream | a task of the wave that resolves it | no other task of the wave starts, its orchestrator plans nothing new, it is neither reviewed nor merged |
| a plan with its target | a **fix wave** `<plan>/fix-<n>` on the plan's branch, even before any wave merged | the plan's other waves go on and can start; the plan does not land |

- One conflict is worked on at a time. Merging the resolution records the conflicting commit as merged, so it does not come back
- **A wave blocks** (`conflict`) when:
  - the conflict is in a file that `factory.yaml` protects, which no task may touch
  - the conflict task was cancelled; `waves.retry` tries again
  - its review and merge met more than 2 conflicts against the same target commit. Conflicts met by syncs do not count
- **A plan** gets one fix wave per conflicting commit, without a limit. If that wave ends without resolving it (e.g. cancelled), or the file is protected, the landing fails and names the conflict

## A plan from approval to landing

### Start

- **Approval starts the plan at once**, whatever its goals link to; no chat has to stay open. After the start the approval is final
- **Refused**, among others: open questions in the plan, a goal whose title is no conventional commit title like `feat: text`, a branch that has the plan's name already
- **Where it lands** is decided by the approval: the branch the approving session works towards, else the one checked out. Approving again before the start decides anew. In another repository it is the branch checked out at the start
- **Waves**: every goal gets one right away, waiting where links say so. Two exceptions come later by themselves:
  - goals that need a merge in another repository, also through an upstream that has no wave yet
  - goals of a plan that asked for an architect (`architect: yes`), until it is done

### Landing

A plan lands by itself, as a whole, once

1. every wave of it is merged or cancelled, and every goal, in every repository, has a merged wave
2. its links allow it ([table](#what-a-link-holds-back))

The factory then merges the target into the plan's branch, proves the result with the full checks, and lands it: one commit per wave with a goal, below a merge commit with the plan's [message](../README.md#commit-messages) ([what a landing leaves](central-worktree.md#what-a-landing-leaves-on-a-target)). With several repositories, the one others build on lands first, and a failure stops those after it.

| The landing meets | What happens |
|---|---|
| a link that holds it back | Nothing is recorded as failed; it lands by itself later. `plans.finish`, the landing by hand, is refused and names the waves |
| a plan without a commit message | Refused before the target is merged in; nothing counts as failed and the plan shows as `running`. The supervisor is told once; the plan lands by itself once `commit_title` and `commit_body` stand in the plan record |
| a conflict with the target | A fix wave, see [Conflicts](#conflicts) |
| failed checks, or uncommitted changes in the plan's own folder that do not apply | A fix wave, at most 3 per plan; then the landing fails and the supervisor is told. The fix wave starts without a gate proof; its result passes the merge checks like any wave. With no fix wave left, a branch [known red](#a-wave-from-start-to-merge) fails the landing with the recorded failure: `gates.prove` of the plan's branch, then `plans.finish` |
| uncommitted files of the owner in the target's checkout that it would overwrite | It waits, tells the supervisor once per state of the branch, and lands once they are gone |

### States of a plan

| State | A plan that |
|---|---|
| `draft` | is not approved |
| `parked` | is not approved and was set aside by the owner |
| `ready` | is approved and about to start |
| `running` | has started, and something of it can go on |
| `waiting` | has started, and only links hold it back: the start or merge of its waves, or its landing |
| `stuck` | needs someone: its start was refused, its landing or architect failed, a repository is gone, it waits for a wave that is blocked or cancelled, or for a deleted goal, or a wave of its own is blocked or stands still and nothing else of it goes on. A wave stands still when nothing of it runs or can start and nobody was asked, for example after its last task was stopped. While its orchestrator is still to be told of that, or to rule on the block, the plan stays `running` |
| `done` | has landed |
| `cancelled` | ended because all its waves were cancelled |

### Stopping and deleting a plan

- **Stop** (`plans.stop`, the owner's): cancels the plan's open waves and makes it a `draft` again. It neither lands nor is synced with its target from then on
  - Merged waves and all branches stay. Approved again, it goes on from them, with new waves for its other goals
  - Refused while the plan lands. One that landed before and was reopened only loses its open waves
- **Delete**: only a plan that is not being built. Its goals go with it, except those a goal of another plan links to. Code and branches stay

### Nothing is lost by a crash

`plans.start` without a plan starts and wakes whatever is due. The factory calls it after each landing and change of links; gigachad's backend also calls it every 5 minutes.

- It catches up missed starts, waiting waves and held landings, and finishes landings that were cut off. Repeated or simultaneous calls start nothing twice
- An architect whose process died is started again, after the agent it left at work has lost its tools and been ended; after three times in a row the plan reads `stuck`
- A failed landing is not repeated by it: it is tried again when a wave of the plan ends, or by `plans.finish`

## When plans change

A link can be added or removed until the dependent's plan has landed. The change takes effect with the write.

| Change | Effect |
|---|---|
| Link added before the wave starts | The wave waits for the upstream |
| Link added to a wave that has started | It works on. The upstream's code comes in by a sync once built; review and merge wait |
| Link added after the wave merged | Only the plan's landing still waits |
| Link removed before the wave merged | Nothing waits for the upstream any more. Code of it that is already in the branch **stays** and counts as the wave's own change, so its review shows it |
| Link removed after the wave merged | The upstream's code lands with this plan, maybe before its own. The supervisor is told when it belongs to another plan and the target lacks it |
| Upstream wave cancelled, or its goal deleted | The dependent is **not** cancelled: it keeps its work and waits, and its supervisor is told once |
| Goal moved to another plan | Its links stay. Its waiting wave disappears, and the other plan declares a new one |

- **Why code is never taken back out**: dependents already hold it, and git would treat a revert as the newer decision: the upstream's code would then be missing without a word when it arrives through the target
- **Ways on after a cancelled upstream**: a new wave for its goal, or removing the link. After a deleted goal: removing the link
  - A wave without a goal changes its own `after` (`waves.update`) while none of its tasks started; after that it can only be cancelled
- **A wave cannot be removed** (`waves.remove`) while a goal of a plan that has not landed links to its goal
- **The text of a goal** can change until its wave is reviewed. After that a change is a new goal

Code: `src/plan/link-changes.ts`.

## Reading and changing the graph

- **`graph.get`**: every open plan with its goals, their waves and links. Open means neither landed, cancelled nor parked; drafts are included. It carries a `revision`, which stands for exactly this state
- **`graph.goal`**: one goal in full, or one of its contracts, word for word
- **`graph.apply`**: changes the graph in one batch built on a `revision`: adds and removes links, moves goals between plans, each with a reason
  - All or nothing, judged on the state the batch ends in. So one batch can turn a link around
  - A refusal that starts with `stale:` means that something the batch touches changed since the revision: read again, rebuild the batch. Changes elsewhere do not matter
  - A goal moves only before it has started, and between two plans that are both approved or both not
  - The answer names the contracts a moved goal no longer has (they stay in the old plan's store), and each plan that now waits as a whole for another one: a plan lands only once its target holds everything its goals link to

Who may change what. The factory knows the caller's role from its session, not from a parameter:

| `graph.apply` by | Links of | Moves |
|---|---|---|
| supervisor | any goal of an open plan | any goal that has not started |
| architect | goals of its own plan, started or not; goals of another open plan that have not started | none |
| orchestrator | goals its own wave serves | none |

- The goal that *waits* decides whose link it is. The one it needs may have started and may be in any open plan
- A supervisor can also edit `after` of a specification with its `brainstorm` tool; the same faults are refused

## Who does what

| Who | Decides in planning |
|---|---|
| **Owner** | What is wanted: ideas, decisions, specifications, goals that contradict each other. Approves plans |
| **Supervisor** | Runs plans for the owner: records plans and approvals, sets links, changes contracts, answers questions, declares or corrects waves, retries and cancels. All of it is recorded |
| **Architect** | [Optional](#the-architect), once per plan and repository, after the approval and before the waves: writes the contracts between the goals and sets links, also between goals of other open plans |
| **Orchestrator** | One per wave with a goal: tasks, their order and contracts; links of its own goals when it finds a real need. Answers its coders; rules on a blocked task or a rejected wave twice, then the supervisor does |
| **Coder, documenter** | The change itself; may ask and leave notes |
| **Reviewer** | Approves or rejects, never edits |
| **Factory** | Everything that follows from the state: starts, syncs, fix tasks, merges, landings, who is told |

- **Contract**: a written agreement on an interface, stored with the plan. Two waves that both build against a contract need no link, which is the cheapest way to make work parallel. A change of a contract reaches every open wave that lists it

### The architect

**When a plan gets one**: the supervisor decides, with `architect: yes` on the plan record. The default is `no`, and nothing turns it on by itself. What the owner says wins over these rules:

| Work | What plans it |
|---|---|
| a plan with several goals, or whose goals share interfaces, or that overlaps with another open plan | an architect |
| a plan with one clear goal | no architect: its orchestrator alone |
| a tiny change | no plan: a single task in the fast lane (`tasks.start`) |

The supervisor writes why, with or without an architect, as the `reason` of that write of the plan record.

- **What it does**: writes the contracts between the plan's goals and sets links ([who may change what](#reading-and-changing-the-graph)). It moves no goal
- **What it only hands over**: `proposals` for what it may not do, e.g. splitting or moving a goal, and `goal_conflicts`, goals that contradict each other, which the owner decides. The notice of its turn holds both; with a conflict it needs an answer
- **Architects of different plans may run at once.** What keeps them apart is the batch of `graph.apply`: it is refused as `stale:` when a goal it names was written after its `revision`, so of two batches on one revision that touch the same goal exactly one is written. There is no queue of architects
- **Other plans are told**: after each turn, done or failed, the supervisor of every other open plan whose goals' links the turn changed gets one message in the pool `repository/<repo>`
  - Per goal the net change of the turn, the reasons, and how to object: `graph.apply` itself, or `intercom` to the supervisor of the architect's plan, who is also the sender
  - A supervisor that cannot be told is logged; the others are still told and the turn ends
  - A turn whose process died is reported by the plan's next turn, once the agent it left is ended; until then the other plans are not told

## Messages

A plan's agents see the graph, but not the intentions behind another wave or plan. So its agents message each other with the tool `intercom`, in **pools**: groups whose members may write to each other. How a pool stores and delivers, and what it guarantees: [message pools](../../harness-bridge/.docs/message-pools.md).

| Pool | Members | Settles |
|---|---|---|
| `orchestrator/<wave>` | a wave's orchestrator and its supervisor | decisions the goal and contracts leave open, changed requirements |
| `plan/<plan record id>` | the orchestrators of the plan's waves and of the waves linked with them | interfaces, shared files, timing |
| `repository/<repo>` | the supervisors of the live plans | what concerns several plans |
| `coder/<wave>/<key>`, `coder/<task>` | one coder (or documenter) and its **partner**: the wave's orchestrator, else whoever supervises | what the coder's request leaves open, and what it passes on |
| `wave/<wave>` | the wave's coders until their task is final or dropped (one that waits, is blocked or is under review reads a message with its next run) and its running reviewers; reviewers also see the orchestrator | names, shared files and facts between tasks, what a reviewer cannot tell from the diff |
| `architect/<plan store>` | a plan's running architect and its supervisor | what the specifications leave open |

- **Nobody in `wave/<wave>` is above another**: every question there needs a `default`, and what changes a task's scope or a contract still goes to the orchestrator
- **A message in `wave/<wave>` starts no resting task**, and the orchestrator is not told of it
- **Reviewers and architects have a seat only while they run**, under their session's id: later messages go back to the sender
- **Membership is computed** from the plans, links and waves at each use
- **Addressed to whoever is in charge**: the supervisor of a wave is the session that supervises it at delivery, so a successor gets what is undelivered and can answer what is open
- Orchestrators of linked waves in different plans share both plan pools: a message between them names the `pool` as well as `to`

What a message sets off:

| To | Effect |
|---|---|
| a coder | [A coder's messages](#a-coders-messages) |
| an orchestrator | Any message starts a turn while its wave orchestrates or builds, except one that came back more than a day after it was sent; in another stage it waits for the next turn. A turn gets everything waiting at its start, and what arrives meanwhile between its steps, so several messages cost one turn |
| a reviewer or an architect | Goes into its running turn |
| a supervisor | A turn in its session, at once or when that session can take it. Until then the message waits |

- **A question carries what the asker does meanwhile** (`default`). Only a coder asking its partner and an orchestrator asking its supervisor may leave it out: then the coder's task pauses, or the wave rests once nothing else can go on, until the answer
- **The orchestrator's question is also the wave's notice**: the supervisor answers with `waves.message`, as the owner does from the app. The question's text names that call with the question's id, a coder's names `tasks.message`: a chat that owns a plan need not hold the factory's `intercom`
- **Nothing is lost silently**: a message its recipient can no longer get, e.g. because its wave ended, comes back to its sender
- **An agreement counts only once it is written down** in the graph (a link), a specification or a contract. The message itself changes nothing and binds nobody: only what is written there does the factory act on, and later agents never see the conversation
- **Same name, other pools**: genai-host's `intercom` is for messages between the user's sessions, whatever they work on. The factory's agents are no members there
- **Measured**: every message is a row in the factory's figures (`figures.export`, `messages`): whether and when it arrived and was answered

### A coder's messages

The pool exists from the task's declaration, so a message can wait there for a task that has not started. What the coder sends:

| Sent | Effect on its task |
|---|---|
| `ask` without `default` | Pauses it (`waiting_answer`) before the coder takes another step. Words of the factory already on their way to the coder (contract notes, syncs, notices) reach it first |
| `ask` with `default` | None |
| `send` | None: it waits for the partner |

- A paused task goes on with the answer. A question nobody can get any more comes back and ends the pause too, naming who is in charge
- A question answered before the task paused pauses nothing

What a message to the coder does:

| Task | Effect |
|---|---|
| not started | Waits, and is given to the coder at its start |
| running | Goes into the running round |
| waiting for an answer | The answer resumes the round, as does a word of the owner or the supervisor. Another message is read with the next turn |
| resting, or finished and open to messages | Starts new rounds. A message sent before a cancel does not undo it |
| merging | Waits until the merge ended |
| done in a wave, dropped or deleted | The coder has ended: the pools return the message |

- **`tasks.message`** (and the message of `tasks.retry`) writes into the coder's pool from the partner's address, so it works for a task that has not started too. It answers the question it names, else the one the task waits with; the answer to another question does not end the wait. The coder is told whether the owner or the supervisor spoke
- **The orchestrator is told** what the owner or the supervisor said to its coder, in a turn of its own or the running one

For the orchestrator:

- It answers a coder's question with `reply`. One it cannot settle it asks in `orchestrator/<wave>` and ends its turn: the coder stays paused until the orchestrator replies
- A coder's question that a turn left open, with no question of its own to the supervisor since, is noted to the supervisor, once per question
- The wave leaves `building` only once a turn got every message its coders sent

A task worked in a user's own Pi, not by a runner (`src/pi/task-session.ts`):

- The Pi holds the task's lock while it runs, merges or waits for an answer. Any other rest, the session's end, or a run that does not start within 30 seconds releases it
- While it holds the lock, messages reach the coder in that Pi and no runner starts. `tasks.cancel` answers `busy`, as does `tasks.retry`, which for a task waiting for an answer is refused as always. The way out is `/factory cancel` in the Pi, or closing it: the cancel stays asked for, and the runner of an open wave completes it once the Pi lets go. A task outside one is cancelled again by hand
- An answer typed into the paused Pi counts as the owner's
- If the task went on in another process since the session was opened, the Pi refuses typed messages and asks to open the session again
- An `ask` without `default` beside other tool calls pauses the task at the run's end. While the question is open, the tool calls of the next step are refused

Code: the pools' members `src/plan/message-kinds.ts`, `src/plan/coder-kind.ts` and `src/plan/run-kinds.ts`, their holder `src/agents/message-host.ts`, the coder's side `src/task/coder-inbox.ts` and `src/wave/coder-delivery.ts`.

## Worked example

Both plans are approved on the same morning and land on `master`:

```mermaid
flowchart LR
  subgraph S["Plan 'search'"]
    S1["index"]
    S2["search page"]
  end
  subgraph R["Plan 'reports'"]
    R1["report builder"]
    R2["report templates"]
  end
  S2 -- needs --> S1
  R1 -- needs --> S1
```

| # | What happens | Why |
|---|---|---|
| 1 | Both plans start. The waves of *index* and *report templates* run; *search page* and *report builder* are queued | No plan waits. Only two goals have links |
| 2 | *report templates* is reviewed and merges into `reports` | It needs nothing from anybody |
| 3 | The last task of *index* merges: it is built. *search page* and *report builder* both start | "Built" is enough to start. Each is cut from its own plan's branch, with the branch of *index* merged in |
| 4 | The review of *index* has a `high` finding. The factory adds a fix task; the other two work on | Built counts from the first time on |
| 5 | The fix merges into *index* and reaches both dependents by a sync. In *report builder* it conflicts, so a conflict task comes first | Later changes of an upstream arrive by themselves; a conflict is work of the wave that meets it |
| 6 | All tasks of *report builder* are done, but *index* is still in its second review. *report builder* waits, reading `building` | Its review needs *index* merged |
| 7 | *index* merges into `search`. *report builder* gets its last commit, is reviewed on its own change only, and merges into `reports` | The link is fulfilled for the merge. The commits of *index* are now part of the branch `reports` too |
| 8 | All waves of *reports* are merged, yet the plan does not land. It reads `waiting` and names the wave of *index* | `master` does not hold the merge of *index*. Landing now would put a part of `search` there |
| 9 | *search page* merges, and `search` lands on `master`: a commit for *index*, one for *search page*, and the plan's merge commit above them | All its goals are merged, and no link leads out of the plan |
| 10 | The factory wakes *reports*: `master` is merged in without a conflict on *index*, the result is tested, `reports` lands | For the factory's git, `master` now holds the very commits of *index* that `reports` already has |

What the owner can learn from it:

- *report builder* never needed *search page*, yet step 8 waits for it: `search` lands as a whole. If that matters, move *index* into a plan of its own before it starts, or have both sides build against a contract instead of the link
- Removing the link at step 8 lands `reports` at once, and brings *index* onto `master` before the rest of `search`. The supervisor is told so
- Had *index* been cancelled at step 4, *report builder* would have kept its work and waited for a new wave of that goal, or for the link to be removed
