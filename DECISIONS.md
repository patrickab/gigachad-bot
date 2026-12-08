# Decisions

Generated from the decision log of the repository's brainstorm when a plan lands; edit the decisions in the brainstorm, not here.

## Stores live in ~/.pi/memory_store, one per repository (decision-1)

Per machine, not committed; only rendered views go into the repository.

Answers: question-1
Ideas: idea-1

## Rendered on every merge to main by the factory and by /repomix (decision-2)

The factory renders the committable view at each merge to main; /repomix renders too and injects the module map programmatically (not agent output). The /repomix agent reads the repomix output and cross-checks the map for concise, relevant, current content.

Answers: question-2
Ideas: idea-1

## repo-map is its own small repository, a plugin of memory-store built on its log primitive (decision-3)

Little code: tree, descriptions, facts, staleness, render.

Answers: question-4
Ideas: idea-1

## architecture.md stays a pure /repomix output, not part of the repo-map (decision-4)



Answers: question-6
Ideas: idea-1

## Today's stores move with a one-time migration script (decision-5)

Run by the supervisor at deploy, then deleted.

Answers: question-7
Ideas: idea-1

## Agents stop reading .docs/; the memory store is the source of truth (decision-6)

Whatever agents write in the repo-map may also be rendered to .docs/<name>.md for humans.

Ideas: idea-1

## Stale module-map parts are refreshed by /repomix and by scouts (decision-7)

repo-map computes the stale entries; /repomix refreshes all of them; between runs scouts get the stale lines of their area to update.

Answers: question-5
Ideas: idea-1

## memory-store becomes a TypeScript (Bun) package that absorbs the record/log primitive, schemas and renderers (decision-8)

The factory's records.ts, field schemas and jsonl-to-markdown rendering move into memory-store; the factory and repo-map call it as a library. Plugins (repo-map, factory logs) declare their schemas and renderers there.

Answers: question-8, question-3
Ideas: idea-1

## The repo-map's subjects are free, with three fixed rules (decision-9)

One subject per file; every claim cites file:line; every file has a one-line subject for the index. The module map is the only fixed part.

Answers: question-9
Ideas: idea-1

## The planner names every reading list; map files are ordered oldest change first (decision-10)

Every path except the fast lane goes through the planner; the architect does not always run. Planner names an orchestrator's map files, the orchestrator a coder's. In every context, map files are ordered by last change, oldest first, so the cached prefix survives.

Answers: question-10
Ideas: idea-1

## Module map: stored as one log entry per path, rendered as an indented tree with one line per entry (decision-11)

Stored: {path, line, stamp} per described path in a jsonl log (agent-friendly: one entry is one write, diffable, stale per entry). The tree is computed from git ls-files at render. Rendered to the same markdown for agents and humans: indented list, folders with trailing '/', '— description' after each name, no box-drawing characters (they cost tokens), ★ for entry points, generated/vendored folders and test folders collapsed to one line. Undescribed paths render with '— ?' so the gap is visible.

Ideas: idea-1

## New repositories ~/git/memory-store and ~/git/repo-map (TypeScript, Bun), registered with the factory (decision-12)



Answers: question-11
Ideas: idea-1

## memory-store drops its MCP server: CLI plus library (decision-13)

Pi tools come from the plugins.

Answers: question-12
Ideas: idea-1

## The module map describes every path that is not gitignored (decision-14)

Every folder and every file from git ls-files, no collapsing; this replaces the collapsing in decision-11.

Answers: question-13
Ideas: idea-1

## The module map takes an optional exclude list beside .gitignore (decision-15)

Three layers: .git/ is always excluded (hardcoded); .gitignore is respected; an optional .repomapignore in the repository root (gitignore syntax, e.g. assets/**, *.lock) leaves out further tracked paths. Excluded paths are neither described nor reported stale. Without .repomapignore: every tracked path. Extends decision-14.

Ideas: idea-1

## Entities relate to each other generically; the view renders the roots as cards with their related entities layered inside (decision-16)

Any record (idea, question, decision, plan, specification) and factory entity (plan, wave, task) may name the entities it comes from; that is the only link kind. Roots are entities nothing points above: usually ideas, but any entity can be a root and there can be many. No fixed hierarchy is handcrafted; a question raised by a decision is simply a question that names that decision.

Answers: question-14
Ideas: idea-2

## Factory work starts from the brainstorm: the supervisor writes plan and specifications, the owner approves, brainstorm.flush writes the plan file (decision-17)

brainstorm.flush already writes the plan file (plans.write) from the approved specifications. The supervisor never calls plans.write directly for brainstorm work. Each goal written by flush carries the ideas of its specification, so the tree shows the plan's waves and tasks under those ideas. A plan spanning several repositories is one brainstorm plan flushed per repository.

Answers: question-15
Ideas: idea-2

## Every agent's context is traceable and visualized (decision-18)

Per agent: its exact first context (system prompt, first message, the files they name) shown as its parts in order with their size in tokens and which part was cached, so inefficiencies stand out; per repository the rendered .docs/. Opened from the tree and the agents table.

Answers: question-16
Ideas: idea-2

## The tree replaces the grouped lists (decision-19)

Cards layered by relation, roots at the top; open questions marked, with a filter 'open only'. The exact rendering stays open and is easy to change.

Answers: question-17
Ideas: idea-2

## One action table in the factory code is the single source of action texts (decision-20)

The schema, a help action and the README reference are generated from it; whatever is easiest to keep in sync.

Answers: question-18
Ideas: idea-3

## Each role gets exactly the tools and actions it needs, declared in one place (decision-21)

Agents' own tools get the same slimming. Per role one declaration of its tools and factory actions, next to the role's context declaration in src/context-launcher.ts.

Answers: question-19
Ideas: idea-3

## Every failed tool call is logged deterministically and shown in plans.report (decision-22)

Per call: role, agent, tool, action, error. The retro reads them; no separate before/after study.

Answers: question-20
Ideas: idea-3
