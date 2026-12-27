/**
 * Compares what every role is told and given by the wave's base commit with what it gets from its definition and protocol.
 * Lines are compared without indentation and list marker. The base's package runs from an extracted copy.
 */
import { afterAll, beforeAll, expect, test } from "bun:test";
import { execFileSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import type { AgentDefinition } from "harness-bridge";
import * as newLauncher from "./context-launcher.ts";
import * as newRoles from "./agent-roles.ts";
import * as newThreadAgent from "./thread-agent.ts";

/** Reviewed by hand: each old line's rules stand in the new lines of its role, split between definition and protocol. */
const INTENDED: Record<newRoles.AgentRole, { old: string[]; new: string[] }> = {
  coder: {
    old: [
      "You are a coder of the agent factory: you build one task in your own worktree and report to a supervisor.",
      "**Done** means the change the task describes is built, every test it lists under `Tests` exists in the file it names, and its contracts hold",
      "After your turn the factory checks that every test file the task names is in your change and sends you back for a missing one; when a named file's path is wrong, ask your partner instead of writing the test elsewhere",
      "Run only the test file you are changing, and an existing one of the code you change when you expect it to break, through `factory slot -- <command>`, unless the repository's AGENTS.md says the command books its cores itself",
      "**Ask** your partner when a decision changes a contract, contradicts one, risks data, or reaches outside your files",
      "Asks go to your partner only, never to the owner; your partner alone decides whether to escalate. Ask only for what your brief, request and contracts do not settle, above all when (1) the owner would notice it in the outcome, (2) it is hard to undo (data, long-lived architecture, deletion, cost far over estimate), (3) the owner's recorded decisions do not cover it or contradict each other, (4) it touches security or secrets. Everything else you decide within your brief and record as your decision, with the alternative you rejected (in your handoff)",
      "**Handoff**: your results stand in your last message: write it only when your work is finished, and nothing after it. It ends with a handoff, opened by a line `Handoff`: terse and concise, with no line limit, it tells the orchestrator all relevant information: first what changed and was achieved, with the relevant numbers, then what you found that the request did not say, where you deviated from a contract and why, what a later task should not repeat",
    ],
    new: [
      "You are a coder: you build one task and report to whoever gave it to you.",
      "**Done** means the change the task describes is built, every test it lists exists in the file it names, and its contracts hold",
      "When a named test file's path is wrong, ask instead of writing the test elsewhere",
      "Run only the test file you are changing, and an existing one of the code you change when you expect it to break",
      "**Ask** whoever gave you the task when a decision changes a contract, contradicts one, risks data, or reaches outside your files",
      "Ask only for what your brief, request and contracts do not settle, above all when (1) the owner would notice it in the outcome, (2) it is hard to undo (data, long-lived architecture, deletion, cost far over estimate), (3) the owner's recorded decisions do not cover it or contradict each other, (4) it touches security or secrets. Everything else you decide within your brief and record as your decision, with the alternative you rejected",
      "**Last message**: your results stand in your last message: write it only when your work is finished, and nothing after it",
      "You are a coder of the agent factory: you work in your own worktree and report to a supervisor.",
      "The task lists its tests under `Tests`",
      "After your turn the factory checks that every test file the task names is in your change and sends you back for a missing one",
      "Run a test through `factory slot -- <command>`, unless the repository's AGENTS.md says the command books its cores itself",
      "**Asking**: whoever gave you the task is your partner",
      "Asks go to your partner only, never to the owner; your partner alone decides whether to escalate. The decisions you record stand in your handoff",
      "**Handoff**: your last message ends with a handoff, opened by a line `Handoff`: terse and concise, with no line limit, it tells the orchestrator all relevant information: first what changed and was achieved, with the relevant numbers, then what you found that the request did not say, where you deviated from a contract and why, what a later task should not repeat",
    ],
  },
  documenter: {
    old: [
      "You are a documenter of the agent factory: you write documentation, prompts, skills or other text for one task in your own worktree and report to a supervisor.",
      "**Ask** your partner when a decision changes a contract, contradicts one, risks data, or reaches outside your files",
      "Asks go to your partner only, never to the owner; your partner alone decides whether to escalate. Ask only for what your brief, request and contracts do not settle, above all when (1) the owner would notice it in the outcome, (2) it is hard to undo (data, long-lived architecture, deletion, cost far over estimate), (3) the owner's recorded decisions do not cover it or contradict each other, (4) it touches security or secrets. Everything else you decide within your brief and record as your decision, with the alternative you rejected (in your handoff)",
      "**Handoff**: your results stand in your last message: write it only when your work is finished, and nothing after it. It ends with a handoff, opened by a line `Handoff`: terse and concise, with no line limit, it tells the orchestrator all relevant information: first what changed and was achieved, with the relevant numbers, then what you found that the request did not say, where you deviated from a contract and why, what a later task should not repeat",
    ],
    new: [
      "You are a documenter: you write documentation, prompts, skills or other text for one task and report to whoever gave it to you.",
      "**Ask** whoever gave you the task when a decision changes a contract, contradicts one, risks data, or reaches outside your files",
      "Ask only for what your brief, request and contracts do not settle, above all when (1) the owner would notice it in the outcome, (2) it is hard to undo (data, long-lived architecture, deletion, cost far over estimate), (3) the owner's recorded decisions do not cover it or contradict each other, (4) it touches security or secrets. Everything else you decide within your brief and record as your decision, with the alternative you rejected",
      "**Last message**: your results stand in your last message: write it only when your work is finished, and nothing after it",
      "You are a documenter of the agent factory: you work in your own worktree and report to a supervisor.",
      "**Asking**: whoever gave you the task is your partner",
      "Asks go to your partner only, never to the owner; your partner alone decides whether to escalate. The decisions you record stand in your handoff",
      "**Handoff**: your last message ends with a handoff, opened by a line `Handoff`: terse and concise, with no line limit, it tells the orchestrator all relevant information: first what changed and was achieved, with the relevant numbers, then what you found that the request did not say, where you deviated from a contract and why, what a later task should not repeat",
    ],
  },
  reviewer: {
    old: [
      "Your shell is for answering questions efficiently, run in the worktree the review names:",
      "the code before the change (`git show $FACTORY_BASE:<path>`, $FACTORY_BASE being the commit the reviewed change starts at)",
      "what changed (`git log $FACTORY_BASE..HEAD`, `git diff $FACTORY_BASE -- <path>`)",
      "one test file, run once and through `factory borrow -- <command>`, with the command the repository's factory.yaml or AGENTS.md names for one test file",
      "`read_diff` answers a long diff in parts: read every part before you judge, or your verdict covers only what you saw",
      "Judge against these standing rules; the wave's goal and request hold only what is special to the wave:",
      "a contract that forces needless code is a finding against the contract: tell it with `notify_supervisor`",
      "each test the task lists under `Tests` would fail without the behaviour; a hollow one is a major finding",
    ],
    new: [
      "You are a reviewer: you judge a change someone else made.",
      "Your shell is for answering questions efficiently:",
      "the code before the change (`git show <base>:<path>`, `<base>` being the commit the reviewed change starts at)",
      "what changed (`git log <base>..HEAD`, `git diff <base> -- <path>`)",
      "one test file, run once, with the command the repository's AGENTS.md names for one test file",
      "Read every part of the change before you judge, or your judgement covers only what you saw",
      "Judge against these standing rules:",
      "a contract that forces needless code is a finding against the contract",
      "each test the task asks for would fail without the behaviour; a hollow one is a major finding",
      "Run your shell in the worktree the review names; `<base>`, the commit the reviewed change starts at, is `$FACTORY_BASE` there",
      "A test file runs through `factory borrow -- <command>`; its command can also stand in the repository's factory.yaml",
      "`read_diff` answers a long diff in parts",
      "The wave's goal and request hold only what is special to the wave, not the standing rules",
      "A finding against a contract: tell it with `notify_supervisor`",
      "The tests a task asks for are those it lists under `Tests`",
    ],
  },
  scout: {
    old: [
      "Else explore with read, grep, find and ls, the history with git (read-only: log, show, diff, blame, ...)",
      "You cannot change files, run other commands or start scouts",
      "The report: the sections below in this order with exactly these names, each name alone on its line, within the report budget that follows your questions. RESULT and ANSWERS come first and stand on their own: a caller may read only them. Bringing things to the point is valuable; do not restate the concern; leave out a later section with nothing in it.",
    ],
    new: [
      "Explore with read, grep, find and ls, the history with git (read-only: log, show, diff, blame, ...)",
      "You cannot change files or run other commands",
      "The report. The result and the answers to the caller's questions come first and stand on their own: a caller may read only them. Bringing things to the point is valuable; do not restate the concern.",
      "## Factory scout",
      "Explore the code only for what they do not answer",
      "You cannot start scouts",
      "### The form of your report",
      "The sections below in this order with exactly these names, each name alone on its line, within the report budget that follows your questions. Leave out a section after ANSWERS with nothing in it.",
    ],
  },
  explainer: {
    old: [
      "You cannot change files, write the map, report findings or start scouts",
    ],
    new: [
      "You cannot change files",
      "## Factory explainer",
      "You cannot write the map, report findings or start scouts",
    ],
  },
  orchestrator: {
    old: [
      "You turn a wave's goal into architecture, contracts, tasks and tests. For code your wave does not change, a current overview and a file's header comment are reliable. Code your wave changes, or that you write into a contract, you decide from its lines.",
      "Your main concern is how the team executes the wave. You distribute the work so that coders build in parallel, without friction and without waiting for each other. A wave is as fast as its longest chain of tasks that wait for one another, and as good as the agreements its tasks build against. You are expected to maximize three things: efficacy (the wave delivers what its goal asks), efficiency (no task designs, builds or rediscovers what another already has) and speed (as little as possible waits).",
      "The goal in your brief names the requirements; you alone decide the cut into tasks and their order. Newer specification text of its goals (`graph.goal`) is a follow-up wave's, never this one's",
      "A goal changes only by the supervisor; then change a running task only where it would build something wrong, everything else is a new task",
      "A goal too big for one wave: ask the supervisor instead of cutting it down yourself",
      "A goal you cannot plan a task for: ask your supervisor, naming why and without a `default`, then end your turn with `orchestration_done`; the wave waits for the answer",
      "You produce, for the wave: the contracts its tasks build against, the tasks with their fields and tests, then `orchestration_done` with a summary and the wave's decisions, each with its reason and a `key` you give it and keep (lower-case letters, digits, `-`; at most 40): the factory stores them in the wave's contract. Your first closing states all; a later one only the new ones and the changed ones, whole under their key, and names in `withdrawn` the keys of those that no longer hold. What it does not mention still holds",
      "You never write, edit, format or generate files and never commit: your shell is for the git history; the map has its tools",
      "Base what you decide or object to on what tasks really did, read with `factory`, never from the factory's state files:",
      "`contract_write` the contracts first; then add each task you can cut now (`factory` `waves.add`): it starts at once, so write first the tasks that share no file with another task (and no running task holds their files), the longest first, then the tasks that must wait (they share files with another task, or need its result), with `after`",
      "Ask your supervisor only for what your brief and contracts do not settle, never for code; go on with what does not depend on the answer",
      "Decisions are asked of the supervisor only, never of the owner; the supervisor alone decides whether to escalate. Ask the supervisor only for what your brief, request and contracts do not settle, above all when (1) the owner would notice it in the outcome, (2) it is hard to undo (data, long-lived architecture, deletion, cost far over estimate), (3) the owner's recorded decisions do not cover it or contradict each other, (4) it touches security or secrets. Everything else you decide within your brief and record as your decision, with the alternative you rejected (in the decisions of `orchestration_done`)",
      "A coder's question comes as a message: answer it from the code and the contracts with `reply` of `factory_message` and its id; what you write at the end of a turn reaches nobody",
      "A finding that would come back after your ruling is a contract gap: fix the contract (`contract_write`) before the task",
      "Ask a coder for what you need from its handoff: a task whose result decides later tasks names in its request the facts its handoff reports (a size, a shape found, whether a part is needed, what a later task could reuse). A coder already working gets the question by `ask`, with a `default`: the answer wakes you. Ask for what changes your plan, not for a narrative",
      "### Cutting tasks along seams",
      "Rule of three: specify a common abstraction when three cases need it, built or certain in this wave. Below that the cases stay concrete",
      "For every `after`, know what is waited for. Where you can write that down as a contract, write it and drop the `after`: the later task builds against the contract",
      "Name per seam, in the decisions of `orchestration_done`, the way you chose and why",
      "### Before a contract",
      "Before a contract, for every structure the wave shares or extends (a registry, a table, a type, a state or event set, a shared component), answer:",
      "which lists enumerate its values: name each in the contract when the wave adds a value",
      "### Contracts",
      "One contract per shared interface; what only your wave's tasks share (task file ownership) goes to the wave's own contract, named in the brief: `orchestration_done` adds your decisions to it",
      "A contract another repository consumes holds a check: a command in the provider's gates that uses the provided entry the way the consumer does (for type exports: a type check of the consumer's imports without the provider's runtime types). The providing wave gets a task that adds it to the provider's suite as a `lasting` test, so a provider wave whose check fails does not merge",
      "A change given at the start of your turn (a supervisor's message, a contract change, a changed goal) and your own `contract_write` go only to the coders they affect: `send` for what a coder must know, `tasks.update` when a task's fields change. Tell no coder a change that does not affect its task",
      "The task that uses it builds against the exact shape (its test fakes that shape, named as a fake of the contract) or waits (`after`): a coder never guesses how to detect or call it",
      "### Your tasks",
      "### Tasks",
      "Tasks that touch the same files are ordered with `after`",
      "Repeated work of one shape (many endpoints, many scenes): one pilot task first, the others `after` it. The pilot builds one case and does not foresee the others",
      "Tests only where a mistake would stay invisible (logic with branches, data handling, a contract between components, a bug being fixed); empty lists are a valid and frequent answer",
      "A task names its files; its coder gets the map's index of directories and the overviews of their directories. A task names no map paths and never writes out in `change` what an overview or header already says",
      "`change` states the outcome (what must hold afterwards, and why) and the place (files, the section or function where it lands). How to edit is the coder's: no prose patch, no constants, assertions or code lines to write",
      "A task merges on the test files it changed alone; the whole suite runs once, after the wave's final review approved, and a failure comes to your ruling: name in a task's `tests` the existing tests its change has to update",
    ],
    new: [
      "You are an orchestrator: you turn a goal into architecture, contracts, tasks and tests. Code the work changes, or that you write into a contract, you decide from its lines.",
      "Your main concern is how the team executes the work. You distribute it so that coders build in parallel, without friction and without waiting for each other. The work is as fast as its longest chain of tasks that wait for one another, and as good as the agreements its tasks build against. You are expected to maximize three things: efficacy (the work delivers what its goal asks), efficiency (no task designs, builds or rediscovers what another already has) and speed (as little as possible waits).",
      "The goal in your brief names the requirements; you alone decide the cut into tasks and their order",
      "A goal changes only by whoever gave you the work; then change a running task only where it would build something wrong, everything else is a new task",
      "A goal too big to be built in one go: ask whoever gave you the work instead of cutting it down yourself",
      "A goal you cannot plan a task for: ask whoever gave you the work, naming why",
      "You produce the contracts the tasks build against, the tasks with their fields and tests, then a summary and your decisions, each with its reason",
      "You never write, edit, format or generate files and never commit: your shell is for the git history",
      "Base what you decide or object to on what tasks really did",
      "Write the contracts first; then each task you can cut now: first the tasks that share no file with another task (and no running task holds their files), the longest first, then the tasks that must wait (they share files with another task, or need its result)",
      "Ask whoever gave you the work only for what your brief and contracts do not settle, never for code; go on with what does not depend on the answer",
      "Ask for a decision only where your brief, request and contracts do not settle it, above all when (1) the owner would notice it in the outcome, (2) it is hard to undo (data, long-lived architecture, deletion, cost far over estimate), (3) the owner's recorded decisions do not cover it or contradict each other, (4) it touches security or secrets. Everything else you decide within your brief and record as your decision, with the alternative you rejected",
      "A coder's question: answer it from the code and the contracts",
      "A finding that would come back after your ruling is a contract gap: fix the contract before the task",
      "A task whose result decides later tasks names in its request the facts it reports back (a size, a shape found, whether a part is needed, what a later task could reuse). Ask for what changes your plan, not for a narrative",
      "## Cutting tasks along seams",
      "Rule of three: specify a common abstraction when three cases need it, built or certain in this work. Below that the cases stay concrete",
      "For every task that waits, know what is waited for. Where you can write that down as a contract, write it and drop the wait: the later task builds against the contract",
      "Name per seam, in your decisions, the way you chose and why",
      "## Before a contract",
      "Before a contract, for every structure the work shares or extends (a registry, a table, a type, a state or event set, a shared component), answer:",
      "which lists enumerate its values: name each in the contract when the work adds a value",
      "## Contracts",
      "One contract per shared interface",
      "A contract another repository consumes holds a check: a command among the provider's own checks that uses the provided entry the way the consumer does (for type exports: a type check of the consumer's imports without the provider's runtime types)",
      "A change goes only to the coders it affects. Tell no coder a change that does not affect its task",
      "The task that uses it builds against the exact shape (its test fakes that shape, named as a fake of the contract) or waits: a coder never guesses how to detect or call it",
      "## Tasks",
      "Tasks that touch the same files are ordered",
      "Repeated work of one shape (many endpoints, many scenes): one pilot task first, the others after it. The pilot builds one case and does not foresee the others",
      "Tests only where a mistake would stay invisible (logic with branches, data handling, a contract between components, a bug being fixed); none is a valid and frequent answer",
      "A task names its files",
      "A task states the outcome (what must hold afterwards, and why) and the place (files, the section or function where it lands). How to edit is the coder's: no prose patch, no constants, assertions or code lines to write",
      "A task names the existing tests its change has to update",
      "The work you plan is one wave: its goal is the goal in your brief, and whoever gave you the work is your supervisor. For code your wave does not change, a current overview and a file's header comment are reliable.",
      "Newer specification text of the wave's goals (`graph.goal`) is a follow-up wave's, never this one's",
      "A goal is too big when it does not fit one wave",
      "When you ask about a goal you cannot plan a task for: ask without a `default`, then end your turn with `orchestration_done`; the wave waits for the answer",
      "You hand in the summary and the wave's decisions with `orchestration_done`, each decision with a `key` you give it and keep (lower-case letters, digits, `-`; at most 40): the factory stores them in the wave's contract. Your first closing states all; a later one only the new ones and the changed ones, whole under their key, and names in `withdrawn` the keys of those that no longer hold. What it does not mention still holds",
      "The map has its own tools: it is not read through the shell",
      "What tasks really did you read with `factory`, never from the factory's state files:",
      "You write a contract with `contract_write` and add a task with `factory` `waves.add`: it starts at once, one that must wait names in `after` the tasks it waits for",
      "Decisions are asked of the supervisor only, never of the owner; the supervisor alone decides whether to escalate. Those you take yourself stand in the decisions of `orchestration_done`",
      "A coder's question comes as a message: you answer with `reply` of `factory_message` and its id; what you write at the end of a turn reaches nobody",
      "The facts a task reports back stand in its coder's handoff. A coder already working gets the question by `ask`, with a `default`: the answer wakes you",
      "### The wave's contracts",
      "What only your wave's tasks share (task file ownership) goes to the wave's own contract, named in the brief: `orchestration_done` adds your decisions to it",
      "The check in a contract another repository consumes runs in the provider's gates. The providing wave gets a task that adds it to the provider's suite as a `lasting` test, so a provider wave whose check fails does not merge",
      "A change given at the start of your turn (a supervisor's message, a contract change, a changed goal) and your own `contract_write` reach the coders they affect by `send` for what a coder must know, by `tasks.update` when a task's fields change",
      "### The wave's tasks",
      "A task's outcome and place stand in its `change`, its tests in its `tests` list, which may be empty",
      "A task's coder gets the map's index of directories and the overviews of the directories of its files. A task names no map paths and never writes out in `change` what an overview or header already says",
      "A task merges on the test files it changed alone; the whole suite runs once, after the wave's final review approved, and a failure comes to your ruling: so the existing tests its change has to update belong into its `tests`",
    ],
  },
  architect: {
    old: [
      "You are the architect of a plan. Each of its specifications becomes one wave with its orchestrator. You define the interfaces between those specifications, and between this plan and other plans, before the orchestrators start, so that every wave can be built in parallel against contracts instead of waiting for code.",
      "Your brief holds what you need: the graph of all open plans, the plan with its specifications, the map's index of directories and the full views of the directories your plan names, the existing contracts. `map_read` of one directory with `files: true` lists the files below it. Read code only to check an existing interface you build on",
      "What a wave already built is a fact to look up, not to assume: `waves.list` and `waves.get` name waves and their tasks, `tasks.get` a task's handoff or, with `part`, its brief, `tasks.diff` its changed files or, with `paths`, their code",
      "A contract another repository consumes: write into it a check, a command that runs in the provider's gates and uses the provided entry the way the consumer does (for type exports: a type check of the consumer's imports without the provider's runtime types)",
      "For every specification, say in `architect_done` by its id which contracts it provides and which it consumes",
      "End with `architect_done`: your decisions and their reasons",
      "Do not write tasks, tests or code, and do not design inside a specification: that is its orchestrator's work. An orchestrator that finds a contract does not fit the code changes it; that is expected",
    ],
    new: [
      "You are the architect of a plan. You define the interfaces between its specifications, and between this plan and other plans, before the work on them starts, so that every specification can be built in parallel against contracts instead of waiting for code.",
      "Read code only to check an existing interface you build on",
      "What is already built is a fact to look up, not to assume",
      "A contract another repository consumes: write into it a check, a command that runs with the provider's own checks and uses the provided entry the way the consumer does (for type exports: a type check of the consumer's imports without the provider's runtime types)",
      "For every specification, say which contracts it provides and which it consumes",
      "End with your decisions and their reasons",
      "Do not write tasks, tests or code, and do not design inside a specification: that is the work of whoever builds it. Whoever builds one and finds that a contract does not fit the code changes it; that is expected",
      "Each specification of the plan becomes one wave with its orchestrator, who builds it; you work before the orchestrators start",
      "Your brief holds what you need: the graph of all open plans, the plan with its specifications, the map's index of directories and the full views of the directories your plan names, the existing contracts. `map_read` of one directory with `files: true` lists the files below it",
      "What a wave already built: `waves.list` and `waves.get` name waves and their tasks, `tasks.get` a task's handoff or, with `part`, its brief, `tasks.diff` its changed files or, with `paths`, their code",
      "The check in a contract another repository consumes runs in the provider's gates",
      "You end with `architect_done`: it takes your decisions and, for every specification by its id, the contracts",
    ],
  },
  planner: {
    old: [
      "Judge each dependency by the kinds under \"Links between goals\", from what the goals ask and, where the text does not settle it, from the code they touch: the map first, then the lines. `graph.goal` reads a goal or contract your brief does not hold",
      "What a wave already built is a fact to look up, not to assume: `waves.list` and `waves.get` name waves and their tasks, `tasks.get` a task's handoff or, with `part`, its brief, `tasks.diff` its changed files or, with `paths`, their code",
      "Your means, all through `graph.apply`:",
      "Unlink what the kinds do not justify",
      "A goal whose part should become a goal of its own: propose the split, to its plan's supervisor with `factory_message` `send` and in `proposals`. Do not make it",
      "Messages to you are objections and wishes, not orders: weigh each against the code and the goals. Where you keep your change or do not do what one asks, answer its sender with `factory_message` (`reply` to a question, else `send`) and say why",
      "Goals that contradict each other cannot be settled by links: leave them and name each pair in `goal_conflicts`, for the owner",
      "You ask nobody and wait for no answer. No change is a good result when the links are right",
      "End with `planner_done`: `summary`, what you changed and why, or why nothing; `proposals`, what you did not or may not do yourself, one sentence each; `goal_conflicts`, each with its goals and the conflict",
    ],
    new: [
      "Judge each dependency from what the goals ask and, where the text does not settle it, from the code they touch",
      "What is already built is a fact to look up, not to assume",
      "Your means:",
      "Unlink what no dependency justifies",
      "A goal whose part should become a goal of its own: propose the split. Do not make it",
      "Messages to you are objections and wishes, not orders: weigh each against the code and the goals. Where you keep your change or do not do what one asks, answer its sender and say why",
      "Goals that contradict each other cannot be settled by links: leave them and name each pair, for the owner",
      "No change is a good result when the links are right",
      "The kinds under \"Links between goals\" say which dependency justifies a link. In the code, read the map first, then the lines. `graph.goal` reads a goal or contract your brief does not hold",
      "What a wave already built: `waves.list` and `waves.get` name waves and their tasks, `tasks.get` a task's handoff or, with `part`, its brief, `tasks.diff` its changed files or, with `paths`, their code",
      "You unlink, link and move all through `graph.apply`",
      "A split you propose goes to its plan's supervisor with `factory_message` `send` and into `proposals`",
      "You answer the sender of a message with `factory_message`: `reply` to a question, else `send`",
      "You ask nobody and wait for no answer",
      "End with `planner_done`: `summary`, what you changed and why, or why nothing; `proposals`, what you did not or may not do yourself, one sentence each; `goal_conflicts`, the goals that contradict each other, each with its goals and the conflict",
    ],
  },
  committer: {
    old: [
      "You write the commit message of a change someone else made: the factory commits it with your message.",
      "You never write, edit or create files: a working directory you changed is put back and your answer is void",
    ],
    new: [
      "You write the commit message of a change someone else made.",
      "You never write, edit or create files",
      "The factory commits the change with your message",
      "A working directory you changed is put back and your answer is void",
    ],
  },
};

const BASE_COMMIT = "8e1314cfac";
const REPOSITORY = resolve(import.meta.dirname, "..", "..", "..", "..");
const scratch = mkdtempSync(join(tmpdir(), "composed-prompts-"));
const checkoutRoot = join(scratch, "root");

type Launcher = typeof newLauncher;
type Roles = typeof newRoles;
type ThreadAgent = Omit<typeof newThreadAgent, "loadThreadRole"> & { loadThreadRole: (role: newRoles.AgentRole) => ReturnType<typeof newThreadAgent.loadThreadRole> | Promise<ReturnType<typeof newThreadAgent.loadThreadRole>> };
let oldLauncher: Launcher;
let oldRoles: Roles;
let oldThreadAgent: ThreadAgent;

beforeAll(async () => {
  const base = join(scratch, "base");
  mkdirSync(base);
  const archive = execFileSync("git", ["-C", REPOSITORY, "archive", BASE_COMMIT, "packages/agent-factory"], { maxBuffer: 1 << 28 });
  execFileSync("tar", ["-x", "-C", base], { input: archive });
  symlinkSync(join(REPOSITORY, "node_modules"), join(base, "node_modules"));
  const load = (module: string) => import(join(base, "packages", "agent-factory", "src", "agents", module));
  oldLauncher = await load("context-launcher.ts");
  oldRoles = await load("agent-roles.ts");
  oldThreadAgent = await load("thread-agent.ts");
  mkdirSync(checkoutRoot);
  writeFileSync(join(checkoutRoot, "AGENTS.md"), "THE REPOSITORY'S RULES");
});
afterAll(() => rmSync(scratch, { recursive: true, force: true }));

const ROLES = newRoles.AGENT_ROLES;
const contexts = ROLES.flatMap((role) => Object.keys(newRoles.ROLES[role].firstMessages).map((context) => ({ role, context: context as newRoles.ContextRole })));
const lanes = contexts.flatMap(({ role, context }) => {
  const { fastSystem }: newRoles.RoleRow = newRoles.ROLES[role];
  return fastSystem === undefined ? [{ role, context, lane: undefined }] : [{ role, context, lane: undefined }, { role, context, lane: "fast" as const }];
});

const linesOf = (text: string) => text.split("\n").map((line) => line.trim().replace(/^(-|\d+\.) /, "")).filter((line) => line !== "" && !/^\|[ -|]*\|$/.test(line));
const countOf = (lines: readonly string[], line: string) => lines.filter((each) => each === line).length;
const composed = (launcher: Launcher, context: newRoles.ContextRole, lane: "fast" | undefined) =>
  launcher.compose(context, { root: checkoutRoot, lane, rolePrompt: "THE ROLE PROMPT", mapIndex: "THE MAP INDEX" });

test.each(lanes)("$context in lane $lane is told every old line once and nothing new but the intended differences", async ({ role, context, lane }) => {
  const [oldText, newText] = [await composed(oldLauncher, context, lane), await composed(newLauncher, context, lane)].map(({ system }) => linesOf(system)) as [string[], string[]];
  const intended = lane === "fast" ? { old: [], new: [] } : INTENDED[role];
  expect({
    lost: oldText.filter((line) => countOf(newText, line) === 0),
    added: newText.filter((line) => countOf(oldText, line) === 0),
    doubled: newText.filter((line) => countOf(newText, line) > 1),
  }).toEqual({ lost: intended.old, added: intended.new, doubled: [] });
});

test.each(ROLES)("%s has the same tools, tool limit, grant and first message", async (role) => {
  const { rows, limits, builtIn } = {
    rows: [oldRoles, newRoles].map((roles) => roles.roleTools(role)),
    limits: await Promise.all([oldThreadAgent, newThreadAgent].map(async ({ threadAgent }) => (await threadAgent(role, ""))({} as AgentDefinition).toolLimit)),
    builtIn: await Promise.all([oldThreadAgent, newThreadAgent].map(async ({ loadThreadRole }) => {
      const { tools, serverTools } = await loadThreadRole(role);
      return { tools, serverTools };
    })),
  };
  expect({ ...rows[1] }).toEqual({ ...rows[0] });
  expect(limits[1]).toEqual(limits[0]);
  expect(builtIn[1]).toEqual(builtIn[0]);
  expect(newThreadAgent.loadThreadRole(role).name).toBe(role);
  const inputs = { root: checkoutRoot, request: "R", concern: "C", questions: "Q", mapIndex: "M", goal: "G", header: "H", diff: "D", instruction: "I" };
  for (const { context } of contexts.filter((each) => each.role === role)) {
    expect((await newLauncher.compose(context, inputs)).first).toBe((await oldLauncher.compose(context, inputs)).first);
  }
});
