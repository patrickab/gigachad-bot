/**
 * The body of a wave's task: one text, or the fields `change`, `contracts`, `tests`. No I/O.
 *
 * - Provides the types, `TEST_KINDS` (the one home of the test kinds) and `checkTaskBody`, which makes a stored body of
 *   a task's fields
 * - Provides `testFiles`, the one reader of the test files a task names; it never returns a `ui` test's file (a check
 *   the reviewer runs in the preview, `file` = the view's source file)
 * - Provides `taskMarkdown`, the only code that turns a stored body into text
 * - Provides `TASK_BODY_PROPERTIES`, the pi-schema properties every writer of a task shares and the one check of each
 *   field's shape; `checkTaskBody` adds what a schema does not hold (request or change, neither empty, tests with change)
 */
import { arr, obj, oneOf, opt, str } from "harness-bridge/schema";
import { FactoryError } from "../base/util.ts";

export const TEST_KINDS = ["acceptance", "lasting", "ui"] as const;
export type TestKind = (typeof TEST_KINDS)[number];
/** One test the task asks for. */
export type TaskTest = { file: string; kind: TestKind; proves: string };
/** What the task builds against: a contract of the plan, or one fact of it. */
export type ContractRef = { name: string; fact?: string };
/** A task as one text: the supervisor's, the reviewer's fix, the factory's own (conflict, minors). */
export type TextBody = { request: string };
/** A task as fields, as stored: every list present. */
export type StructuredBody = {
  change: string;
  contracts: ContractRef[];
  tests: TaskTest[];
};
export type TaskBody = TextBody | StructuredBody;

/** The kinds whose file is a test file of the repository; a `ui` test's file is a view source file, checked in the preview. */
const FILE_TEST_KINDS: readonly TestKind[] = ["acceptance", "lasting"];

/** The repository paths of the test files `task` names under `kinds`, each once; none for a text task or a `ui` test. */
export function testFiles(task: TaskBody, kinds: readonly TestKind[] = FILE_TEST_KINDS): string[] {
  if (!("change" in task)) return [];
  const files = task.tests
    .filter((test) => FILE_TEST_KINDS.includes(test.kind) && kinds.includes(test.kind)).map((test) => test.file);
  return [...new Set(files)];
}

const STRUCTURED_ONLY_FIELDS = ["contracts", "tests"] as const;

function invalid(message: string): FactoryError {
  return new FactoryError("invalid", message);
}

/**
 * The body in `raw`, whose fields have the shapes of `TASK_BODY_PROPERTIES` (an action's schema checked them, or the
 * factory built them); `where` starts every error (e.g. "tasks[0]").
 */
export function checkTaskBody(raw: Record<string, unknown>, where: string): TaskBody {
  const { request, change, contracts = [], tests } = raw as Partial<TextBody & StructuredBody>;
  if (change === undefined) {
    if (!request) throw invalid(`${where}.request must be a non-empty string`);
    const structuredField = STRUCTURED_ONLY_FIELDS.find((field) => raw[field] !== undefined);
    if (structuredField) {
      throw invalid(`${where}.${structuredField} must be absent in a task with request: a task with tests is written with change and tests`);
    }
    return { request };
  }
  if (request !== undefined) throw invalid(`${where} must have either request or change, not both`);
  if (change === "") throw invalid(`${where}.change must be a non-empty string`);
  if (tests === undefined) throw invalid(`${where}.tests is required with change ([]: no test)`);
  return { change, contracts, tests };
}

function section(heading: string, lines: string[]): string[] {
  return lines.length === 0 ? [] : [`### ${heading}\n${lines.join("\n")}`];
}

function testLines(tests: TaskTest[]): string[] {
  const lines = tests.map((test) => `- ${test.kind} \`${test.file}\`: ${test.proves}`);
  return lines.length === 0 ? ["none"] : lines;
}

/** The task's text as markdown: what its coder, its reviewer and every view read. */
export function taskMarkdown(task: TaskBody & { files?: readonly string[] }): string {
  if (!("change" in task)) return task.request;
  const contractLines = task.contracts.map((ref) => (ref.fact === undefined ? `- ${ref.name}` : `- ${ref.name}: ${ref.fact}`));
  const blocks = [
    task.change,
    ...section("Contracts", contractLines),
    ...section("Files", (task.files ?? []).map((path) => `- ${path}`)),
    ...section("Tests", testLines(task.tests)),
  ];
  return blocks.join("\n\n");
}

const NON_EMPTY_STRING = str({ minLength: 1 });

/** pi-schema properties of a task's body, shared by every action and tool that writes a task. */
export const TASK_BODY_PROPERTIES = {
  request: opt(str({ description: "A task as one text instead of `change` and `tests` (the supervisor's own tasks)" })),
  change: opt(
    str({
      description:
        "The one prose field: the outcome (what must hold afterwards, and why) and the place (files, section or function). Not how to edit: no steps, no code. Nothing another field holds: no file list, no contract text, no test, no 'done' section",
    }),
  ),
  contracts: opt(
    arr(obj({ name: NON_EMPTY_STRING, fact: opt(NON_EMPTY_STRING) }), {
      description: "What the task builds against: contracts of the plan by `name`, `fact` = the path of one fact inside it",
    }),
  ),
  tests: opt(
    arr(obj({ file: NON_EMPTY_STRING, kind: oneOf(TEST_KINDS), proves: NON_EMPTY_STRING }), {
      description:
        "Required with `change`: the tests the task writes or changes, `[]` = no test. `kind` acceptance: proves the task done, its file is removed before the merge; lasting: stays in the repository; ui: a check the reviewer runs in the preview, `file` = the changed source file of the view, `proves` = what to do and what must be seen, nothing is committed or removed for it",
    }),
  ),
};
