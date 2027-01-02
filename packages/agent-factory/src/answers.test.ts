/**
 * The published answers' contract: the samples are current, their committed shapes (`answer-shapes.json`) only lose
 * or retype a path with a raised version (contract `answer-version`), and the entries stay a closed, self-typed set.
 */
import { describe, expect, test } from "bun:test";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import ts from "typescript";
import { namespaceNotices } from "./actions/namespaces.ts";
import { ANSWER_SAMPLES, NOTICE_SAMPLES } from "./answer-samples.ts";
import { callAction } from "./core.ts";
import type { TaskView } from "./answers.ts";
import { fakePiPrompt, reply, writeFileToolCall } from "../../harness-bridge/test/support/fakePi.ts";
import { git, until } from "./base/base-test-kit.ts";
import { caseDir, makeRepo, recordOf, runnerEnded, stateOf, useCoreFixture } from "./task/core-test-kit.ts";
import { answerSamples, noticeSamples, regeneratedShapes, sampleShapes, type AnswerShapes } from "./views/view-fixtures.ts";
import { useFakePiModels, useInProcessAgents } from "./wave/in-process-agents-test-kit.ts";

const PACKAGE_ROOT = join(import.meta.dir, "..");
const ANSWER_ENTRIES = ["./answers", "./answer-samples", "./detail-text"];
const CLOSED_SET = ["src/answer-samples.ts", "src/answers.ts", "src/detail-text.ts", "src/generated-answers.ts"];
const SHAPES_PATH = join(import.meta.dir, "answer-shapes.json");

const entryFiles = (): string[] => {
  const { exports } = JSON.parse(readFileSync(join(PACKAGE_ROOT, "package.json"), "utf8")) as { exports: Record<string, string> };
  return ANSWER_ENTRIES.map((entry) => join(PACKAGE_ROOT, exports[entry]!));
};

/** The type errors of the modules alone, without Bun, node or Pi types. */
function typeErrors(files: string[]): string[] {
  const program = ts.createProgram(files, {
    strict: true,
    noEmit: true,
    target: ts.ScriptTarget.ES2022,
    module: ts.ModuleKind.ESNext,
    moduleResolution: ts.ModuleResolutionKind.Bundler,
    allowImportingTsExtensions: true,
    types: [],
    // The language's library alone, not checked itself: loading and checking the browser's cost 2 s of CPU.
    lib: ["lib.es2022.d.ts"],
    skipDefaultLibCheck: true,
  });
  return ts.getPreEmitDiagnostics(program).map((diagnostic) => ts.flattenDiagnosticMessageText(diagnostic.messageText, "\n"));
}

/** Every module the entries reach, type imports included: package-relative paths, bare specifiers as written. */
function importClosure(entries: string[]): string[] {
  const reached = new Set<string>();
  const visit = (module: string) => {
    if (reached.has(module)) return;
    reached.add(module);
    if (!module.startsWith("/")) return;
    for (const { fileName } of ts.preProcessFile(readFileSync(module, "utf8"), true, true).importedFiles) visit(fileName.startsWith(".") ? join(dirname(module), fileName) : fileName);
  };
  entries.forEach(visit);
  return [...reached].map((module) => (module.startsWith("/") ? relative(PACKAGE_ROOT, module) : module)).sort();
}

describe("agent-factory/answers", () => {
  test("the published samples are what the sample builder produces now (rerun `bun scripts/answer-samples.ts`)", () => {
    expect(ANSWER_SAMPLES).toEqual(JSON.parse(JSON.stringify(answerSamples())));
  });

  test("the published notices are what the notice builders word now (rerun `bun scripts/answer-samples.ts`)", () => {
    expect(NOTICE_SAMPLES).toEqual(noticeSamples(namespaceNotices));
  });

  test.each([
    ["figures.export", "figures-export-sample.json"],
    ["reviews.findings", "review-findings-sample.json"],
    ["reviews.texts", "review-texts-sample.json"],
  ] as const)("the committed JSON sample of `%s` is what the sample builder produces now", (action, file) => {
    const committed: unknown = JSON.parse(readFileSync(join(import.meta.dir, file), "utf8"));
    expect(committed).toEqual(JSON.parse(JSON.stringify(answerSamples()[action])));
  });

  test("the committed shapes are the published samples' shapes and versions (a removed or retyped path needs its version raised)", () => {
    const committed = JSON.parse(readFileSync(SHAPES_PATH, "utf8")) as AnswerShapes;
    expect(committed).toEqual(sampleShapes(ANSWER_SAMPLES));
  });

  const shapes = (version: number, paths: Record<string, string>): AnswerShapes => ({ "plans.get": { version, paths } });
  const COMMITTED = shapes(1, { plan: "string", stage: "string" });
  test.each([
    ["an added path is added", shapes(1, { plan: "string", stage: "string", unknown: "array" }), shapes(1, { plan: "string", stage: "string", unknown: "array" })],
    ["a removed path stays at the same version", shapes(1, { plan: "string" }), COMMITTED],
    ["a retyped path keeps its committed types at the same version", shapes(1, { plan: "string", stage: "null|string" }), COMMITTED],
    ["a raised version replaces the entry", shapes(2, { plan: "string" }), shapes(2, { plan: "string" })],
  ])("regenerating: %s", (_, fresh, expected) => {
    expect(regeneratedShapes(COMMITTED, fresh)).toEqual(expected);
  });

  test("regenerating refuses a lowered version", () => {
    expect(() => regeneratedShapes(shapes(2, {}), shapes(1, {}))).toThrow();
  });

  test("its entries reach no module outside the closed set", () => {
    expect(importClosure(entryFiles())).toEqual(CLOSED_SET);
  });

  test("its entries type-check alone, without Bun, node or Pi types", () => {
    expect(typeErrors(entryFiles())).toEqual([]);
  });

  describe("the factory's own values", () => {
    const agents = useInProcessAgents();
    useCoreFixture();

    test("satisfy the published types, without an unpublished field", async () => {
      const repo = makeRepo();
      // The timeline's entries are the ones a real runner writes, so its coder is a thread of the fake Pi engine; a
      // gate that always fails leaves the task at rest.
      writeFileSync(join(repo, "factory.yaml"), Bun.YAML.stringify({ gates: [], task_gates: [["false"]] }));
      git(repo, "commit", "--quiet", "--all", "-m", "gates");
      agents.isolated();
      useFakePiModels(repo);
      // `release.status` answers only for the factory's own repository: a master holding the release script.
      mkdirSync(join(repo, "src"));
      writeFileSync(join(repo, "src", "release.ts"), "");
      git(repo, "add", "src");
      git(repo, "commit", "--quiet", "-m", "release script");
      git(repo, "branch", "master");
      const request = fakePiPrompt(writeFileToolCall("fix.txt", "fixed\n"), reply("added fix.txt"));
      const started = (await callAction("tasks.start", { title: "feat: add fix", request }, { cwd: repo })) as TaskView;
      const record = await recordOf(started);
      await until(async () => (await stateOf(record)) === "blocked" && (await runnerEnded(record)));
      const { id } = record;
      const { entries } = (await callAction("tasks.timeline", { id })) as { entries: unknown[] };
      const { resolved } = (await callAction("settings.get", {}, { cwd: repo })) as { resolved: unknown };
      const values = {
        TaskView: await callAction("tasks.get", { id }),
        "TimelineEntry[]": entries,
        ResolvedSettings: resolved,
        ReleaseStatus: await callAction("release.status", { repo }),
      };
      const declarations = Object.entries(values).map(([type, value], index) => `export const value${index} = ${JSON.stringify(value)} satisfies answers.${type};`);
      const checked = join(caseDir, "values.ts");
      writeFileSync(checked, [`import type * as answers from ${JSON.stringify(join(import.meta.dir, "answers.ts"))};`, ...declarations].join("\n"));

      expect(entries).not.toEqual([]);
      expect(typeErrors([checked])).toEqual([]);
    });
  });
});
