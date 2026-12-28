/**
 * The tool `report_finding`, with which an agent reports what it noticed while working: the categories it gets, the
 * tool's text and schema, and the checks of a call. It stores nothing.
 */
import { posix } from "node:path";

import { MemoryStoreError } from "../plugin-kit.ts";

/** Category name -> the one sentence that says what belongs to it. */
export type FindingCategories = Readonly<Record<string, string>>;

/** From the highest impact to the lowest. */
export const IMPACTS = ["critical", "high", "medium"] as const;

export type Evidence = { file: string; line: number } | { command: string; input?: string; output?: string };

export interface FindingReport {
  category: string;
  impact: (typeof IMPACTS)[number];
  title: string;
  problem: string;
  evidence: Evidence[];
}

export const DEFAULT_CATEGORIES: FindingCategories = {
  security: "Someone can read, change or run something they must not.",
  "data-loss": "User data or work can be lost or silently corrupted.",
  performance: "A user waits noticeably, or cost grows with data that keeps growing.",
};

export const FACTORY_CATEGORIES: FindingCategories = {
  friction: "A tool, the environment, instructions or protocol failed you, cost you time or made you guess.",
  wish: "A new tool, or an addition to an existing one, that would have made your work easier. Say what you would call and what it answers; the evidence is what you had to do instead.",
};

export const REPORT_FINDING_TOOL = "report_finding";

const DESCRIPTION_LINES = [
  "Report something you noticed while working that has real leverage and is worth acting on.",
  "Report only what fits a category below and what you have evidence for",
  "Do not go looking for findings. Most tasks have none",
  "Do not report what your task already covers",
  "Report once, then go on with your task",
];

export const EVIDENCE_FORMS = "{file, line} or {command, input and/or output}";

/** `declared`, a repository's `categories_findings`, as categories; the error starts with `place`. */
export function checkedCategories(declared: unknown, place: string): FindingCategories {
  const isMap = typeof declared === "object" && declared !== null && !Array.isArray(declared);
  const entries = isMap ? Object.entries(declared) : [];
  const isNamedSentence = ([name, sentence]: [string, unknown]) => name.trim() !== "" && optionalText(sentence) !== undefined;
  const isCategoryMap = entries.length > 0 && entries.every(isNamedSentence);
  if (!isCategoryMap) throw invalid(`${place} must map at least one category name to one sentence`);
  return Object.fromEntries(entries) as FindingCategories;
}

/** The categories one agent gets: `repository` replaces all defaults, `additional` adds to either and must not repeat a name. */
export function findingCategories(input: {
  repository?: FindingCategories;
  additional?: FindingCategories;
  isFactoryAgent: boolean;
}): FindingCategories {
  const defaults = input.isFactoryAgent ? { ...DEFAULT_CATEGORIES, ...FACTORY_CATEGORIES } : DEFAULT_CATEGORIES;
  const base = input.repository ?? defaults;
  const additional = input.additional ?? {};

  const repeatedName = Object.keys(additional).find((name) => Object.hasOwn(base, name));
  if (repeatedName !== undefined) {
    const basePlace = input.repository ? "the repository's categories_findings" : "the default categories";
    const rolePlace = "the role's own categories (categories_findings_additional in a role file)";
    throw invalid(`the category "${repeatedName}" is in both ${basePlace} and ${rolePlace}`);
  }
  return { ...base, ...additional };
}

export function reportFindingSpec(categories: FindingCategories): { name: string; description: string; parameters: object } {
  const categoryLines = Object.entries(categories).map(([name, sentence]) => `${name}: ${sentence}`);
  const evidenceEntry = {
    anyOf: [
      {
        type: "object",
        properties: { file: { type: "string", description: "relative to the repository's root" }, line: { type: "integer", minimum: 1 } },
        required: ["file", "line"],
      },
      {
        type: "object",
        properties: { command: { type: "string" }, input: { type: "string" }, output: { type: "string" } },
        required: ["command"],
        description: "with input, output or both",
      },
    ],
  };
  return {
    name: REPORT_FINDING_TOOL,
    description: [...DESCRIPTION_LINES, ...categoryLines].join("\n"),
    parameters: {
      type: "object",
      properties: {
        category: { type: "string", enum: Object.keys(categories) },
        impact: { type: "string", enum: [...IMPACTS], description: "judged within the category" },
        title: { type: "string", description: "the problem or opportunity in one plain sentence" },
        problem: { type: "string", description: "what happens, when, and for whom" },
        evidence: { type: "array", minItems: 1, items: evidenceEntry },
      },
      required: ["category", "impact", "title", "problem", "evidence"],
    },
  };
}

/** The report of a call, which must be checked with the categories the agent was shown; the error says what is missing or allowed. */
export function checkedReport(input: Record<string, unknown>, categories: FindingCategories): FindingReport {
  const { category, impact, evidence } = input;
  if (typeof category !== "string" || !Object.hasOwn(categories, category)) {
    throw invalid(`category must be one of: ${Object.keys(categories).join(", ")}`);
  }
  if (!isImpact(impact)) throw invalid(`impact must be one of: ${IMPACTS.join(", ")}`);
  const title = requiredText(input.title, "title");
  const problem = requiredText(input.problem, "problem");
  if (!Array.isArray(evidence) || evidence.length === 0) {
    throw invalid(`evidence is missing: give at least one entry, ${EVIDENCE_FORMS}`);
  }
  return { category, impact, title, problem, evidence: evidence.map(checkedEvidence) };
}

/** Leaves out a blank input or output and unknown keys; throws `invalid` for an entry in neither form. */
export function checkedEvidence(entry: unknown): Evidence {
  const fields = (typeof entry === "object" && entry !== null ? entry : {}) as Record<string, unknown>;
  const isFileEvidence = fields.file !== undefined && fields.command === undefined;
  const isCommandEvidence = fields.command !== undefined && fields.file === undefined;
  if (isFileEvidence) return checkedFileEvidence(fields);
  if (isCommandEvidence) return checkedCommandEvidence(fields);
  throw invalid(`an evidence entry needs either file or command: ${EVIDENCE_FORMS}`);
}

function checkedFileEvidence(fields: Record<string, unknown>): Evidence {
  const file = requiredText(fields.file, "the file of an evidence entry");
  const normalizedFile = posix.normalize(file);
  const isInsideRepository = !posix.isAbsolute(file) && normalizedFile !== ".." && !normalizedFile.startsWith("../");
  if (!isInsideRepository) throw invalid(`the file "${file}" must be a path relative to the repository's root, inside it`);

  const { line } = fields;
  if (typeof line !== "number" || !Number.isInteger(line) || line < 1) {
    throw invalid(`the evidence on "${file}" needs a line, a whole number from 1`);
  }
  return { file: normalizedFile, line };
}

function checkedCommandEvidence(fields: Record<string, unknown>): Evidence {
  const command = requiredText(fields.command, "the command of an evidence entry");
  const input = optionalText(fields.input);
  const output = optionalText(fields.output);
  if (input === undefined && output === undefined) {
    throw invalid(`the evidence of the command "${command}" needs its input, its output or both`);
  }
  return { command, ...(input !== undefined && { input }), ...(output !== undefined && { output }) };
}

function isImpact(value: unknown): value is FindingReport["impact"] {
  return IMPACTS.some((impact) => impact === value);
}

/** `value` untrimmed, as the indentation of quoted output matters; undefined when it is no text or blank. */
function optionalText(value: unknown): string | undefined {
  return typeof value === "string" && value.trim() !== "" ? value : undefined;
}

function requiredText(value: unknown, name: string): string {
  const content = optionalText(value);
  if (content === undefined) throw invalid(`${name} is missing or blank`);
  return content.trim();
}

function invalid(message: string): MemoryStoreError {
  return new MemoryStoreError("invalid", message);
}
