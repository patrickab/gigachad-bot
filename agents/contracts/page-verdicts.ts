/**
 * What a scout that checks pages of the repository's map answers with: its verdict on each page, the wrong documentation
 * it met and, when its brief asks, findings about the code.
 */
import { arr, int, obj, oneOf, opt, str, type Static } from "harness-bridge/schema";
import type { AgentContract } from "./contract.ts";
import { codeFinding, filledText } from "./shapes.ts";

export const ERROR_KINDS = ["absolute", "missing-condition", "wrong-actor", "outdated", "repeats-documentation", "other"] as const;

export const PAGE_VERDICT_CHOICES = ["holds", "corrected"] as const;

const SOURCE_LINE_FIELDS = {
  path: filledText("Path relative to the repository's root"),
  line: int({ minimum: 1, description: "The line of the file itself, from 1 (look it up with `grep -n`)" }),
};

/** What a wrong claim of a page and a wrong documentation have in common. */
const CLAIM_ERROR_FIELDS = {
  claim: filledText("The text as it stood"),
  correction: str({ description: "For a page: the text as it stands now. For documentation: what is true. Empty when the claim was deleted" }),
  kind: oneOf(ERROR_KINDS, {
    description:
      "absolute: a word such as only, never or every that the source contradicts. missing-condition: a behaviour without its condition or exception. " +
      "wrong-actor: another part does it. outdated: the source changed. repeats-documentation: a false promise copied from a docstring or README. other: any other error",
  }),
  evidence: arr(obj(SOURCE_LINE_FIELDS), { minItems: 1, description: "The lines of the source that show the correction" }),
};

const page = obj({
  path: filledText("The page as your brief lists it, `.` for the root"),
  verdict: oneOf(PAGE_VERDICT_CHOICES, {
    description: "corrected: the text stored at the end differs from the one you were given. holds: it is the same word for word",
  }),
  errors: arr(obj(CLAIM_ERROR_FIELDS), { description: "One entry for each change of a corrected page; empty for one that holds" }),
  absolutes: arr(
    obj({
      claim: filledText("The sentence with the absolute, as kept or written"),
      search: filledText("The command or query you really ran to look for a counterexample"),
    }),
    { description: "Every sentence kept or written with only, never, every or always; a page whose text holds one of these words and names none is refused" },
  ),
});

const PAGE_VERDICTS_SCHEMA = obj({
  pages: arr(page, { description: "Every page your brief lists, each exactly once" }),
  documentation: arr(obj({ ...SOURCE_LINE_FIELDS, ...CLAIM_ERROR_FIELDS }), {
    description: "Wrong docstrings, comments and READMEs you met and cannot change: where each stands (`path`, `line`) and what is wrong; empty when none",
  }),
  findings: opt(arr(codeFinding, { description: "Findings about the code: left out unless your brief asks for them, then always given, empty when none" })),
});

export type PageVerdicts = Static<typeof PAGE_VERDICTS_SCHEMA>;

export const PAGE_VERDICTS: AgentContract<PageVerdicts> = {
  name: "page_verdicts",
  description: "Your verdicts on the pages of the repository's map that you compared with the source.",
  schema: PAGE_VERDICTS_SCHEMA,
};
