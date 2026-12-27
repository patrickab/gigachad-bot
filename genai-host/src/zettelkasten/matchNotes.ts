// A program that matches notes against search terms: reads a `MatchRequest` from stdin and prints a `MatchAnswer`.

/** `head` is what a match in counts more than one in `rest`. */
export type MatchRequest = { terms: string[]; notes: { head: string; rest: string }[] };
/** The positions in `notes` of those that match every term, those that do so in their head alone first. */
export type MatchAnswer = number[] | "runaway expression";

/** A sound expression takes far less for a note. */
const RUNAWAY_CPU_MS = 200;

/** The engine gives up on some expressions that run away and answers "no match": only the time tells. */
class RunawayExpression extends Error {}

function isMatch(pattern: RegExp, text: string): boolean {
  const before = process.cpuUsage();
  const matched = pattern.test(text);
  if (process.cpuUsage(before).user / 1000 > RUNAWAY_CPU_MS) throw new RunawayExpression();
  return matched;
}

function termPattern(term: string): RegExp {
  try {
    return new RegExp(term, "im");
  } catch {
    return new RegExp(RegExp.escape(term), "im");
  }
}

function matchesIn({ terms, notes }: MatchRequest): number[] {
  const patterns = terms.map(termPattern);
  const matchesAll = (text: string) => patterns.every((pattern) => isMatch(pattern, text));
  const matches = [...notes.keys()].filter((index) => matchesAll(`${notes[index]!.head}\n${notes[index]!.rest}`));
  const inHead = new Set(matches.filter((index) => matchesAll(notes[index]!.head)));
  return [...inHead, ...matches.filter((index) => !inHead.has(index))];
}

function answerTo(request: MatchRequest): MatchAnswer {
  try {
    return matchesIn(request);
  } catch (error) {
    if (error instanceof RunawayExpression) return "runaway expression";
    throw error;
  }
}

await Bun.write(Bun.stdout, JSON.stringify(answerTo(await Bun.stdin.json())));
