// What a thread's model is asked when it writes a zettelkasten note, and how its answer is read.
// - It is asked beside its conversation (`ToolDeps.askAside`), so it has the whole context, the user's communication
//   directives among it, but no tools: the names of the other notes and the text to revise come with the request
// - The answer is Markdown, not JSON: escaping would break formulas and code
// - The request states the intent and leaves the form open on purpose. Do not turn it into a template
import type { Note, NoteEntry, NoteText } from "./store.ts";

export type NoteRequest = { topic: string; focus: string; revised?: Note; others: readonly NoteEntry[] };

export function writeRequest({ topic, focus, revised, others }: NoteRequest): string {
  const parts = [
    `Write a note for the user's zettelkasten about: ${topic}`,
    focus && `What the user wants from it: ${focus}`,
    `# Intent

The user met this topic while working with you and wants to understand it more deeply, later and with full attention, away from this chat. The note should leave them with a clear mental model they can build on.

- It stands alone: the reader does not have this conversation at hand. Use what came up here where it makes the topic concrete
- It is condensed: every line earns its place. Depth comes from the few ideas that unlock the rest, not from covering everything. Name what deserves a note of its own instead of squeezing it in
- It is layered: the core idea first, then what it rests on, then details. The reader can stop at any depth and has understood something whole
- The user's directives on communication and format, as you were given them, hold here too: plain language, short headings, one-line bullets whose sub-bullets carry the detail, prose where it explains better
- Show instead of tell where that is clearer. The reader renders Markdown tables, LaTeX math, code, ASCII diagrams, \`mermaid\` blocks and mind maps (a \`markmap\` block holding a Markdown outline)
- Say what is uncertain or only assumed

The topic decides the structure. Use no form for its own sake.`,
    others.length > 0 &&
      `# Other notes

Link one as \`[[name]]\` where it really helps the reader, only names from this list:

${others.map(({ name, title, summary }) => `- ${name}: ${title}${summary && ` (${summary})`}`).join("\n")}`,
    revised &&
      `# The note as it is now

Revise this note into one coherent whole: keep what is still right, do not append.

# ${revised.title}

${revised.summary}

${revised.body}`,
    `# Answer

Answer with the note alone, as Markdown:

- First line: \`# \` and a short title
- Then one short sentence, at most 25 words, on a line of its own that says what the topic is and why it matters: it is shown in the list of notes
- Then the note, its sections starting at \`##\``,
  ];
  return parts.filter(Boolean).join("\n\n");
}

/** The note in the model's answer, undefined when it does not start with a title or holds nothing below its summary. */
export function noteIn(answer: string): NoteText | undefined {
  const match = /^#[ \t]+(.+)\n+([^\n]+)\n+([\s\S]+)$/.exec(answer.replaceAll("\r\n", "\n").trim());
  if (!match) return undefined;
  const [title, summary, body] = match.slice(1).map((part) => part.trim());
  return title && summary && body ? { title, summary, body } : undefined;
}
