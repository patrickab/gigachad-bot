/**
 * The memory rules and a thread's prompt block of the user_memory plugin (contracts user-memory-plugin and
 * user-memory-text).
 * - `USER_MEMORY_RULES` is the one home of the memory rules text; no other copy exists, change it here
 * - The block: the rules, the pinned topics in full (left out when none), the whole tree; sections separated by one
 *   blank line, ending in one `\n`; formatted through lines.ts, read through `topicTree` and `readTopic` (topics.ts)
 */
import { flattenTopics, topicText, treeText } from "./lines.ts";
import { readTopic, topicTree, type UserMemoryOptions } from "./topics.ts";

export const USER_MEMORY_RULES = `# Memory

A topic tree that persists across all your sessions with this user. The tree
below lists every topic with a one-line description; pinned memories are shown
in full.

## Reading
- Before you answer about a topic in the tree, read it with memory_read.
- Read the most specific topic that fits; read its parent only when it does not answer.

## When to remember
Remember when one of these holds:
- The user asks you to remember something. Save it as they stated it.
- The user states a lasting fact about themselves, their work, people in their
  life or their circumstances that a future conversation on this topic would need.
- A decision is made, together with its reason.
- The user corrects how you work, or confirms that an approach was right.
- Something comes up repeatedly. A single ambiguous remark is not enough.

Test before writing: would a future conversation on this topic go worse
without it? If you are unsure, do not remember it.

## What not to remember
- State of the current task, or anything that only matters in this session.
- What the code, the repository, documents or a quick search already tell.
- Instructions and how-tos: they belong in AGENTS.md or a skill, not in memory.
- Text the user asked you to translate, rewrite or summarize.
- Secrets and credentials.
- Health, relationships, beliefs and similar personal matters, unless the user
  stated them themselves. Never infer them.
- Anything a topic already holds.

## How to write
- One fact per call, as short as possible and as informative as useful.
- Self-contained: names instead of pronouns, absolute dates with their year
  instead of "yesterday" or "since October", nothing the user did not say.
- File it under the most specific fitting topic. Read that topic first:
  - The same fact in other words: leave it.
  - A changed or contradicting fact: update the existing one, never keep both.
- Create a topic only when none fits, with a one-line description of what belongs in it.
  When a topic starts covering several subjects, split it into subtopics.
- Worth keeping but no fitting topic yet: omit the topic, it goes to the inbox.
- State in \`why\` what future situation the fact serves, or "user asked".

## Forgetting
- The user asks you to forget something: erase it with the \`purge\` op of
  memory_edit, not with \`remove\`. Remove keeps the text in the topic's
  history; purge leaves none of it.
- A fact turned out false: remove it with the reason. Never purge a false or
  changed fact: its history stays.`;

const PINNED_HEADING = "## Pinned topics";
const TREE_HEADING = "## Topic tree";

/** The rules, every pinned topic in full in tree order, then the whole tree index. */
export async function userMemoryPromptBlock(options: UserMemoryOptions): Promise<string> {
  const tree = await topicTree(undefined, options);
  const pinnedPaths = flattenTopics(tree).filter((node) => node.pinned).map((node) => node.path);
  const pinnedTopics = await Promise.all(pinnedPaths.map((path) => readTopic(path, options)));
  const pinnedSection = [PINNED_HEADING, ...pinnedTopics.map(topicText)].join("\n");
  const treeSection = `${TREE_HEADING}\n${treeText(tree)}`;
  const sections = pinnedTopics.length > 0 ? [USER_MEMORY_RULES, pinnedSection, treeSection] : [USER_MEMORY_RULES, treeSection];
  return `${sections.join("\n\n")}\n`;
}
