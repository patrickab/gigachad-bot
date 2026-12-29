# `templates/prompts`

The system prompts a user can choose for a chat, each setting how the model answers: as tutor, critic, article writer.

Each prompt is one Markdown file with a name in its header and the instructions as its body; one prompt is empty on purpose, for chatting without instructions. The files are defaults: the app copies them into a user's stored prompts once, when that user has none yet, and from then on offers the stored ones, which the user can edit and reorder. A separate order file decides the sequence the stored prompts start in.

Prompts pull in shared passages by writing the passage's name in double braces, such as `{{didactics}}`, so common teaching and format rules are worded once. The article and in-depth prompts consist almost entirely of such passages, while the tutor and Feynman prompts use none and state their own format rules, so a change to a shared passage does not reach those two.

## Boundaries

- The tutor prompt calls three chat tools `plot`, `mermaid` and `mindmap`, while the chat offers them to the model as `sandbox_plot`, `diagram` and `mindmap`: renaming `mindmap` needs a change here

## Where to change

- Reorder the default chat prompts, or update their order after adding, renaming or removing a prompt file: `templates/prompts/_order`
- Change the answer format or teaching style of several prompts at once: `templates/prompts/_blocks`
- Change the answer format of the prompts that use no shared passages: `templates/prompts/feynman.md`, `templates/prompts/tutor.md`

## Parent

- [`templates/`](../templates.md)

## Contents

| Name                                                    | Description |
| ------------------------------------------------------- | --- |
| [`_blocks/`](prompts/_blocks.md)                        | Text passages that chat prompts insert: teaching style, answer format, emoji use and wiki structure. |
| [`_order`](prompts/_order.md)                           | Lists the chat's selectable system prompts in their order, one prompt file name per line. |
| [`advisor.md`](prompts/advisor.md.md)                   | Chat prompt "Advisor": a blunt strategic critic that tests ideas and plans against evidence. |
| [`article.md`](prompts/article.md.md)                   | Chat prompt "Concept - Article": writes a wiki-style reference article to keep and reread. |
| [`concept-in-depth.md`](prompts/concept-in-depth.md.md) | Chat prompt "Concept - In-Depth": explains a topic as one continuous lesson from intuition to mastery. |
| [`empty.md`](prompts/empty.md.md)                       | Chat prompt "&lt;empty prompt>": the choice to chat without instructions from a prompt. |
| [`feynman.md`](prompts/feynman.md.md)                   | Chat prompt "Feynman": plays a sceptical student while the user explains a concept, to expose gaps. |
| [`quick-overview.md`](prompts/quick-overview.md.md)     | Chat prompt "Quick Overview": the shortest answer that still gives a correct picture of a topic. |
| [`tutor.md`](prompts/tutor.md.md)                       | Chat prompt "Tutor": guides a learner to understand and answer by themselves instead of handing out solutions. |
