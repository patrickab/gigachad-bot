# `templates/prompts/_blocks`

Text passages shared by several chat prompts: teaching style, answer format, emoji use and wiki structure.

A prompt inserts a passage by writing its file name in double braces, such as `{{didactics}}`, so a rule is worded once for every prompt that uses it. A change here reaches only prompts that insert the passage: the tutor and Feynman prompts state their own answer format.

## Where to change

- Change the answer format of the advisor, article, in-depth and quick overview prompts: `templates/prompts/_blocks/format-general.md`
- Change how the article and in-depth prompts teach: `templates/prompts/_blocks/didactics.md`

## Parent

- [`templates/prompts/`](../prompts.md)

## Contents

| Name                                                | Description |
| --------------------------------------------------- | --- |
| [`didactics.md`](_blocks/didactics.md.md)           | Shared prompt text on how to teach: intuition first, core concepts, correct but simple, takeaways at the end. |
| [`format-emoji.md`](_blocks/format-emoji.md.md)     | Shared prompt text that allows a few emojis with fixed meanings in answers. |
| [`format-general.md`](_blocks/format-general.md.md) | Shared prompt text on answer format: Obsidian Markdown, LaTeX for math, no opening phrases. |
| [`wiki-style.md`](_blocks/wiki-style.md.md)         | Shared prompt text on wiki structure: overview first, table of contents, then sections that go deeper. |
