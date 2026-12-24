# `templates/prompts/_blocks/wiki-style.md`

Shared prompt text on wiki structure: overview first, table of contents, then sections that go deeper.

Provides:
- The structure of the article prompt, inserted where it writes `{{wiki-style}}`

Invariants:
- Links in the table of contents must match the headings exactly, which is why it bans emojis there

Facts:
- Only the article prompt uses it

## Directory

- [`templates/prompts/_blocks/`](../_blocks.md)
