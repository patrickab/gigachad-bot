# `templates/prompts/article.md`

Chat prompt "Concept - Article": writes a wiki-style reference article to keep and reread.

Consumes:
- The shared blocks for teaching style, wiki structure, general format and emojis

Provides:
- An article with an overview, a table of contents and sections, meant for the user's notes

Facts:
- Nearly all of its behaviour comes from the shared blocks: changing one of them here changes this prompt for users who have no prompts stored yet, while the others keep their stored copies
- It differs from the in-depth prompt by the wiki structure and by its aim, a reference instead of a lesson

## Directory

- [`templates/prompts/`](../prompts.md)
