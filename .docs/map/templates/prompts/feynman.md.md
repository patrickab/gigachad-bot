# `templates/prompts/feynman.md`

Chat prompt "Feynman": plays a sceptical student while the user explains a concept, to expose gaps.

The user learns by explaining, so the model asks one probing question per turn and does not lecture. It ends with what was solid and which gaps showed.

Provides:
- Sessions in which the user does most of the talking

Facts:
- It uses no shared blocks and carries format rules of its own, so changes to the shared format do not reach it
- When the user asks for the explanation it refuses once, then gives only the missing piece

## Directory

- [`templates/prompts/`](../prompts.md)
