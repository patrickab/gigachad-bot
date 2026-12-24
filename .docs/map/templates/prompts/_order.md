# `templates/prompts/_order`

Lists the chat's selectable system prompts in their order, one prompt file name per line.

Consumes:
- The names of the prompt files beside it, without `.md`

Provides:
- The order a user's prompts start with, from the quick overview to the empty prompt; it is copied into the user's storage with the prompts, and only when none are stored there yet

Facts:
- All seven prompts are listed: a prompt without a line here is still shown, after the listed ones in alphabetical order

## Directory

- [`templates/prompts/`](../prompts.md)
