"""What a faked model call streams."""

from collections.abc import AsyncGenerator, Iterable
from types import SimpleNamespace


async def streamed[T](items: Iterable[T]) -> AsyncGenerator[T, None]:
    for item in items:
        yield item


def text_chunk(text: str) -> SimpleNamespace:
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=text, tool_calls=None))], usage=None)


def tool_chunk(index: int, call_id: str, name: str | None, arguments: str) -> SimpleNamespace:
    """A chunk with one tool call, or a fragment of it."""
    call = SimpleNamespace(index=index, id=call_id, function=SimpleNamespace(name=name, arguments=arguments))
    return SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=None, tool_calls=[call]))], usage=None)


def usage_chunk(total: int) -> SimpleNamespace:
    return SimpleNamespace(usage=SimpleNamespace(prompt_tokens=total, completion_tokens=0, total_tokens=total), choices=[])
