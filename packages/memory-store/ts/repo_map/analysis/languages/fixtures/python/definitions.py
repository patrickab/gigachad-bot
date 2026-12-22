from .tools import helper, other as renamed
import numpy as np

LIMIT = 3
RATE: float = 0.5
NAME: str

@decorator
def run(times: int) -> None:
    """Run it.

    More.
    """
    go()


async def fetch(
    url: str,
    retries: int = 3,
) -> dict[str, int]:
    return {}


class Store(Base):
    '''Holds things.'''

    value = 1


def plain(): return 1
