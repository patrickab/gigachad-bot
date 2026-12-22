__all__ = ["_listed", "plain"]

_hidden = 1
_listed = 2


def plain():
    """Usage:

LIMIT = 3
def fake(): pass
    """
    return 1


def _private():
    pass
