"""Which levels of reasoning effort a model accepts, and how a completion asks for one."""

from typing import Any

from lib.model_access import pi_models

# The app's name for no reasoning, which Pi calls `off`.
NONE = "none"
PI_OFF = "off"


def levels(model: str) -> list[str]:
    """Effort levels of the stored selector *model*, empty when the gateway lacks it or is down."""
    gateway_levels = pi_models.thinking_levels(pi_models.gateway_model_id(model)) or []
    return [NONE if level == PI_OFF else level for level in gateway_levels]


def effort_kwargs(effort: str | None) -> dict[str, Any]:
    """The completion's arguments for *effort*, empty when it is unset or off."""
    if effort and effort not in (NONE, PI_OFF):
        return {"reasoning_effort": effort}
    return {}
