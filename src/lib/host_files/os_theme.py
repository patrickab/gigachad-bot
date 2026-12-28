"""Turns the color scheme of the user's desktop, `~/.config/theme/palette.json`, into CSS for the app."""

import json
from pathlib import Path

PALETTE_FILE = Path.home() / ".config" / "theme" / "palette.json"

# `:root:root` beats the fallback's `html:root` whatever the stylesheet order
_SELECTORS = {"dark": "html:root:root", "light": "html.light:root:root"}


def render_theme_css(path: Path = PALETTE_FILE) -> str | None:
    """CSS that overrides the app's own color variables, None when there is no usable palette file."""
    try:
        palette = json.loads(path.read_text(encoding="utf-8"))
        blocks = []
        for mode, selector in _SELECTORS.items():
            colors = palette[mode]
            lines = [f"  --md-{role.replace('_', '-')}: {colors[key]};" for role, key in palette["markup"].items()]
            lines += [f"  --nb-syn-{role}: {colors[key]};" for role, key in palette["syntax"].items()]
            blocks.append(f"{selector} {{\n" + "\n".join(lines) + "\n}")
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return "\n".join(blocks) + "\n"
