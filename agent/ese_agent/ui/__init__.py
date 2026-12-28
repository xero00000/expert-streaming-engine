"""Terminal UI: themes, animated ASCII boot POST, live Swarm dashboard, and interactive TUI."""

from ese_agent.ui.boot import play_boot_sequence, render_boot_panel
from ese_agent.ui.swarm_view import SwarmDashboard, render_swarm_dashboard
from ese_agent.ui.theme import THEMES, ThemePalette, get_theme

__all__ = [
    "THEMES",
    "SwarmDashboard",
    "ThemePalette",
    "get_theme",
    "play_boot_sequence",
    "render_boot_panel",
    "render_swarm_dashboard",
]
