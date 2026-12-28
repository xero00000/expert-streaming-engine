"""Obsidian & Electric Emerald cyber-systems themes for ESE Agent."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ThemePalette:
    name: str
    primary: str      # main accent & borders
    bright: str       # highlight / logo peak / OK
    telemetry: str    # live metrics / cyan readouts
    warn: str         # amber / active work / caution
    error: str        # crimson / failures / conflicts
    muted: str        # dim secondary text & grid rules
    text: str         # primary readable foreground
    toolbar_bg: str   # prompt_toolkit bottom toolbar background hex
    toolbar_fg: str   # prompt_toolkit bottom toolbar foreground hex


THEMES: dict[str, ThemePalette] = {
    "emerald": ThemePalette(
        name="emerald",
        primary="#10B981",
        bright="#34D399",
        telemetry="#22D3EE",
        warn="#F59E0B",
        error="#EF4444",
        muted="#64748B",
        text="#E2E8F0",
        toolbar_bg="#0B1220",
        toolbar_fg="#E2E8F0",
    ),
    "cyber": ThemePalette(
        name="cyber",
        primary="#A855F7",
        bright="#C084FC",
        telemetry="#22D3EE",
        warn="#F59E0B",
        error="#F43F5E",
        muted="#64748B",
        text="#F1F5F9",
        toolbar_bg="#110B22",
        toolbar_fg="#F1F5F9",
    ),
    "amber": ThemePalette(
        name="amber",
        primary="#F59E0B",
        bright="#FBBF24",
        telemetry="#FDE68A",
        warn="#FB923C",
        error="#EF4444",
        muted="#78716C",
        text="#FEF3C7",
        toolbar_bg="#1C1408",
        toolbar_fg="#FEF3C7",
    ),
    "minimal": ThemePalette(
        name="minimal",
        primary="#CBD5E1",
        bright="#FFFFFF",
        telemetry="#94A3B8",
        warn="#EAB308",
        error="#EF4444",
        muted="#64748B",
        text="#F8FAFC",
        toolbar_bg="#111827",
        toolbar_fg="#F8FAFC",
    ),
}


def get_theme(name: str | None) -> ThemePalette:
    return THEMES.get((name or "emerald").strip().lower(), THEMES["emerald"])
