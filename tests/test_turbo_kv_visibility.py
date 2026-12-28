# SPDX-License-Identifier: MIT
"""Guard graduated vs internal Turbo KV tiers on CLI and launcher surfaces."""

from pathlib import Path
import re
import unittest


ROOT = Path.cwd()
GRADUATED_TIERS = ("turbo4_0", "turbo3_tcq", "bc5_tmu")
INTERNAL_ONLY_TIERS = ("turbo1_0", "turbo2_0", "turbo3_0", "turbo8_0", "turbo1_tcq", "turbo2_tcq")


class TurboKVVisibilityTests(unittest.TestCase):
    def test_native_kv_parser_exposes_graduated_turbo_tiers_only(self) -> None:
        source = (ROOT / "common/common.cpp").read_text(encoding="utf-8")
        match = re.search(
            r"static ggml_type kv_cache_type_from_str\(const std::string & s\) \{"
            r"(?P<body>.*?)"
            r"\n\}",
            source,
            flags=re.DOTALL,
        )
        self.assertIsNotNone(match, "native KV-cache parser was not found")
        body = match.group("body")
        for tier in GRADUATED_TIERS:
            self.assertIn(f'"{tier}"', body)
        for tier in INTERNAL_ONLY_TIERS:
            self.assertNotIn(f'"{tier}"', body)

    def test_launcher_cache_choices_expose_graduated_turbo_tiers_only(self) -> None:
        source = (ROOT / "tools/ese.py").read_text(encoding="utf-8")
        match = re.search(r"KNOWN_KV_TYPES\s*=\s*\((?P<body>.*?)\)", source, re.DOTALL)
        self.assertIsNotNone(match, "launcher KV choices were not found")
        body = match.group("body")
        for tier in GRADUATED_TIERS:
            self.assertIn(f'"{tier}"', body)
        for tier in INTERNAL_ONLY_TIERS:
            self.assertNotIn(f'"{tier}"', body)


if __name__ == "__main__":
    unittest.main()
