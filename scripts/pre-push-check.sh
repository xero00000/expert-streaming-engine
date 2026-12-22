#!/usr/bin/env bash
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"

# Collect files changed vs origin/main (or last commit if detached/initial)
if git rev-parse --verify origin/main >/dev/null 2>&1; then
    CHANGED="$(git diff --name-only origin/main...HEAD 2>/dev/null || true)"
else
    CHANGED="$(git diff --name-only HEAD~1..HEAD 2>/dev/null || true)"
fi

if [ "${1:-}" = "--all" ]; then
    RUN_RUST=1
    RUN_FRONTEND=1
    RUN_DOCS=1
else
    RUN_RUST=0
    RUN_FRONTEND=0
    RUN_DOCS=0
    if echo "$CHANGED" | grep -qE '^studio/src-tauri/'; then RUN_RUST=1; fi
    if echo "$CHANGED" | grep -qE '^studio/(src|package\.json|tsconfig|vite\.config|scripts)/'; then RUN_FRONTEND=1; fi
    if echo "$CHANGED" | grep -qE '^(README\.md|CHANGELOG\.md|docs/|scripts/check-docs\.py|tests/test_release_assets\.py|studio/package\.json|studio/src-tauri/Cargo\.toml|studio/src-tauri/tauri\.conf\.json)'; then RUN_DOCS=1; fi
fi

if [ "$RUN_RUST" = "1" ]; then
    echo "[pre-push] Checking Studio Rust formatting (cargo fmt --check)..."
    cargo fmt --manifest-path studio/src-tauri/Cargo.toml --all -- --check
    echo "[pre-push] Checking Studio Rust clippy (-D warnings)..."
    cargo clippy --locked --manifest-path studio/src-tauri/Cargo.toml --all-targets --all-features -- -D warnings
    echo "[pre-push] Running Studio Rust unit tests..."
    cargo test --locked --manifest-path studio/src-tauri/Cargo.toml --lib
fi

if [ "$RUN_FRONTEND" = "1" ]; then
    echo "[pre-push] Running Studio frontend build & tests..."
    (cd studio && CI=true COREPACK_ENABLE_DOWNLOAD_PROMPT=0 pnpm exec tsc --noEmit && pnpm exec vite build && npm test)
fi

if [ "$RUN_DOCS" = "1" ]; then
    echo "[pre-push] Running docs & release metadata checks..."
    python3 scripts/check-docs.py --check-remote-branches
    python3 -m unittest discover -s tests -p "test_release_assets.py" -v
fi

echo "[pre-push] All CI pre-flight checks passed!"
