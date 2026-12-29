"""Configuration loader for ESE Agent.

Merges, in descending precedence:
1. CLI overrides
2. ESE Studio & OpenAI environment variables (`ESE_*`, `OPENAI_*`, `LLM_*`)
3. Repository config (`<repo>/.ese-agent/config.toml`)
4. User config (`~/.ese-agent/config.toml`)
5. ESE Studio config (`~/.config/ese/studio.toml`)
6. Built-in defaults
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

try:
    import tomllib  # Python 3.11+
except ModuleNotFoundError:  # pragma: no cover
    import tomli as tomllib  # type: ignore[no-redef]


DEFAULT_ENDPOINT = "http://127.0.0.1:8080"
DEFAULT_CONTEXT = 32768
DEFAULT_THEME = "emerald"
DEFAULT_MODE = "auto-edit"


def normalize_base_url(raw: str) -> str:
    """Normalize an ESE/OpenAI endpoint to root origin (without trailing `/v1` or `/`)."""
    url = (raw or "").strip().rstrip("/")
    if not url:
        return DEFAULT_ENDPOINT
    if url.endswith("/v1"):
        url = url[:-3].rstrip("/")
    return url or DEFAULT_ENDPOINT


def _load_toml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        with path.open("rb") as fh:
            data = tomllib.load(fh)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _safe_int(value: Any, default: int | None = None) -> int | None:
    if value is None or value == "":
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _safe_float(value: Any, default: float) -> float:
    if value is None or value == "":
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _safe_json(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def find_repo_root(start: Path | None = None) -> Path:
    """Walk upward from `start` to locate git root; fall back to `start`."""
    current = (start or Path.cwd()).resolve()
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists():
            return candidate
    return current


def _default_studio_config_path(home: Path, environ: dict[str, str]) -> Path:
    explicit = environ.get("ESE_STUDIO_CONFIG")
    if explicit:
        return Path(explicit).expanduser()
    posix_default = home / ".config" / "ese" / "studio.toml"
    if os.name == "nt":
        appdata = environ.get("APPDATA")
        win_default = (
            Path(appdata) / "xero00000" / "ese" / "config" / "studio.toml"
            if appdata
            else home / "AppData" / "Roaming" / "xero00000" / "ese" / "config" / "studio.toml"
        )
        if win_default.is_file() or not posix_default.is_file():
            return win_default
    return posix_default


@dataclass
class AgentConfig:
    """Resolved runtime configuration for ESE Agent."""

    # Connection & model identity
    endpoint: str = DEFAULT_ENDPOINT
    telemetry_endpoint: str = ""
    api_key: str = "ese-local"
    model_id: str = ""
    model_label: str = ""
    model_path: str = ""
    context_length: int = DEFAULT_CONTEXT
    architecture: str = ""
    quantization: str = ""
    kv_type: str = ""
    batch_size: int | None = None
    ubatch_size: int | None = None
    concurrent_sessions: int = 1
    resource_plan: dict[str, Any] = field(default_factory=dict)
    model_info: dict[str, Any] = field(default_factory=dict)

    # Runtime & UX preferences
    cwd: Path = field(default_factory=Path.cwd)
    repo_root: Path = field(default_factory=Path.cwd)
    global_dir: Path = field(default_factory=lambda: Path.home() / ".ese-agent")
    studio_config_path: Path = field(
        default_factory=lambda: Path.home() / ".config" / "ese" / "studio.toml"
    )
    studio_models: list[dict[str, Any]] = field(default_factory=list)
    launched_from_studio: bool = False

    theme: str = DEFAULT_THEME
    mode: str = DEFAULT_MODE  # safe | auto-edit | yolo
    temperature: float = 0.2
    max_tokens: int = 4096
    max_turns: int = 40
    reasoning_effort: str = "medium"
    offline: bool = False
    no_boot: bool = False
    auto_learn: bool = True
    compact_threshold: float = 0.80

    # Swarm & Thought Collapse defaults
    swarm_max_workers: int = 3
    swarm_use_worktrees: bool = False
    swarm_max_heal_rounds: int = 3
    thought_branches: int = 8
    thought_top_k: int = 4

    # Local-teacher GPU handoff / hibernate lifecycle hooks
    slot_save_dir: str = ""
    stop_server_cmd: str = ""
    start_server_cmd: str = ""

    @property
    def openai_base_url(self) -> str:
        return f"{self.endpoint.rstrip('/')}/v1"

    @property
    def effective_telemetry_endpoint(self) -> str:
        return normalize_base_url(self.telemetry_endpoint) if self.telemetry_endpoint else self.endpoint

    @property
    def repo_agent_dir(self) -> Path:
        return self.repo_root / ".ese-agent"

    @property
    def global_memory_db(self) -> Path:
        return self.global_dir / "memory.db"

    @property
    def repo_memory_db(self) -> Path:
        return self.repo_agent_dir / "memory.db"

    @property
    def sessions_db(self) -> Path:
        return self.global_dir / "sessions.db"

    @property
    def history_file(self) -> Path:
        return self.global_dir / "history"

    @classmethod
    def load(
        cls,
        cwd: Path | str | None = None,
        overrides: dict[str, Any] | None = None,
        env: dict[str, str] | None = None,
    ) -> "AgentConfig":
        """Load configuration from Studio config, user/repo TOMLs, env vars, and CLI overrides."""
        environ = dict(os.environ) if env is None else dict(env)
        work_dir = Path(cwd).resolve() if cwd is not None else Path.cwd().resolve()
        repo_root = find_repo_root(work_dir)

        home_raw = environ.get("HOME") or environ.get("USERPROFILE") or str(Path.home())
        home = Path(home_raw).expanduser()
        global_dir = Path(environ.get("ESE_AGENT_HOME") or str(home / ".ese-agent")).expanduser()
        studio_cfg_path = _default_studio_config_path(home, environ)

        studio_toml = _load_toml(studio_cfg_path)
        user_toml = _load_toml(global_dir / "config.toml")
        repo_toml = _load_toml(repo_root / ".ese-agent" / "config.toml")

        merged_file: dict[str, Any] = {}
        for layer in (user_toml, repo_toml):
            for k, v in layer.items():
                if isinstance(v, dict) and isinstance(merged_file.get(k), dict):
                    merged_file[k] = {**merged_file[k], **v}
                else:
                    merged_file[k] = v

        studio_models = [
            m for m in (studio_toml.get("models") or []) if isinstance(m, dict)
        ]

        # Parse Studio JSON payloads first as baseline for Studio metadata
        model_info = _safe_json(environ.get("ESE_MODEL_INFO_JSON"))
        resource_plan = _safe_json(environ.get("ESE_RESOURCE_PLAN_JSON"))

        launched_from_studio = any(
            environ.get(k)
            for k in ("ESE_ENDPOINT", "ESE_MODEL_ID", "ESE_MODEL_INFO_JSON")
        )

        # Endpoint precedence: env > file > default
        raw_endpoint = (
            environ.get("ESE_ENDPOINT")
            or environ.get("OPENAI_BASE_URL")
            or merged_file.get("endpoint")
            or DEFAULT_ENDPOINT
        )
        endpoint = normalize_base_url(str(raw_endpoint))
        raw_telemetry = (
            environ.get("ESE_TELEMETRY_URL")
            or merged_file.get("telemetry_endpoint")
            or ""
        )
        telemetry_endpoint = normalize_base_url(str(raw_telemetry)) if raw_telemetry else ""
        model_label = str(environ.get("ESE_MODEL_LABEL") or "")

        api_key = (
            environ.get("ESE_API_KEY")
            or environ.get("OPENAI_API_KEY")
            or str(merged_file.get("api_key") or "ese-local")
        )

        # Model ID & metadata
        default_studio_model = studio_models[0] if studio_models else {}
        model_id = (
            environ.get("ESE_MODEL_ID")
            or environ.get("OPENAI_MODEL")
            or environ.get("LLM_MODEL")
            or str(model_info.get("modelId") or model_info.get("model_id") or "")
            or str(merged_file.get("model") or merged_file.get("model_id") or "")
            or str(default_studio_model.get("id") or "")
        )
        model_path = (
            environ.get("ESE_MODEL_PATH")
            or str(model_info.get("modelPath") or model_info.get("model_path") or "")
            or str(default_studio_model.get("path") or "")
        )
        context_length = (
            _safe_int(environ.get("ESE_MODEL_CONTEXT"))
            or _safe_int(environ.get("LLM_CONTEXT_LENGTH"))
            or _safe_int(model_info.get("context"))
            or _safe_int(merged_file.get("context_length"))
            or _safe_int(default_studio_model.get("context"))
            or DEFAULT_CONTEXT
        )
        architecture = (
            environ.get("ESE_MODEL_ARCHITECTURE")
            or str(model_info.get("architecture") or "")
            or str(default_studio_model.get("architecture") or "")
        )
        quantization = (
            environ.get("ESE_MODEL_QUANTIZATION")
            or str(model_info.get("quantization") or "")
            or str(default_studio_model.get("quantization") or "")
        )
        kv_type = (
            environ.get("ESE_KV_TYPE")
            or str(model_info.get("kvType") or model_info.get("kv_type") or "")
            or str(default_studio_model.get("kvType") or "")
        )
        batch_size = (
            _safe_int(environ.get("ESE_BATCH_SIZE"))
            or _safe_int(model_info.get("batchSize") or model_info.get("batch_size"))
            or _safe_int(default_studio_model.get("batchSize"))
        )
        ubatch_size = (
            _safe_int(environ.get("ESE_UBATCH_SIZE"))
            or _safe_int(model_info.get("ubatchSize") or model_info.get("ubatch_size"))
            or _safe_int(default_studio_model.get("ubatchSize"))
        )
        concurrent_sessions = max(
            1,
            _safe_int(environ.get("ESE_CONCURRENT_SESSIONS"))
            or _safe_int(model_info.get("slots"))
            or _safe_int(merged_file.get("concurrent_sessions"))
            or _safe_int(default_studio_model.get("slots"))
            or 1,
        )

        cfg = cls(
            endpoint=endpoint,
            telemetry_endpoint=telemetry_endpoint,
            api_key=api_key,
            model_id=model_id,
            model_label=model_label,
            model_path=model_path,
            context_length=int(context_length),
            architecture=architecture,
            quantization=quantization,
            kv_type=kv_type,
            batch_size=batch_size,
            ubatch_size=ubatch_size,
            concurrent_sessions=int(concurrent_sessions),
            resource_plan=resource_plan,
            model_info=model_info,
            cwd=work_dir,
            repo_root=repo_root,
            global_dir=global_dir,
            studio_config_path=studio_cfg_path,
            studio_models=studio_models,
            launched_from_studio=launched_from_studio,
            theme=str(merged_file.get("theme") or DEFAULT_THEME),
            mode=str(merged_file.get("mode") or DEFAULT_MODE),
            temperature=_safe_float(merged_file.get("temperature"), 0.2),
            max_tokens=int(_safe_int(merged_file.get("max_tokens"), 4096) or 4096),
            max_turns=int(_safe_int(merged_file.get("max_turns"), 40) or 40),
            reasoning_effort=str(merged_file.get("reasoning_effort") or "medium"),
            offline=bool(merged_file.get("offline", False)),
            no_boot=bool(merged_file.get("no_boot", False)),
            auto_learn=bool(merged_file.get("auto_learn", True)),
            compact_threshold=_safe_float(merged_file.get("compact_threshold"), 0.80),
            swarm_max_workers=int(_safe_int(merged_file.get("swarm_max_workers"), 3) or 3),
            swarm_use_worktrees=bool(merged_file.get("swarm_use_worktrees", False)),
            swarm_max_heal_rounds=int(_safe_int(merged_file.get("swarm_max_heal_rounds"), 3) or 3),
            thought_branches=int(_safe_int(merged_file.get("thought_branches"), 8) or 8),
            thought_top_k=int(_safe_int(merged_file.get("thought_top_k"), 4) or 4),
            slot_save_dir=str(environ.get("ESE_SLOT_SAVE_DIR") or merged_file.get("slot_save_dir") or ""),
            stop_server_cmd=str(environ.get("ESE_STOP_SERVER_CMD") or merged_file.get("stop_server_cmd") or ""),
            start_server_cmd=str(environ.get("ESE_START_SERVER_CMD") or merged_file.get("start_server_cmd") or ""),
        )

        # Apply explicit CLI overrides
        if overrides:
            if overrides.get("endpoint"):
                cfg.endpoint = normalize_base_url(str(overrides["endpoint"]))
            if overrides.get("api_key"):
                cfg.api_key = str(overrides["api_key"])
            if overrides.get("model"):
                cfg.model_id = str(overrides["model"])
            if overrides.get("slots") is not None:
                cfg.concurrent_sessions = max(1, int(overrides["slots"]))
            if overrides.get("theme"):
                cfg.theme = str(overrides["theme"])
            if overrides.get("mode"):
                cfg.mode = str(overrides["mode"])
            if overrides.get("temperature") is not None:
                cfg.temperature = float(overrides["temperature"])
            if overrides.get("max_tokens") is not None:
                cfg.max_tokens = int(overrides["max_tokens"])
            if overrides.get("max_turns") is not None:
                cfg.max_turns = int(overrides["max_turns"])
            if overrides.get("reasoning_effort"):
                cfg.reasoning_effort = str(overrides["reasoning_effort"])
            if overrides.get("offline") is not None:
                cfg.offline = bool(overrides["offline"])
            if overrides.get("no_boot") is not None:
                cfg.no_boot = bool(overrides["no_boot"])
            if overrides.get("swarm_max_workers") is not None:
                cfg.swarm_max_workers = max(1, int(overrides["swarm_max_workers"]))
            if overrides.get("swarm_use_worktrees") is not None:
                cfg.swarm_use_worktrees = bool(overrides["swarm_use_worktrees"])
            if overrides.get("thought_branches") is not None:
                cfg.thought_branches = max(2, min(64, int(overrides["thought_branches"])))

        return cfg
