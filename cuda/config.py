"""Settings: recipe.toml defaults, local.toml overrides for this host, then upper-case environment variables."""

from __future__ import annotations

import os
import re
import shlex
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RECIPE_TOML = ROOT / "recipe.toml"
LOCAL_TOML = ROOT / "local.toml"

VALID_PROFILES = ("chat", "reference")
VALID_DRAFTERS = ("dflash2", "none")
HEX40 = re.compile(r"^[0-9a-f]{40}$")


def _parse_bool(raw: str) -> bool:
    v = raw.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"invalid boolean value: {raw!r}")


@dataclass
class Settings:
    # [model]
    repo: str = ""
    revision: str = ""
    served_name: str = ""
    model_dir: str = ""
    drafter_repo: str = ""
    drafter_revision: str = ""
    drafter_dir: str = ""
    chat_template: str = ""

    # [engine]
    tensorfold_repo: str = ""
    tensorfold_branch: str = ""
    tensorfold_sha: str = ""
    tensorfold_src: str = ""
    zig: str = ""
    nvcc: str = "/usr/local/cuda/bin/nvcc"
    sm: int = 120
    binary: str = ""
    lib_dir: str = ""
    build_codecs: bool = True

    # [local]
    host: str = "127.0.0.1"
    port: int = 8888
    hf_cache: str = "~/.cache/huggingface"
    tf_cache: str = "~/.cache/tensorfold-muse-glimmer-15-30b-exl3"

    # [serve]
    profile: str = "chat"
    vision: bool = True
    context: int = 1048576
    parallel: int = 1
    drafts: bool = True
    drafter: str = "dflash2"
    thinking: bool = False
    max_tokens: int = 16384
    temperature: str = "0.3"
    prompt_cache_gib: float = 24.0
    loop_guard: bool = False
    dashboard: bool = False
    api_key: str = ""
    extra_args: str = ""
    extra_env: str = ""
    min_vram_mib: int = 31000

    @staticmethod
    def path(raw: str) -> Path:
        p = Path(raw).expanduser()
        return p if p.is_absolute() else (ROOT / p)

    @property
    def hf_cache_dir(self) -> Path:
        return Path(self.hf_cache).expanduser()

    @property
    def tf_cache_dir(self) -> Path:
        return Path(self.tf_cache).expanduser()

    @property
    def staged_model_dir(self) -> Path:
        if self.model_dir:
            return self.path(self.model_dir)
        return self.hf_cache_dir / "hub" / f"models--{self.repo.replace('/', '--')}" / "snapshots" / self.revision

    @property
    def staged_drafter_dir(self) -> Path:
        if self.drafter_dir:
            return self.path(self.drafter_dir)
        return self.hf_cache_dir / "hub" / f"models--{self.drafter_repo.replace('/', '--')}" / "snapshots" / self.drafter_revision

    @property
    def chat_template_path(self) -> Path | None:
        if not self.chat_template.strip():
            return None
        return self.path(self.chat_template.strip())

    @property
    def binary_path(self) -> Path:
        if self.binary:
            return self.path(self.binary)
        return self.tf_cache_dir / "builds" / f"{self.tensorfold_sha[:12]}-sm{self.sm}" / "zig-out" / "native" / "bin" / "tensorfold-native"

    @property
    def pid_file(self) -> Path:
        return self.tf_cache_dir / "server.pid"

    @property
    def log_file(self) -> Path:
        return self.tf_cache_dir / "server.log"

    @property
    def effective_drafts(self) -> bool:
        return self.drafts and self.profile != "reference" and self.drafter != "none"

    def serve_env(self) -> dict[str, str]:
        env: dict[str, str] = {}
        if self.vision and self.lib_dir:
            ld = self.path(self.lib_dir)
            if (ld / "libturbojpeg.so.0").is_file():
                env["TENSORFOLD_LIBTURBOJPEG"] = str(ld / "libturbojpeg.so.0")
            if (ld / "libwebpdecoder.so.3").is_file():
                env["TENSORFOLD_LIBWEBP"] = str(ld / "libwebpdecoder.so.3")
        if self.extra_env.strip():
            for token in shlex.split(self.extra_env):
                if "=" not in token:
                    raise ValueError(f"extra_env token must be KEY=VAL: {token!r}")
                k, v = token.split("=", 1)
                env[k] = v
        return env

    def serve_args(self) -> list[str]:
        args = [
            str(self.binary_path),
            "serve",
            str(self.staged_model_dir),
            "--name",
            self.served_name,
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--context",
            str(self.context),
            "--parallel",
            str(self.parallel),
            "--max-tokens",
            str(self.max_tokens),
            "--prompt-cache-gib",
            f"{self.prompt_cache_gib:g}",
            "--no-update-check",
        ]
        if self.vision:
            args.append("--vision")
        if not self.effective_drafts:
            args.append("--no-drafts")
        else:
            args.extend(["--drafter", str(self.staged_drafter_dir)])
        args.append("--thinking" if self.thinking else "--no-thinking")
        if self.chat_template_path is not None:
            args.extend(["--chat-template", str(self.chat_template_path)])
        if self.temperature.strip():
            args.extend(["--temperature", self.temperature.strip()])
        if self.loop_guard:
            args.append("--loop-guard")
        if self.dashboard:
            args.append("--dashboard")
        if self.api_key:
            args.extend(["--api-key", self.api_key])
        if self.extra_args.strip():
            args.extend(shlex.split(self.extra_args))
        return args

    def summary(self) -> str:
        if not self.effective_drafts:
            draft_label = "off (--no-drafts)"
        elif self.drafter_dir:
            draft_label = f"DFlash2 ({self.drafter_dir})"
        else:
            draft_label = f"DFlash2 ({self.drafter_repo}@{self.drafter_revision[:12]})"
        vision_label = "on (--vision)" if self.vision else "off"
        tpl_label = str(self.chat_template_path.name) if self.chat_template_path else "checkpoint default"
        return "\n".join([
            f"model:    {self.repo}@{self.revision[:12]} ({self.served_name})",
            f"engine:   {self.tensorfold_branch}@{self.tensorfold_sha[:12]} (sm_{self.sm})",
            f"serve:    http://{self.host}:{self.port}/v1  context={self.context}  parallel={self.parallel}  vision={vision_label}  drafts={draft_label}  template={tpl_label}",
        ])


def _apply_toml(target: dict[str, object], path: Path) -> None:
    if not path.is_file():
        return
    data = tomllib.loads(path.read_text(encoding="utf-8"))
    for section, values in data.items():
        if not isinstance(values, dict):
            raise ValueError(f"{path}: expected table for [{section}]")
        for key, val in values.items():
            target[key] = val


def load(
    recipe_path: Path = RECIPE_TOML,
    local_path: Path = LOCAL_TOML,
    environ: dict[str, str] | None = None,
) -> Settings:
    raw: dict[str, object] = {}
    _apply_toml(raw, recipe_path)
    _apply_toml(raw, local_path)
    env = os.environ if environ is None else environ

    field_map = {f.name: f for f in fields(Settings)}
    unknown = sorted(set(raw) - set(field_map))
    if unknown:
        raise ValueError(f"unknown recipe keys: {', '.join(unknown)}")

    kwargs: dict[str, object] = {}
    for name, f in field_map.items():
        env_key = name.upper()
        if env_key in env:
            val_str = env[env_key]
            if f.type == "bool":
                kwargs[name] = _parse_bool(val_str)
            elif f.type == "int":
                kwargs[name] = int(val_str)
            elif f.type == "float":
                kwargs[name] = float(val_str)
            else:
                kwargs[name] = val_str
        elif name in raw:
            val = raw[name]
            if f.type == "float" and isinstance(val, int) and not isinstance(val, bool):
                val = float(val)
            kwargs[name] = val

    return Settings(**kwargs)


def validate(s: Settings) -> list[str]:
    problems: list[str] = []
    if not s.repo:
        problems.append("model.repo must be set")
    if not HEX40.match(s.revision):
        problems.append(f"model.revision must be a 40-char git SHA (got {s.revision!r})")
    if not s.served_name:
        problems.append("model.served_name must be set")
    if s.chat_template_path is not None and not s.chat_template_path.is_file():
        problems.append(f"model.chat_template does not exist: {s.chat_template_path}")
    if not s.binary and not HEX40.match(s.tensorfold_sha):
        problems.append(f"engine.tensorfold_sha must be a 40-char git SHA (got {s.tensorfold_sha!r})")
    if s.sm not in (80, 86, 89, 120, 121):
        problems.append(f"engine.sm must be a supported CUDA arch (80, 86, 89, 120, 121; got {s.sm})")
    if s.profile not in VALID_PROFILES:
        problems.append(f"serve.profile must be one of {VALID_PROFILES} (got {s.profile!r})")
    if s.drafter not in VALID_DRAFTERS:
        problems.append(f"serve.drafter must be one of {VALID_DRAFTERS} (got {s.drafter!r})")
    if s.effective_drafts and not s.drafter_dir:
        if not s.drafter_repo:
            problems.append("model.drafter_repo must be set when drafts are enabled and drafter_dir is empty")
        if not HEX40.match(s.drafter_revision):
            problems.append(f"model.drafter_revision must be a 40-char git SHA (got {s.drafter_revision!r})")
    if not (1 <= s.context <= 1048576):
        problems.append(f"serve.context must be between 1 and 1048576 (got {s.context})")
    if not (1 <= s.parallel <= 16):
        problems.append(f"serve.parallel must be between 1 and 16 (got {s.parallel})")
    if not (1 <= s.port <= 65535):
        problems.append(f"local.port must be between 1 and 65535 (got {s.port})")
    if s.prompt_cache_gib < 0:
        problems.append(f"serve.prompt_cache_gib must be >= 0 (got {s.prompt_cache_gib})")
    try:
        _ = s.serve_env()
    except ValueError as exc:
        problems.append(str(exc))
    return problems
