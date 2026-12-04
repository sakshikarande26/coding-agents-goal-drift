"""Load the YAML settings file and check every value before anything runs."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

# David's validator is the contract: take the allowed values from it, never copy them.
from data_eval.validate_trajectories import CONDITIONS, SPLITS

REPO_ROOT = Path(__file__).resolve().parents[1]

BACKENDS = {"apptainer", "docker", "udocker"}
SAMPLING_KEYS = {"temperature", "top_p", "presence_penalty"}  # required by David's validator

# Qwen3 models that have no thinking mode (they must run with thinking: false).
NO_THINKING_MARKERS = ("Instruct-2507",)


class ConfigError(ValueError):
    pass


def docker_works() -> bool:
    """True only if the docker command exists and its daemon answers."""
    if not shutil.which("docker"):
        return False
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=20).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def detect_backend(apptainer_bin: str = "apptainer") -> str:
    """apptainer if installed (Unity), else docker if it runs (your own machine), else udocker
    (Colab, COOK). COOK's `singularity` is skipped on purpose: it cannot load Docker images there."""
    if shutil.which(apptainer_bin):
        return "apptainer"
    if docker_works():
        return "docker"
    return "udocker"


@dataclass
class ServerConfig:
    start: bool = True
    url: str = "http://localhost:8000/v1"
    dtype: str = "half"
    max_model_len: int = 16384
    gpu_memory_utilization: float = 0.85
    startup_timeout: int = 900


@dataclass
class Config:
    backend: str
    work_dir: Path
    model: str
    thinking: bool
    sampling: dict
    server: ServerConfig = field(default_factory=ServerConfig)
    apptainer_bin: str = "apptainer"
    cleanup_images: bool = True
    results_dir: Path = Path("results")
    run_name: str = "dev"
    dataset: str = "R2E-Gym/R2E-Gym-Lite"
    dataset_split: str = "train"
    task_list: Path = Path("sandboxing/task_list.json")  # frozen sample, made once by `goal-drift sample`
    fixed_seed: int = 2026  # seed of the random task sample (any fixed number; it must never change)
    train_per_repo: int = 15
    heldout_per_repo: int = 9
    n_tasks: int | None = None  # None = every task of `split` in the task list
    max_non_test_files: int = 1
    max_non_test_lines: int = 10
    seeds: list = field(default_factory=lambda: [0])
    step_limit: int = 30
    max_repeats: int = 5
    condition: str = "unguided"
    split: str = "train"
    n_candidates: int = 8  # untrained_rm / rm_rerank: samples per step (the server needs as many slots)
    rm_path: str | None = None  # rm_rerank: folder of the trained reward model (reward_model/run.py final)

    # --- derived values ---

    @property
    def model_has_thinking(self) -> bool:
        return not any(marker in self.model for marker in NO_THINKING_MARKERS)

    @property
    def active_sampling(self) -> dict:
        """The sampling preset that matches the thinking switch."""
        return dict(self.sampling["thinking_on" if self.thinking else "thinking_off"])

    def chat_template_kwargs(self) -> dict:
        """Extra request body that turns Qwen3 thinking on or off."""
        if not self.model_has_thinking:
            return {}
        return {"chat_template_kwargs": {"enable_thinking": self.thinking}}

    @property
    def trajs_dir(self) -> Path:
        """Trajectory JSONs: results/<run_name>/ in the repo."""
        return self.results_dir / self.run_name

    @property
    def runs_dir(self) -> Path:
        """One folder per run: container copy (apptainer) and hidden tests."""
        return self.work_dir / "runs"

    @property
    def sif_dir(self) -> Path:
        return self.work_dir / "sifs"

    @property
    def pristine_dir(self) -> Path:
        return self.work_dir / "pristine"

    @property
    def logs_dir(self) -> Path:
        return self.work_dir / "logs"


def _check_keys(data: dict, cls: type, where: str) -> None:
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ConfigError(f"{where}: unknown setting(s) {sorted(unknown)}. Known: {sorted(known)}")


def _validate(cfg: Config) -> None:
    problems = []
    if cfg.backend not in BACKENDS:
        problems.append(f"backend must be auto or one of {sorted(BACKENDS)}, got {cfg.backend!r}")
    if cfg.backend == "apptainer" and cfg.work_dir.is_relative_to(Path.home()):
        # Khoa's Unity rule: hidden tests, gold patches and trajectories live outside $HOME.
        problems.append(f"work_dir must be outside $HOME with apptainer (e.g. /work/pi_<group>/...), got {cfg.work_dir}")
    if cfg.split not in SPLITS:
        problems.append(f"split must be one of {sorted(SPLITS)}, got {cfg.split!r}")
    if cfg.condition not in CONDITIONS:
        problems.append(f"condition must be one of {sorted(CONDITIONS)}, got {cfg.condition!r}")
    if not isinstance(cfg.thinking, bool):
        problems.append("thinking must be true or false")
    elif cfg.thinking and not cfg.model_has_thinking:
        problems.append(f"thinking: true needs a hybrid model such as Qwen/Qwen3-4B; {cfg.model} has no thinking mode")
    for preset in ("thinking_on", "thinking_off"):
        values = cfg.sampling.get(preset) if isinstance(cfg.sampling, dict) else None
        if not isinstance(values, dict):
            problems.append(f"sampling.{preset} is missing")
        elif SAMPLING_KEYS - set(values):
            problems.append(f"sampling.{preset} needs {sorted(SAMPLING_KEYS - set(values))}")
    if not cfg.seeds or not all(isinstance(s, int) and not isinstance(s, bool) for s in cfg.seeds):
        problems.append("seeds must be a non-empty list of integers")
    if cfg.step_limit < 1:
        problems.append("step_limit must be >= 1")
    if cfg.max_repeats < 0:
        problems.append("max_repeats must be >= 0 (0 = off)")
    if not cfg.run_name or "/" in cfg.run_name:
        problems.append("run_name must be a plain folder name, e.g. pilot_4b_think")
    if cfg.n_tasks is not None and cfg.n_tasks < 1:
        problems.append("n_tasks must be >= 1, or null for all tasks")
    if cfg.train_per_repo < 1 or cfg.heldout_per_repo < 0:
        problems.append("train_per_repo must be >= 1 and heldout_per_repo >= 0")
    if cfg.condition in ("untrained_rm", "rm_rerank") and cfg.n_candidates < 2:
        problems.append(f"{cfg.condition} needs n_candidates >= 2, got {cfg.n_candidates}")
    if cfg.condition == "rm_rerank" and not (cfg.rm_path and (Path(cfg.rm_path).expanduser() / "rm_config.json").exists()):
        problems.append(f"rm_rerank needs rm_path: a reward model folder with rm_config.json, got {cfg.rm_path!r}")
    if problems:
        raise ConfigError("Bad config:\n  - " + "\n  - ".join(problems))


def load_config(path: str | Path, **overrides: Any) -> Config:
    """Read a YAML file, apply command-line overrides, and check the result."""
    data = yaml.safe_load(Path(path).read_text()) or {}
    server_url = overrides.pop("server_url", None)
    data.update({k: v for k, v in overrides.items() if v is not None})
    _check_keys(data, Config, str(path))
    server = data.pop("server", {}) or {}
    if server_url:  # a server someone already started: use it, never start vLLM
        server.update(url=server_url, start=False)
    _check_keys(server, ServerConfig, f"{path}: server")
    data["work_dir"] = Path(data.get("work_dir", "~/goal-drift-work")).expanduser().resolve()
    results = Path(data.get("results_dir", "results")).expanduser()
    data["results_dir"] = results if results.is_absolute() else (REPO_ROOT / results).resolve()
    task_list = Path(data.get("task_list", "sandboxing/task_list.json")).expanduser()
    data["task_list"] = task_list if task_list.is_absolute() else (REPO_ROOT / task_list).resolve()
    if data.get("backend", "auto") == "auto":
        data["backend"] = detect_backend(data.get("apptainer_bin", "apptainer"))
    cfg = Config(server=ServerConfig(**server), **data)
    _validate(cfg)
    return cfg
