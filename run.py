#!/usr/bin/env python3
"""Topo Lab bootstrap & server entrypoint.

Usage:
    python3 run.py                 # bootstrap env via uv, then serve
    python3 run.py --port 8123
    python3 run.py --host 0.0.0.0
    python3 run.py --no-browser
    python3 run.py --check         # verify environment and exit

The first invocation creates .venv through uv, installs the app, tries to
install a CPU PyTorch wheel and then silently re-executes itself inside the
managed environment. A requirements/platform/torch/ripser stamp skips the
slow uv sync on later starts. No user interaction is required.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REPO_ENV = ROOT / ".venv"
try:
    _CACHE_HOME = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
except Exception:
    _CACHE_HOME = ROOT
CACHE_ENV = _CACHE_HOME / "topolab" / "venv-3.12"
VENV: Path = CACHE_ENV
LOG = ROOT / ".bootstrap.log"
REQUIREMENTS = ROOT / "requirements.txt"
MARK = "TOPOLAB_BOOTSTRAPPED"
TORCH_INDEX = "https://download.pytorch.org/whl/cpu"
STAMP_VERSION = 1
STAMP_NAME = ".topolab-deps.json"
RUNTIME_MODULES = ("fastapi", "uvicorn", "websockets", "numpy", "pydantic", "rich")


def _log(msg: str) -> None:
    print(f"\033[36m▸\033[0m {msg}", flush=True)


def _append_log(data: str) -> None:
    try:
        if LOG.exists() and LOG.stat().st_size > 2_000_000:
            LOG.write_text("", encoding="utf-8")
        with LOG.open("a", encoding="utf-8") as fh:
            fh.write(data)
    except OSError:
        pass


def _run(
    cmd: list[str],
    env: dict[str, str] | None = None,
    quiet: bool = True,
    show_log: bool = True,
) -> None:
    _append_log("\n$ " + " ".join(map(str, cmd)) + "\n")
    run_env = os.environ.copy()
    run_env.setdefault("UV_LINK_MODE", "copy")
    run_env.setdefault("UV_NO_PROJECT", "1")
    run_env.setdefault("UV_NO_CONFIG", "1")
    if env:
        run_env.update(env)
    if quiet:
        with LOG.open("a", encoding="utf-8") as fh:
            proc = subprocess.run(cmd, cwd=ROOT, env=run_env, stdout=fh, stderr=subprocess.STDOUT)
    else:
        proc = subprocess.run(cmd, cwd=ROOT, env=run_env)
    if proc.returncode != 0:
        if show_log:
            tail = ""
            try:
                tail = LOG.read_text(encoding="utf-8", errors="replace")[-5000:]
            except OSError:
                pass
            print("\n[topo-lab] Setup fehlgeschlagen. Log-Auszug:\n" + tail, file=sys.stderr)
        raise SystemExit(proc.returncode)


def _venv_python_for(env_dir: Path) -> Path | None:
    candidates = [env_dir / "bin" / "python", env_dir / "Scripts" / "python.exe"]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def _venv_python() -> Path | None:
    return _venv_python_for(VENV)


def _resolve_env() -> Path:
    override = os.environ.get("TOPOLAB_VENV")
    if override:
        return Path(override).expanduser().resolve()

    valid: list[tuple[Path, Path, bool]] = []
    for env_dir in (CACHE_ENV, REPO_ENV):
        python = _venv_python_for(env_dir)
        if python is None:
            continue
        # A current stamp already implies a working Python; avoid spawning a
        # validation process for every environment on every start.
        if _read_stamp(env_dir) is not None or _venv_python_ok(python):
            valid.append((env_dir, python, _env_has_torch(env_dir, python)))

    # Prefer the persistent cache environment if it already has PyTorch.
    for env_dir, _python, has_torch in valid:
        if env_dir == CACHE_ENV and has_torch:
            return env_dir
    # Otherwise reuse any working environment that already has PyTorch (this
    # avoids reinstalling while an existing .venv is still healthy).
    for env_dir, _python, has_torch in valid:
        if has_torch:
            return env_dir
    # Otherwise use the cache if healthy, then a working repository .venv.
    return valid[0][0] if valid else CACHE_ENV


def _ensure_uv() -> str:
    found = shutil.which("uv")
    if found:
        return found
    for candidate in (ROOT / ".uv" / "uv", ROOT / ".uv" / "bin" / "uv"):
        if candidate.exists():
            return str(candidate)
    _log("uv fehlt - installiere es lokal ...")
    env = os.environ.copy()
    env["UV_INSTALL_DIR"] = str(ROOT / ".uv")
    env["UV_NO_MODIFY_PATH"] = "1"
    _run(["sh", "-c", "curl -LsSf https://astral.sh/uv/install.sh | sh"], env=env)
    for candidate in (ROOT / ".uv" / "uv", ROOT / ".uv" / "bin" / "uv"):
        if candidate.exists():
            return str(candidate)
    raise SystemExit("[topo-lab] uv konnte nicht installiert werden.")


def _has_module(python: Path, module: str) -> bool:
    return subprocess.run(
        [str(python), "-I", "-c", f"import {module}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0


def _venv_python_ok(python: Path) -> bool:
    code = (
        "import sys; "
        "raise SystemExit(0 if (3, 11) <= sys.version_info[:2] <= (3, 13) else 1)"
    )
    try:
        proc = subprocess.run(
            [str(python), "-I", "-c", code],
            capture_output=True,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            _append_log(
                f"venv check failed: rc={proc.returncode} "
                f"stdout={proc.stdout!r} stderr={proc.stderr!r}\n"
            )
        return proc.returncode == 0
    except Exception as exc:
        _append_log(f"venv check exception: {exc!r}\n")
        return False


def _requirements_hash() -> str:
    try:
        payload = REQUIREMENTS.read_bytes()
    except OSError:
        payload = b""
    return hashlib.sha256(payload).hexdigest()


def _stamp_path(env_dir: Path) -> Path:
    return env_dir / STAMP_NAME


def _read_stamp(env_dir: Path) -> dict | None:
    path = _stamp_path(env_dir)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    python = _venv_python_for(env_dir)
    if (
        data.get("version") != STAMP_VERSION
        or data.get("requirements") != _requirements_hash()
        or bool(data.get("musl")) != _is_musl()
        or python is None
        or data.get("python") != str(python)
    ):
        return None
    return data


def _write_stamp(env_dir: Path, torch: bool, ripser: bool) -> None:
    python = _venv_python_for(env_dir)
    if python is None:
        return
    payload = {
        "version": STAMP_VERSION,
        "requirements": _requirements_hash(),
        "musl": _is_musl(),
        "python": str(python),
        "torch": bool(torch),
        "ripser": bool(ripser),
    }
    try:
        _stamp_path(env_dir).write_text(json.dumps(payload), encoding="utf-8")
    except OSError:
        pass


def _has_spec(python: Path, module: str) -> bool:
    code = (
        "import importlib.util, sys; "
        f"sys.exit(0 if importlib.util.find_spec({module!r}) else 1)"
    )
    return subprocess.run(
        [str(python), "-I", "-c", code],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    ).returncode == 0


def _spec_state(python: Path) -> dict[str, bool] | None:
    names = json.dumps([*RUNTIME_MODULES, "torch", "ripser"])
    code = (
        "import importlib.util, json; "
        f"mods=json.loads({names!r}); "
        "print(json.dumps({m: importlib.util.find_spec(m) is not None for m in mods}))"
    )
    try:
        proc = subprocess.run(
            [str(python), "-I", "-c", code],
            capture_output=True,
            text=True,
            timeout=20,
        )
        if proc.returncode != 0:
            return None
        return json.loads(proc.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _runtime_specs_ok(python: Path) -> bool:
    state = _spec_state(python)
    return state is not None and all(state.get(name, False) for name in RUNTIME_MODULES)


def _torch_present(python: Path, env_dir: Path) -> bool:
    return _has_spec(python, "torch") and not (env_dir / ".torch_import_failed").exists()


def _ripser_present(python: Path, env_dir: Path) -> bool:
    return _has_spec(python, "ripser") and not (env_dir / ".no_ripser").exists()


def _env_has_torch(env_dir: Path, python: Path) -> bool:
    stamp = _read_stamp(env_dir)
    if stamp is not None:
        return bool(stamp.get("torch"))
    return _torch_present(python, env_dir)


def _try_fast_boot(python: Path) -> bool:
    stamp = _read_stamp(VENV)
    if stamp is None:
        return False
    spec = _spec_state(python)
    if spec is None or not all(spec.get(name, False) for name in RUNTIME_MODULES):
        return False
    torch_ready = bool(spec.get("torch")) and not (VENV / ".torch_import_failed").exists()
    ripser_ready = bool(spec.get("ripser")) and not (VENV / ".no_ripser").exists()
    if bool(stamp.get("torch")) != torch_ready:
        return False
    if bool(stamp.get("ripser")) != ripser_ready:
        return False
    _append_log(f"fast boot: stamp ok, python={python}\n")
    _log("Umgebung bereit.")
    return True


def _is_musl() -> bool:
    return bool(glob.glob("/lib/ld-musl-*.so.1") or glob.glob("/lib64/ld-musl-*.so.1"))


def _bootstrap() -> None:
    try:
        LOG.write_text("", encoding="utf-8")
    except OSError:
        pass

    python = _venv_python()
    if python is not None and _try_fast_boot(python):
        env = os.environ.copy()
        env[MARK] = "1"
        env.setdefault("PYTHONUNBUFFERED", "1")
        os.execve(str(python), [str(python), str(ROOT / "run.py"), *sys.argv[1:]], env)
    if python is not None and not _venv_python_ok(python):
        _log("Bestehende Umgebung ist unbrauchbar - wird ersetzt ...")
        python = None
    if python is None:
        uv = _ensure_uv()
        if VENV.exists():
            _log(f"Ersetze unbrauchbare uv-Umgebung: {VENV}")
            _run([uv, "venv", "--clear", "--no-project", "--no-config", "--python", "3.12", str(VENV)])
        else:
            _log(f"Erstelle persistente uv-Umgebung: {VENV}")
            _run([uv, "venv", "--no-project", "--no-config", "--python", "3.12", str(VENV)])
        python = _venv_python()
    if python is None:
        raise SystemExit("[topo-lab] venv konnte nicht erstellt werden.")

    uv = _ensure_uv()
    stamp = _read_stamp(VENV)
    if stamp is None or not _runtime_specs_ok(python):
        _log("Synchronisiere Abhängigkeiten ...")
        if REQUIREMENTS.exists():
            # Install runtime deps only. This avoids building a local project and
            # therefore avoids parsing unrelated parent pyproject.toml files.
            _run(
                [
                    uv,
                    "pip",
                    "install",
                    "--no-config",
                    "--python",
                    str(python),
                    "-r",
                    str(REQUIREMENTS),
                ]
            )
        else:
            _run([uv, "pip", "install", "--no-config", "--python", str(python), "-e", str(ROOT)])
    else:
        _append_log("runtime specs ok, skip dependency sync\n")
        _log("Abhängigkeiten sind aktuell.")

    if VENV != REPO_ENV:
        _append_log(f"selected env: {VENV}\n")

    torch_marker = VENV / ".musl_no_torch"
    torch_broken = VENV / ".torch_import_failed"
    torch_ready = _torch_present(python, VENV)
    if _is_musl():
        torch_ready = False
        if not torch_marker.exists():
            if not _has_spec(python, "torch"):
                _log("musl erkannt - keine PyTorch-Wheels; starte mit NumPy-Backend.")
                torch_marker.write_text("musl\n", encoding="utf-8")
            else:
                torch_marker.unlink(missing_ok=True)
    elif torch_ready:
        torch_broken.unlink(missing_ok=True)
    elif torch_broken.exists():
        _log(
            "PyTorch-Import schlägt weiterhin fehl - NumPy-Backend. "
            "Für einen neuen Versuch .venv/.torch_import_failed löschen."
        )
    elif _has_spec(python, "torch"):
        # The package exists but an earlier import was marked broken.  Keep the
        # fast fallback instead of importing torch on every start.
        _log(
            "PyTorch ist installiert, wurde aber als defekt markiert - NumPy-Backend. "
            "Für einen neuen Versuch .venv/.torch_import_failed löschen."
        )
    else:
        _log("Installiere PyTorch CPU (einmalig, uv-cache) ...")
        try:
            _run(
                [
                    uv,
                    "pip",
                    "install",
                    "--no-config",
                    "--python",
                    str(python),
                    "torch>=2.5",
                    "--index-url",
                    TORCH_INDEX,
                    "--extra-index-url",
                    "https://pypi.org/simple",
                    "--index-strategy",
                    "unsafe-best-match",
                ],
                show_log=False,
            )
        except SystemExit:
            _log("PyTorch nicht verfügbar - starte mit NumPy-Backend.")
        torch_ready = _has_module(python, "torch")
        if not torch_ready:
            torch_broken.write_text("import failed\n", encoding="utf-8")
            _log(
                "PyTorch installiert, aber Import fehlgeschlagen - NumPy-Backend. "
                "Für einen neuen Versuch .venv/.torch_import_failed löschen."
            )
        else:
            torch_broken.unlink(missing_ok=True)

    ripser_marker = VENV / ".no_ripser"
    ripser_ready = _ripser_present(python, VENV)
    if not _is_musl() and not ripser_ready:
        if ripser_marker.exists():
            _log("TDA bleibt deaktiviert (ripser-Marker). Für neuen Versuch .no_ripser löschen.")
        else:
            _log("Installiere TDA-Abhängigkeit ripser (einmalig, uv-cache) ...")
            try:
                _run(
                    [
                        uv,
                        "pip",
                        "install",
                        "--no-config",
                        "--python",
                        str(python),
                        "ripser>=0.6,<1",
                    ],
                    show_log=False,
                )
            except SystemExit:
                ripser_marker.write_text("install failed\n", encoding="utf-8")
                _log("ripser nicht verfügbar - TDA-Ansicht bleibt deaktiviert.")
            ripser_ready = _has_module(python, "ripser")
            if ripser_ready:
                ripser_marker.unlink(missing_ok=True)
    elif ripser_ready:
        ripser_marker.unlink(missing_ok=True)

    _write_stamp(VENV, torch_ready, ripser_ready)
    env = os.environ.copy()
    env[MARK] = "1"
    env.setdefault("PYTHONUNBUFFERED", "1")
    _log("Starte Topo Lab ...")
    os.execve(str(python), [str(python), str(ROOT / "run.py"), *sys.argv[1:]], env)

def _free_port(start: int, host: str) -> int:
    for port in range(start, start + 80):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                sock.bind((host if host not in ("0.0.0.0", "::") else "127.0.0.1", port))
            except OSError:
                continue
            return port
    return start


def _banner(url: str, backend: str) -> None:
    try:
        from rich import box
        from rich.console import Console
        from rich.panel import Panel
        from rich.table import Table
        from rich.text import Text

        console = Console(highlight=False)
        title = Text()
        title.append("TOPO LAB", style="bold bright_white")
        title.append("   neuronale betti-maschine", style="dim")

        table = Table.grid(padding=(0, 2))
        table.add_column(style="dim", justify="right", no_wrap=True)
        table.add_column(no_wrap=True)
        table.add_row("Browser", f"[bold bright_cyan]{url}[/]")
        backend_style = "bold bright_green" if "PyTorch" in backend else "bold bright_yellow"
        table.add_row("Backend", f"[{backend_style}]{backend}[/]")
        table.add_row("Datensets", "[dim]Presets im linken Panel[/]")
        table.add_row("Modelle", "[dim]Speichern / Laden im Panel „Modell“[/]")
        table.add_row("Stop", "[dim]Strg+C[/]")

        console.print()
        console.print(
            Panel.fit(
                table,
                title=title,
                title_align="left",
                border_style="bright_cyan",
                box=box.ROUNDED,
                padding=(1, 2),
            ),
            justify="left",
        )
        console.print(
            "  [dim]Tipp: Die Batch-Ansicht zeigt alle Beispiele der aktuellen Trainings-Batch.[/]\n"
        )
        return
    except Exception:
        pass

    line = "─" * 58
    print(f"\n\033[38;5;51m╭{line}╮\033[0m")
    print("\033[38;5;51m│\033[0m  \033[1mTOPO LAB\033[0m  ·  neuronale Betti-Maschine          \033[38;5;51m│\033[0m")
    print(f"\033[38;5;51m│\033[0m  {url:<54}\033[38;5;51m│\033[0m")
    print(f"\033[38;5;51m│\033[0m  Backend: {backend:<45}\033[38;5;51m│\033[0m")
    print(f"\033[38;5;51m╰{line}╯\033[0m")
    print("  Strg+C beendet den Server.\n", flush=True)


def _serve(args: argparse.Namespace) -> None:
    import uvicorn

    from app.main import app
    from app.nn import BACKEND_NAME

    port = args.port or _free_port(8000, args.host)
    browser_host = "127.0.0.1" if args.host in ("0.0.0.0", "::") else args.host
    url = f"http://{browser_host}:{port}"
    _banner(url, BACKEND_NAME)
    if not args.no_browser and not os.environ.get("TOPOLAB_NO_BROWSER"):
        threading.Timer(1.1, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=args.host, port=port, log_level="warning", access_log=False)


def main() -> None:
    global VENV
    VENV = _resolve_env()
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
    parser = argparse.ArgumentParser(description="Topo Lab")
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    if os.environ.get(MARK) != "1":
        _bootstrap()
        return

    if args.check:
        import numpy
        from app.nn import BACKEND_NAME

        print(f"python={sys.executable}")
        print(f"numpy={numpy.__version__}")
        print(f"backend={BACKEND_NAME}")
        return

    _serve(args)


if __name__ == "__main__":
    main()
