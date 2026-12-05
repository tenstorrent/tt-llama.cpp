#!/usr/bin/env python3
# SPDX-License-Identifier: MIT

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


SCHEMA_VERSION = 5
LEGACY_SCHEMA_VERSIONS = {3, 4}
PRODUCER = "tt-metal-controlled-build-transaction-v4"
PRODUCER_IDENTITY = "ggml/src/ggml-metalium/tools/build_tt_metal_with_source_id.py"
RECORD_NAME = "tt-metal-eval-build-provenance.json"
INPUTS_NAME = "tt-metal-eval-build-inputs.json"
OUTPUTS_NAME = "tt-metal-eval-build-outputs.json"
TRANSACTION_NAME = "tt-metal-eval-build-transaction.json"
# The build opens no device: device selectors and device lease handles are cleared from its environment.
DEVICE_SELECTOR_ENVIRONMENT_KEYS = (
    "TT_VISIBLE_DEVICES",
    "TT_METAL_DEVICE",
    "TT_METAL_DEVICE_ID",
    "GGML_METALIUM_DEVICE_ID",
    "GGML_METALIUM_MESH_SHAPE",
)
DEVICE_LEASE_TOKEN_ENV = "LLAMA_METALIUM_DEVICE_LEASE_TOKEN"
DEVICE_LEASE_EVIDENCE_ENV = "LLAMA_METALIUM_DEVICE_LEASE_EVIDENCE"
DEVICE_LEASE_LOCK_FD_ENV = "LLAMA_METALIUM_DEVICE_LEASE_LOCK_FD"
TERMINATION_GRACE_SECONDS = 30.0


class ProvenanceError(RuntimeError):
    pass


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _json_bytes(value: Any) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True) + "\n").encode("utf-8")


def _atomic_write(path: Path, payload: bytes) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def _producer_fingerprint() -> dict[str, Any]:
    producer_path = Path(__file__).resolve(strict=True)
    repo_root = producer_path.parents[4]
    try:
        identity = producer_path.relative_to(repo_root).as_posix()
    except ValueError as error:
        raise ProvenanceError(
            "build producer is outside its reviewed repository layout"
        ) from error
    if identity != PRODUCER_IDENTITY:
        raise ProvenanceError(
            f"build producer identity {identity!r} is not {PRODUCER_IDENTITY!r}"
        )
    files = [{"identity": identity, "sha256": _sha256(producer_path)}]
    return {
        "identity": identity,
        "sha256": hashlib.sha256(
            _json_bytes({"schema_version": 1, "files": files})
        ).hexdigest(),
        "files": files,
    }


def _group_alive(group: int) -> bool:
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _stop_group(group: int) -> None:
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(group, sig)
        except ProcessLookupError:
            return
        deadline = time.monotonic() + TERMINATION_GRACE_SECONDS
        while _group_alive(group) and time.monotonic() < deadline:
            time.sleep(0.2)
        if not _group_alive(group):
            return


def _run_step(
    command: list[str],
    *,
    cwd: Path,
    timeout_seconds: float,
    environment: dict[str, str],
    unset_environment: tuple[str, ...],
    stdout_path: Path,
    stderr_path: Path,
) -> dict[str, Any]:
    # One build step in its own process group, its output in the two logs. A step that times out, or leaves processes
    # of its group running after it exits, is stopped (TERM, then KILL) and is not clean.
    env = os.environ.copy()
    env.update(environment)
    for key in unset_environment:
        env.pop(key, None)
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    with stdout_path.open("wb") as stdout, stderr_path.open("wb") as stderr:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
        timed_out = False
        try:
            returncode = process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            _stop_group(process.pid)
            returncode = process.wait()
    survivors = []
    if _group_alive(process.pid):
        survivors.append(process.pid)
        _stop_group(process.pid)
    return {
        "command": [str(part) for part in command],
        "returncode": returncode,
        "timed_out": timed_out,
        "cleanup": {
            "status": "complete" if not _group_alive(process.pid) else "incomplete",
            "scope": "process-group",
            "survivors": survivors,
        },
    }


def _step_succeeded(step: dict[str, Any]) -> bool:
    return (
        step["returncode"] == 0
        and not step["timed_out"]
        and step["cleanup"]["status"] == "complete"
        and step["cleanup"]["survivors"] == []
    )


def _run_text(command: list[str], *, cwd: Path) -> str:
    completed = subprocess.run(
        command,
        cwd=cwd,
        check=False,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip()
        raise ProvenanceError(f"command failed ({shlex.join(command)}): {detail}")
    return completed.stdout.rstrip("\n")


def _git_identity(source_root: Path, expected_commit: str) -> dict[str, Any]:
    commit = _run_text(["git", "rev-parse", "HEAD"], cwd=source_root)
    tree = _run_text(["git", "rev-parse", "HEAD^{tree}"], cwd=source_root)
    status = _run_text(
        ["git", "status", "--porcelain=v1", "--untracked-files=all"],
        cwd=source_root,
    )
    submodules = _run_text(
        ["git", "submodule", "status", "--recursive"], cwd=source_root
    )
    if commit != expected_commit:
        raise ProvenanceError(
            f"tt-metal source commit {commit} does not match {expected_commit}"
        )
    if status:
        raise ProvenanceError("tt-metal source has tracked or untracked changes")
    if any(line.startswith(("-", "+", "U")) for line in submodules.splitlines()):
        raise ProvenanceError("tt-metal submodules are not at recorded commits")
    return {
        "commit": commit,
        "tree": tree,
        "submodules": submodules.splitlines(),
    }


def _regular_file_entry(path: Path) -> dict[str, str]:
    resolved = path.resolve(strict=True)
    if not resolved.is_file():
        raise ProvenanceError(f"provenance input is not a regular file: {path}")
    return {
        "path": str(path.absolute()),
        "resolved_path": str(resolved),
        "sha256": _sha256(resolved),
    }


def _deduplicated_entries(paths: Iterable[Path]) -> list[dict[str, str]]:
    entries: dict[str, dict[str, str]] = {}
    for path in paths:
        entry = _regular_file_entry(path)
        entries[entry["path"]] = entry
    return [entries[path] for path in sorted(entries)]


def _compile_commands(build_root: Path) -> list[dict[str, Any]]:
    compile_commands = build_root / "compile_commands.json"
    try:
        commands = json.loads(compile_commands.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ProvenanceError(f"cannot read {compile_commands}: {error}") from error
    if not isinstance(commands, list) or not commands:
        raise ProvenanceError("compile_commands.json is empty")
    if not all(isinstance(entry, dict) for entry in commands):
        raise ProvenanceError("compile_commands.json contains a non-object entry")
    return commands


def _compile_entry_path(
    entry: dict[str, Any],
    key: str,
    index: int,
) -> Path:
    directory = entry.get("directory")
    value = entry.get(key)
    if not isinstance(directory, str) or not isinstance(value, str) or not value:
        raise ProvenanceError(
            f"compile command {index} lacks directory or {key}"
        )
    path = Path(value)
    if not path.is_absolute():
        path = Path(directory) / path
    return path.absolute()


def _built_compile_sources(build_root: Path) -> set[Path]:
    paths: set[Path] = set()
    for index, entry in enumerate(_compile_commands(build_root)):
        output = _compile_entry_path(entry, "output", index)
        if not output.is_file():
            continue
        paths.add(_compile_entry_path(entry, "file", index))
    if not paths:
        raise ProvenanceError("fresh build produced no compiled objects")
    return paths


def _materialize_generated_compile_sources(
    build_root: Path,
    *,
    parallel: int | None,
    timeout_seconds: float,
    environment: dict[str, str],
    unset_environment: tuple[str, ...],
) -> dict[str, Any]:
    missing = sorted(
        path for path in _built_compile_sources(build_root) if not path.is_file()
    )
    if not missing:
        return {"status": "not_needed", "targets": []}

    targets: list[str] = []
    for path in missing:
        try:
            relative = path.relative_to(build_root)
        except ValueError as error:
            raise ProvenanceError(
                f"compiled source disappeared outside the build root: {path}"
            ) from error
        targets.append(relative.as_posix())

    command = [
        "cmake",
        "--build",
        str(build_root),
        "--target",
        *targets,
    ]
    if parallel is not None:
        command.extend(["--parallel", str(parallel)])
    result = _run_step(
        command,
        cwd=build_root,
        timeout_seconds=timeout_seconds,
        environment=environment,
        unset_environment=unset_environment,
        stdout_path=build_root / "tt-metal-eval-generated-inputs.stdout.log",
        stderr_path=build_root / "tt-metal-eval-generated-inputs.stderr.log",
    )
    if not _step_succeeded(result):
        raise ProvenanceError("generated compiler inputs could not be materialized")
    still_missing = [str(path) for path in missing if not path.is_file()]
    if still_missing:
        raise ProvenanceError(
            "generated compiler inputs remain missing: " + ", ".join(still_missing)
        )
    return {
        "status": "complete",
        "targets": targets,
        **result,
    }


def _ninja_input_paths(build_root: Path) -> set[Path]:
    # ``ninja -t inputs`` is not available in the Ninja 1.10 shipped on the
    # Linux evaluation hosts.  The graph tool is older and exposes the same
    # transitive target/input nodes for the roots that this producer owns.
    graph = _run_text(
        [
            "ninja",
            "-C",
            str(build_root),
            "-t",
            "graph",
            "all",
            "install",
            "build.ninja",
        ],
        cwd=build_root,
    )
    node_pattern = re.compile(
        r'^"[^"]+" \[label=("(?:\\.|[^"\\])*")(?:, shape=ellipse)?\]$'
    )
    paths: set[Path] = set()
    for line in graph.splitlines():
        match = node_pattern.fullmatch(line)
        if match is None:
            continue
        try:
            value = json.loads(match.group(1))
        except json.JSONDecodeError as error:
            raise ProvenanceError(
                f"cannot decode Ninja graph node {match.group(1)!r}: {error}"
            ) from error
        if not isinstance(value, str) or not value:
            raise ProvenanceError("Ninja graph contains an invalid node label")
        path = Path(value)
        if not path.is_absolute():
            path = build_root / path
        path = path.absolute()
        if path.is_file():
            paths.add(path)
    if not paths:
        raise ProvenanceError("Ninja input inventory is empty")
    return paths


def _compile_dependency_paths(build_root: Path) -> set[Path]:
    paths = _built_compile_sources(build_root)

    deps = _run_text(["ninja", "-C", str(build_root), "-t", "deps"], cwd=build_root)
    for line in deps.splitlines():
        if not line.startswith("    "):
            continue
        value = line.strip()
        if not value:
            continue
        path = Path(value)
        if not path.is_absolute():
            path = build_root / path
        paths.add(path.absolute())
    if not paths:
        raise ProvenanceError("ninja dependency inventory is empty")
    paths.update(_ninja_input_paths(build_root))
    return paths


def _read_cmake_cache(build_root: Path) -> dict[str, str]:
    path = build_root / "CMakeCache.txt"
    cache: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="strict").splitlines():
        if not line or line.startswith(("#", "//")) or "=" not in line:
            continue
        key_and_type, value = line.split("=", 1)
        key = key_and_type.split(":", 1)[0]
        cache[key] = value
    return cache


def _tool_paths(build_root: Path, python_executable: Path) -> set[Path]:
    cache = _read_cmake_cache(build_root)
    cmake = shutil.which("cmake")
    ninja = shutil.which("ninja")
    git = shutil.which("git")
    if not cmake or not ninja or not git:
        raise ProvenanceError("required build tool is unavailable")
    paths = {
        Path(cmake),
        Path(ninja),
        Path(git),
        python_executable,
    }
    commands = _compile_commands(build_root)
    for entry in commands:
        arguments = entry.get("arguments")
        command = entry.get("command")
        if isinstance(arguments, list) and arguments:
            executable = arguments[0]
        elif isinstance(command, str) and command:
            executable = shlex.split(command)[0]
        else:
            raise ProvenanceError("compile command lacks compiler executable")
        resolved = (
            shutil.which(executable)
            if not Path(executable).is_absolute()
            else executable
        )
        if not resolved:
            raise ProvenanceError(f"compiler executable is unavailable: {executable}")
        paths.add(Path(resolved))
    for key in ("CMAKE_AR", "CMAKE_LINKER", "CMAKE_RANLIB"):
        value = cache.get(key)
        if value:
            paths.add(Path(value))
    return {path.absolute() for path in paths}


def _cmake_command_bodies(source: str, command: str) -> Iterable[str]:
    command_start = re.compile(rf"\b{re.escape(command)}\s*\(", re.IGNORECASE)
    position = 0
    while match := command_start.search(source, position):
        start = match.end()
        depth = 1
        quoted = False
        escaped = False
        index = start
        while index < len(source) and depth:
            character = source[index]
            if quoted:
                if escaped:
                    escaped = False
                elif character == "\\":
                    escaped = True
                elif character == '"':
                    quoted = False
            elif character == '"':
                quoted = True
            elif character == "#":
                newline = source.find("\n", index)
                index = len(source) if newline == -1 else newline
            elif character == "(":
                depth += 1
            elif character == ")":
                depth -= 1
            index += 1
        if depth:
            raise ProvenanceError(f"unterminated CMake {command} command")
        yield source[start : index - 1]
        position = index


def _cmake_tokens(body: str) -> list[tuple[str, bool]]:
    token = re.compile(r'"((?:\\.|[^"\\])*)"|([^\s()]+)')
    values: list[tuple[str, bool]] = []
    for match in token.finditer(body):
        quoted = match.group(1) is not None
        value = match.group(1) if quoted else match.group(2)
        assert value is not None
        if quoted:
            value = re.sub(r"\\(.)", r"\1", value)
        values.append((value, quoted))
    return values


def _reachable_install_scripts(build_root: Path) -> list[Path]:
    first = (build_root / "cmake_install.cmake").resolve(strict=True)
    pending = [first]
    discovered: set[Path] = set()
    while pending:
        script = pending.pop()
        if script in discovered:
            continue
        discovered.add(script)
        source = script.read_text(encoding="utf-8", errors="strict")
        for body in _cmake_command_bodies(source, "include"):
            tokens = _cmake_tokens(body)
            if not tokens:
                continue
            value = tokens[0][0]
            if not value.endswith("cmake_install.cmake"):
                continue
            if not Path(value).is_absolute() or "$" in value:
                raise ProvenanceError(
                    f"install script includes an unresolved child: {value}"
                )
            pending.append(Path(value).resolve(strict=True))
    return sorted(discovered)


def _install_command_sources(source: str) -> Iterable[Path]:
    trailing_options = {
        "CONFIGURATIONS",
        "COMPONENT",
        "EXCLUDE",
        "EXCLUDE_FROM_ALL",
        "FILES_MATCHING",
        "FOLLOW_SYMLINK_CHAIN",
        "MESSAGE_ALWAYS",
        "MESSAGE_LAZY",
        "MESSAGE_NEVER",
        "NAMELINK_COMPONENT",
        "NAMELINK_ONLY",
        "NAMELINK_SKIP",
        "OPTIONAL",
        "PATTERN",
        "PERMISSIONS",
        "REGEX",
        "RENAME",
        "TYPE",
        "USE_SOURCE_PERMISSIONS",
    }
    for body in _cmake_command_bodies(source, "file"):
        tokens = _cmake_tokens(body)
        if not tokens or tokens[0][0].upper() != "INSTALL":
            continue
        collecting = False
        for value, quoted in tokens[1:]:
            keyword = value.upper()
            if not collecting:
                collecting = not quoted and keyword == "FILES"
                continue
            if not quoted and keyword in trailing_options:
                break
            candidate = Path(value)
            if candidate.is_absolute() and "$" not in value:
                yield candidate


def _install_copy_input_paths(build_root: Path, install_root: Path) -> set[Path]:
    paths: set[Path] = set()
    install_root = install_root.resolve(strict=True)
    for script in _reachable_install_scripts(build_root):
        paths.add(script.absolute())
        source = script.read_text(encoding="utf-8", errors="strict")
        for candidate in _install_command_sources(source):
            try:
                candidate.resolve(strict=False).relative_to(install_root)
            except ValueError:
                pass
            else:
                continue
            if candidate.is_file():
                paths.add(candidate.absolute())
            elif candidate.is_dir():
                paths.update(
                    path.absolute()
                    for path in candidate.rglob("*")
                    if path.is_file()
                )
    if not paths:
        raise ProvenanceError("CMake install-copy input inventory is empty")
    return paths


def _input_inventory(
    source_root: Path,
    build_root: Path,
    install_root: Path,
    python_executable: Path,
) -> dict[str, Any]:
    paths = _compile_dependency_paths(build_root)
    paths.update(_tool_paths(build_root, python_executable))
    paths.update(_install_copy_input_paths(build_root, install_root))
    for required in (
        build_root / "CMakeCache.txt",
        build_root / "build.ninja",
        build_root / "compile_commands.json",
    ):
        paths.add(required.absolute())
    cache = _read_cmake_cache(build_root)
    toolchain = cache.get("CMAKE_TOOLCHAIN_FILE")
    if toolchain:
        toolchain_path = Path(toolchain)
        if not toolchain_path.is_absolute():
            toolchain_path = build_root / toolchain_path
        paths.add(toolchain_path.absolute())
    entries = _deduplicated_entries(paths)
    return {
        "schema_version": 1,
        "kind": "tt-metal-compiler-input-inventory",
        "entries": entries,
        "count": len(entries),
    }


def _find_unique(build_root: Path, name: str) -> Path:
    matches = sorted(path for path in build_root.rglob(name) if path.is_file())
    if len(matches) != 1:
        raise ProvenanceError(
            f"expected one build artifact named {name}, found {len(matches)}"
        )
    return matches[0]


def _output_inventory(build_root: Path, install_root: Path) -> dict[str, Any]:
    paths = {
        path.absolute()
        for path in install_root.rglob("*")
        if path.is_file()
    }
    paths.add(_find_unique(build_root, "libtt_metal.so").absolute())
    paths.add(_find_unique(build_root, "_ttnncpp.so").absolute())
    entries = _deduplicated_entries(paths)
    if not entries:
        raise ProvenanceError("tt-metal installed output inventory is empty")
    return {
        "schema_version": 1,
        "kind": "tt-metal-build-output-inventory",
        "entries": entries,
        "count": len(entries),
    }


def _verify_inventory(record: dict[str, Any], expected_kind: str) -> None:
    if (
        record.get("schema_version") != 1
        or record.get("kind") != expected_kind
        or not isinstance(record.get("entries"), list)
        or record.get("count") != len(record["entries"])
        or not record["entries"]
    ):
        raise ProvenanceError(f"invalid {expected_kind}")
    prior = None
    for entry in record["entries"]:
        if not isinstance(entry, dict) or set(entry) != {
            "path",
            "resolved_path",
            "sha256",
        }:
            raise ProvenanceError(f"malformed {expected_kind} entry")
        path = entry["path"]
        if not isinstance(path, str) or prior is not None and path <= prior:
            raise ProvenanceError(f"unordered or duplicate {expected_kind} entry")
        prior = path
        current = _regular_file_entry(Path(path))
        if current != entry:
            raise ProvenanceError(f"changed {expected_kind} entry: {path}")


def _load_json(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ProvenanceError(f"cannot read {label} {path}: {error}") from error
    if not isinstance(value, dict):
        raise ProvenanceError(f"{label} must be a JSON object")
    return value


def _transaction_environment() -> tuple[dict[str, str], tuple[str, ...]]:
    environment = {
        "GGML_METALIUM_NO_DEVICE": "1",
        "PYTHONNOUSERSITE": "1",
    }
    unset = (
        *DEVICE_SELECTOR_ENVIRONMENT_KEYS,
        DEVICE_LEASE_TOKEN_ENV,
        DEVICE_LEASE_EVIDENCE_ENV,
        DEVICE_LEASE_LOCK_FD_ENV,
        "PYTHONPATH",
        "PYTEST_ADDOPTS",
    )
    return environment, unset


def _build(args: argparse.Namespace) -> None:
    source_root = args.source_root.resolve(strict=True)
    build_root = source_root / "build"
    install_root = args.install_root.resolve(strict=False)
    toolchain = args.toolchain.resolve(strict=True)
    python_executable = args.python_executable.absolute()
    if not python_executable.exists():
        raise ProvenanceError(f"Python executable is missing: {python_executable}")
    producer = _producer_fingerprint()

    if build_root.exists() or build_root.is_symlink():
        raise ProvenanceError(f"build root must not exist: {build_root}")
    if install_root.exists() or install_root.is_symlink():
        raise ProvenanceError(f"install root must not exist: {install_root}")
    if source_root == install_root or source_root in install_root.parents:
        raise ProvenanceError("install root must be outside the tt-metal source checkout")
    if source_root not in toolchain.parents:
        raise ProvenanceError("toolchain must be inside the exact tt-metal source checkout")
    if len(args.expected_commit) != 40 or any(
        character not in "0123456789abcdef" for character in args.expected_commit
    ):
        raise ProvenanceError("expected commit must be a full lowercase SHA-1")
    source = _git_identity(source_root, args.expected_commit)

    python_include = Path(
        _run_text(
            [
                str(python_executable),
                "-c",
                "import sysconfig; print(sysconfig.get_paths()['include'])",
            ],
            cwd=source_root,
        )
    )
    python_library_value = _run_text(
        [
            str(python_executable),
            "-c",
            (
                "import pathlib, sysconfig; "
                "p = pathlib.Path(sysconfig.get_config_var('LIBDIR') or '') / "
                "(sysconfig.get_config_var('LDLIBRARY') or ''); "
                "print(p if p.is_file() else '')"
            ),
        ],
        cwd=source_root,
    )
    python_library = Path(python_library_value) if python_library_value else None
    if not python_include.is_dir():
        raise ProvenanceError("selected Python does not provide build headers")

    configure_command = [
        "cmake",
        "-S",
        str(source_root),
        "-B",
        str(build_root),
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_INSTALL_PREFIX={install_root}",
        "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
        f"-DCMAKE_TOOLCHAIN_FILE={toolchain}",
        "-DBUILD_PROGRAMMING_EXAMPLES=OFF",
        "-DBUILD_TT_TRAIN=OFF",
        "-DENABLE_DISTRIBUTED=OFF",
        "-DTTNN_BUILD_TESTS=OFF",
        "-DTT_METAL_BUILD_TESTS=OFF",
        "-DTT_UMD_BUILD_TESTS=OFF",
        "-DTT_UNITY_BUILDS=OFF",
        "-DWITH_PYTHON_BINDINGS=ON",
        f"-DPython3_EXECUTABLE={python_executable}",
        f"-DPython3_INCLUDE_DIR={python_include}",
    ]
    if python_library is not None:
        configure_command.append(f"-DPython3_LIBRARY={python_library}")
    build_command = [
        "cmake",
        "--build",
        str(build_root),
        "--target",
        "install",
    ]
    if args.parallel is not None:
        build_command.extend(["--parallel", str(args.parallel)])

    transaction_id = f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{uuid.uuid4().hex}"
    started_at = datetime.now(timezone.utc).isoformat()
    environment, unset_environment = _transaction_environment()
    build_root.parent.mkdir(parents=True, exist_ok=True)
    configure = _run_step(
        configure_command,
        cwd=source_root,
        timeout_seconds=args.configure_timeout,
        environment=environment,
        unset_environment=unset_environment,
        stdout_path=build_root / "tt-metal-eval-configure.stdout.log",
        stderr_path=build_root / "tt-metal-eval-configure.stderr.log",
    )
    if not _step_succeeded(configure):
        raise ProvenanceError("fresh tt-metal configure did not complete cleanly")
    build = _run_step(
        build_command,
        cwd=source_root,
        timeout_seconds=args.build_timeout,
        environment=environment,
        unset_environment=unset_environment,
        stdout_path=build_root / "tt-metal-eval-build.stdout.log",
        stderr_path=build_root / "tt-metal-eval-build.stderr.log",
    )
    if not _step_succeeded(build):
        raise ProvenanceError("fresh tt-metal build/install did not complete cleanly")

    materialized_inputs = _materialize_generated_compile_sources(
        build_root,
        parallel=args.parallel,
        timeout_seconds=args.build_timeout,
        environment=environment,
        unset_environment=unset_environment,
    )

    completed_at = datetime.now(timezone.utc).isoformat()
    cache = _read_cmake_cache(build_root)
    if Path(cache.get("CMAKE_HOME_DIRECTORY", "")).resolve() != source_root:
        raise ProvenanceError("fresh build cache names a different source checkout")
    if Path(cache.get("CMAKE_INSTALL_PREFIX", "")).resolve() != install_root:
        raise ProvenanceError("fresh build cache names a different install root")
    if cache.get("CMAKE_EXPORT_COMPILE_COMMANDS") != "ON":
        raise ProvenanceError("fresh build did not retain compile commands")

    input_inventory = _input_inventory(
        source_root,
        build_root,
        install_root,
        python_executable,
    )
    output_inventory = _output_inventory(build_root, install_root)
    inputs_path = build_root / INPUTS_NAME
    outputs_path = build_root / OUTPUTS_NAME
    transaction_path = build_root / TRANSACTION_NAME
    record_path = build_root / RECORD_NAME
    _atomic_write(inputs_path, _json_bytes(input_inventory))
    _atomic_write(outputs_path, _json_bytes(output_inventory))

    transaction = {
        "schema_version": 1,
        "transaction_id": transaction_id,
        "status": "complete",
        "started_at": started_at,
        "completed_at": completed_at,
        "fresh_build_root": True,
        "fresh_install_root": True,
        "source_root": str(source_root),
        "build_root": str(build_root.resolve()),
        "install_root": str(install_root),
        "configure": configure,
        "build_install": build,
        "materialize_generated_inputs": materialized_inputs,
    }
    _atomic_write(transaction_path, _json_bytes(transaction))
    record = {
        "schema_version": SCHEMA_VERSION,
        "producer": PRODUCER,
        "producer_identity": producer["identity"],
        "producer_sha256": producer["sha256"],
        "producer_files": producer["files"],
        "python_executable": _regular_file_entry(python_executable),
        "source": source,
        "source_root": str(source_root),
        "build_root": str(build_root.resolve()),
        "install_root": str(install_root),
        "cmake_cache_sha256": _sha256(build_root / "CMakeCache.txt"),
        "compile_commands_sha256": _sha256(build_root / "compile_commands.json"),
        "build_ninja_sha256": _sha256(build_root / "build.ninja"),
        "install_manifest_sha256": _sha256(build_root / "install_manifest.txt"),
        "transaction": {
            "path": str(transaction_path),
            "sha256": _sha256(transaction_path),
        },
        "compiler_inputs": {
            "path": str(inputs_path),
            "sha256": _sha256(inputs_path),
            "count": input_inventory["count"],
        },
        "outputs": {
            "path": str(outputs_path),
            "sha256": _sha256(outputs_path),
            "count": output_inventory["count"],
        },
    }
    _atomic_write(record_path, _json_bytes(record))
    _verify(
        argparse.Namespace(
            source_root=source_root,
            build_root=build_root,
            install_root=install_root,
            expected_commit=args.expected_commit,
            record=record_path,
        )
    )
    print(record_path)


def _verify(args: argparse.Namespace) -> None:
    source_root = args.source_root.resolve(strict=True)
    build_root = args.build_root.resolve(strict=True)
    install_root = args.install_root.resolve(strict=True)
    record_path = args.record.resolve(strict=True)
    source = _git_identity(source_root, args.expected_commit)
    record = _load_json(record_path, "build provenance")
    common_keys = {
        "schema_version",
        "producer",
        "producer_sha256",
        "source",
        "source_root",
        "build_root",
        "install_root",
        "cmake_cache_sha256",
        "compile_commands_sha256",
        "build_ninja_sha256",
        "install_manifest_sha256",
        "transaction",
        "compiler_inputs",
        "outputs",
    }
    schema_version = record.get("schema_version")
    if schema_version in LEGACY_SCHEMA_VERSIONS:
        raise ProvenanceError(
            f"build provenance schema {schema_version} is legacy read-only "
            "evidence and cannot "
            "authorize a current build"
        )
    if schema_version != SCHEMA_VERSION:
        raise ProvenanceError(
            f"build provenance schema_version must be {SCHEMA_VERSION}"
        )
    required_keys = common_keys | {
        "producer_identity",
        "producer_files",
        "python_executable",
    }
    if set(record) != required_keys:
        raise ProvenanceError("build provenance has unexpected or missing fields")
    expected_scalar = {
        "source": source,
        "source_root": str(source_root),
        "build_root": str(build_root),
        "install_root": str(install_root),
        "cmake_cache_sha256": _sha256(build_root / "CMakeCache.txt"),
        "compile_commands_sha256": _sha256(build_root / "compile_commands.json"),
        "build_ninja_sha256": _sha256(build_root / "build.ninja"),
        "install_manifest_sha256": _sha256(build_root / "install_manifest.txt"),
    }
    # The record names the tool version that wrote it; the build it describes is checked, not that version.
    expected_scalar.update({"schema_version": SCHEMA_VERSION, "producer": PRODUCER})
    if (
        not isinstance(record["producer_identity"], str)
        or not isinstance(record["producer_sha256"], str)
        or not isinstance(record["producer_files"], list)
    ):
        raise ProvenanceError("build provenance producer fields are malformed")
    for key, expected in expected_scalar.items():
        if record.get(key) != expected:
            raise ProvenanceError(f"build provenance field {key} is stale")

    transaction_ref = record["transaction"]
    inputs_ref = record["compiler_inputs"]
    outputs_ref = record["outputs"]
    for label, reference in (
        ("transaction", transaction_ref),
        ("compiler_inputs", inputs_ref),
        ("outputs", outputs_ref),
    ):
        if not isinstance(reference, dict) or not isinstance(reference.get("path"), str):
            raise ProvenanceError(f"build provenance {label} reference is invalid")
        path = Path(reference["path"])
        if not path.is_file() or reference.get("sha256") != _sha256(path):
            raise ProvenanceError(f"build provenance {label} checksum changed")

    transaction = _load_json(Path(transaction_ref["path"]), "build transaction")
    if (
        transaction.get("schema_version") != 1
        or transaction.get("status") != "complete"
        or transaction.get("fresh_build_root") is not True
        or transaction.get("fresh_install_root") is not True
        or transaction.get("source_root") != str(source_root)
        or transaction.get("build_root") != str(build_root)
        or transaction.get("install_root") != str(install_root)
    ):
        raise ProvenanceError("build transaction is incomplete or bound to other roots")
    for step in ("configure", "build_install"):
        evidence = transaction.get(step)
        if (
            not isinstance(evidence, dict)
            or evidence.get("returncode") != 0
            or evidence.get("timed_out") is not False
            or not isinstance(evidence.get("command"), list)
            or evidence.get("cleanup", {}).get("status") != "complete"
            or evidence.get("cleanup", {}).get("survivors") != []
        ):
            raise ProvenanceError(f"build transaction step {step} is not clean")

    materialized_inputs = transaction.get("materialize_generated_inputs")
    if not isinstance(materialized_inputs, dict):
        raise ProvenanceError("generated compiler input transaction is missing")
    materialized_status = materialized_inputs.get("status")
    targets = materialized_inputs.get("targets")
    if not isinstance(targets, list) or not all(
        isinstance(target, str) and target for target in targets
    ):
        raise ProvenanceError("generated compiler input targets are invalid")
    if materialized_status == "not_needed":
        if targets or set(materialized_inputs) != {"status", "targets"}:
            raise ProvenanceError("unused generated compiler input step is malformed")
    elif materialized_status == "complete":
        if (
            not targets
            or materialized_inputs.get("returncode") != 0
            or materialized_inputs.get("timed_out") is not False
            or not isinstance(materialized_inputs.get("command"), list)
            or materialized_inputs.get("cleanup", {}).get("status") != "complete"
            or materialized_inputs.get("cleanup", {}).get("survivors") != []
        ):
            raise ProvenanceError("generated compiler input step is not clean")
    else:
        raise ProvenanceError("generated compiler input status is invalid")

    inputs = _load_json(Path(inputs_ref["path"]), "compiler input inventory")
    outputs = _load_json(Path(outputs_ref["path"]), "build output inventory")
    _verify_inventory(inputs, "tt-metal-compiler-input-inventory")
    _verify_inventory(outputs, "tt-metal-build-output-inventory")
    if inputs_ref.get("count") != inputs.get("count"):
        raise ProvenanceError("compiler input count changed")
    if outputs_ref.get("count") != outputs.get("count"):
        raise ProvenanceError("build output count changed")

    if schema_version == SCHEMA_VERSION:
        python_record = record["python_executable"]
        if not isinstance(python_record, dict) or set(python_record) != {
            "path",
            "resolved_path",
            "sha256",
        }:
            raise ProvenanceError("build provenance Python executable is invalid")
        python_executable = Path(python_record["path"])
        if _regular_file_entry(python_executable) != python_record:
            raise ProvenanceError("build provenance Python executable changed")
        configured_python = _read_cmake_cache(build_root).get("Python3_EXECUTABLE")
        if configured_python != str(python_executable):
            raise ProvenanceError(
                "build provenance Python executable conflicts with CMakeCache.txt"
            )
    else:
        python_candidates = [
            Path(entry["path"])
            for entry in inputs["entries"]
            if Path(entry["path"]).name.startswith("python")
            and os.access(entry["path"], os.X_OK)
        ]
        if len(python_candidates) != 1:
            raise ProvenanceError("compiler input inventory lacks one Python executable")
        python_executable = python_candidates[0]
    current_inputs = _input_inventory(
        source_root,
        build_root,
        install_root,
        python_executable,
    )
    current_outputs = _output_inventory(build_root, install_root)
    if current_inputs != inputs:
        raise ProvenanceError("tt-metal compiler input inventory changed")
    if current_outputs != outputs:
        raise ProvenanceError("tt-metal build output inventory changed")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build and verify an exact-source tt-metal installation with provenance."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build")
    build.add_argument("--source-root", type=Path, required=True)
    build.add_argument("--install-root", type=Path, required=True)
    build.add_argument("--expected-commit", required=True)
    build.add_argument("--toolchain", type=Path, required=True)
    build.add_argument("--python-executable", type=Path, required=True)
    build.add_argument("--parallel", type=int)
    build.add_argument("--configure-timeout", type=float, default=1800.0)
    build.add_argument("--build-timeout", type=float, default=10800.0)

    verify = subparsers.add_parser("verify")
    verify.add_argument("--source-root", type=Path, required=True)
    verify.add_argument("--build-root", type=Path, required=True)
    verify.add_argument("--install-root", type=Path, required=True)
    verify.add_argument("--expected-commit", required=True)
    verify.add_argument("--record", type=Path, required=True)
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        if args.command == "build":
            if args.parallel is not None and args.parallel <= 0:
                raise ProvenanceError("parallelism must be positive")
            _build(args)
        else:
            _verify(args)
    except (OSError, ProvenanceError, subprocess.TimeoutExpired, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
