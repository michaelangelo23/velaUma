#!/home/zero/.local/velaVisionVenv/bin/python3
"""Offline, resumable velaUma v2.2 PDF and visual ingestion."""

from __future__ import annotations

import argparse
import collections
import contextlib
import fcntl
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import random
import re
import resource
import selectors
import shutil
import signal
import socket
import sqlite3
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import warnings


MIB = 1024 * 1024
TEXT_CAP = 4 * MIB
PDF_CAP = 256 * MIB
PAGE_CAP = 2000
PIXEL_CAP = 50_000_000
IMAGE_CAP = 24
IMAGE_MAX_BYTES = 64 * MIB
IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
IMAGE_SKIP_DIRS = frozenset({
    "velaArchive",
    "velaCorpora",
    "velaModels",
    "velaScratch",
    "backups",
    "build",
    "node_modules",
    "target",
    "__pycache__",
    "results",
    "lost+found",
})
DIM = 768
SEED = 42

VISION_SHA = (
    "ba9107df6e412828dae8c675096209aa"
    "39f6536de8ec8d9a872665b54dc750c3"
)
VISION_SIZE = 96_745_606

PLAN_REV = "v22-pdf-5"
VIS_REV = "v22-clip-3"
OCR_REV = "v22-rapidocr-3"

FVECS = struct.Struct("<i768f")
VECTOR = struct.Struct("<768f")
BUNDLE = struct.Struct("<4sIIf32s32s32s32s16x32s")

CAPTION = re.compile(
    r"^(?:Figure|Fig\.|Table)\s*[0-9]+[^\r\n\f]*",
    re.IGNORECASE | re.MULTILINE,
)

PASSWORD = re.compile(
    r"incorrect password|password required|requires a password|"
    r"encrypted file|unsupported encryption|"
    r"copying of text from this document is not allowed|"
    r"document is encrypted|password protected",
    re.IGNORECASE,
)

TERMINAL = (
    "indexed",
    "ocr",
    "duplicateOf",
    "corrupt",
    "encrypted",
    "empty",
    "truncated",
    "timeout",
    "badPath",
    "pageSplitFallback",
)

LIVE = {os.getpid()}
RSS_PEAK = 0
RSS_PHASES = {}
PHASE = "startup"
STOP_MONITOR = threading.Event()
POPPLER_BIN = {}
POPPLER_ENV = {"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8"}
ROOT_FD = -1
ROOT_PATH = None

ENV_LIMITS = {
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "2",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "MALLOC_ARENA_MAX": "2",
    "TOKENIZERS_PARALLELISM": "false",
    "LC_ALL": "C",
    "LANG": "C",
}

for env_key, env_value in ENV_LIMITS.items():
    os.environ[env_key] = env_value


class Problem(Exception):
    def __init__(self, kind, message):
        super().__init__(message)
        self.kind = kind


def log(message):
    print(message, flush=True)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def text_model_id(file_sha_hex):
    return digest(
        b"VEMB_GGUF_V2\x00"
        + struct.pack("<I", DIM)
        + bytes.fromhex(file_sha_hex)
    )


def vis_model_id(letterbox):
    suffix = (
        b"|clip224-bicubic-letterbox"
        if letterbox else b"|clip224-bicubic-centercrop"
    )
    return digest(bytes.fromhex(VISION_SHA) + suffix)


def sha_fd(fd):
    h = hashlib.sha256()
    while True:
        block = os.read(fd, MIB)
        if not block:
            break
        h.update(block)
    return h.hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW
    flags |= os.O_NONBLOCK
    fd = os.open(path, flags)

    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise ValueError("Expected a regular file")
        while True:
            block = stream.read(MIB)
            if not block:
                break
            h.update(block)

    return h.hexdigest()


def regular_bytes(path, cap):
    flags = os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW
    flags |= os.O_NONBLOCK
    fd = os.open(path, flags)

    with os.fdopen(fd, "rb") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > cap:
            raise ValueError("Invalid regular file or file size")
        data = stream.read(cap + 1)
        if len(data) > cap:
            raise ValueError("File exceeds configured limit")
        return data


def open_rel_nofollow(root_fd, rel_path):
    """Walk rel_path component-by-component with O_NOFOLLOW from pinned root_fd."""
    parts = [p for p in rel_path.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        raise Problem("badPath", "Unsafe relative path")
    cur = os.dup(root_fd)
    try:
        for comp in parts[:-1]:
            nxt = os.open(
                comp,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
                dir_fd=cur,
            )
            os.close(cur)
            cur = nxt
        leaf = os.open(
            parts[-1],
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
            dir_fd=cur,
        )
        os.close(cur)
        cur = -1
        st = os.fstat(leaf)
        if not stat.S_ISREG(st.st_mode):
            os.close(leaf)
            raise Problem("badPath", "Non-regular source")
        fl = fcntl.fcntl(leaf, fcntl.F_GETFL)
        fcntl.fcntl(leaf, fcntl.F_SETFL, fl & ~os.O_NONBLOCK)
        return leaf, st
    finally:
        if cur >= 0:
            os.close(cur)


@contextlib.contextmanager
def pinned_pdf_fd(pdf_or_record):
    if isinstance(pdf_or_record, dict) and ROOT_FD >= 0:
        fd, _ = open_rel_nofollow(ROOT_FD, pdf_or_record["path"])
        try:
            yield fd, f"/proc/self/fd/{fd}"
        finally:
            os.close(fd)
        return

    src = pdf_or_record["source"] if isinstance(pdf_or_record, dict) else str(pdf_or_record)
    if ROOT_FD >= 0 and ROOT_PATH is not None:
        rel = Path(src).relative_to(ROOT_PATH).as_posix()
        fd, _ = open_rel_nofollow(ROOT_FD, rel)
        try:
            yield fd, f"/proc/self/fd/{fd}"
        finally:
            os.close(fd)
        return

    fd = os.open(src, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise Problem("badPath", "Non-regular source")
        fl = fcntl.fcntl(fd, fcntl.F_GETFL)
        fcntl.fcntl(fd, fcntl.F_SETFL, fl & ~os.O_NONBLOCK)
        yield fd, f"/proc/self/fd/{fd}"
    finally:
        os.close(fd)


def fingerprint(path, rel_path=None):
    if ROOT_FD >= 0 and rel_path is not None:
        fd, info = open_rel_nofollow(ROOT_FD, rel_path)
        os.close(fd)
    else:
        info = os.stat(path, follow_symlinks=False)
        if not stat.S_ISREG(info.st_mode):
            raise Problem("badPath", "Non-regular source")
    return [
        info.st_dev,
        info.st_ino,
        info.st_size,
        info.st_mtime_ns,
        info.st_ctime_ns,
    ]


def check_source(record):
    if fingerprint(record["source"], record.get("path")) != record["stat"]:
        raise RuntimeError(
            "Source changed during ingestion: " + record["path"]
        )


def clean_text(value):
    return (
        value.replace("\x00", " ")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )


def one_line(value, limit=320):
    value = "".join(
        c if ord(c) >= 32 and ord(c) != 127 else " "
        for c in value
    )
    return " ".join(value.split())[:limit]


def reject_path(value):
    try:
        encoded = value.encode("utf-8", "strict")
    except UnicodeEncodeError:
        return True

    if len(encoded) >= 4096:
        return True

    return any(ord(c) < 32 or ord(c) == 127 for c in value)


def sync_parent(path):
    fd = os.open(
        path.parent,
        os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC,
    )
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


@contextlib.contextmanager
def atomic_stream(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    fd, temporary = tempfile.mkstemp(
        prefix="." + path.name + ".",
        dir=path.parent,
    )

    try:
        with os.fdopen(fd, "wb") as stream:
            yield stream
            stream.flush()
            os.fdatasync(stream.fileno())

        os.replace(temporary, path)
        sync_parent(path)

    finally:
        with contextlib.suppress(FileNotFoundError):
            os.unlink(temporary)


def atomic_bytes(path, data):
    with atomic_stream(path) as stream:
        stream.write(data)


def atomic_json(path, value):
    data = json.dumps(
        value,
        ensure_ascii=True,
        sort_keys=True,
        indent=2,
        allow_nan=False,
    )
    atomic_bytes(path, (data + "\n").encode("ascii"))


def set_soft_as(mib):
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    requested = mib * MIB

    if hard != resource.RLIM_INFINITY and requested > hard:
        raise RuntimeError("Existing address-space hard limit is too low")

    resource.setrlimit(resource.RLIMIT_AS, (requested, hard))


def rss_bytes(pid):
    try:
        with open(
            f"/proc/{pid}/status",
            encoding="ascii",
            errors="replace",
        ) as stream:
            for line in stream:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        pass

    return 0


def drm_mem_bytes():
    total = 0
    drm = Path("/sys/class/drm")

    try:
        entries = sorted(drm.glob("card*/device/mem_info_*_used"))
    except OSError:
        return 0

    for entry in entries:
        name = entry.name
        if name not in ("mem_info_gtt_used", "mem_info_vram_used"):
            continue
        try:
            value = int(entry.read_text(encoding="ascii").strip())
            if value > 0:
                total += value
        except (OSError, ValueError):
            pass

    return total


def rss_monitor():
    global RSS_PEAK

    while not STOP_MONITOR.wait(0.1):
        proc_rss = sum(rss_bytes(pid) for pid in LIVE.copy())
        total = proc_rss + drm_mem_bytes()
        RSS_PEAK = max(RSS_PEAK, total)
        RSS_PHASES[PHASE] = max(RSS_PHASES.get(PHASE, 0), total)

        if total > 4096 * MIB:
            os.kill(os.getpid(), signal.SIGTERM)
            return


FALLBACK_LIMITER = r"""
import ctypes
import os
import resource
import signal
import sys

parent = int(sys.argv[1])
address = int(sys.argv[2])
cpu = int(sys.argv[3])
limit_file = int(sys.argv[4])

libc = ctypes.CDLL(None, use_errno=True)
if libc.prctl(1, signal.SIGKILL, 0, 0, 0) != 0:
    raise OSError(ctypes.get_errno(), "PR_SET_PDEATHSIG failed")
if os.getppid() != parent:
    os._exit(125)

_, hard_as = resource.getrlimit(resource.RLIMIT_AS)
if address > 0:
    eff = min(address, hard_as) if hard_as != resource.RLIM_INFINITY else address
    resource.setrlimit(resource.RLIMIT_AS, (eff, hard_as))
else:
    resource.setrlimit(resource.RLIMIT_AS, (hard_as, hard_as))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))

if cpu:
    resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
if limit_file:
    resource.setrlimit(
        resource.RLIMIT_FSIZE, (limit_file, limit_file)
    )

os.execvp(sys.argv[5], sys.argv[5:])
"""


def limited_command(command, mib, poppler=False):
    command = [str(part) for part in command]
    cpu = 120 if poppler else 0
    file_limit = 256 * MIB if poppler else 0

    _, hard_as = resource.getrlimit(resource.RLIMIT_AS)
    if mib > 0:
        req = mib * MIB
        if hard_as != resource.RLIM_INFINITY and req > hard_as:
            req = hard_as
        as_spec = f"--as={req}:{req}"
    else:
        # Explicitly restore child soft RLIMIT_AS to hard limit (fixes S-C1 384 MiB inheritance).
        if hard_as == resource.RLIM_INFINITY:
            as_spec = "--as=unlimited"
        else:
            as_spec = f"--as={hard_as}:{hard_as}"

    setpriv = shutil.which("setpriv")
    prlimit = shutil.which("prlimit")

    if setpriv and prlimit:
        result = [
            setpriv,
            "--pdeathsig",
            "KILL",
            "--",
            prlimit,
            as_spec,
            "--core=0",
        ]

        if cpu:
            result.append(f"--cpu={cpu}:{cpu + 1}")

        if file_limit:
            result.append(f"--fsize={file_limit}")

        return result + ["--"] + command

    return [
        sys.executable,
        "-c",
        FALLBACK_LIMITER,
        str(os.getpid()),
        str(mib * MIB),
        str(cpu),
        str(file_limit),
    ] + command


def stop_process(process, fast=False):
    """Terminate entire process group strictly before reaping leader (S-H5)."""
    blocked = {signal.SIGINT, signal.SIGTERM}
    old_mask = signal.pthread_sigmask(signal.SIG_BLOCK, blocked)
    try:
        if process.returncode is not None:
            return

        def leader_done():
            try:
                res = os.waitid(
                    os.P_PID,
                    process.pid,
                    os.WEXITED | os.WNOHANG | os.WNOWAIT,
                )
                return res is not None and res.si_pid == process.pid
            except ChildProcessError:
                return True

        done = leader_done()
        if not done and not fast:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            end = time.monotonic() + 3.0
            while time.monotonic() < end:
                done = leader_done()
                if done:
                    break
                time.sleep(0.05)

        # Always killpg SIGKILL BEFORE reaping leader to prevent orphan descendants.
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        if not done:
            with contextlib.suppress(ProcessLookupError):
                os.kill(process.pid, signal.SIGKILL)
        with contextlib.suppress(ChildProcessError):
            process.wait()
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, old_mask)


@contextlib.contextmanager
def child(command, mib, poppler=False, **kwargs):
    wrapped = limited_command(command, mib, poppler)

    process = subprocess.Popen(
        wrapped,
        process_group=0,
        stdin=subprocess.DEVNULL,
        close_fds=True,
        **kwargs,
    )

    LIVE.add(process.pid)
    interrupted = False

    try:
        yield process
    except BaseException:
        interrupted = True
        raise
    finally:
        stop_process(process, fast=interrupted)
        LIVE.discard(process.pid)

        for stream in (process.stdout, process.stderr):
            if stream is not None:
                stream.close()


def dir_exceeds_budget(folder, max_files=4096, max_bytes=512 * MIB):
    count = 0
    total = 0
    try:
        for entry in os.scandir(folder):
            count += 1
            if count > max_files:
                return True
            try:
                st = entry.stat(follow_symlinks=False)
                if st.st_size > 0:
                    total += st.st_size
                    if total > max_bytes:
                        return True
            except OSError:
                pass
    except OSError:
        return False
    return False


def pop(command, cap=8 * MIB, timeout=180, watch_dir=None, pass_fds=()):
    output = bytearray()
    diagnostic = bytearray()
    deadline = time.monotonic() + timeout

    resolved = [str(part) for part in command]
    if resolved and resolved[0] in POPPLER_BIN:
        resolved[0] = POPPLER_BIN[resolved[0]]

    with child(
        resolved,
        1536,
        poppler=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=POPPLER_ENV,
        pass_fds=pass_fds,
    ) as process:
        with selectors.DefaultSelector() as selected:
            selected.register(process.stdout, selectors.EVENT_READ, True)
            selected.register(process.stderr, selectors.EVENT_READ, False)

            while selected.get_map():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise Problem("timeout", "Poppler wall timeout")
                if watch_dir is not None and dir_exceeds_budget(watch_dir):
                    raise Problem("truncated", "Poppler scratch output budget exceeded")

                events = selected.select(min(remaining, 0.25))

                for key, _ in events:
                    block = os.read(key.fd, 65536)

                    if not block:
                        selected.unregister(key.fileobj)
                        continue

                    if key.data:
                        if len(output) + len(block) > cap:
                            raise Problem(
                                "truncated",
                                "Poppler output cap exceeded",
                            )
                        output.extend(block)
                    elif len(diagnostic) < 65536:
                        diagnostic.extend(block[:65536 - len(diagnostic)])

        # Wait using WNOWAIT so PGID descendants are killed before leader reap (S-H5).
        while True:
            if watch_dir is not None and dir_exceeds_budget(watch_dir):
                raise Problem("truncated", "Poppler scratch output budget exceeded")
            try:
                res = os.waitid(
                    os.P_PID,
                    process.pid,
                    os.WEXITED | os.WNOHANG | os.WNOWAIT,
                )
            except ChildProcessError:
                res = None
            if res is not None and res.si_pid == process.pid:
                break
            if time.monotonic() >= deadline:
                raise Problem("timeout", "Poppler exit timeout")
            time.sleep(0.05)

        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        code = process.wait()

        if code != 0:
            message = diagnostic.decode("utf-8", "replace").strip()
            message = one_line(message, 1024)

            if code in (-signal.SIGKILL, -signal.SIGXCPU):
                raise Problem("timeout", message or "Poppler killed")

            if code == -signal.SIGXFSZ:
                raise Problem("truncated", "Poppler file size limit")

            raise Problem("corrupt", message or f"Poppler exit {code}")

    return bytes(output)


class State:
    def __init__(self, path):
        self.db = sqlite3.connect(
            path,
            timeout=30,
            isolation_level=None,
        )

        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=FULL")
        self.db.execute("PRAGMA busy_timeout=30000")
        self.db.execute("PRAGMA cache_size=-8192")

        self.db.executescript(
            """
            CREATE TABLE IF NOT EXISTS pdf_ledger(
                path TEXT PRIMARY KEY,
                state TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS ocr_cache(
                pdf_sha256 TEXT NOT NULL,
                page_num INTEGER NOT NULL,
                policy TEXT NOT NULL,
                text TEXT NOT NULL,
                PRIMARY KEY(pdf_sha256, page_num)
            );

            CREATE TABLE IF NOT EXISTS vision_cache(
                policy TEXT NOT NULL,
                img_sha256 TEXT NOT NULL,
                dhash TEXT NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                vector BLOB NOT NULL,
                PRIMARY KEY(policy, img_sha256)
            );
            """
        )

    @staticmethod
    def key(path):
        return json.dumps(path, ensure_ascii=True)

    def previous(self, path):
        row = self.db.execute(
            "SELECT state FROM pdf_ledger WHERE path=?",
            (self.key(path),),
        ).fetchone()

        return json.loads(row[0]) if row else {}

    def save(self, record):
        self.db.execute(
            "INSERT OR REPLACE INTO pdf_ledger VALUES(?,?)",
            (
                self.key(record["path"]),
                json.dumps(
                    record,
                    ensure_ascii=True,
                    sort_keys=True,
                    allow_nan=False,
                ),
            ),
        )

    def get_ocr(self, sha, page):
        row = self.db.execute(
            """
            SELECT text FROM ocr_cache
            WHERE pdf_sha256=? AND page_num=? AND policy=?
            """,
            (sha, page, OCR_REV),
        ).fetchone()

        return row[0] if row else None

    def put_ocr(self, sha, page, text):
        self.db.execute(
            "INSERT OR REPLACE INTO ocr_cache VALUES(?,?,?,?)",
            (sha, page, OCR_REV, text),
        )

    def get_vector(self, policy, sha):
        row = self.db.execute(
            """
            SELECT dhash,width,height,vector FROM vision_cache
            WHERE policy=? AND img_sha256=?
            """,
            (policy, sha),
        ).fetchone()

        if row is None:
            return None

        validate_vector(row[3])
        return row

    def put_vector(self, policy, sha, result):
        blob = bytes.fromhex(result["vector"])
        validate_vector(blob)

        self.db.execute(
            """
            INSERT OR REPLACE INTO vision_cache
            VALUES(?,?,?,?,?,?)
            """,
            (
                policy,
                sha,
                result["dhash"],
                result["w"],
                result["h"],
                blob,
            ),
        )

    def close(self):
        self.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
        self.db.close()


def validate_vector(blob):
    if len(blob) != VECTOR.size:
        raise ValueError("Invalid visual vector length")

    values = VECTOR.unpack(blob)

    if not all(math.isfinite(x) for x in values):
        raise ValueError("Non-finite visual vector")

    norm = math.sqrt(math.fsum(x * x for x in values))

    if abs(norm - 1.0) > 1e-4:
        raise ValueError("Visual vector is not L2 normalized")


def extract_text(pdf, extra=()):
    with pinned_pdf_fd(pdf) as (fd, fd_path):
        base = ["pdftotext", "-enc", "UTF-8", *extra, "--", fd_path, "-"]

        try:
            data = pop(
                ["pdftotext", "-q", *base[1:]],
                cap=TEXT_CAP,
                pass_fds=(fd,),
            )
        except Problem as error:
            if error.kind != "corrupt":
                raise

            if PASSWORD.search(str(error)):
                raise Problem("encrypted", str(error)) from error

            # Quiet mode can suppress the actual password diagnostic.
            try:
                data = pop(base, cap=TEXT_CAP, pass_fds=(fd,))
            except Problem as diagnostic:
                if (
                    diagnostic.kind == "corrupt"
                    and PASSWORD.search(str(diagnostic))
                ):
                    raise Problem(
                        "encrypted", str(diagnostic)
                    ) from diagnostic
                raise

    return clean_text(data.decode("utf-8", "replace"))


def pdf_info(pdf):
    try:
        with pinned_pdf_fd(pdf) as (fd, fd_path):
            data = pop(
                ["pdfinfo", "-f", "1", "-l", str(PAGE_CAP), "--", fd_path],
                cap=2 * MIB,
                pass_fds=(fd,),
            ).decode("utf-8", "replace")
    except Problem as error:
        if error.kind == "corrupt":
            try:
                extract_text(pdf)
            except Problem as extraction:
                if extraction.kind == "encrypted":
                    raise extraction from error
        raise

    # Parse from the LAST ^Pages: match so Info-dict newlines cannot spoof metadata (S-H4).
    pages_matches = list(re.finditer(r"^Pages:\s*(\d+)\s*$", data, re.MULTILINE))
    if not pages_matches:
        raise Problem("corrupt", "Missing pdfinfo page count")

    match = pages_matches[-1]
    structural = data[match.start():]
    count = int(match.group(1))

    if count > PAGE_CAP:
        raise Problem("truncated", "PDF exceeds page cap")

    if count <= 0:
        raise Problem("empty", "PDF contains no pages")

    sizes = {}
    common = None

    for match in re.finditer(
        r"^Page(?:\s+(\d+))?\s+size:\s*"
        r"(\d+(?:\.\d+)?)\s+x\s+(\d+(?:\.\d+)?)\s+pts",
        structural,
        re.MULTILINE,
    ):
        try:
            w = float(match.group(2))
            h = float(match.group(3))
        except ValueError as error:
            raise Problem("corrupt", "Invalid page geometry") from error

        if not (math.isfinite(w) and math.isfinite(h)):
            raise Problem("corrupt", "Invalid page geometry")

        if w <= 0 or h <= 0:
            raise Problem("corrupt", "Nonpositive page geometry")

        if match.group(1):
            sizes[int(match.group(1))] = [w, h]
        else:
            common = [w, h]

    if common is None and count == 1:
        common = sizes.get(1)

    dimensions = []

    for page in range(1, count + 1):
        size = sizes.get(page, common)
        if size is None:
            raise Problem("corrupt", "Missing per-page geometry")
        dimensions.append(size)

    encrypted = bool(
        re.search(r"^Encrypted:\s+yes\b", structural, re.MULTILINE)
    )

    return count, dimensions, encrypted


def inventory(root, state, max_pdfs=0):
    candidates = []
    failures = []

    def walk_error(error):
        failures.append(str(error))

    for directory, dirs, names in os.walk(
        root,
        followlinks=False,
        onerror=walk_error,
    ):
        dirs[:] = sorted(
            name for name in dirs
            if not (Path(directory) / name).is_symlink()
        )

        for name in sorted(names):
            if not name.lower().endswith(".pdf"):
                continue

            source = Path(directory) / name
            relative = source.relative_to(root).as_posix()
            try:
                size_key = os.lstat(source).st_size
            except OSError:
                size_key = sys.maxsize
            candidates.append((size_key, os.fsencode(relative), relative, source))

    if failures:
        raise RuntimeError("Incomplete inventory: " + " | ".join(failures))

    candidates.sort(key=lambda item: (item[0], item[1]))
    if max_pdfs > 0:
        candidates = candidates[:max_pdfs]

    records = []

    for _, _, relative, source in candidates:
        record = {
            "path": relative,
            "source": str(source),
            "issues": [],
        }

        try:
            if reject_path(relative) or reject_path(str(source)):
                raise Problem("badPath", "Unsafe source path")

            before = fingerprint(source, relative)
            record["size"] = before[2]
            record["stat"] = before

            if before[2] > PDF_CAP:
                raise Problem("truncated", "PDF exceeds 256 MiB")

            with pinned_pdf_fd(record) as (fd, _):
                record["sha"] = sha_fd(fd)
            check_source(record)

            count, sizes, encrypted = pdf_info(record)
            record["pages"] = count
            record["sizes"] = sizes
            record["encryptedMetadata"] = encrypted
            check_source(record)

        except Problem as error:
            record["failure"] = error.kind
            record["reason"] = str(error)
        except OSError as error:
            record["failure"] = "corrupt"
            record["reason"] = str(error)

        records.append(record)

    records.sort(
        key=lambda row: (
            row.get("size", sys.maxsize),
            os.fsencode(row["path"]),
        )
    )

    owners = {}

    for record in records:
        if "failure" in record:
            state.save(record)
            continue

        key = (record["size"], record["sha"])

        if key in owners:
            record["duplicateOf"] = owners[key]
            record.pop("sizes", None)
            state.save(record)
        else:
            owners[key] = record["path"]

    return records


def split_pages(record):
    text = extract_text(record)
    count = record["pages"]

    pages = text.split("\f")

    if text.endswith("\f"):
        pages.pop()

    if len(pages) == count:
        return pages, False

    result = []
    total = 0

    for page in range(1, count + 1):
        value = extract_text(
            record,
            ("-f", str(page), "-l", str(page)),
        )

        value = value.removesuffix("\f").replace("\f", " ")
        total += len(value.encode("utf-8")) + 1

        if total > TEXT_CAP:
            raise Problem("truncated", "Combined page text exceeds cap")

        result.append(value)

    if len(result) != count:
        raise Problem("corrupt", "Page fallback count mismatch")

    return result, True


def strip_running_lines(pages):
    if len(pages) < 5:
        return pages

    top = collections.Counter()
    bottom = collections.Counter()
    boundaries = []

    for page in pages:
        lines = page.split("\n")
        first = next(
            (i for i, line in enumerate(lines) if line.strip()),
            None,
        )
        last = next(
            (
                i for i in range(len(lines) - 1, -1, -1)
                if lines[i].strip()
            ),
            None,
        )

        boundaries.append((first, last))

        if first is not None:
            top[lines[first]] += 1

        if last is not None:
            bottom[lines[last]] += 1

    threshold = math.ceil(0.60 * len(pages))
    result = []

    for page, (first, last) in zip(pages, boundaries):
        lines = page.split("\n")
        remove = set()

        if first is not None and top[lines[first]] >= threshold:
            remove.add(first)

        if last is not None and bottom[lines[last]] >= threshold:
            remove.add(last)

        result.append(
            "\n".join(
                line for index, line in enumerate(lines)
                if index not in remove
            )
        )

    return result


def parse_images(record, pages):
    with pinned_pdf_fd(record) as (fd, fd_path):
        raw = pop(
            ["pdfimages", "-list", "--", fd_path],
            cap=12 * MIB,
            pass_fds=(fd,),
        )

    page_images = collections.defaultdict(list)
    page_counts = collections.Counter()
    repeat_pages = collections.defaultdict(set)
    parsed = 0

    for line in raw.decode("utf-8", "replace").splitlines():
        fields = line.split()

        if not fields or not (fields[0].isascii() and fields[0].isdigit()):
            continue

        if len(fields) < 14:
            raise Problem("corrupt", "Malformed pdfimages listing")

        page = int(fields[0])
        kind = fields[2]

        if page < 1 or page > record["pages"]:
            raise Problem("corrupt", "Image page outside PDF")

        parsed += 1

        if parsed > 100000:
            raise Problem("truncated", "Image listing exceeds row cap")

        # Poppler 24.02 pdfimages -png -j emits an image-NNN file per -list row
        # (image, smask, stencil), so increment page_counts before kind filter.
        index = page_counts[page]
        page_counts[page] += 1

        # Check kind BEFORE parsing numeric fields so '-' on mask/stencil never drops the PDF (S-H3).
        if kind != "image":
            continue

        try:
            width = int(fields[3])
            height = int(fields[4])
            encoding = fields[8]
            object_id = " ".join(fields[10:-4])
            xppi_s = fields[-4]
            yppi_s = fields[-3]
            if xppi_s == "-" or yppi_s == "-":
                continue
            xppi = float(xppi_s)
            yppi = float(yppi_s)
        except (ValueError, IndexError):
            continue

        if width <= 0 or height <= 0:
            continue

        if (
            not math.isfinite(xppi)
            or not math.isfinite(yppi)
            or xppi <= 0
            or yppi <= 0
        ):
            continue

        pw, ph = record["sizes"][page - 1]
        drawn = (width * 72 / xppi) * (height * 72 / yppi)
        coverage = drawn / (pw * ph)

        if not math.isfinite(coverage):
            continue

        small = min(width, height)
        large = max(width, height)

        safe = width * height <= PIXEL_CAP
        geometric = (
            small >= 64
            and large / small <= 8.0
            and safe
            and coverage >= 0.02
        )

        signature = None

        if re.fullmatch(r"\d+\s+\d+", object_id):
            signature = (width, height, encoding, object_id)

            if geometric:
                repeat_pages[signature].add(page)

        item = {
            "page": page,
            "k": index + 1,
            "w": width,
            "h": height,
            "area": coverage,
            "safe": safe,
            "keep": geometric,
            "strip": small < 64 and large >= 400,
            "signature": signature,
        }

        page_images[page].append(item)

    figures = []
    scans = []
    captions = []
    repeated = 0
    geometric_count = 0

    for page, page_text in enumerate(pages, 1):
        images = page_images[page]
        matches = [
            one_line(match.group(0))
            for match in CAPTION.finditer(page_text)
        ]

        captions.extend(
            {"page": page, "text": value}
            for value in matches
            if value
        )

        low_text = sum(not c.isspace() for c in page_text) < 50

        full = sorted(
            (image for image in images if image["area"] >= 0.70),
            key=lambda image: (-image["area"], image["k"]),
        )

        strips = sum(image["strip"] for image in images)

        if low_text and (full or strips >= 3):
            if full:
                image = full[0]
                scans.append({
                    "page": page,
                    "kind": "native",
                    "k": image["k"],
                    "w": image["w"],
                    "h": image["h"],
                    "count": page_counts[page],
                    "safe": image["safe"],
                })
            else:
                scans.append({
                    "page": page,
                    "kind": "strips",
                })
            continue

        kept = []

        for image in images:
            if not image["keep"]:
                continue

            geometric_count += 1
            signature = image["signature"]

            if signature and len(repeat_pages[signature]) >= 3:
                repeated += 1
                continue

            kept.append({
                "page": page,
                "kind": "native",
                "k": image["k"],
                "w": image["w"],
                "h": image["h"],
                "area": image["area"],
                "count": page_counts[page],
                "caption": matches[0] if matches else "",
            })

        if not kept and matches:
            kept.append({
                "page": page,
                "kind": "render",
                "k": 0,
                "area": 1.0,
                "caption": matches[0],
            })

        figures.extend(kept)

    figures.sort(key=lambda item: (-item["area"], item["page"], item["k"]))
    available = len(figures)
    figures = figures[:IMAGE_CAP]
    figures.sort(key=lambda item: (item["page"], item["k"]))

    record["imageStats"] = {
        "listed": parsed,
        "geometric": geometric_count,
        "repeated": repeated,
        "beforeCap": available,
        "selected": len(figures),
        "scans": len(scans),
    }

    record["figures"] = figures
    record["scans"] = scans
    record["captions"] = captions


def sidecar_path(sidecars, record):
    return sidecars / (record["sha"] + ".vtxt")


def write_sidecar(sidecars, record, pages):
    if len(pages) != record["pages"]:
        raise RuntimeError("Sidecar page count mismatch")

    if any("\f" in page or "\x00" in page for page in pages):
        raise RuntimeError("Invalid sidecar page contents")

    data = "\f".join(pages).encode("utf-8")

    if len(data) > TEXT_CAP:
        raise Problem("truncated", "Normalized text exceeds 4 MiB")

    atomic_bytes(sidecar_path(sidecars, record), data)

    nonempty = [page for page in pages if page.strip()]
    record["textSha"] = digest(data)
    record["textBytes"] = len(data)
    record["nonemptyPages"] = len(nonempty)

    # Scheduling estimate only. C owns every actual chunk boundary.
    record["estimatedChunks"] = sum(
        max(1, math.ceil(len(page.encode("utf-8")) / 1000))
        for page in nonempty
    )


def paths_overlap(a, b):
    sa = str(a)
    sb = str(b)
    if sa == sb or sa == "/" or sb == "/":
        return True
    if sa.startswith(sb + "/") or sb.startswith(sa + "/"):
        return True
    return False


def inventory_images(image_dirs):
    """Walk --image-dir roots safely via pinned O_NOFOLLOW fds; <= 64 MiB regular files."""
    if not image_dirs:
        return [], {}

    root_fds = {}
    seen_inodes = set()
    candidates = []
    failures = []

    def walk_error(error):
        failures.append(str(error))

    try:
        for idx, root in enumerate(image_dirs):
            rfd = os.open(
                root,
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
            )
            root_fds[idx] = rfd

            for directory, dirs, names in os.walk(
                root,
                followlinks=False,
                onerror=walk_error,
            ):
                dirs[:] = sorted(
                    name for name in dirs
                    if not name.startswith(".")
                    and name not in IMAGE_SKIP_DIRS
                    and not (Path(directory) / name).is_symlink()
                )

                for name in sorted(names):
                    if name.startswith("."):
                        continue
                    ext = Path(name).suffix.lower()
                    if ext not in IMAGE_EXTS:
                        continue
                    source = Path(directory) / name
                    if source.is_symlink():
                        continue
                    relative = source.relative_to(root).as_posix()
                    candidates.append((os.fsencode(str(source)), idx, relative, str(source), ext))

        if failures:
            raise RuntimeError("Incomplete image inventory: " + " | ".join(failures))

        candidates.sort(key=lambda item: item[0])
        records = []

        for _, idx, relative, source, ext in candidates:
            rec = {
                "rootIdx": idx,
                "relPath": relative,
                "path": source,
                "source": source,
                "ext": ext,
                "issues": [],
            }
            try:
                if reject_path(relative) or reject_path(source):
                    raise Problem("badPath", "Unsafe image path")
                fd, st = open_rel_nofollow(root_fds[idx], relative)
                try:
                    ino_key = (st.st_dev, st.st_ino)
                    if ino_key in seen_inodes:
                        continue
                    seen_inodes.add(ino_key)
                    if st.st_size <= 0:
                        raise Problem("empty", "Empty image file")
                    if st.st_size > IMAGE_MAX_BYTES:
                        raise Problem("truncated", "Image exceeds 64 MiB")
                    rec["size"] = st.st_size
                    rec["stat"] = [
                        st.st_dev,
                        st.st_ino,
                        st.st_size,
                        st.st_mtime_ns,
                        st.st_ctime_ns,
                    ]
                    rec["sha"] = sha_fd(fd)
                finally:
                    os.close(fd)
            except Problem as error:
                rec["failure"] = error.kind
                rec["reason"] = str(error)
            except OSError as error:
                rec["failure"] = "corrupt"
                rec["reason"] = str(error)

            records.append(rec)

        return records, root_fds
    except BaseException:
        for rfd in root_fds.values():
            os.close(rfd)
        raise


def check_loose_image(rec, root_fds):
    fd, st = open_rel_nofollow(root_fds[rec["rootIdx"]], rec["relPath"])
    os.close(fd)
    cur = [st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns]
    if cur != rec["stat"]:
        raise RuntimeError("Loose image changed during ingestion: " + rec["source"])


def seed_from_sqlite(state, seed_path, root_path):
    """Copy verified cached rows read-only from an existing v2.2 SQLite DB."""
    if seed_path is None:
        return {"vision": 0, "ocr": 0, "ledger": 0}

    fd = os.open(
        seed_path,
        os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
    )
    try:
        st_seed = os.fstat(fd)
        if not stat.S_ISREG(st_seed.st_mode):
            raise RuntimeError("Seed SQLite must be a regular file")
    finally:
        os.close(fd)

    dst_row = state.db.execute("PRAGMA database_list").fetchone()
    if dst_row and dst_row[2]:
        try:
            st_dst = os.stat(dst_row[2], follow_symlinks=False)
            if st_dst.st_dev == st_seed.st_dev and st_dst.st_ino == st_seed.st_ino:
                return {"vision": 0, "ocr": 0, "ledger": 0}
        except OSError:
            pass

    counts = {"vision": 0, "ocr": 0, "ledger": 0}
    src = sqlite3.connect(f"file:{seed_path}?mode=ro", uri=True, timeout=30)
    try:
        root_prefix = str(root_path).rstrip("/") + "/"
        for row in src.execute(
            "SELECT policy, img_sha256, dhash, width, height, vector FROM vision_cache"
        ):
            try:
                validate_vector(row[5])
            except ValueError:
                continue
            cur = state.db.execute(
                "INSERT OR IGNORE INTO vision_cache VALUES(?,?,?,?,?,?)",
                row,
            )
            counts["vision"] += cur.rowcount

        for row in src.execute(
            "SELECT pdf_sha256, page_num, policy, text FROM ocr_cache"
        ):
            cur = state.db.execute(
                "INSERT OR IGNORE INTO ocr_cache VALUES(?,?,?,?)",
                row,
            )
            counts["ocr"] += cur.rowcount

        for key_str, val_str in src.execute("SELECT path, state FROM pdf_ledger"):
            try:
                rec = json.loads(val_str)
            except ValueError:
                continue
            if not isinstance(rec, dict):
                continue
            src_pdf = rec.get("source")
            if not isinstance(src_pdf, str) or not src_pdf.startswith(root_prefix):
                continue
            # Never carry bundle receipts across distinct output bundles.
            rec.pop("receipt", None)
            clean_val = json.dumps(
                rec,
                ensure_ascii=True,
                sort_keys=True,
                allow_nan=False,
            )
            cur = state.db.execute(
                "INSERT OR IGNORE INTO pdf_ledger VALUES(?,?)",
                (key_str, clean_val),
            )
            counts["ledger"] += cur.rowcount
    finally:
        src.close()

    return counts


def extract_stage(records, state, sidecars, use_ocr, plan_policy, seed_sidecars=None):
    for record in records:
        if "failure" in record or "duplicateOf" in record:
            continue

        previous = state.previous(record["path"])
        sidecar = sidecar_path(sidecars, record)

        reusable = (
            previous.get("sha") == record["sha"]
            and previous.get("planPolicy") == plan_policy
            and previous.get("extracted") is True
            and previous.get("pages") == record["pages"]
            and "failure" not in previous
            and (
                not previous.get("ocrPages")
                or (
                    use_ocr
                    and previous.get("ocrPolicy") == OCR_REV
                )
            )
        )

        if reusable:
            try:
                data = regular_bytes(sidecar, TEXT_CAP)
                reusable = (
                    digest(data) == previous.get("textSha")
                    and data.count(b"\f") + 1 == record["pages"]
                )
            except (OSError, ValueError):
                reusable = False
                if seed_sidecars is not None:
                    try:
                        seeded = regular_bytes(
                            seed_sidecars / (record["sha"] + ".vtxt"),
                            TEXT_CAP,
                        )
                        if (
                            digest(seeded) == previous.get("textSha")
                            and seeded.count(b"\f") + 1 == record["pages"]
                        ):
                            atomic_bytes(sidecar, seeded)
                            reusable = True
                    except (OSError, ValueError):
                        reusable = False

        if reusable:
            current = record.copy()
            record.update(previous)
            record.update(current)
            record["issues"] = []
            state.save(record)
            continue

        try:
            check_source(record)

            pages, fallback = split_pages(record)

            if len(pages) != record["pages"]:
                raise Problem("corrupt", "Unresolved page mismatch")

            record["pageSplitFallback"] = fallback
            pages = strip_running_lines(pages)

            parse_images(record, pages)
            check_source(record)
            write_sidecar(sidecars, record, pages)

            record["planPolicy"] = plan_policy
            record["extracted"] = True
            record["ocrPages"] = []

        except Problem as error:
            record["failure"] = error.kind
            record["reason"] = str(error)

        state.save(record)


def worker_main(mode, descriptor, model):
    import numpy as np
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = PIXEL_CAP
    warnings.simplefilter("error", Image.DecompressionBombWarning)

    channel = socket.socket(fileno=descriptor)
    reader = channel.makefile("rb")

    def send(value):
        channel.sendall(
            json.dumps(
                value,
                ensure_ascii=True,
                allow_nan=False,
                separators=(",", ":"),
            ).encode("ascii") + b"\n"
        )

    session = None
    engine = None

    if mode == "vision":
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        options.inter_op_num_threads = 1
        options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        session = ort.InferenceSession(
            model,
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

        inputs = session.get_inputs()
        outputs = session.get_outputs()

        if (
            len(inputs) != 1
            or inputs[0].name != "pixel_values"
            or list(inputs[0].shape[1:]) != [3, 224, 224]
            or inputs[0].type != "tensor(float)"
            or not outputs
            or outputs[0].name != "last_hidden_state"
            or list(outputs[0].shape[1:]) != [197, 768]
            or outputs[0].type != "tensor(float)"
        ):
            raise RuntimeError("Unexpected vision model interface")

        if session.get_providers() != ["CPUExecutionProvider"]:
            raise RuntimeError("Unexpected ORT execution provider")

    elif mode == "ocr":
        import cv2
        from rapidocr_onnxruntime import RapidOCR

        cv2.setNumThreads(1)
        engine = RapidOCR(
            intra_op_num_threads=2,
            inter_op_num_threads=1,
        )
    else:
        raise RuntimeError("Unknown worker mode")

    mean = np.asarray(
        [0.48145466, 0.4578275, 0.40821073],
        dtype=np.float32,
    )
    std = np.asarray(
        [0.26862954, 0.26130258, 0.27577711],
        dtype=np.float32,
    )

    send({"ready": True})

    while True:
        line = reader.readline(65537)

        if not line:
            break

        if len(line) > 65536:
            raise RuntimeError("Oversized worker request")

        request = json.loads(line)

        if request.get("stop"):
            break

        try:
            img_path = Path(request["path"])
            is_loose = bool(request.get("loose"))
            if is_loose:
                ext_map = {
                    ".png": "PNG",
                    ".jpg": "JPEG",
                    ".jpeg": "JPEG",
                    ".webp": "WEBP",
                }
                allowed_formats = ("PNG", "JPEG", "WEBP")
                max_bytes = IMAGE_MAX_BYTES
            else:
                ext_map = {
                    ".png": "PNG",
                    ".jpg": "JPEG",
                    ".jpeg": "JPEG",
                    ".ppm": "PPM",
                    ".pgm": "PPM",
                    ".pbm": "PPM",
                }
                allowed_formats = ("PNG", "JPEG", "PPM")
                max_bytes = 128 * MIB

            expected_fmt = ext_map.get(img_path.suffix.lower())
            if not expected_fmt:
                raise ValueError("Unsupported extracted image extension")

            img_fd = os.open(
                img_path,
                os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
            )
            try:
                st = os.fstat(img_fd)
                if not stat.S_ISREG(st.st_mode) or st.st_size <= 0 or st.st_size > max_bytes:
                    raise ValueError("Invalid image file or size")
                req_stat = request.get("stat")
                if req_stat is not None:
                    cur_stat = [
                        st.st_dev,
                        st.st_ino,
                        st.st_size,
                        st.st_mtime_ns,
                        st.st_ctime_ns,
                    ]
                    if cur_stat != req_stat:
                        raise ValueError("Loose image changed before decode")
                fl = fcntl.fcntl(img_fd, fcntl.F_GETFL)
                fcntl.fcntl(img_fd, fcntl.F_SETFL, fl & ~os.O_NONBLOCK)
            except BaseException:
                os.close(img_fd)
                raise

            # Restrict Pillow decoders to allowlisted formats (S-H1 + WebP frame-0 guard).
            with os.fdopen(img_fd, "rb") as stream:
                with Image.open(stream, formats=allowed_formats) as image:
                    if image.format != expected_fmt:
                        raise ValueError(
                            f"Image format {image.format} does not match suffix {img_path.suffix}"
                        )
                    if getattr(image, "is_animated", False):
                        image.seek(0)
                    w, h = image.size

                    if w <= 0 or h <= 0 or w * h > PIXEL_CAP:
                        raise ValueError("Image exceeds pixel cap")

                    if request.get("expected"):
                        if [w, h] != request["expected"]:
                            raise ValueError("Image dimensions do not match listing")

                    if mode == "vision" and image.format == "JPEG":
                        image.draft("RGB", (448, 448))

                    if mode == "ocr":
                        if image.format == "JPEG":
                            image.draft("RGB", (2000, 2000))

                        image.thumbnail(
                            (2000, 2000),
                            Image.Resampling.LANCZOS,
                        )

                    rgb = image.convert("RGB")

        except (
            OSError,
            ValueError,
            SyntaxError,
            EOFError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
        ) as error:
            send({"problem": str(error)})
            continue

        if mode == "vision":
            mini = rgb.convert("L").resize(
                (9, 8),
                Image.Resampling.BICUBIC,
            )

            gray = np.asarray(mini, dtype=np.uint8)
            bits = gray[:, 1:] > gray[:, :-1]
            dhash = np.packbits(bits).tobytes().hex()

            iw, ih = rgb.size

            if request.get("letterbox"):
                ratio = 224.0 / max(iw, ih)
                nw = max(1, min(224, round(iw * ratio)))
                nh = max(1, min(224, round(ih * ratio)))

                resized = rgb.resize(
                    (nw, nh),
                    Image.Resampling.BICUBIC,
                )

                prepared = Image.new("RGB", (224, 224), "white")
                prepared.paste(
                    resized,
                    ((224 - nw) // 2, (224 - nh) // 2),
                )
            else:
                ratio = 224.0 / min(iw, ih)
                nw = max(224, round(iw * ratio))
                nh = max(224, round(ih * ratio))

                resized = rgb.resize(
                    (nw, nh),
                    Image.Resampling.BICUBIC,
                )

                left = (nw - 224) // 2
                top = (nh - 224) // 2
                prepared = resized.crop(
                    (left, top, left + 224, top + 224)
                )

            x = np.asarray(prepared, dtype=np.float32)
            x = (x / np.float32(255.0) - mean) / std
            x = np.ascontiguousarray(
                x.transpose(2, 0, 1)[None, ...],
                dtype=np.float32,
            )

            output = session.run(
                ["last_hidden_state"],
                {"pixel_values": x},
            )[0]

            if output.shape != (1, 197, 768):
                raise RuntimeError("Unexpected ORT output shape")

            vector = output[:, 0, :][0].astype(np.float64)

            norm = float(np.linalg.norm(vector))

            if not np.isfinite(vector).all() or not math.isfinite(norm):
                raise RuntimeError("Non-finite ORT vector")

            if norm <= 1e-12:
                raise RuntimeError("Degenerate ORT vector")

            vector = np.asarray(vector / norm, dtype="<f4")

            send({
                "w": w,
                "h": h,
                "dhash": dhash,
                "vector": vector.tobytes().hex(),
            })

            del output, vector, x, prepared, resized, mini, gray

        else:
            try:
                bgr = np.ascontiguousarray(
                    np.asarray(rgb, dtype=np.uint8)[:, :, ::-1]
                )

                result, _ = engine(bgr)
                lines = []

                for entry in result or []:
                    if len(entry) >= 2 and isinstance(entry[1], str):
                        lines.append(entry[1])

                value = clean_text("\n".join(lines)).replace("\f", " ")

                if len(value.encode("utf-8")) > TEXT_CAP:
                    send({"problem": "OCR page exceeds text limit"})
                else:
                    send({"text": value})

                del bgr, result
            except Exception as error:
                send({"problem": "OCR engine error: " + str(error)})

        rgb.close()
        del rgb

    reader.close()
    channel.close()


class Worker:
    def __init__(self, mode, model, as_mib=0):
        self.mode = mode
        self.model = model
        self.as_mib = as_mib
        self.failed = False
        self.stack = contextlib.ExitStack()

    def __enter__(self):
        try:
            left, right = socket.socketpair()
            self.channel = self.stack.enter_context(left)

            with right:
                self.process = self.stack.enter_context(
                    child(
                        [
                            sys.executable,
                            "-u",
                            str(Path(__file__).resolve()),
                            "--internal-worker",
                            self.mode,
                            str(right.fileno()),
                            str(self.model),
                        ],
                        self.as_mib,
                        pass_fds=(right.fileno(),),
                    )
                )

            self.channel.settimeout(240)
            self.reader = self.stack.enter_context(
                self.channel.makefile("rb")
            )

            if self.receive() != {"ready": True}:
                raise RuntimeError("Worker initialization failed")

            return self

        except BaseException:
            self.stack.close()
            raise

    def receive(self):
        limit = 6 * TEXT_CAP + 65536
        line = self.reader.readline(limit + 1)

        if not line or len(line) > limit or not line.endswith(b"\n"):
            raise RuntimeError("Incomplete worker response")

        return json.loads(line)

    def request(self, path, expected=None, letterbox=False, loose=False, stat_sig=None):
        request = {
            "path": str(path),
            "expected": expected,
            "letterbox": letterbox,
            "loose": loose,
            "stat": stat_sig,
        }

        self.channel.sendall(
            json.dumps(request, ensure_ascii=True).encode("ascii")
            + b"\n"
        )

        response = self.receive()

        if "problem" in response:
            raise Problem("corrupt", response["problem"])

        return response

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is None and not self.failed:
            with contextlib.suppress(OSError):
                self.channel.sendall(b'{"stop":true}\n')
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
        else:
            stop_process(self.process, fast=True)
        self.stack.close()


def render_page(record, page, folder, dpi, gray):
    pw, ph = record["sizes"][page - 1]

    estimated_pixels = (
        math.ceil(pw * dpi / 72) *
        math.ceil(ph * dpi / 72)
    )

    if estimated_pixels > PIXEL_CAP:
        raise Problem("truncated", "Rendered image exceeds pixel cap")

    prefix = folder / "page"

    with pinned_pdf_fd(record) as (fd, fd_path):
        command = [
            "pdftoppm",
            "-singlefile",
            "-cropbox",
            "-r",
            str(dpi),
            "-f",
            str(page),
            "-l",
            str(page),
        ]

        command.append("-gray" if gray else "-png")
        command.extend(["--", fd_path, prefix])

        pop(command, cap=65536, watch_dir=folder, pass_fds=(fd,))

    result = prefix.with_suffix(".pgm" if gray else ".png")

    if not result.is_file() or result.is_symlink():
        raise Problem("corrupt", "Missing page render")

    return result


def extract_native(record, page, expected_count, folder):
    if expected_count <= 0 or expected_count > 4096:
        raise Problem("truncated", "Unsafe page image count")

    prefix = folder / "image"

    with pinned_pdf_fd(record) as (fd, fd_path):
        pop(
            [
                "pdfimages",
                "-f",
                str(page),
                "-l",
                str(page),
                "-png",
                "-j",
                "--",
                fd_path,
                prefix,
            ],
            cap=65536,
            watch_dir=folder,
            pass_fds=(fd,),
        )

    files = {}

    for path in folder.iterdir():
        match = re.fullmatch(
            r"image-(\d+)\.(?:png|jpg|jpeg|ppm|pgm|pbm)",
            path.name,
            re.IGNORECASE,
        )

        if not match:
            continue

        index = int(match.group(1))

        if index in files:
            raise Problem("corrupt", "Ambiguous extracted image number")

        if path.is_symlink() or not path.is_file():
            raise Problem("corrupt", "Invalid extracted image file")

        files[index] = path

    if sorted(files) != list(range(expected_count)):
        raise Problem("corrupt", "Page image numbering mismatch")

    return files


def issue(record, stage, page, error):
    record["issues"].append({
        "stage": stage,
        "page": page,
        "kind": error.kind,
        "reason": one_line(str(error), 512),
    })


def vision_policy(item, letterbox):
    padded = item["kind"] == "render" or letterbox

    return (
        VIS_REV + ":" + VISION_SHA +
        (":letterbox" if padded else ":crop")
    )


def vision_stage(records, state, args, scratch, counters):
    with contextlib.ExitStack() as stack:
        worker = None

        for record in records:
            if not record.get("extracted"):
                continue

            grouped = collections.defaultdict(list)

            for item in record["figures"]:
                policy = vision_policy(item, args.letterbox)
                item["policy"] = policy

                if item.get("imgSha"):
                    cached = state.get_vector(policy, item["imgSha"])

                    if cached is not None:
                        counters["visionResumeHits"] += 1
                        item["w"] = cached[1]
                        item["h"] = cached[2]
                        continue

                item.pop("imgSha", None)
                grouped[item["page"]].append(item)

            if not grouped:
                state.save(record)
                continue

            check_source(record)

            with tempfile.TemporaryDirectory(
                prefix="vision-",
                dir=scratch,
            ) as pdf_folder:
                for page, items in sorted(grouped.items()):
                    with tempfile.TemporaryDirectory(
                        prefix=f"p{page}-",
                        dir=pdf_folder,
                    ) as page_folder:
                        directory = Path(page_folder)

                        try:
                            native = None

                            if items[0]["kind"] == "native":
                                native = extract_native(
                                    record,
                                    page,
                                    items[0]["count"],
                                    directory,
                                )

                            for item in items:
                                try:
                                    if item["kind"] == "render":
                                        image = render_page(
                                            record, page, directory, 100, False
                                        )
                                        expected = None
                                    else:
                                        slot = item["k"] - 1
                                        if slot not in native:
                                            raise Problem(
                                                "corrupt",
                                                "Extracted figure index missing",
                                            )
                                        image = native[slot]
                                        expected = [item["w"], item["h"]]

                                    sha = sha_file(image)
                                    policy = item["policy"]
                                    cached = state.get_vector(policy, sha)

                                    if cached is None:
                                        if worker is None:
                                            worker = stack.enter_context(
                                                Worker(
                                                    "vision",
                                                    args.vision_model,
                                                    args.worker_as_mb,
                                                )
                                            )

                                        try:
                                            result = worker.request(
                                                image,
                                                expected=expected,
                                                letterbox=(
                                                    args.letterbox
                                                    or item["kind"] == "render"
                                                ),
                                            )
                                        except (TimeoutError, OSError, RuntimeError) as err:
                                            worker.failed = True
                                            stack.close()
                                            worker = None
                                            raise Problem(
                                                "timeout" if isinstance(err, TimeoutError) else "corrupt",
                                                "Vision worker error: " + str(err),
                                            ) from err

                                        state.put_vector(policy, sha, result)
                                        cached = state.get_vector(policy, sha)
                                        counters["visionEmbedded"] += 1
                                    else:
                                        counters["visionExactHits"] += 1

                                    if expected and [cached[1], cached[2]] != expected:
                                        raise Problem(
                                            "corrupt",
                                            "Cached dimensions mismatch",
                                        )

                                    item["imgSha"] = sha
                                    item["w"] = cached[1]
                                    item["h"] = cached[2]
                                    item["dhash"] = cached[0]
                                    state.save(record)

                                except Problem as error:
                                    issue(record, "E", page, error)

                        except Problem as error:
                            issue(record, "E", page, error)

                        state.save(record)

            check_source(record)


def vision_stage_loose(loose_images, root_fds, state, args, counters):
    if not loose_images:
        return

    policy = (
        VIS_REV + ":" + VISION_SHA +
        (":letterbox" if args.letterbox else ":crop")
    )

    with contextlib.ExitStack() as stack:
        worker = None

        for rec in loose_images:
            if "failure" in rec:
                continue

            rec["policy"] = policy
            sha = rec["sha"]
            cached = state.get_vector(policy, sha)
            if cached is not None:
                counters["looseVisionCacheHits"] += 1
                rec["dhash"] = cached[0]
                rec["w"] = cached[1]
                rec["h"] = cached[2]
                rec["embedded"] = True
                continue

            try:
                check_loose_image(rec, root_fds)
                if worker is None:
                    worker = stack.enter_context(
                        Worker(
                            "vision",
                            args.vision_model,
                            args.worker_as_mb,
                        )
                    )

                try:
                    result = worker.request(
                        rec["source"],
                        expected=None,
                        letterbox=args.letterbox,
                        loose=True,
                        stat_sig=rec["stat"],
                    )
                except (TimeoutError, OSError, RuntimeError) as err:
                    worker.failed = True
                    stack.close()
                    worker = None
                    raise Problem(
                        "timeout" if isinstance(err, TimeoutError) else "corrupt",
                        "Loose image vision error: " + str(err),
                    ) from err

                state.put_vector(policy, sha, result)
                cached = state.get_vector(policy, sha)
                rec["dhash"] = cached[0]
                rec["w"] = cached[1]
                rec["h"] = cached[2]
                rec["embedded"] = True
                counters["looseVisionEmbedded"] += 1
                check_loose_image(rec, root_fds)

            except Problem as error:
                rec["failure"] = error.kind
                rec["reason"] = one_line(str(error), 512)


def ocr_stage_loose(loose_images, root_fds, state, args, sidecars, counters):
    """Run optional RapidOCR on loose standalone images and emit <out>.img-ocr.tsv."""
    ocr_rows = []
    if not loose_images or not args.ocr:
        return ocr_rows

    with contextlib.ExitStack() as stack:
        worker = None

        for rec in loose_images:
            if "failure" in rec:
                continue

            try:
                check_loose_image(rec, root_fds)
                text = state.get_ocr(rec["sha"], 0)
                if text is None:
                    if worker is None:
                        worker = stack.enter_context(
                            Worker(
                                "ocr",
                                args.vision_model,
                                args.worker_as_mb,
                            )
                        )
                    try:
                        result = worker.request(
                            rec["source"],
                            expected=None,
                            loose=True,
                            stat_sig=rec["stat"],
                        )
                    except (TimeoutError, OSError, RuntimeError) as err:
                        worker.failed = True
                        stack.close()
                        worker = None
                        raise Problem(
                            "timeout" if isinstance(err, TimeoutError) else "corrupt",
                            "Loose image OCR error: " + str(err),
                        ) from err
                    text = result["text"]
                    state.put_ocr(rec["sha"], 0, text)
                    counters["looseOcrExecuted"] += 1
                else:
                    counters["looseOcrCacheHits"] += 1

                cleaned = clean_text(text).replace("\f", " ").strip()
                if cleaned:
                    data = cleaned.encode("utf-8")
                    if len(data) > TEXT_CAP:
                        raise Problem("truncated", "Loose image OCR exceeds 4 MiB")
                    atomic_bytes(sidecars / (rec["sha"] + ".vtxt"), data)
                    text_sha = digest(data)
                    rec["ocrTextSha"] = text_sha
                    rec["ocrBytes"] = len(data)
                    ocr_rows.append((rec["sha"], text_sha, rec["source"]))
            except Problem as error:
                rec["issues"].append({
                    "stage": "D-img",
                    "page": 0,
                    "kind": error.kind,
                    "reason": one_line(str(error), 512),
                })

    return ocr_rows


def export_visual(records, state, prefix, loose_images=()):
    fvec_path = Path(str(prefix) + ".vis.fvecs")
    tsv_path = Path(str(prefix) + ".vis.tsv")
    sha_path = Path(str(prefix) + ".vis.sha256")

    identities = []
    hashes = collections.defaultdict(set)
    loose_rows = 0

    with (
        atomic_stream(fvec_path) as fvec,
        atomic_stream(tsv_path) as tsv,
        atomic_stream(sha_path) as provenance,
    ):
        for record in records:
            if not record.get("extracted"):
                continue

            for item in record["figures"]:
                if not item.get("imgSha"):
                    continue

                entry = state.get_vector(
                    item["policy"],
                    item["imgSha"],
                )

                if entry is None:
                    raise RuntimeError("Missing committed visual vector")

                dhash, width, height, vector = entry
                hashes[dhash].add(item["imgSha"])

                page = item["page"]
                path = record["source"]

                if reject_path(path):
                    raise RuntimeError("Unsafe visual TSV path")

                snippet = (
                    f"p.{page} img{item['k']} "
                    f"{width}x{height} "
                    f"sha:{item['imgSha'][:16]} | "
                    f"{one_line(item['caption'])}"
                )

                row = f"{path}\t{page}\t{page}\t{snippet}\n"
                tsv.write(row.encode("utf-8"))

                provenance.write(
                    (
                        record["sha"] + "\t" +
                        item["imgSha"] + "\n"
                    ).encode("ascii")
                )

                fvec.write(struct.pack("<i", DIM))
                fvec.write(vector)
                identities.append(record["sha"])

        for rec in loose_images:
            if "failure" in rec or not rec.get("embedded"):
                continue

            entry = state.get_vector(rec["policy"], rec["sha"])
            if entry is None:
                raise RuntimeError("Missing committed loose-image visual vector")

            dhash, width, height, vector = entry
            hashes[dhash].add(rec["sha"])

            path = rec["source"]
            if reject_path(path):
                raise RuntimeError("Unsafe loose-image TSV path")

            label = one_line(Path(path).name)
            snippet = (
                f"img0 {width}x{height} "
                f"sha:{rec['sha'][:16]} | {label}"
            )
            row = f"{path}\t0\t0\t{snippet}\n"
            tsv.write(row.encode("utf-8"))
            provenance.write((rec["sha"] + "\t" + rec["sha"] + "\n").encode("ascii"))
            fvec.write(struct.pack("<i", DIM))
            fvec.write(vector)
            identities.append(rec["sha"])
            loose_rows += 1

    collisions = sum(
        len(values) - 1 for values in hashes.values()
        if len(values) > 1
    )

    return identities, {
        "rows": len(identities),
        "pdfFigureRows": len(identities) - loose_rows,
        "looseImageRows": loose_rows,
        "distinctDHash": len(hashes),
        "differentShaSameDHash": collisions,
        "fvecsSha256": sha_file(fvec_path),
        "tsvSha256": sha_file(tsv_path),
        "provenanceSha256": sha_file(sha_path),
    }


def ocr_stage(records, state, args, scratch, sidecars, counters):
    changed = 0

    with contextlib.ExitStack() as stack:
        worker = None

        for record in records:
            if not record.get("extracted") or not record["scans"]:
                continue

            check_source(record)

            original = regular_bytes(
                sidecar_path(sidecars, record),
                TEXT_CAP,
            )

            if digest(original) != record["textSha"]:
                raise RuntimeError("Sidecar changed before OCR")

            pages = original.decode("utf-8").split("\f")

            if len(pages) != record["pages"]:
                raise RuntimeError("OCR page count mismatch")

            merged = set(record.get("ocrPages", []))

            with tempfile.TemporaryDirectory(
                prefix="ocr-",
                dir=scratch,
            ) as pdf_folder:
                for scan in record["scans"]:
                    page = scan["page"]

                    try:
                        text = state.get_ocr(record["sha"], page)

                        if text is None:
                            with tempfile.TemporaryDirectory(
                                prefix=f"p{page}-",
                                dir=pdf_folder,
                            ) as page_folder:
                                directory = Path(page_folder)

                                if scan["kind"] == "native":
                                    if not scan["safe"]:
                                        raise Problem(
                                            "truncated",
                                            "Native scan exceeds pixel cap",
                                        )

                                    files = extract_native(
                                        record,
                                        page,
                                        scan["count"],
                                        directory,
                                    )

                                    slot = scan["k"] - 1
                                    if slot not in files:
                                        raise Problem(
                                            "corrupt",
                                            "Extracted scan index missing",
                                        )
                                    image = files[slot]
                                    expected = [scan["w"], scan["h"]]
                                else:
                                    image = render_page(
                                        record, page, directory, 150, True
                                    )
                                    expected = None

                                if worker is None:
                                    worker = stack.enter_context(
                                        Worker(
                                            "ocr",
                                            args.vision_model,
                                            args.worker_as_mb,
                                        )
                                    )

                                try:
                                    result = worker.request(
                                        image,
                                        expected=expected,
                                    )
                                except (TimeoutError, OSError, RuntimeError) as err:
                                    worker.failed = True
                                    stack.close()
                                    worker = None
                                    raise Problem(
                                        "timeout" if isinstance(err, TimeoutError) else "corrupt",
                                        "OCR worker error: " + str(err),
                                    ) from err

                                text = result["text"]
                                state.put_ocr(record["sha"], page, text)
                                counters["ocrExecuted"] += 1
                        else:
                            counters["ocrCacheHits"] += 1

                        if not text.strip() or page in merged:
                            continue

                        existing = pages[page - 1].strip()
                        replacement = text.strip()

                        if existing and existing not in replacement:
                            replacement = existing + "\n" + replacement

                        prior = pages[page - 1]
                        pages[page - 1] = replacement

                        if len("\f".join(pages).encode("utf-8")) > TEXT_CAP:
                            pages[page - 1] = prior
                            raise Problem(
                                "truncated",
                                "OCR merge exceeds 4 MiB",
                            )

                        merged.add(page)

                    except Problem as error:
                        issue(record, "D", page, error)

                    state.save(record)

            check_source(record)

            new_data = "\f".join(pages).encode("utf-8")

            if new_data != original:
                write_sidecar(sidecars, record, pages)
                changed += 1

            record["ocrPages"] = sorted(merged)
            record["ocrPolicy"] = OCR_REV
            state.save(record)

    return changed


def api_request(port, method, path, body=None, timeout=60):
    connection = http.client.HTTPConnection(
        "127.0.0.1",
        port,
        timeout=timeout,
    )

    try:
        payload = None

        if body is not None:
            payload = json.dumps(
                body,
                ensure_ascii=True,
                allow_nan=False,
            ).encode("ascii")

        connection.request(
            method,
            path,
            body=payload,
            headers={"Content-Type": "application/json"},
        )

        response = connection.getresponse()
        data = response.read(2 * MIB + 1)

        if len(data) > 2 * MIB:
            raise RuntimeError("Oversized embedding response")

        if response.status != 200:
            raise RuntimeError(
                f"Embedding API HTTP {response.status}"
            )

        return json.loads(data)

    finally:
        connection.close()


@contextlib.contextmanager
def embedding_server(args):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]

    command = [
        args.llama_server,
        "-m",
        args.text_model,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-t",
        "4",
        "-c",
        "4096",
        "-b",
        "4096",
        "-ub",
        "4096",
        "-np",
        "1",
        "-ngl",
        str(args.ngl),
        "--embeddings",
        "--pooling",
        "mean",
    ]

    server_env = os.environ.copy()
    lib_dir = str(args.llama_server.parent)
    existing_ld = server_env.get("LD_LIBRARY_PATH", "")
    server_env["LD_LIBRARY_PATH"] = (
        f"{lib_dir}:{existing_ld}" if existing_ld else lib_dir
    )

    # Vulkan RADV maps large GPU virtual apertures (>2 GiB VA); rely on
    # rss_monitor() (VmRSS + DRM GTT + VRAM <= 4 GiB) when ngl > 0.
    as_mib = 0 if args.ngl > 0 else 1408

    with child(
        command,
        as_mib,
        stdout=subprocess.DEVNULL,
        env=server_env,
    ) as process:
        deadline = time.monotonic() + 120
        response = None

        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError("llama-server exited during startup")

            try:
                response = api_request(
                    port,
                    "GET",
                    "/v1/models",
                    timeout=3,
                )
                break
            except (OSError, RuntimeError, http.client.HTTPException):
                time.sleep(0.25)

        if response is None:
            raise RuntimeError("llama-server readiness timeout")

        models = response.get("data", [])

        if len(models) != 1:
            raise RuntimeError("Expected exactly one embedding model")

        model = models[0]
        identity = model.get("id")

        if identity != str(args.text_model):
            raise RuntimeError("Embedding model identity mismatch")

        metadata = model.get("meta") or {}
        dimension = metadata.get("n_embd", model.get("n_embd"))

        if dimension is not None and int(dimension) != DIM:
            raise RuntimeError("Embedding dimension mismatch")

        if sha_file(args.text_model) != args.text_file_sha:
            raise RuntimeError("Text model changed during startup")

        yield port


def invoke_pack(args, *parts):
    command = [args.pack, *parts]

    with child(command, 2112) as process:
        try:
            status = process.wait(timeout=args.pack_timeout)
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("velaPack timeout") from error

        if status != 0:
            raise RuntimeError(
                f"velaPack {parts[0]} failed with status {status}"
            )


def metadata_anchor(prefix):
    path = Path(str(prefix) + ".vmeta")

    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC
    flags |= os.O_NONBLOCK
    fd = os.open(path, flags)

    with os.fdopen(fd, "rb") as stream:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            raise RuntimeError("Invalid metadata file")

        data = stream.read(192)

    if len(data) != 192 or data[:4] != b"VELA":
        raise RuntimeError("Invalid v2 metadata header")

    if struct.unpack_from("<I", data, 4)[0] != 2:
        raise RuntimeError("Unexpected metadata version")

    if hashlib.sha256(b"\x02" + data[:160]).digest() != data[160:]:
        raise RuntimeError("Metadata anchor mismatch")

    return data[160:]


def gc_generations(prefix_path, keep_text, keep_vis):
    """Keep current + previous anchor-named generations under exclusive flock."""
    lock_path = Path(str(prefix_path) + ".vbundle.gc.lock")
    lock_flags = (
        os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
    )
    try:
        fd = os.open(lock_path, lock_flags, 0o600)
    except OSError:
        return

    try:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return

        parent = prefix_path.parent
        stem = prefix_path.name
        pat = re.compile(
            r"^"
            + re.escape(stem)
            + r"\.(text|vis)\.([0-9a-f]{64})\.(vmeta|vshard|vidx|vdocs)$"
        )
        removed = 0
        for entry in parent.iterdir():
            m = pat.match(entry.name)
            if not m:
                continue
            role, anc = m.group(1), m.group(2)
            keep = keep_text if role == "text" else keep_vis
            if anc in keep:
                continue
            with contextlib.suppress(OSError):
                entry.unlink()
                removed += 1
        if removed:
            sync_parent(lock_path)
    finally:
        os.close(fd)


def read_previous_anchors(bundle_path):
    try:
        data = regular_bytes(bundle_path, 192)
        if len(data) != 192:
            return None, None
        fields = BUNDLE.unpack(data)
        if (
            fields[0] != b"VBDL"
            or fields[1] != 1
            or hashlib.sha256(b"\x03" + data[:160]).digest() != fields[8]
        ):
            return None, None
        prev_text = fields[4].hex()
        prev_vis = fields[5].hex() if (fields[2] & 1) else None
        return prev_text, prev_vis
    except (FileNotFoundError, ValueError, OSError):
        return None, None


def publish(args, tau=None):
    prefix = str(args.out)
    path = Path(prefix + ".vbundle")
    prev_text, prev_vis = read_previous_anchors(path)
    text_anchor = metadata_anchor(prefix + ".text")
    has_vis = tau is not None
    visual_anchor = (
        metadata_anchor(prefix + ".vis")
        if has_vis else bytes(32)
    )

    flags = 3 if has_vis else 0
    text_model = bytes.fromhex(args.text_id)
    visual_model = bytes.fromhex(args.vis_id) if has_vis else bytes(32)

    tau_value = float(tau) if has_vis else 0.0

    body = struct.pack(
        "<4sIIf32s32s32s32s16x",
        b"VBDL",
        1,
        flags,
        tau_value,
        text_anchor,
        visual_anchor,
        text_model,
        visual_model,
    )

    expected = hashlib.sha256(b"\x03" + body).digest()

    command = [
        "bundle",
        "--text",
        prefix + ".text",
        "--text-model-id",
        args.text_id,
        "--out",
        path,
    ]

    if has_vis:
        command.extend([
            "--vis",
            prefix + ".vis",
            "--vis-model-id",
            args.vis_id,
            "--vis-cos-tau",
            format(tau_value, ".9g"),
            "--center-vis",
        ])

    invoke_pack(args, *command)

    actual = regular_bytes(path, 192)

    if actual != body + expected:
        raise RuntimeError("Published bundle differs from expected bytes")

    invoke_pack(
        args,
        "verify",
        "--bundle",
        path,
        "--bundle-hash",
        expected.hex(),
    )

    keep_text = {text_anchor.hex()}
    if prev_text:
        keep_text.add(prev_text)
    keep_vis = {visual_anchor.hex()} if has_vis else set()
    if prev_vis:
        keep_vis.add(prev_vis)
    gc_generations(args.out, keep_text, keep_vis)

    return expected.hex()


def manifest_row(record):
    return (
        record["sha"] + "\t" +
        record["textSha"] + "\t" +
        str(record["pages"]) + "\t" +
        record["path"] + "\n"
    ).encode("utf-8")


def text_candidates(records):
    return [
        record for record in records
        if record.get("extracted")
        and record.get("nonemptyPages", 0) > 0
    ]


def make_checkpoints(rows, first, interval):
    checkpoints = []
    estimate = 0
    target = first

    for index, record in enumerate(rows, 1):
        estimate += record["estimatedChunks"]

        if estimate >= target:
            checkpoints.append(index)
            estimate = 0
            target = interval

    if rows and (not checkpoints or checkpoints[-1] != len(rows)):
        checkpoints.append(len(rows))

    return checkpoints


def manifest_identity(args, data, extra_ocr_data=b""):
    backend = "vk" if args.ngl > 0 else "cpu"
    extra_block = ""
    if args.extra_text_dir:
        extra_block = "".join(f"extra={d}\n" for d in sorted(str(p) for p in args.extra_text_dir))
    parameters = (
        str(args.root) + "\n" +
        args.text_id + "\n" +
        f"pdf-overlap=1\nfmt={args.text_fmt}\ndim=768\nbackend={backend}\n" +
        extra_block
    ).encode("utf-8")

    return digest(parameters + data + extra_ocr_data)


def current_checkpoint(args, rows, points):
    path = Path(str(args.out) + ".vbundle")

    try:
        data = regular_bytes(path, 192)

        if len(data) != 192:
            return 0

        fields = BUNDLE.unpack(data)

        if (
            fields[0] != b"VBDL"
            or fields[1] != 1
            or fields[6] != bytes.fromhex(args.text_id)
            or hashlib.sha256(b"\x03" + data[:160]).digest() != fields[8]
            or metadata_anchor(str(args.out) + ".text") != fields[4]
        ):
            return 0

        pin = fields[8].hex()

        for end in reversed(points):
            receipt = rows[end - 1].get("receipt")

            if not receipt or receipt.get("pin") != pin:
                continue

            manifest = b"".join(manifest_row(row) for row in rows[:end])

            if receipt.get("plan") != manifest_identity(args, manifest):
                continue

            invoke_pack(
                args,
                "verify",
                "--bundle",
                path,
                "--bundle-hash",
                pin,
            )

            return end

    except (FileNotFoundError, ValueError, OSError):
        return 0

    return 0


def ingest_command(args, sidecars, manifest, port, extra_ocr_tsv=None):
    backend = "vk" if args.ngl > 0 else "cpu"
    parts = [
        "ingest",
        "--dir",
        args.root,
        "--pdfs",
        "--abs-paths",
        "--pdf-text-dir",
        sidecars,
        "--pdf-manifest-order",
        manifest,
        "--pdf-overlap",
        "1",
        "--max-pdf-mb",
        "256",
        "--fmt",
        args.text_fmt,
        "--dim",
        "768",
        "--embed-url",
        f"http://127.0.0.1:{port}",
        "--embed-backend",
        backend,
        "--model",
        args.text_model,
        "--text-model-id",
        args.text_id,
    ]
    for extra_dir in args.extra_text_dir:
        parts.extend(["--extra-text-dir", extra_dir])
    for seed_man in args.seed_manifest:
        parts.extend(["--seed-manifest", seed_man])
    if extra_ocr_tsv is not None:
        parts.extend(["--extra-ocr-tsv", extra_ocr_tsv])
    parts.extend(["--out", str(args.out) + ".text"])
    invoke_pack(args, *parts)


def text_stage(records, state, args, sidecars, delta=False, extra_ocr_tsv=None):
    rows = text_candidates(records)

    if not rows:
        return []

    manifest_path = Path(str(args.out) + ".pdf-order.tsv")

    points = (
        [len(rows)]
        if (delta or bool(args.seed_manifest)) else make_checkpoints(
            rows,
            args.first_chunks,
            args.checkpoint_chunks,
        )
    )

    completed = 0 if delta else current_checkpoint(args, rows, points)
    pending = [end for end in points if end > completed]

    # When extra text directories or loose-image OCR are active, always run the final
    # unified pack so newly added/edited non-PDF files are picked up (VMAN caches hits).
    if not pending and (args.extra_text_dir or extra_ocr_tsv is not None):
        pending = [len(rows)]

    if not pending:
        log("[PASS] Verified existing text checkpoint")
        return rows

    with embedding_server(args) as port:
        for end in pending:
            manifest = b"".join(
                manifest_row(record) for record in rows[:end]
            )

            atomic_bytes(manifest_path, manifest)
            ingest_command(args, sidecars, manifest_path, port, extra_ocr_tsv=extra_ocr_tsv)

            if not delta:
                pin = publish(args)

                rows[end - 1]["receipt"] = {
                    "plan": manifest_identity(args, manifest),
                    "pin": pin,
                }

                state.save(rows[end - 1])

                log(
                    f"[PASS] Text checkpoint PDFs={end} "
                    f"bundleHash={pin}"
                )

    return rows


def centered_query(port, model, caption):
    response = api_request(
        port,
        "POST",
        "/v1/embeddings",
        {
            "model": str(model),
            "input": ["search_query: " + caption],
            "encoding_format": "float",
        },
    )

    entries = response.get("data", [])

    if len(entries) != 1 or entries[0].get("index", 0) != 0:
        raise RuntimeError("Invalid calibration embedding response")

    values = entries[0].get("embedding")

    if not isinstance(values, list) or len(values) != DIM:
        raise RuntimeError("Invalid calibration vector dimension")

    values = [float(value) for value in values]

    if not all(math.isfinite(value) for value in values):
        raise RuntimeError("Non-finite calibration vector")

    mean = math.fsum(values) / DIM
    centered = [value - mean for value in values]

    norm = math.sqrt(math.fsum(value * value for value in centered))

    if not math.isfinite(norm) or norm <= 1e-12:
        raise RuntimeError("Degenerate centered query")

    return [value / norm for value in centered]


def calibrate(args, records, owners):
    captions = {}

    for record in records:
        if not record.get("extracted"):
            continue

        for item in record["captions"]:
            caption = item["text"]

            if caption:
                captions.setdefault(
                    caption,
                    (record["sha"], item["page"]),
                )

    counts = collections.Counter(owners)

    candidates = [
        (caption, owner, page)
        for caption, (owner, page) in sorted(captions.items())
        if len(owners) - counts[owner] >= 50
    ]

    if not candidates:
        raise RuntimeError(
            "Calibration requires captions and 50 other-PDF negatives"
        )

    rng = random.Random(SEED)
    chosen = rng.sample(candidates, min(200, len(candidates)))

    scores = []
    pair_hash = hashlib.sha256()

    with embedding_server(args) as port:
        fv_fd = os.open(
            str(args.out) + ".vis.fvecs",
            os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC,
        )
        if not stat.S_ISREG(os.fstat(fv_fd).st_mode):
            os.close(fv_fd)
            raise RuntimeError("Invalid visual fvecs file")
        with os.fdopen(fv_fd, "rb") as vectors:
            for caption, owner, page in chosen:
                query = centered_query(port, args.text_model, caption)

                pool = [
                    index for index, other in enumerate(owners)
                    if other != owner
                ]

                negatives = rng.sample(pool, 50)

                pair_hash.update(
                    json.dumps(
                        [owner, page, caption, negatives],
                        ensure_ascii=True,
                        separators=(",", ":"),
                    ).encode("ascii") + b"\n"
                )

                for index in negatives:
                    vectors.seek(index * FVECS.size)
                    raw = vectors.read(FVECS.size)

                    if len(raw) != FVECS.size:
                        raise RuntimeError("Short calibration fvecs read")

                    row = FVECS.unpack(raw)

                    if row[0] != DIM:
                        raise RuntimeError("Calibration fvecs dimension mismatch")

                    score = math.fsum(
                        a * b for a, b in zip(query, row[1:])
                    )

                    if not math.isfinite(score):
                        raise RuntimeError("Non-finite calibration cosine")

                    scores.append(max(-1.0, min(1.0, score)))

    scores.sort()

    position = 0.95 * (len(scores) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    fraction = position - lower

    tau = (
        scores[lower] * (1.0 - fraction)
        + scores[upper] * fraction
    )

    tau = struct.unpack("<f", struct.pack("<f", tau))[0]

    return {
        "seed": SEED,
        "n_queries": len(chosen),
        "n_neg_per_query": 50,
        "n_pairs": len(scores),
        "tau": tau,
        "percentile": 95,
        "method": "linear",
        "centered": True,
        "pairPlanSha256": pair_hash.hexdigest(),
    }


def status_of(record):
    if "failure" in record:
        return record["failure"]

    if "duplicateOf" in record:
        return "duplicateOf"

    if record.get("ocrPages"):
        return "ocr"

    if record.get("pageSplitFallback"):
        return "pageSplitFallback"

    has_visual = any(
        item.get("imgSha") for item in record.get("figures", [])
    )

    if record.get("nonemptyPages", 0) > 0 or has_visual:
        return "indexed"

    return "empty"


def final_ledger(
    records, args, counters, timings, visual, calibration, pin, loose_images=()
):
    result = []
    counts = collections.Counter()

    for record in records:
        status = status_of(record)

        if status not in TERMINAL:
            raise RuntimeError("Unknown terminal PDF status")

        counts[status] += 1

        output = {
            "path": record["path"],
            "status": status,
            "size": record.get("size"),
            "pdfSha256": record.get("sha"),
            "pages": record.get("pages"),
            "duplicateOf": record.get("duplicateOf"),
            "pageSplitFallback": record.get("pageSplitFallback", False),
            "encryptedMetadata": record.get("encryptedMetadata", False),
            "textSha256": record.get("textSha"),
            "textBytes": record.get("textBytes", 0),
            "ocrPages": record.get("ocrPages", []),
            "imageStats": record.get("imageStats", {}),
            "visualRows": sum(
                bool(item.get("imgSha"))
                for item in record.get("figures", [])
            ),
            "reason": record.get("reason"),
            "issues": record.get("issues", []),
        }

        result.append(output)

    if sum(counts.values()) != len(records):
        raise RuntimeError("Ledger accounting mismatch")

    if len({record["path"] for record in records}) != len(records):
        raise RuntimeError("Duplicate ledger path")

    loose_out = []
    for rec in loose_images:
        l_status = rec.get("failure") or ("indexed" if rec.get("embedded") else "empty")
        loose_out.append({
            "path": rec["source"],
            "status": l_status,
            "size": rec.get("size"),
            "imgSha256": rec.get("sha"),
            "width": rec.get("w"),
            "height": rec.get("h"),
            "ocrBytes": rec.get("ocrBytes", 0),
            "reason": rec.get("reason"),
            "issues": rec.get("issues", []),
        })

    return {
        "version": "2.2.0",
        "root": str(args.root),
        "extraTextDirs": [str(p) for p in args.extra_text_dir],
        "imageDirs": [str(p) for p in args.image_dir],
        "totalPdfs": len(records),
        "totalLooseImages": len(loose_out),
        "counts": {key: counts[key] for key in TERMINAL},
        "textModelId": args.text_id,
        "textModelFileSha256": args.text_file_sha,
        "embedBackend": "vk" if args.ngl > 0 else "cpu",
        "textFmt": args.text_fmt,
        "visModelId": args.vis_id if visual.get("rows") else None,
        "bundleHash": pin,
        "visual": visual,
        "calibration": calibration,
        "counters": dict(counters),
        "stageSeconds": timings,
        "sampledPeakRssBytes": RSS_PEAK,
        "sampledPhaseRssBytes": dict(RSS_PHASES),
        "pdfs": result,
        "looseImages": loose_out,
    }


@contextlib.contextmanager
def measured_stage(name, timings):
    global PHASE

    PHASE = name
    log(f"[NOTE] Stage {name}")
    start = time.monotonic()

    try:
        yield
    finally:
        elapsed = time.monotonic() - start
        timings[name] = round(elapsed, 3)
        log(f"[NOTE] Stage {name} elapsed={elapsed:.3f}s")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Offline velaUma v2.2 PDF and visual ingestion"
    )

    parser.add_argument("--root", type=Path, default=Path("/mnt/hd2/thesis"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pack", type=Path, required=True)

    parser.add_argument(
        "--scratch",
        type=Path,
        default=Path.home() / ".cache/velaUma/scratch",
    )

    parser.add_argument(
        "--text-model",
        type=Path,
        default=Path(
            str(Path.home() / ".local/share/velaUma/models/nomic-embed-text-v1.5.Q8_0.gguf")
            if (Path.home() / ".local/share/velaUma/models/nomic-embed-text-v1.5.Q8_0.gguf").is_file()
            else "/mnt/hd1/velaModels/nomic-embed-text-v1.5.Q8_0.gguf"
        ),
    )

    parser.add_argument(
        "--vision-model",
        type=Path,
        default=Path(
            str(Path.home() / ".local/share/velaUma/models/nomic-embed-vision-v1.5-int8.onnx")
            if (Path.home() / ".local/share/velaUma/models/nomic-embed-vision-v1.5-int8.onnx").is_file()
            else "/mnt/hd1/velaModels/nomic-embed-vision-v1.5-int8.onnx"
        ),
    )

    vk_server = Path("/home/zero/.local/velaLlamaVk/llama-server")
    cpu_server = Path("/home/zero/.local/velaLlama/llama-server")
    default_server = vk_server if vk_server.exists() else cpu_server

    parser.add_argument(
        "--llama-server",
        type=Path,
        default=default_server,
    )

    parser.add_argument("--ngl", type=int, default=None)
    parser.add_argument(
        "--text-fmt",
        choices=("int4", "int8"),
        default="int4",
    )
    parser.add_argument("--max-pdfs", type=int, default=0)
    parser.add_argument("--worker-as-mb", type=int, default=0)
    parser.add_argument("--ocr", action="store_true")
    parser.add_argument("--letterbox", action="store_true")
    parser.add_argument("--first-chunks", type=int, default=200)
    parser.add_argument("--checkpoint-chunks", type=int, default=2000)
    parser.add_argument("--pack-timeout", type=int, default=86400)
    parser.add_argument("--extra-text-dir", type=Path, action="append", default=[])
    parser.add_argument("--image-dir", type=Path, action="append", default=[])
    parser.add_argument("--seed-manifest", type=Path, action="append", default=[])
    parser.add_argument("--seed-sqlite", type=Path, default=None)
    parser.add_argument("--seed-pdf-text-dir", type=Path, default=None)

    args = parser.parse_args()

    if min(
        args.first_chunks,
        args.checkpoint_chunks,
        args.pack_timeout,
    ) <= 0:
        parser.error("Chunk targets and timeouts must be positive")

    if args.max_pdfs < 0 or args.worker_as_mb < 0:
        parser.error("--max-pdfs and --worker-as-mb must be non-negative")

    for field in (
        "root",
        "pack",
        "text_model",
        "vision_model",
        "llama_server",
    ):
        setattr(args, field, getattr(args, field).resolve(strict=True))

    is_vk = "/velaLlamaVk/" in str(args.llama_server)
    if args.ngl is None:
        args.ngl = 99 if is_vk else 0
    if args.ngl < 0 or args.ngl > 999:
        parser.error("--ngl must be in 0..999")
    if args.ngl > 0 and not is_vk:
        parser.error("--ngl > 0 requires a Vulkan binary under /velaLlamaVk/")
    args.is_vk = is_vk

    args.out = Path(os.path.normpath(str(args.out.absolute())))
    args.scratch = Path(os.path.normpath(str(args.scratch.absolute())))

    if not args.root.is_dir():
        parser.error("Root must be a directory")

    if reject_path(str(args.root)) or reject_path(str(args.out)):
        parser.error("Unsafe root or output path")

    for opt_name, attr in (
        ("--extra-text-dir", "extra_text_dir"),
        ("--image-dir", "image_dir"),
    ):
        resolved = []
        for entry in getattr(args, attr):
            rp = entry.resolve(strict=True)
            if not rp.is_dir() or reject_path(str(rp)):
                parser.error(f"Invalid {opt_name}: {entry}")
            for prev in resolved:
                if paths_overlap(prev, rp):
                    parser.error(f"{opt_name} {rp} duplicates or overlaps {prev}")
            resolved.append(rp)
        setattr(args, attr, resolved)

    resolved_seeds = []
    for entry in args.seed_manifest:
        rp = entry.resolve(strict=True)
        if not rp.is_file() or reject_path(str(rp)):
            parser.error(f"Invalid --seed-manifest: {entry}")
        resolved_seeds.append(rp)
    args.seed_manifest = resolved_seeds

    if args.seed_sqlite is not None:
        args.seed_sqlite = args.seed_sqlite.resolve(strict=True)
        if not args.seed_sqlite.is_file() or reject_path(str(args.seed_sqlite)):
            parser.error("Invalid --seed-sqlite path")

    if args.seed_pdf_text_dir is not None:
        args.seed_pdf_text_dir = args.seed_pdf_text_dir.resolve(strict=True)
        if not args.seed_pdf_text_dir.is_dir() or reject_path(str(args.seed_pdf_text_dir)):
            parser.error("Invalid --seed-pdf-text-dir path")

    return args


def preflight(args):
    if sys.version_info[:2] != (3, 12):
        raise RuntimeError("Python 3.12 is required")

    if sys.platform != "linux":
        raise RuntimeError("Linux is required")

    if sys.byteorder != "little":
        raise RuntimeError("Little-endian host is required")

    if BUNDLE.size != 192 or VECTOR.size != 3072:
        raise RuntimeError("Unexpected binary struct layout")

    for path in (args.pack, args.llama_server):
        if not path.is_file() or not os.access(path, os.X_OK):
            raise RuntimeError("Missing executable: " + str(path))

    identities = []

    for command in ("pdfinfo", "pdftotext", "pdfimages", "pdftoppm"):
        path = shutil.which(command, path="/usr/bin:/bin")

        if not path:
            raise RuntimeError("Missing Poppler executable: " + command)

        resolved_bin = str(Path(path).resolve(strict=True))
        POPPLER_BIN[command] = resolved_bin
        identities.append([command, sha_file(Path(resolved_bin))])

    if not shutil.which("setpriv") or not shutil.which("prlimit"):
        log("[WARNING] Using Python resource-limit launcher")

    if args.vision_model.stat().st_size != VISION_SIZE:
        raise RuntimeError("Unexpected vision model size")

    if sha_file(args.vision_model) != VISION_SHA:
        raise RuntimeError("Vision model SHA-256 mismatch")

    args.text_file_sha = sha_file(args.text_model)
    args.text_id = text_model_id(args.text_file_sha)
    args.vis_id = vis_model_id(args.letterbox)

    return digest(
        json.dumps(
            [PLAN_REV, identities],
            ensure_ascii=True,
            separators=(",", ":"),
        ).encode("ascii")
    )


def run(args):
    global ROOT_FD, ROOT_PATH

    os.umask(0o077)
    set_soft_as(384)

    # Validate /mnt/hd1/velaScratch containment BEFORE mkdir (S-M11).
    nvme_root = (Path.home() / ".cache/velaUma/scratch").resolve(strict=False)
    hdd_root = Path("/mnt/hd1/velaScratch").resolve(strict=False)
    cand_scratch = args.scratch.resolve(strict=False)
    if cand_scratch == nvme_root or nvme_root in cand_scratch.parents:
        approved_scratch = nvme_root
    elif cand_scratch == hdd_root or hdd_root in cand_scratch.parents:
        approved_scratch = hdd_root
    else:
        raise RuntimeError("Scratch must remain under ~/.cache/velaUma/scratch or /mnt/hd1/velaScratch")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.scratch.mkdir(parents=True, exist_ok=True)

    scratch = args.scratch.resolve(strict=True)
    if scratch != approved_scratch and approved_scratch not in scratch.parents:
        raise RuntimeError("Scratch escaped approved root")

    os.environ["TMPDIR"] = str(scratch)
    tempfile.tempdir = str(scratch)

    prefix = str(args.out)
    sidecars = Path(prefix + ".pdf-text")
    if sidecars.is_symlink():
        raise RuntimeError("Sidecar directory must not be a symlink")
    sidecars.mkdir(parents=True, exist_ok=True)
    if sidecars.is_symlink() or not sidecars.is_dir():
        raise RuntimeError("Invalid sidecar directory")

    db_path = Path(prefix + ".v22.sqlite3")
    if db_path.is_symlink():
        raise RuntimeError("State database must not be a symlink")
    if db_path.exists():
        st_db = os.stat(db_path, follow_symlinks=False)
        if not stat.S_ISREG(st_db.st_mode):
            raise RuntimeError("State database must be a regular file")

    lock_flags = (
        os.O_RDWR | os.O_CREAT | os.O_CLOEXEC | os.O_NOFOLLOW | os.O_NONBLOCK
    )
    lock_fd = os.open(prefix + ".v22.lock", lock_flags, 0o600)

    try:
        if not stat.S_ISREG(os.fstat(lock_fd).st_mode):
            raise RuntimeError("Lock file must be a regular file")
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BaseException:
        os.close(lock_fd)
        raise

    ROOT_PATH = args.root
    ROOT_FD = os.open(
        args.root,
        os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC,
    )

    state = None
    img_root_fds = {}
    monitor = threading.Thread(target=rss_monitor, daemon=True)
    monitor.start()

    timings = {}
    counters = collections.Counter()

    try:
        plan_policy = preflight(args)
        state = State(prefix + ".v22.sqlite3")
        if args.seed_sqlite is not None:
            seeded = seed_from_sqlite(state, args.seed_sqlite, args.root)
            log(
                f"[NOTE] Seeded SQLite cache: vision={seeded['vision']} "
                f"ocr={seeded['ocr']} ledger={seeded['ledger']}"
            )

        with measured_stage("A", timings):
            records = inventory(args.root, state, args.max_pdfs)
            loose_images, img_root_fds = inventory_images(args.image_dir)

            if not records:
                raise RuntimeError("No PDFs found")

            log(
                f"[NOTE] PDFs={len(records)} "
                f"duplicates={sum('duplicateOf' in r for r in records)} "
                f"looseImages={len(loose_images)}"
            )

        with measured_stage("B", timings):
            extract_stage(
                records,
                state,
                sidecars,
                args.ocr,
                plan_policy,
                seed_sidecars=args.seed_pdf_text_dir,
            )

            counters["estimatedBornDigitalChunks"] = sum(
                record.get("estimatedChunks", 0)
                for record in records
            )

            counters["selectedVisualCandidates"] = sum(
                len(record.get("figures", []))
                for record in records
            ) + len(loose_images)

            counters["scanCandidates"] = sum(
                len(record.get("scans", []))
                for record in records
            )

        with measured_stage("C", timings):
            text_rows = text_stage(
                records, state, args, sidecars
            )

        with measured_stage("E", timings):
            vision_stage(records, state, args, scratch, counters)
            vision_stage_loose(loose_images, img_root_fds, state, args, counters)

            owners, visual = export_visual(
                records, state, args.out, loose_images=loose_images
            )

            if owners:
                invoke_pack(
                    args,
                    "pack-vecs",
                    "--fvecs",
                    prefix + ".vis.fvecs",
                    "--docs-tsv",
                    prefix + ".vis.tsv",
                    "--vis-digests",
                    prefix + ".vis.sha256",
                    "--fmt",
                    "int8",
                    "--out",
                    prefix + ".vis",
                )

        with measured_stage("D", timings):
            changed = 0
            loose_ocr_rows = []
            extra_ocr_tsv = None

            if args.ocr:
                changed = ocr_stage(
                    records,
                    state,
                    args,
                    scratch,
                    sidecars,
                    counters,
                )
                loose_ocr_rows = ocr_stage_loose(
                    loose_images,
                    img_root_fds,
                    state,
                    args,
                    sidecars,
                    counters,
                )
                if loose_ocr_rows:
                    extra_ocr_tsv = Path(prefix + ".img-ocr.tsv")
                    ocr_payload = "".join(
                        f"{sha}\t{tsha}\t{src}\n"
                        for sha, tsha, src in loose_ocr_rows
                    ).encode("utf-8")
                    atomic_bytes(extra_ocr_tsv, ocr_payload)

            counters["ocrChangedPdfs"] = changed
            counters["ocrLooseImages"] = len(loose_ocr_rows)

        with measured_stage("C-prime", timings):
            if args.ocr and (changed or loose_ocr_rows or not text_rows):
                text_rows = text_stage(
                    records,
                    state,
                    args,
                    sidecars,
                    delta=True,
                    extra_ocr_tsv=extra_ocr_tsv,
                )

        if not text_rows:
            ledger = final_ledger(
                records, args, counters, timings, visual, None, None,
                loose_images=loose_images,
            )
            atomic_json(Path(prefix + ".v22ledger.json"), ledger)
            raise RuntimeError("No searchable text index can be published")

        calibration = None
        calibration_error = None

        with measured_stage("F", timings):
            for record in records:
                if record.get("extracted"):
                    check_source(record)
            for rec in loose_images:
                if rec.get("embedded"):
                    check_loose_image(rec, img_root_fds)

            if sha_file(args.text_model) != args.text_file_sha:
                raise RuntimeError("Text model changed during ingestion")

            if sha_file(args.vision_model) != VISION_SHA:
                raise RuntimeError("Vision model changed during ingestion")

            if owners:
                try:
                    calibration = calibrate(args, records, owners)
                except RuntimeError as error:
                    if "Calibration requires" not in str(error):
                        raise
                    calibration_error = str(error)

            pin = publish(
                args,
                calibration["tau"] if calibration else None,
            )

            manifest = b"".join(
                manifest_row(record) for record in text_rows
            )

            text_rows[-1]["receipt"] = {
                "plan": manifest_identity(args, manifest),
                "pin": pin,
            }

            state.save(text_rows[-1])

        ledger = final_ledger(
            records,
            args,
            counters,
            timings,
            visual,
            calibration,
            pin,
            loose_images=loose_images,
        )

        if calibration_error:
            ledger["calibrationError"] = calibration_error

        atomic_json(Path(prefix + ".v22ledger.json"), ledger)

        log(f"[PASS] bundleHash={pin}")
        log(
            "[NOTE] PDF accounting=" +
            json.dumps(ledger["counts"], sort_keys=True)
        )
        log(f"[NOTE] sampledPeakRSS={RSS_PEAK / MIB:.1f} MiB")

        if calibration_error:
            log("[WARNING] " + calibration_error)
            log("[WARNING] Published verified text-only bundle")
            return 2

        issues = (
            sum(len(record["issues"]) for record in records)
            + sum(len(rec["issues"]) for rec in loose_images)
        )

        if issues:
            log(f"[WARNING] Recoverable page issues={issues}")
            return 2

        return 0

    finally:
        STOP_MONITOR.set()
        monitor.join(timeout=2)

        try:
            if state is not None:
                state.close()
        finally:
            for rfd in img_root_fds.values():
                os.close(rfd)
            if ROOT_FD >= 0:
                os.close(ROOT_FD)
                ROOT_FD = -1
            os.close(lock_fd)


def interrupt_handler(signum, frame):
    del frame
    raise KeyboardInterrupt(f"Signal {signum}")


def main():
    if len(sys.argv) == 5 and sys.argv[1] == "--internal-worker":
        worker_main(
            sys.argv[2],
            int(sys.argv[3]),
            sys.argv[4],
        )
        return 0

    signal.signal(signal.SIGTERM, interrupt_handler)
    signal.signal(signal.SIGINT, interrupt_handler)

    try:
        args = parse_args()
        return run(args)

    except KeyboardInterrupt:
        log("[WARNING] Interrupted. Committed cache entries are retained.")
        return 130

    except (
        OSError,
        RuntimeError,
        ValueError,
        sqlite3.Error,
        http.client.HTTPException,
        MemoryError,
    ) as error:
        log("[FAIL] " + str(error))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
