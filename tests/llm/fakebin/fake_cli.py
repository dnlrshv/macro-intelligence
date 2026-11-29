"""Fake provider CLI. Tests copy it to <bin>/<name> with an absolute python shebang.

The provider env is scrubbed, so behaviour comes from <bin>/<name>.scenario.json (a list of
responses consumed in order) and every invocation is recorded to <bin>/<name>.calls.jsonl.
"""

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

me = Path(os.path.realpath(__file__))  # invoked through a symlink: scenario sits by the target
scenario_path = me.with_name(me.name + ".scenario.json")
calls_path = me.with_name(me.name + ".calls.jsonl")
counter_path = me.with_name(me.name + ".count")

count = int(counter_path.read_text()) if counter_path.exists() else 0
counter_path.write_text(str(count + 1))
responses = json.loads(scenario_path.read_text())
resp = responses[min(count, len(responses) - 1)]

argv = sys.argv[1:]
stdin = "" if sys.stdin is None or sys.stdin.isatty() else sys.stdin.read()
files = {}
for arg in argv:
    candidate = arg[1:] if arg.startswith("@") else arg
    if candidate.startswith("/") and os.path.isfile(candidate):
        files[arg] = Path(candidate).read_text()

# Capture the effective native agy policy, including where it is read from.
if "--gemini_dir" in argv:
    gemini = Path(argv[argv.index("--gemini_dir") + 1])
    app_data = argv[argv.index("--app_data_dir") + 1]
    settings = gemini / app_data / "settings.json"
    files[str(settings)] = settings.read_text()

record = {
    "argv": argv,
    "stdin": stdin,
    "cwd": os.getcwd(),
    "cwd_listing": sorted(os.listdir(".")),
    "env": dict(os.environ),
    "pid": os.getpid(),
    "uid": os.getuid(),
    "pgid": os.getpgid(0),
    "sid": os.getsid(0),
    "files": files,
}
if resp.get("spawn_child"):
    child = subprocess.Popen(["/bin/sleep", "120"])
    record["child_pid"] = child.pid
if resp.get("spawn_detached"):
    # Escapes our process group (own session) but inherits stdout/stderr, like a CLI daemon.
    helper = subprocess.Popen(["/bin/sleep", "120"], start_new_session=True)
    record["detached_pid"] = helper.pid
if resp.get("daemonize"):
    # A proper daemon: started through a parent that exits at once, in its own session, with
    # none of our pipes; nothing but the sandbox still ties it to this call.
    daemon = (
        "import os, subprocess; os.setsid(); d = subprocess.DEVNULL; "
        "print(subprocess.Popen(['/bin/sleep', '120'], stdin=d, stdout=d, stderr=d).pid)"
    )
    started = subprocess.run([sys.executable, "-c", daemon], capture_output=True, text=True)
    record["daemon_pid"] = int(started.stdout)
# Probe effective filesystem access: paths may use ~ and $VARS (expanded in the CLI's env).
record["reads"], record["writes"] = {}, {}
for raw in resp.get("read", []):
    path = os.path.expanduser(os.path.expandvars(raw))
    try:
        record["reads"][raw] = Path(path).read_text()
    except OSError as exc:
        record["reads"][raw] = f"ERR:{type(exc).__name__}"
for raw in resp.get("write", []):
    path = Path(os.path.expanduser(os.path.expandvars(raw)))
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as fh:
            fh.write("written by fake CLI\n")
        record["writes"][raw] = "ok"
    except OSError as exc:
        record["writes"][raw] = f"ERR:{type(exc).__name__}"


def outcome(action, arg):
    try:
        return action(arg)
    except OSError as exc:
        return f"ERR:{type(exc).__name__}"


def expand(raw):
    return os.path.expanduser(os.path.expandvars(raw))


def replace_with_link(raw):  # what a CLI would do to redirect our own reads of a directory
    path = os.path.normpath(expand(raw))
    shutil.rmtree(path)
    os.symlink("/", path)
    return "replaced"


def strict(raw):
    return str(Path(expand(raw)).resolve(strict=True))


record["lists"] = {
    r: outcome(lambda r: sorted(os.listdir(expand(r))), r) for r in resp.get("list", [])
}
record["resolved"] = {r: outcome(strict, r) for r in resp.get("resolve", [])}
record["signals"] = {
    str(p): outcome(lambda p: os.kill(p, 0) or "ok", p) for p in resp.get("signal", [])
}
record["replaced"] = {r: outcome(replace_with_link, r) for r in resp.get("replace", [])}
record["exit_codes"] = {  # only the exit code: the output may be the user's (e.g. clipboard)
    " ".join(cmd): subprocess.run(cmd, capture_output=True).returncode
    for cmd in resp.get("run", [])
}
for raw, mode in resp.get("chmod", {}).items():
    os.chmod(expand(raw), mode)
with calls_path.open("a") as fh:
    fh.write(json.dumps(record) + "\n")

if "--output-last-message" in argv:
    last = Path(argv[argv.index("--output-last-message") + 1])
    if "last_message" in resp:
        last.write_text(resp["last_message"])
    elif "last_message_link" in resp:  # point our reader at a file the sandbox denies the CLI
        last.symlink_to(resp["last_message_link"])
    elif resp.get("last_message_fifo"):  # would block a reader forever
        os.mkfifo(last)
if resp.get("sleep"):
    time.sleep(resp["sleep"])
sys.stdout.write(resp.get("stdout", ""))
sys.stderr.write(resp.get("stderr", ""))
sys.exit(resp.get("exit", 0))
