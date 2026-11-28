"""
Run the odds recorder + team-news bettor on a Google Cloud VM (London) instead of the laptop.

The laptop goes to sleep and Windows Update restarts it, so the recorder misses tosses
(Australia v England, 18 Nov 2026: offline 18:34 -> 10:10). A small always-on VM fixes that.
This script, run on the laptop, does every step through the Google Cloud CLI:

    py scripts/cloud_deploy.py create             # enable Compute Engine, create the VM
    py scripts/cloud_deploy.py push --first-run   # code + data + credentials + betting state
    py scripts/cloud_deploy.py setup              # Python 3.14 (uv), packages, systemd service
    py scripts/cloud_deploy.py check              # Betfair login + ESPN XIs from the VM
    py scripts/cloud_deploy.py start              # start the service (and on every boot)
    py scripts/cloud_deploy.py status | logs      # service state / recorder log tail (logs --inplay: in-play bettor)
    py scripts/cloud_deploy.py pull               # VM's ledger, decisions, odds DB -> laptop
    py scripts/cloud_deploy.py push-models        # after a refit / import: ratings + models -> VM, restart

ONE WRITER: once the VM runs the bettor it owns data/betting (ledger, decisions log, odds DB,
period registry). `push --first-run` copies the laptop's betting state up once; after that only
`pull` moves it, VM -> laptop, and the laptop's recorder + settlement tasks must stay disabled.
Start new betting periods on the VM (cloud_deploy.py run "scripts/start_betting_period.py ...").

Settings come from the environment (defaults in brackets):
    GCP_PROJECT [gcloud's configured project], GCP_ZONE [europe-west2-b],
    GCP_VM [cricket-recorder], GCP_MACHINE [e2-medium: 2 vCPU, 4 GB], GCLOUD [auto-detected]
"""
import argparse
import glob
import io
import os
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZONE = os.environ.get("GCP_ZONE", "europe-west2-b")
VM = os.environ.get("GCP_VM", "cricket-recorder")
MACHINE = os.environ.get("GCP_MACHINE", "e2-medium")
REMOTE_DIR = "cricket"  # in the VM user's home
SERVICE = "cricket-recorder"
INPLAY_SERVICE = "cricket-inplay"   # in-play blend paper bettor (scripts/run_inplay_bettor.py)
SERVICES = (SERVICE, INPLAY_SERVICE)
FORMATS = ("t20", "od", "hnd", "t20w", "odw", "hndw")

# Exactly what the recorder + bettor read (traced 2026-11-19 by recording file opens over every
# code path they use). Deliveries parquets are included for the historical-squad fallback.
DATA_PATTERNS = (
    [f"data/processed/{f}_{stem}" for f in FORMATS for stem in (
        "xgb_models.pkl", "elo_ratings.parquet", "player_elo_ratings.parquet", "match_metadata.parquet",
        "venue_features.parquet", "venue_lookup.parquet", "team_venue_dist.parquet", "cricket_data.parquet")]
    + [f"data/processed/_{f}_bowler_volume.parquet" for f in FORMATS]
    + ["data/processed/empirical_dls_*.parquet", "data/processed/player_meta.csv", "data/reference/*.json",
       "data/processed/inplay_blend_t20.json", "data/raw/cricsheet_register/people.csv"]
)
CODE_PATTERNS = ["src/**/*.py", "scripts/run_odds_recorder.py", "scripts/run_inplay_bettor.py",
                 "scripts/start_betting_period.py",
                 "scripts/reconcile_legacy_bets.py", "scripts/predicted_xi_backtest.py", "requirements.txt"]
BETTING_STATE = ["data/betting/bet_log.csv", "data/betting/match_time_decisions.csv",
                 "data/betting/exotic_bet_log.csv", "data/betting/periods"]
PULL_DBS = ("odds_history.db", "inplay_history.db")              # SQLite, copied via .backup
PULL_FILES = ("bet_log.csv", "match_time_decisions.csv", "inplay_bet_log.csv", "periods")

SERVICE_UNIT = """[Unit]
Description=Cricket odds recorder + team-news paper bettor
After=network-online.target
Wants=network-online.target

[Service]
User={user}
WorkingDirectory={home}/{remote}
ExecStart={home}/{remote}/.venv/bin/python -u scripts/run_odds_recorder.py --log-to-file
Restart=always
RestartSec=30
Environment=PYTHONUNBUFFERED=1
Environment=OPENBLAS_NUM_THREADS=1

[Install]
WantedBy=multi-user.target
"""

INPLAY_UNIT = SERVICE_UNIT.replace(
    "Description=Cricket odds recorder + team-news paper bettor",
    "Description=Cricket in-play blend paper bettor (men's T20)").replace(
    "scripts/run_odds_recorder.py --log-to-file", "scripts/run_inplay_bettor.py --log-to-file")

SETUP_SCRIPT = r"""
set -euo pipefail
cd ~/{remote}
sudo apt-get update -qq && sudo apt-get install -y -qq curl ca-certificates sqlite3 > /dev/null
if ! command -v uv > /dev/null && [ ! -x ~/.local/bin/uv ]; then curl -LsSf https://astral.sh/uv/install.sh | sh; fi
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.14
[ -d .venv ] || uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -r requirements.txt
mkdir -p logs
chmod 600 credentials.env 2>/dev/null || true
cat > /tmp/{service}.service <<'UNIT'
{unit}
UNIT
sudo mv /tmp/{service}.service /etc/systemd/system/{service}.service
cat > /tmp/{service2}.service <<'UNIT'
{unit2}
UNIT
sudo mv /tmp/{service2}.service /etc/systemd/system/{service2}.service
sudo systemctl daemon-reload
sudo systemctl enable {service} {service2}
echo "setup done: $(.venv/bin/python --version)"
"""

CHECK_SCRIPT = r"""
cd ~/{remote}
.venv/bin/python - <<'PY'
import sys; sys.path.insert(0, ".")
from src.betting.betfair_client import BetfairClient
from src.betting.live_scorecard import ESPNCricInfoScraper as S
bf = BetfairClient(); ev = bf.get_upcoming_cricket_events(hours_ahead=24)
print(f"BETFAIR OK: {len(ev)} cricket events in the next 24h")
games = S.list_live_games(include_upcoming=True)
print(f"ESPN OK: {len(games)} games listed")
for g in games[:6]:
    s = S(); s.connect(g["event_id"], league_id=g["league_id"])
    print(f"  {g['state']:<4} {g['team_a']} v {g['team_b']}: rosters {[len(v) for v in s.get_lineups().values()]}, squads {[len(v) for v in s.get_squads().values()]}")
PY
"""


def gcloud_bin():
    for cand in (os.environ.get("GCLOUD"), shutil.which("gcloud"),
                 os.path.expandvars(r"%LOCALAPPDATA%\Google\CloudSDK\google-cloud-sdk\bin\gcloud.cmd")):
        if cand and Path(cand).exists():
            return cand
    sys.exit("Google Cloud CLI not found: set GCLOUD to the path of gcloud(.cmd).")


def gcloud(*args, capture=False, check=True):
    cmd = [gcloud_bin(), *args, "--quiet"]
    project = os.environ.get("GCP_PROJECT")
    if project:
        cmd += ["--project", project]
    # On Windows gcloud uses PuTTY (plink/pscp), which ignores --strict-host-key-checking and
    # asks once per new host whether to trust its key: answer "y" on stdin (nothing else reads it).
    r = subprocess.run(cmd, capture_output=capture, text=True, input="y\n")
    if check and r.returncode != 0:
        sys.exit(f"gcloud {' '.join(args[:3])} failed (exit {r.returncode}){': ' + r.stderr if capture else ''}")
    return r


def ssh(command, check=True):
    return gcloud("compute", "ssh", VM, "--zone", ZONE, "--strict-host-key-checking=no", "--command", command, check=check)


def _remote_path(remote):
    # PuTTY's pscp doesn't expand "~"; relative paths are already relative to the home dir.
    return remote[2:] if remote.startswith("~/") else remote


def scp_up(local, remote):
    gcloud("compute", "scp", "--zone", ZONE, "--strict-host-key-checking=no", str(local), f"{VM}:{_remote_path(remote)}")


def scp_down(remote, local):
    gcloud("compute", "scp", "--zone", ZONE, "--strict-host-key-checking=no", f"{VM}:{_remote_path(remote)}", str(local))


def run_script(text, name):
    """Run a multi-line bash script on the VM. gcloud on Windows is a .cmd batch file, and
    cmd.exe cannot pass a multi-line --command through, so the script is uploaded as a file
    (LF line endings) and run with bash."""
    tmp = Path(tempfile.mkdtemp()) / name
    tmp.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))
    scp_up(tmp, name)
    return ssh(f"bash {name}; rc=$?; rm -f {name}; exit $rc")


def make_tar(paths, extra=None):
    """Tar (gz) of project-relative paths/globs; `extra` = {arcname: bytes}."""
    tmp = Path(tempfile.mkdtemp()) / "bundle.tar.gz"
    added = 0
    with tarfile.open(tmp, "w:gz") as tar:
        for pattern in paths:
            for p in sorted(glob.glob(str(ROOT / pattern), recursive=True)):
                if "__pycache__" in p:
                    continue
                tar.add(p, arcname=str(Path(p).relative_to(ROOT)).replace("\\", "/"))
                added += 1
        for name, data in (extra or {}).items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            tar.addfile(info, io.BytesIO(data))
            added += 1
    print(f"  bundled {added} paths ({tmp.stat().st_size / 1e6:.1f} MB)")
    return tmp


def odds_db_snapshot():
    """Consistent copy of the (live, WAL-mode) odds DB via SQLite's backup API."""
    src = ROOT / "data/betting/odds_history.db"
    if not src.exists():
        return {}
    tmp = Path(tempfile.mkdtemp()) / "odds_history.db"
    with sqlite3.connect(f"file:{src.as_posix()}?mode=ro", uri=True) as s, sqlite3.connect(tmp) as d:
        s.backup(d)
    return {"data/betting/odds_history.db": tmp.read_bytes()}


def push_bundle(paths, extra=None, label="bundle"):
    tar = make_tar(paths, extra)
    scp_up(tar, f"~/{label}.tar.gz")
    ssh(f"mkdir -p ~/{REMOTE_DIR} && tar -xzf ~/{label}.tar.gz -C ~/{REMOTE_DIR} && rm ~/{label}.tar.gz")


def cmd_create(_):
    gcloud("services", "enable", "compute.googleapis.com")
    exists = gcloud("compute", "instances", "describe", VM, "--zone", ZONE, capture=True, check=False)
    if exists.returncode == 0:
        print(f"VM {VM} already exists in {ZONE}.")
        return
    gcloud("compute", "instances", "create", VM, "--zone", ZONE, "--machine-type", MACHINE,
           "--image-family", "debian-12", "--image-project", "debian-cloud",
           "--boot-disk-size", "20GB", "--boot-disk-type", "pd-balanced")
    print(f"Created {VM} ({MACHINE}) in {ZONE}.")


def cmd_push(args):
    print("Code + data ...")
    extra = {}
    paths = CODE_PATTERNS + DATA_PATTERNS
    if args.first_run:
        print("  + betting state (ledger, decisions, periods, odds DB) -- the VM becomes its only writer")
        paths += BETTING_STATE
        extra.update(odds_db_snapshot())
    push_bundle(paths, extra, "deploy")
    creds = ROOT / "credentials.env"
    if creds.exists():
        print("Credentials ...")
        scp_up(creds, f"~/{REMOTE_DIR}/credentials.env")
        ssh(f"chmod 600 ~/{REMOTE_DIR}/credentials.env")


def remote_user_home():
    r = gcloud("compute", "ssh", VM, "--zone", ZONE, "--strict-host-key-checking=no",
               "--command", "echo $USER $HOME", capture=True)
    user, home = r.stdout.strip().splitlines()[-1].split()
    return user, home


def cmd_setup(_):
    user, home = remote_user_home()
    unit = SERVICE_UNIT.format(user=user, home=home, remote=REMOTE_DIR)
    unit2 = INPLAY_UNIT.format(user=user, home=home, remote=REMOTE_DIR)
    run_script(SETUP_SCRIPT.format(remote=REMOTE_DIR, service=SERVICE, unit=unit,
                                   service2=INPLAY_SERVICE, unit2=unit2), "setup.sh")


def cmd_check(_):
    # .replace, not .format: the embedded Python uses braces of its own.
    run_script(CHECK_SCRIPT.replace("{remote}", REMOTE_DIR), "check.sh")


def _services(args):
    which = getattr(args, "service", None) or "all"
    return SERVICES if which == "all" else ({"recorder": SERVICE, "inplay": INPLAY_SERVICE}[which],)


def cmd_service(action):
    def run(args):
        names = " ".join(_services(args))
        ssh(f"sudo systemctl {action} {names} && systemctl --no-pager --lines=0 status {names} | grep -E 'service|Active'")
    return run


def cmd_status(_):
    ssh(f"for s in {' '.join(SERVICES)}; do systemctl --no-pager status $s | head -6; done; free -m | head -2",
        check=False)


def cmd_logs(args):
    log = "inplay_bettor.log" if args.inplay else "odds_recorder.log"
    ssh(f"tail -n {args.lines} ~/{REMOTE_DIR}/logs/{log}", check=False)


def cmd_pull(_):
    """VM's betting state -> laptop (read-only mirror for the dashboard)."""
    remote_tar = "~/pull.tar.gz"
    dbs = " && ".join(f"([ ! -f data/betting/{db} ] || sqlite3 data/betting/{db} '.backup /tmp/pull/data/betting/{db}')"
                      for db in PULL_DBS)
    files = " && ".join(f"(cp -r data/betting/{f} /tmp/pull/data/betting/ 2>/dev/null || true)" for f in PULL_FILES)
    ssh(f"cd ~/{REMOTE_DIR} && rm -rf /tmp/pull && mkdir -p /tmp/pull/data/betting && {dbs} && {files} && "
        f"tar -czf {remote_tar} -C /tmp/pull data && rm -rf /tmp/pull")
    local = Path(tempfile.mkdtemp()) / "pull.tar.gz"
    scp_down(remote_tar, local)
    ssh(f"rm -f {remote_tar}", check=False)
    # The pulled DB is a self-contained snapshot. Stale WAL/SHM files beside the local copy
    # belong to the OLD database and SQLite could replay them onto the new one: remove first.
    for db in PULL_DBS:
        for suffix in ("-wal", "-shm"):
            stale = ROOT / f"data/betting/{db}{suffix}"
            try:
                stale.unlink(missing_ok=True)
            except PermissionError:
                sys.exit(f"{stale} is in use (is the Flask app or a local recorder running?) -- close it and pull again.")
    with tarfile.open(local) as tar:
        tar.extractall(ROOT, filter="data")
    print(f"Pulled the VM's betting state into {ROOT / 'data/betting'}")


PUSH_MANIFEST = ROOT / "data/processed/.cloud_push_manifest.json"
TOSS_GUARD_MIN = 60.0  # never restart the VM's bettor this close to an eligible start


def _data_manifest():
    out = {}
    for pattern in DATA_PATTERNS:
        for p in sorted(glob.glob(str(ROOT / pattern))):
            st = os.stat(p)
            out[str(Path(p).relative_to(ROOT)).replace("\\", "/")] = [st.st_size, int(st.st_mtime)]
    return out


def cmd_push_models(args):
    """Ratings + models -> VM, then restart the service. With --if-changed (the daily task):
    skip when nothing changed since the last push, and never restart while an eligible
    fixture is within TOSS_GUARD_MIN minutes of its start (checked on the laptop's pulled
    copy of the VM's odds DB) -- the next run retries."""
    import json

    manifest = _data_manifest()
    if args.if_changed:
        try:
            last = json.loads(PUSH_MANIFEST.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            last = None
        if last == manifest:
            print("Ratings + models unchanged since the last push -- nothing to do.")
            return
        sys.path.insert(0, str(ROOT))
        from src.betting.match_time_scanner import upcoming_eligible

        soon = [f for f in upcoming_eligible(hours=TOSS_GUARD_MIN / 60.0)
                if 0 < f["minutes_to_start"] <= TOSS_GUARD_MIN and not f.get("decision")]
        if soon:
            print(f"Deferred: {soon[0]['match']} starts in {soon[0]['minutes_to_start']:.0f} min "
                  f"(no restart within {TOSS_GUARD_MIN:.0f} min of a start). Next run retries.")
            return
    print("Ratings + models -> VM ...")
    push_bundle(DATA_PATTERNS, None, "models")
    ssh(f"sudo systemctl restart {' '.join(SERVICES)}")
    PUSH_MANIFEST.write_text(json.dumps(manifest), encoding="utf-8")
    print("Restarted the service on the new data.")


def cmd_run(args):
    ssh(f"cd ~/{REMOTE_DIR} && .venv/bin/python {args.script}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("create").set_defaults(fn=cmd_create)
    p = sub.add_parser("push")
    p.add_argument("--first-run", action="store_true", help="Also copy the laptop's betting state up (once)")
    p.set_defaults(fn=cmd_push)
    sub.add_parser("setup").set_defaults(fn=cmd_setup)
    sub.add_parser("check").set_defaults(fn=cmd_check)
    for action in ("start", "stop", "restart"):
        p = sub.add_parser(action)
        p.add_argument("--service", choices=("all", "recorder", "inplay"), default="all")
        p.set_defaults(fn=cmd_service(action))
    sub.add_parser("status").set_defaults(fn=cmd_status)
    p = sub.add_parser("logs")
    p.add_argument("--lines", type=int, default=30)
    p.add_argument("--inplay", action="store_true", help="Tail the in-play bettor's log instead")
    p.set_defaults(fn=cmd_logs)
    sub.add_parser("pull").set_defaults(fn=cmd_pull)
    p = sub.add_parser("push-models")
    p.add_argument("--if-changed", action="store_true",
                   help="Skip if unchanged since the last push; never restart near an eligible start")
    p.set_defaults(fn=cmd_push_models)
    p = sub.add_parser("run", help='Run a project script on the VM, e.g. run "scripts/start_betting_period.py --list"')
    p.add_argument("script")
    p.set_defaults(fn=cmd_run)
    args = ap.parse_args()
    os.chdir(ROOT)
    args.fn(args)


if __name__ == "__main__":
    main()
