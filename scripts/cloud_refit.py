"""
Run model refits on a temporary, hourly-billed Google Cloud machine instead of the laptop.

The laptop (7.7 GB) can't free the 4 GB a refit needs while desktop apps are open, and the od
refit ran 12+ hours there before a Windows Update restart killed it. This rents an
8 vCPU / 32 GB VM, runs the SAME driver the laptop would (scripts/refit_formats.py: refit +
locked-baseline gates + promote only on a pass + import_state bookkeeping), brings back every
file it changed, then deletes the VM so billing stops.

    py scripts/cloud_refit.py create                  # e2-standard-8 in London
    py scripts/cloud_refit.py push                    # code + raw YAMLs + processed data + refit state
    py scripts/cloud_refit.py setup                   # Python 3.14 + packages
    py scripts/cloud_refit.py start t20w odw od       # runs detached on the VM
    py scripts/cloud_refit.py status                  # progress (log tail) + whether it's still running
    py scripts/cloud_refit.py fetch                   # changed models/ratings/state -> laptop
    py scripts/cloud_refit.py delete                  # delete the VM (stops billing)

Keep the laptop's CricsheetGameImporter task disabled between `push` and `fetch`: the VM works on
a copy of data/processed, and a laptop import in between would be overwritten by `fetch`.
After `fetch`, the laptop's TheInsideEdge_Cloud_Push_Models task sends promoted models to the
recorder VM on its next run.
"""
import argparse
import os
import sys
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("GCP_VM", "cricket-refit")
import cloud_deploy as cd  # noqa: E402  (shares the gcloud / ssh / scp plumbing, VM name above)

MACHINE = os.environ.get("GCP_REFIT_MACHINE", "e2-standard-8")
REMOTE = "refit"
CODE = ["src/**/*.py", "scripts/*.py", "tests/*.py", "requirements.txt"]
STATE = ["data/betting/import_state.json", "data/betting/import_log.csv", "data/betting/refit_log.jsonl",
         "data/reference/*.json"]
SKIP_PARTS = ("model_backups", "candidates", "_bak", ".pre_", "pre_phase", "pre_stretch", "pre_pooling",
              "pre_hndelo", "_icc_delivery_outcome_model", "betfair historical", "_staging")

SETUP = r"""
set -euo pipefail
cd ~/refit
sudo apt-get update -qq && sudo apt-get install -y -qq curl ca-certificates > /dev/null
if [ ! -x ~/.local/bin/uv ]; then curl -LsSf https://astral.sh/uv/install.sh | sh; fi
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.14
[ -d .venv ] || uv venv --python 3.14 .venv
uv pip install --python .venv/bin/python -r requirements.txt
mkdir -p logs
echo "setup done: $(.venv/bin/python --version), $(nproc) vCPU, $(free -g | awk '/Mem:/ {print $2}') GB"
"""


def _bundle():
    """Code + raw Cricsheet YAMLs + processed data (minus backups/candidates/large ICC models) + state."""
    tmp = Path(tempfile.mkdtemp()) / "refit.tar.gz"
    n = 0
    with tarfile.open(tmp, "w:gz", compresslevel=6) as tar:
        def add(p):
            nonlocal n
            rel = str(Path(p).relative_to(ROOT)).replace("\\", "/")
            if "__pycache__" in rel or any(s in rel for s in SKIP_PARTS):
                return
            tar.add(p, arcname=rel)
            n += 1
        import glob
        for pattern in CODE + STATE:
            for p in glob.glob(str(ROOT / pattern), recursive=True):
                add(p)
        for top in ("data/raw", "data/processed"):
            for dirpath, dirnames, filenames in os.walk(ROOT / top):
                dirnames[:] = [d for d in dirnames if not any(s in d for s in SKIP_PARTS)]
                for f in filenames:
                    add(os.path.join(dirpath, f))
    print(f"  bundled {n:,} files ({tmp.stat().st_size / 1e6:.0f} MB)")
    return tmp


def cmd_create(_):
    cd.gcloud("services", "enable", "compute.googleapis.com")
    if cd.gcloud("compute", "instances", "describe", cd.VM, "--zone", cd.ZONE, capture=True, check=False).returncode == 0:
        print(f"VM {cd.VM} already exists.")
        return
    cd.gcloud("compute", "instances", "create", cd.VM, "--zone", cd.ZONE, "--machine-type", MACHINE,
              "--image-family", "debian-12", "--image-project", "debian-cloud",
              "--boot-disk-size", "60GB", "--boot-disk-type", "pd-balanced")
    print(f"Created {cd.VM} ({MACHINE}) in {cd.ZONE} -- billed hourly until `delete`.")


def cmd_push(_):
    tar = _bundle()
    cd.scp_up(tar, "refit.tar.gz")
    cd.ssh(f"mkdir -p ~/{REMOTE} && tar -xzf ~/refit.tar.gz -C ~/{REMOTE} && rm ~/refit.tar.gz && "
           f"du -sh ~/{REMOTE}/data/raw ~/{REMOTE}/data/processed")


def cmd_setup(_):
    cd.run_script(SETUP, "refit_setup.sh")


def cmd_start(args):
    fmts = " ".join(args.formats)
    # Marker first: `fetch` brings back everything modified after it. setsid + nohup so the run
    # survives this SSH session ending.
    cd.ssh(f"cd ~/{REMOTE} && touch .refit_marker && "
           f"setsid nohup .venv/bin/python -u scripts/refit_formats.py {fmts} > logs/refit_cloud.log 2>&1 < /dev/null & "
           f"sleep 2; pgrep -af refit_formats.py | head -2")


def cmd_job(args):
    """Run any project script on the refit VM in the background (survives the SSH session),
    resetting the fetch marker first so `fetch` brings back exactly what the job writes.
    Log: logs/cloud_job.log (`status --job`)."""
    cd.ssh(f"cd ~/{REMOTE} && touch .refit_marker && "
           f"setsid nohup .venv/bin/python -u {args.script} > logs/cloud_job.log 2>&1 < /dev/null & "
           f"sleep 2; pgrep -af '{args.script.split()[0]}' | head -2")


def cmd_status(args):
    if getattr(args, "job", False):
        cd.ssh(f"cd ~/{REMOTE} && (pgrep -f '[.]venv/bin/python -u scripts/' > /dev/null && echo RUNNING || echo FINISHED) && "
               f"tail -n {args.lines} logs/cloud_job.log; uptime; free -g | head -2", check=False)
        return
    cd.ssh(f"cd ~/{REMOTE} && (pgrep -f refit_formats.py > /dev/null && echo RUNNING || echo FINISHED) && "
           f"grep -E 'REFIT \\+ GATE|PROMOT|GATE|FAIL|Error|Done:|\\] \\[' logs/refit_cloud.log | tail -n {args.lines}; "
           f"tail -n 3 logs/refit_cloud.log; uptime", check=False)


def cmd_fetch(_):
    """Every file the run created or changed (promoted models, backups of the replaced ones,
    candidates of any gate failures, rebuilt features/ratings, import_state, refit_log) -> laptop."""
    cd.ssh(f"cd ~/{REMOTE} && find data logs -type f -newer .refit_marker -not -path '*/__pycache__/*' > /tmp/changed.txt && "
           f"wc -l < /tmp/changed.txt && tar -czf ~/refit_results.tar.gz -T /tmp/changed.txt")
    local = Path(tempfile.mkdtemp()) / "refit_results.tar.gz"
    cd.scp_down("refit_results.tar.gz", local)
    with tarfile.open(local) as tar:
        names = tar.getnames()
        logs = [m for m in tar.getmembers() if m.name.startswith("logs/")]
        for m in logs:  # keep the VM's log under its own name, never over the laptop's logs
            m.name = m.name.replace("logs/", "logs/cloud_refit_", 1)
        tar.extractall(ROOT, filter="data")
    print(f"Fetched {len(names)} changed files into {ROOT}:")
    for n in sorted(names)[:40]:
        print("  ", n)


def cmd_delete(_):
    cd.gcloud("compute", "instances", "delete", cd.VM, "--zone", cd.ZONE)
    print(f"Deleted {cd.VM}; billing for it has stopped.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name, fn in (("create", cmd_create), ("push", cmd_push), ("setup", cmd_setup),
                     ("fetch", cmd_fetch), ("delete", cmd_delete)):
        sub.add_parser(name).set_defaults(fn=fn)
    p = sub.add_parser("start")
    p.add_argument("formats", nargs="+")
    p.set_defaults(fn=cmd_start)
    p = sub.add_parser("status")
    p.add_argument("--lines", type=int, default=12)
    p.add_argument("--job", action="store_true", help="Status of a `job` run instead of a refit")
    p.set_defaults(fn=cmd_status)
    p = sub.add_parser("job", help='Run a script in the background, e.g. job "scripts/train_first_innings_win.py --formats t20"')
    p.add_argument("script")
    p.set_defaults(fn=cmd_job)
    args = ap.parse_args()
    os.chdir(ROOT)
    args.fn(args)


if __name__ == "__main__":
    main()
