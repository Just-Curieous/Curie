"""Run GPU-group parity tasks in a Daytona GPU sandbox (see harbor_parity/README.md).

    python harbor_parity/daytona/launch.py --iteration 1 --max-duration 4 --out <dir> <task id or id file>
    python harbor_parity/daytona/launch.py --attach <sandbox id> --out <dir>   # resume polling

Creates an ephemeral sandbox with one RTX 4090 (8 vCPU / 32 GB / 100 GB) from ./Dockerfile,
uploads `git archive <commit> benchmark/exp_bench` and the two env files, and starts run.sh,
which builds upstream's image and runs `run_parity.py run --workers 1 --sandbox-gpus 1
--max-duration <hours>`: one task at a time, as Harbor runs one trial per Daytona sandbox (the
parity runs passed one task per sandbox and 4 hours). It polls, copies the outputs
to --out every --sync-minutes and at the end, then deletes the sandbox (the TTL is a backstop:
an ephemeral sandbox is deleted with everything in it). Needs DAYTONA_API_KEY and
`pip install daytona` (tested with 0.238.0).
"""
import argparse
import io
import subprocess
import sys
import tarfile
import time
from pathlib import Path

from daytona import CreateSandboxFromImageParams, Daytona, GpuType, Image, Resources

HERE = Path(__file__).resolve().parent
EXP_BENCH_DIR = HERE.parent.parent
REMOTE = "/root/Curie/benchmark/exp_bench"
COLLECT = (f"cd {REMOTE} && find workspace -maxdepth 2 \\( -name reproduce_exp_bench.sh -o -name '*eval_gen.json' \\) "
           "> /root/ws-files.txt 2>/dev/null; tar -czf /root/results.tgz --exclude='evaluation/setup' outputs "
           "-T /root/ws-files.txt -C /root logs")


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def collect(sandbox, out: Path) -> None:
    sandbox.process.exec(COLLECT, timeout=1800)
    data = sandbox.fs.download_file("/root/results.tgz")
    (out / "results.tgz").write_bytes(data)
    with tarfile.open(fileobj=io.BytesIO(data)) as t:
        t.extractall(out / "results", filter="data")
    log(f"outputs copied: {len(data) / 1e6:.1f} MB -> {out}")


def start(daytona: Daytona, args) -> object:
    commit = subprocess.run(["git", "-C", str(EXP_BENCH_DIR), "rev-parse", args.commit],
                            check=True, capture_output=True, text=True).stdout.strip()
    git = ["git", "-C", str(EXP_BENCH_DIR)]
    root = subprocess.run(git + ["rev-parse", "--show-toplevel"], check=True, capture_output=True, text=True).stdout.strip()
    prefix = subprocess.run(git + ["rev-parse", "--show-prefix"], check=True, capture_output=True, text=True).stdout.strip()
    # From the repository root: run in a subdirectory, git archive also filters by that directory.
    archive = subprocess.run(["git", "-C", root, "archive", "--format=tar.gz", f"{commit}:{prefix}"],
                             check=True, capture_output=True).stdout
    log(f"benchmark/exp_bench at {commit[:12]}: {len(archive) / 1e6:.1f} MB (uncommitted changes are not included)")
    log(f"creating sandbox: {args.gpu_type}, {args.cpus} vCPU / {args.memory} GB / {args.disk} GB")
    sandbox = daytona.create(
        CreateSandboxFromImageParams(
            image=Image.from_dockerfile(HERE / "Dockerfile"),
            resources=Resources(cpu=args.cpus, memory=args.memory, disk=args.disk, gpu=1, gpu_type=[GpuType(args.gpu_type)]),
            ephemeral=True,
            auto_stop_interval=0,  # a stopped ephemeral sandbox is deleted
            ttl_minutes=args.ttl_minutes,
            labels={"purpose": "exp-bench-original-side", "iteration": str(args.iteration), "commit": commit[:12]},
        ),
        timeout=2400,
        on_snapshot_create_logs=lambda line: None,
    )
    log(f"sandbox {sandbox.id} created")
    sandbox.fs.upload_file(archive, "/root/curie.tar.gz")
    sandbox.fs.upload_file((HERE / "run.sh").read_bytes(), "/root/run.sh")
    r = sandbox.process.exec(f"mkdir -p {REMOTE} /root/logs && tar -xzf /root/curie.tar.gz -C {REMOTE} && echo ok", timeout=300)
    if not r.result.strip().endswith("ok"):
        raise RuntimeError(r.result)
    for local, name in ((args.agent_env, "env-parity-agent.sh"), (args.judge_env, "env-parity-judge.sh")):
        sandbox.fs.upload_file(Path(local).read_bytes(), f"{REMOTE}/evaluation/setup/{name}")
    sandbox.process.exec(f"chmod 600 {REMOTE}/evaluation/setup/env-parity-*.sh", timeout=60)
    tasks = " ".join(args.tasks)
    sandbox.process.exec(f"setsid nohup bash /root/run.sh {args.iteration} {float(args.max_duration):g} {tasks} "
                         "> /root/logs/run.out 2>&1 < /dev/null &",
                         timeout=60)
    log(f"run.sh started: iteration {args.iteration}, {float(args.max_duration):g} h agent limit, tasks {tasks}")
    return sandbox


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--iteration", type=int, help="Parity run (iteration) to do.")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--attach", help="Resume polling a running sandbox (id) instead of starting one.")
    p.add_argument("--max-duration", default="1", help="Agent time limit in hours (the GPU parity runs used 4).")
    p.add_argument("--commit", default="HEAD", help="Commit of this repository to run.")
    p.add_argument("--agent-env", default=str(EXP_BENCH_DIR / "evaluation/setup/env-parity-agent.sh"))
    p.add_argument("--judge-env", default=str(EXP_BENCH_DIR / "evaluation/setup/env-parity-judge.sh"))
    p.add_argument("--gpu-type", default="RTX-4090", help="Daytona GPU type, as gpu_types in the adapter's GPU tasks.")
    p.add_argument("--cpus", type=int, default=8)
    p.add_argument("--memory", type=int, default=32, help="GB")
    p.add_argument("--disk", type=int, default=100, help="GB")
    p.add_argument("--ttl-minutes", type=int, default=1200, help="Daytona deletes the sandbox after this, finished or not.")
    p.add_argument("--poll", type=int, default=60, help="Seconds between polls.")
    p.add_argument("--sync-minutes", type=int, default=60, help="Copy the outputs this often while running.")
    p.add_argument("--keep", action="store_true", help="Do not delete the sandbox at the end.")
    p.add_argument("tasks", nargs="*", help="Task ids and/or id files (paths relative to benchmark/exp_bench).")
    args = p.parse_args()
    if not args.attach and (args.iteration is None or not args.tasks):
        p.error("--iteration and tasks are required unless --attach is given")
    args.out.mkdir(parents=True, exist_ok=True)

    daytona = Daytona()
    sandbox = None
    try:
        sandbox = daytona.get(args.attach) if args.attach else start(daytona, args)
        seen = {"run.out": 0, "run_parity.log": 0}
        last_sync = time.time()
        while True:
            time.sleep(args.poll)
            try:
                for name in seen:
                    out = sandbox.process.exec(f"tail -n +{seen[name] + 1} /root/logs/{name} 2>/dev/null", timeout=60).result
                    seen[name] += len(out.splitlines())
                    for line in out.splitlines():
                        if name == "run.out" or "[harbor-parity]" in line or "Traceback" in line or "Error" in line:
                            log(f"{name}: {line[:300]}")
                done = sandbox.process.exec("cat /root/done 2>/dev/null", timeout=60).result.strip()
                if not done and time.time() - last_sync > args.sync_minutes * 60:
                    collect(sandbox, args.out)
                    last_sync = time.time()
            except Exception as e:  # noqa: BLE001  (a failed poll is retried)
                log(f"poll error: {type(e).__name__}: {str(e)[:200]}")
                continue
            if done:
                log(f"run.sh finished: {done}")
                break
        collect(sandbox, args.out)
        return 0
    except KeyboardInterrupt:
        args.keep = True
        if sandbox is not None:
            log(f"interrupted; the sandbox keeps running. Resume with --attach {sandbox.id} --out {args.out}")
        return 130
    finally:
        if sandbox is not None and not args.keep:
            try:
                daytona.delete(sandbox, timeout=120)
                log(f"sandbox {sandbox.id} deleted")
            except Exception as e:  # noqa: BLE001
                log(f"DELETE FAILED for {sandbox.id}: {e}")


if __name__ == "__main__":
    sys.exit(main())
