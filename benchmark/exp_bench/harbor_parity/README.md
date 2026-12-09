# Harbor parity runs

This branch runs the EXP-Bench harness on the same tasks as the
[Harbor EXP-Bench adapter](https://github.com/harbor-index/adapters/pull/28), so scores
from both can be compared. Without the keys `run_parity.py` adds to the task config, the
harness behaves as upstream.

## Results

Claude Code 2.1.330 with `deepseek-flash` as agent and judge on both sides (percent, mean ±
sample SEM over runs): the CPU group (27 tasks, 3 runs, 1-hour agent limit) and the GPU group
(10 tasks on Daytona RTX 4090 sandboxes, 2 complete runs, 4-hour agent limit). Details,
including the two CPU-group metrics whose run ranges do not overlap (conclusion and
`all_correct_and_execution`; pooling both groups over runs 1–2 does not change that), are in the
adapter's README.

| Metric | CPU: this harness | CPU: Harbor adapter | GPU: this harness | GPU: Harbor adapter |
|---|---|---|---|---|
| Conclusion (C) | 41.97 ± 2.47 | 54.32 ± 3.27 | 30.00 ± 0.00 | 30.00 ± 0.00 |
| Design (D) | 50.06 ± 3.19 | 55.74 ± 5.09 | 60.40 ± 13.80 | 59.65 ± 1.45 |
| Implementation (I) | 64.26 ± 2.58 | 64.17 ± 6.02 | 52.35 ± 8.65 | 61.95 ± 7.65 |
| Execution (E) | 59.26 ± 2.14 | 56.79 ± 3.27 | 30.00 ± 10.00 | 45.00 ± 5.00 |

Raw outputs of both sides:
[harborframework/parity-experiments#331](https://huggingface.co/datasets/harborframework/parity-experiments/discussions/331)
(files in [jingjia/exp-bench-parity-experiments](https://huggingface.co/datasets/jingjia/exp-bench-parity-experiments/tree/main/adapters/exp-bench)).
Details and caveats are in the adapter's README and `parity_experiment.json`.

## Changes to the harness

| Change | Where | Why |
|---|---|---|
| Claude Code agent (`agent_name: claude-code`) | `helper/utils.py:call_claude_code_with_prompt`, `evaluation/eval.py` | Upstream's OpenHands build (Feb 2025) cannot call current models. Same install procedure as Harbor's `claude-code` agent (installs whichever of curl, bash, nodejs, npm and procps the image lacks, then the pinned release), same environment and flags, in a sandbox container with the repository at `/workspace`, as in the OpenHands sandbox. |
| Pinned repository commits | `evaluation/eval.py:git_clone_repo` | Upstream clones `HEAD`; the adapter pins each repository to the commit before its tasks were built. |
| Ground-truth sources at the pinned commit | `evaluation/judge.py`, `helper/utils.py:concatenate_setup_scripts` | Upstream downloads them from `main`/`master` at judge time. |
| OpenAI-compatible judge endpoint, Claude judges | `model.py` | Upstream supports Azure only. Claude models need a non-empty user turn, a strict JSON schema and no temperature; prompts are unchanged. |
| Monitor log truncated to the judge context; patch chunks leave room for the reference files | `evaluation/judge.py`, `helper/utils.py` | Upstream fails with a context-length error on long logs or when large reference files are added to full-size chunks; same rules as the adapter. |
| Judge token counter counts special-token text | `helper/utils.py:count_output_tokens` | Upstream calls tiktoken without `disallowed_special=()`, so a patch that contains text such as `<|endoftext|>` makes it return 0 and the judge sends the whole patch in one request, which can exceed the model's context. The adapter's counter always passed it; added after one GPU-run judge failed (commit `0695d1c`). |
| Image-build retry | `harbor_parity/daytona/run.sh` | Upstream's build downloads micromamba, which sometimes arrived corrupt; the runner tries the build up to 3 times. |
| Build arguments for version pins | `ExpDockerfile_default`, `build_image.sh` | The floating versions upstream installs no longer build the image. |
| Selected iterations, optional docker prune, `docker exec -i` | `evaluation/main_eval.py` | Run 2 and 3 separately; keep other containers on shared hosts; run without a TTY. |

Task lists and records, the same files as in the adapter:

- `data/parity_cpu_task_ids.txt`: the 27 CPU tasks (the default), whose experiment can run on
  CPU; the parity runs gave them a 1-hour agent limit (`--max-duration 1`).
- `data/parity_gpu_task_ids.txt`: the 10 GPU tasks, run with `--sandbox-gpus 1` on a
  single-GPU host and a 4-hour agent limit (`--max-duration 4`), as the adapter's GPU parity tasks.
- `data/parity_task_ids.txt`: the candidates both lists were taken from.
- `data/exp_bench_tasks.json.gz`: the adapter's task bundle.

## Run

From `benchmark/exp_bench` on a Linux x86_64 host with Docker and Python ≥ 3.12. No GPU is
needed for the default task list.

```bash
harbor_parity/build_image.sh
cp harbor_parity/env-parity-agent.sh.example evaluation/setup/env-parity-agent.sh   # fill in
cp harbor_parity/env-parity-judge.sh.example evaluation/setup/env-parity-judge.sh   # fill in

# one run (iteration) at a time, 6 tasks at once, each generated then judged
python harbor_parity/run_parity.py run --workers 6 --max-duration 1 --agent-env evaluation/setup/env-parity-agent.sh \
    --judge-env evaluation/setup/env-parity-judge.sh --iteration 1
python harbor_parity/collect_results.py --agent-env evaluation/setup/env-parity-agent.sh --duration 1 \
    --iterations 1 2 3 --harbor-jobs <harbor job dir per run> --out outputs/harbor_parity/parity_results.json
```

`--duration` is the agent limit in hours as it appears in the output file names (1 for the CPU
parity runs, 4 for the GPU ones). The GPU launcher writes one output folder per (run, task);
copy their `outputs/evaluation` trees into one before collecting.

`run` mode matches a Harbor job: `--workers` tasks at once (Harbor's `n_concurrent_trials`),
each generated and then judged. The workspace is copied right after generation, and judging
starts from that copy, so a regrade sees what the agent left; the copy is kept unless
`--prune-snapshots` is given (the parity runs kept it). A task with a judge result counts as done,
whatever its agent status: infrastructure failures, which `collect_results.py` lists, get a fresh
attempt with `--retry --task-ids <ids>`. Rerunning a task first moves its earlier attempt to
`attempts/archive/`. Run it as root (as in the Modal and Daytona sandboxes): the agent container
leaves root-owned files in the workspace, and a workspace or copy that cannot be removed stops
that task with an error. A task that raises an error is reported in the final summary line and
the other tasks go on. As in the adapter, each repository keeps a single commit
of its masked index after masking, and the execution-check container gets the task's CPU and
memory limits. GPU tasks: `--task-ids harbor_parity/data/parity_gpu_task_ids.txt --sandbox-gpus 1
--workers 1 --max-duration 4` on a single-GPU host. The first, superseded parity runs used the older
`generate`/`judge` modes, with the papers of each group in turn and the tasks of a paper at once.

### GPU group on Daytona

The GPU group runs in Daytona GPU sandboxes, as the Harbor side does. `harbor_parity/daytona/launch.py`
creates one sandbox with an RTX 4090 (8 vCPU / 32 GB), builds the image there and runs the given
tasks one at a time (`run_parity.py run --workers 1 --sandbox-gpus 1 --max-duration <hours>`), so
the agent and the execution check each get 1 GPU, 4 CPUs and 16 GB, as a Harbor trial. The parity
runs gave every (run, task) its own sandbox, 4 at a time, with a 4-hour agent limit. Docker inside the sandbox
reaches the GPU through a CDI spec made without the `disable-device-node-modification` hook, whose
mount the sandbox does not allow; the harness's `--gpus` flags are unchanged. Needs
`pip install daytona` and `DAYTONA_API_KEY`; the env files above are uploaded to the sandbox.

```bash
python harbor_parity/daytona/launch.py --iteration 1 --max-duration 4 --disk 150 --out outputs/daytona/it1-<task> <task>
```

The sandbox is ephemeral and is deleted at the end: the launcher copies the outputs every hour and
when the run ends, and `--attach <sandbox id> --out <dir>` resumes polling after an interruption.

Each task gets one attempt per iteration. Rerun rule, the same as for the Harbor jobs: a run
whose Claude Code stream ends with `success` or `error_max_turns`, or that hits the time
limit, is a result (0 without an answer); any other run (API error, `error_during_execution`,
no result event, setup failure) is an infrastructure failure. The launcher writes the status
next to the agent log (`status.txt`); `collect_results.py` excludes infrastructure failures,
lists them for a rerun (`--retry`) and lists scored runs without a judge result for regrading.

Harbor side, from the root of the adapters repository, one job per run (the GPU group on
Daytona, 4 trials at a time):

```bash
(cd src/exp-bench && uv run exp-bench --split parity-cpu --output-dir ../../datasets/exp-bench-parity-cpu)
harbor run -c src/exp-bench/run_exp-bench_parity_cpu.yaml
(cd src/exp-bench && uv run exp-bench --split parity-gpu --output-dir ../../datasets/exp-bench-parity-gpu)
harbor run -c src/exp-bench/run_exp-bench_parity_gpu.yaml
```
