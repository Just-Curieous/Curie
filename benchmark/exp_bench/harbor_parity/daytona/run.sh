#!/bin/bash
# Inside the Daytona GPU sandbox: start Docker with GPU support, build upstream's image and run
# the original harness (Curie harbor-parity branch) in run mode.
# Usage: run.sh <iteration> <agent time limit in hours> <task id|file>...
set -uo pipefail
ITER=$1; HOURS=$2; shift 2
L=/root/logs; mkdir -p $L
stage() { echo "STAGE $(date -u +%H:%M:%S) $*"; }
finish() { stage "done rc=$1"; echo "$1" > /root/done; exit 0; }

stage "cdi spec"
mkdir -p /etc/cdi
nvidia-ctk cdi generate --format=json --disable-hook=disable-device-node-modification \
    --output=/etc/cdi/nvidia.json > $L/cdi.log 2>&1 || finish cdi-failed
nvidia-ctk runtime configure --runtime=docker >> $L/cdi.log 2>&1

stage "dockerd"
nohup dockerd > $L/dockerd.log 2>&1 &
for i in $(seq 1 60); do docker info >/dev/null 2>&1 && break; sleep 2; done
docker info >/dev/null 2>&1 || finish dockerd-failed
docker run --rm --gpus 1 ubuntu:24.04 nvidia-smi -L > $L/gpu-check.txt 2>&1 || finish nested-gpu-failed
{ lscpu; echo; nvidia-smi; echo; docker info; } > $L/host.txt 2>&1

# GPU use and the limits of every container the harness starts, every 30 s
(
    while true; do
        echo "$(date -u +%H:%M:%S),$(nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader)" >> $L/gpu.csv
        for c in $(docker ps -q); do
            docker inspect -f '{{.Name}} image={{.Config.Image}} gpus={{json .HostConfig.DeviceRequests}} nano_cpus={{.HostConfig.NanoCpus}} memory={{.HostConfig.Memory}}' $c
        done >> $L/containers.raw 2>/dev/null
        sleep 30
    done
) &

cd /root/Curie/benchmark/exp_bench
stage "build exp-bench-image"
# up to 3 tries: upstream's image build fetches micromamba from micro.mamba.pm, which sometimes
# returns a corrupt archive; Docker's layer cache resumes at the failed step
for try in 1 2 3; do
    harbor_parity/build_image.sh > $L/build.log 2>&1 && break
    cp $L/build.log $L/build-failed-$try.log
    [ $try = 3 ] && finish build-failed
    stage "build failed (try $try), retrying in 60 s"
    sleep 60
done

stage "run_parity iteration $ITER, ${HOURS} h agent limit"
python3 harbor_parity/run_parity.py run --workers 1 --sandbox-gpus 1 --iteration "$ITER" --max-duration "$HOURS" \
    --agent-env evaluation/setup/env-parity-agent.sh --judge-env evaluation/setup/env-parity-judge.sh \
    --task-ids "$@" > $L/run_parity.log 2>&1
rc=$?
sort -u $L/containers.raw > $L/containers.txt 2>/dev/null
finish $rc
