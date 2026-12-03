#!/usr/bin/env bash
# Kalib step again for the cameras of an r1pro10 run that have a sequence but no result (CUDA out of memory next to other
# jobs: an infrastructure failure, not the method's).  The sequences are kept; frames/Kalib (partial tracker output) is removed.
#   bash rerun_r1pro.sh <OUT> <GPU> [SCENES="0 1 ... 9"]
set -u
OUT=$1; GPU=$2; SCENES=${3:-"0 1 2 3 4 5 6 7 8 9"}
KALIB=$HOME/Workspace/RSS27/baselines/Kalib
source $HOME/Workspace/RSS27/UniHeC/outputs/s101/env.sh
D="docker run --rm --network host -u $(id -u):$(id -g) -e HOME=/tmp -e OMP_NUM_THREADS=8 -e TORCH_HOME=/data0/haebeom/RSS27/kalib/torch_home \
   -e CUPY_CACHE_DIR=/data0/haebeom/RSS27/kalib/cupy_cache -e PYTHONPATH=/kalib -v $KALIB:/kalib"
for s in $SCENES; do for c in head left right; do
  R=$OUT/s$s/$c
  [ -f $R/sequence_meta.json ] && [ ! -f $R/result.json ] && grep -q "^s$s $c no result" $OUT/s$s/summary.txt 2>/dev/null || continue   # (not one still running)
  for try in 1 2 3 4 5 6; do
    rm -rf $R/frames/Kalib; T1=$(date +%s)
    flock /tmp/kalib_r1pro_gpu$GPU.lock $D -w /kalib --gpus "\"device=$GPU\"" --shm-size 16g $MACHA_DOCKER_ARGS kalib:cu121 python unihec_adapter/run_kalib.py --run $R > $R/kalib.log 2>&1 || true
    grep -q "out of memory" $R/kalib.log || break
    echo "s$s $c: CUDA out of memory (rerun try $try), again in 120 s" >> $OUT/s$s/oom.txt; sleep 120
  done
  echo "s$s $c $(grep RESULT $R/kalib.log || echo "no result: $(tail -1 $R/kalib.log | cut -c1-200)") | container $(( $(date +%s) - T1 )) s | rerun (Kalib step only)" | tee -a $OUT/s$s/summary_rerun.txt
done; done
