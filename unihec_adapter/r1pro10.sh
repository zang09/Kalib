#!/usr/bin/env bash
# Kalib, Galaxea R1 Pro, scenes 0-9 x {head (EtH), left, right (EiH)} (2026-12-03), the Panda protocol (panda10.sh) as far as
# the R1 generator allows: 301 frames = 10 segments x 30 (300 tracked, PnP on the first window of 299), seed 0, surface
# tracking points, oracle click, SpaTracker, the released PnP (ITERATIVE + refinement), no foreground mask, exact encoders.
# Two motions (env MOTION):
#   paper (the table's; OUT default bench_r1pro10/paper): the Panda protocol's = Kalib paper Sec. IV-A1, gripper orientation
#         fixed, 10 straight 1 s segments in random directions at 0.45 m/s (else 0.3 / 0.2), +-0.6 m about the start, one arm
#         moving (numerical IK).  Different from the Panda runs: no collision check (visibility by mesh rays, not rendered depth).
#   joint (OUT default bench_r1pro10): joint-space random waypoints (+-0.4 rad per joint, both arms, cosine-eased, 10 segments
#         x 30 frames); the gripper's orientation changes too.
# Scene servers must be up: R1 Pro on GPU g at port 8775 + 20000 + 100 g.
#   bash r1pro10.sh [SLOTS="2:28975 3:29075"] [SCENES="0 1 ... 9"]
# SLOTS: gpu:server-port per worker (scenes dealt round-robin to the workers, one camera at a time per worker); the run of
# 2026-12-03 used two servers per GPU, "2:28975 2:48975 3:29075 3:49075" (wrist rendering is the slow part).
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
SLOTS=${1:-"2:28975 3:29075"}; SCENES=${2:-"0 1 2 3 4 5 6 7 8 9"}
MOTION=${MOTION:-paper}
if [ $MOTION = paper ]; then SEQ="--motion paper"; export OUT=${OUT:-/data0/haebeom/RSS27/kalib/bench_r1pro10/paper}
else SEQ="--waypoints 11"; export OUT=${OUT:-/data0/haebeom/RSS27/kalib/bench_r1pro10}; fi
mkdir -p $OUT
set -- $SLOTS; NG=$#
i=0
for sl in $SLOTS; do
  ( k=0; g=${sl%%:*}; p=${sl##*:}
    for s in $SCENES; do
      if [ $((k % NG)) = $i ]; then
        KALIB_SIM_URL=http://127.0.0.1:$p SEQ_ARGS="$SEQ" bash $HERE/run_r1pro.sh $s head,left,right 301 0 $g >> $OUT/run_w$i.log 2>&1
      fi
      k=$((k + 1))
    done
    echo "worker $i (gpu $g, :$p) done" >> $OUT/log.txt ) &
  i=$((i + 1))
done
wait; touch $OUT/DONE
