#!/bin/bash
# Run one experiment on a node that has the GPUs.   bash run.sh EXPERIMENT      (after build.sh)
#   sweep   1 GPU       d = 6..18, three 30-second walks each           (Table 2, Figure 1)
#   d8      2 GPUs      d = 8, N = 3e11, three repetitions              (Table 3)
#   d11     2 GPUs      d = 11, N = 2.4e12                              (Table 4)
#   multi   2/4/8 GPUs  d = 11, table shared or merged at the end       (rebuttal, Table R1)
#   dense   2 GPUs      d = 8..2, independent and shared tables         (rebuttal, stress test)
#   cpu     no GPU      complete search on the CPU, d = 16, N = 1e11    (rebuttal, CPU comparison)
# Optional variables: K = index of the first start range (default 1), REPS, DS = list of d for sweep/dense.
set -e
cd "$(dirname "$0")"
mkdir -p out
B=1099511627776                     # 2^40: every run gets its own start range K*B
k=${K:-1}
run() {                             # run TAG command...   full output in out/TAG.log
  local tag=$1; shift
  echo "== $tag: $*"
  "$@" > out/$tag.log 2>&1 || { tail -5 out/$tag.log; exit 1; }
  grep -E '^(METRIC|merges=|DP insert)' out/$tag.log
}
clean() { local tag=$1; shift; run $tag bin/dp_clean --prefix PP2026 --base-nonce $((k*B)) --output out/$tag "$@"; k=$((k+1)); }
v5()    { local tag=$1; shift; run $tag bin/dp_v5    --prefix PP2026 --base-nonce $((k*B)) --output out/$tag "$@"; }

case "$1" in
sweep)
  for d in ${DS:-6 7 8 9 10 12 14 16 18}; do for r in $(seq ${REPS:-3}); do
    run sweep_d${d}_r$r bin/dp_clean_one_card PP2026 30 $((k*B)) out/sweep_d${d}_r$r.ans $d; k=$((k+1))
  done; done;;
d8)
  N=300000000000
  for r in $(seq ${REPS:-3}); do
    clean d8_r${r}_one        --dbits 8 --gpus 1 --table shared      --table-log2 31 --hashes-total $N
    clean d8_r${r}_ind_total  --dbits 8 --gpus 2 --table independent --table-log2 31 --hashes-total $N
    clean d8_r${r}_sh_total   --dbits 8 --gpus 2 --table shared      --table-log2 31 --hashes-total $N
    clean d8_r${r}_ind_pergpu --dbits 8 --gpus 2 --table independent --table-log2 32 --hashes-per-gpu $N
    clean d8_r${r}_sh_pergpu  --dbits 8 --gpus 2 --table shared      --table-log2 32 --hashes-per-gpu $N
  done;;
d11)
  C="--dbits 11 --table-log2 31 --hashes-total 2400000000000"
  clean d11_one --gpus 1 --table shared      $C
  clean d11_ind --gpus 2 --table independent $C
  clean d11_sh  --gpus 2 --table shared      $C;;
multi)
  for p in 2 4 8; do for t in shared exchange; do
    v5 multi_p${p}_$t --gpus $p --table $t --dbits 11 --table-log2 31 --hashes-total 2400000000000
  done; k=$((k+1)); done;;
dense)
  for d in ${DS:-8 6 5 4 3 2}; do
    case $d in 8) n=300000000000;; 6) n=100000000000;; 5) n=50000000000;; 4) n=25000000000;; 3) n=12500000000;; 2) n=6250000000;; esac
    for t in independent shared; do v5 dense_d${d}_$t --gpus 2 --table $t --dbits $d --table-log2 32 --hashes-total $n; done
    k=$((k+1))
  done;;
cpu)   # same start range, N, d and chain count as a one-GPU dp_clean run, so the counts must match it
  run cpu_d16 bin/cpu_dp   --dbits 16 --table-log2 24 --hashes 100000000000 --base-nonce $((k*B)) --threads ${THREADS:-$(nproc)} --output out/cpu_d16
  echo "GPU side: bin/dp_clean --prefix PP2026 --dbits 16 --table-log2 24 --hashes-total 100000000000 --gpus 1 --table shared --base-nonce $((k*B)) --output out/gpu_d16";;
*) sed -n '2,9p' run.sh; exit 2;;
esac
