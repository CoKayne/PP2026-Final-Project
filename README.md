# Parallel Distinguished-Point Search for SHA-256 Prefix Collisions

Code for Paper 16 of the NTU Parallel Programming MiniConf 2026. The programs search for two 64-bit nonces whose SHA-256 digests, taken over the prefix `PP2026` followed by the nonce, share as many leading bits as possible.

| File | Contents |
| --- | --- |
| `src/dp_clean_one_card.cu` | one-GPU search with a time limit |
| `src/dp_clean.cu` | one- or two-GPU search, independent tables or one shared table |
| `src/dp_v5.cu` | extension used for the rebuttal: up to eight GPUs, and tables merged at the end |
| `src/cpu_dp.cpp` | CPU version of the search, used for the CPU comparison in the rebuttal |
| `src/sha256_walk.cuh` | SHA-256 step used by all GPU programs |
| `build.sh`, `run.sh` | build and run scripts |

## Hardware and environment

- **GPU**: one node of the Nano5 cluster (NCHC, Taiwan), with eight NVIDIA H100 80 GB HBM3 GPUs and two Intel Xeon Platinum 8480CL CPUs. CUDA 12.6, g++ 12.5.0, Slurm. NVIDIA driver 550.127.08 during the rebuttal runs.
- **CPU comparison**: Intel Xeon Platinum 8352V, 16 threads on 8 cores, g++ 15.2.0.
- Runs on two or more GPUs with a shared table need peer access and native peer atomics between the GPUs. The program checks this at start-up.

## Build

```bash
bash build.sh
# if nvcc or g++ is not on PATH:
NVCC=/path/to/cuda-12.6/bin/nvcc CXX=/path/to/g++ bash build.sh
```

## Run

```bash
bash run.sh d11
# with Slurm:
srun -A <project> -p <partition> -N1 -n1 -c4 --gpus-per-node=2 -t 10 bash run.sh d11
```

| Command | GPUs | Reproduces | Approximate time |
| --- | --- | --- | --- |
| `bash run.sh sweep` | 1 | Table 2, Figure 1 | 16 min |
| `bash run.sh d8` | 2 | Table 3 and the `d = 8` rows of Tables 5 and 6 | 6 min |
| `bash run.sh d11` | 2 | Table 4 and the `d = 11` rows of Tables 5 and 6 | 7 min |
| `bash run.sh multi` | 8 | rebuttal, Table R1 | 6 min |
| `bash run.sh dense` | 2 | rebuttal, smaller `d` | 2 min |
| `bash run.sh cpu` | 0 | rebuttal, CPU comparison | 8 min |

Table and figure numbers refer to the submitted paper. Each run prints its main counts and times, and its full output goes to `out/`.

The search uses no random numbers. `K=<n> bash run.sh ...` selects a different range of starting nonces (default 1). The ranges of the original runs were not recorded, so candidate counts will differ slightly from the paper.

## Authors

Yu-Chian Duan, Shu-Yu Wu, Yu-Ting Chen
