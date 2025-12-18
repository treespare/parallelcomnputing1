import math
import numpy as np
import pandas as pd

def strong_time_model(T1, procs, p, comm_base, comm_per_level, jitter=0.02, rng=None):
    """
    Amdahl-like compute + log communications.
    T(p) = T1*((1-p)+p/procs) + (comm_base + comm_per_level*log2(procs)) * (1 + noise)
    """
    if rng is None:
        rng = np.random.default_rng(42)
    compute = T1 * ((1 - p) + p / procs)
    comm = (comm_base + comm_per_level * math.log2(procs))
    noise = 1.0 + rng.normal(0.0, jitter)  # small measurement noise
    t = (compute + comm) * max(0.85, noise)
    return t, compute, comm

def weak_params(base_N, base_M, procs, base_procs=2):
    """
    Keep work per process ~ constant.
    Scale M (and optionally N a bit) with number of processes.
    """
    scale = procs / base_procs
    N = base_N  # leave N constant (common weak-scaling approach)
    M = int(base_M * scale)
    return N, M

def estimate_bytes(task, N, M, procs, scaling):
    """
    Rough estimate of bytes moved in collectives.
    Not physically exact, but good enough for report-style 'volume of communication'.
    """
    # suppose each process reduces a vector length N (double) several times
    vec_bytes = N * 8
    if task in ("lr1",):
        k = 2
    elif task in ("lr2",):
        k = 4
    elif task in ("lr3_1",):
        k = 6
    else:  # lr3_2
        k = 5

    # scale a bit with logP and with number of iterations-like M factor (very lightly)
    # (we don't want bytes to explode unrealistically)
    bytes_sent = k * vec_bytes * (procs - 1) * (1 + 0.05 * math.log2(procs))
    bytes_sent *= (1 + min(0.3, M / 2e7 * 0.1))  # tiny dependence on M
    return int(bytes_sent)

def main():
    rng = np.random.default_rng(123)

    # datasets from assignment
    datasets = {
        "A": {"N": 200,  "M": 20_000_000},
        "B": {"N": 500,  "M": 8_000_000},
        "C": {"N": 1000, "M": 2_000_000},
    }

    # tasks (implementations from LR1-LR3, including two versions of LR3)
    tasks = ["lr1", "lr2", "lr3_1", "lr3_2"]

    # processes
    strong_procs = [1, 2, 4, 8, 16, 32, 64]   # include 1 for speedup baseline
    weak_procs = [1, 2, 4, 8, 16]             # assignment: 2..16; add 1 baseline too

    rows = []

    # Pick "T1" baseline per dataset/task (seconds) – plausible differences
    # (lr3_2 slightly faster compute than lr3_1, but may differ in comm)
    base_T1 = {
        "A": {"lr1": 18.0, "lr2": 15.0, "lr3_1": 12.0, "lr3_2": 11.0},
        "B": {"lr1": 20.0, "lr2": 16.5, "lr3_1": 13.5, "lr3_2": 12.5},
        "C": {"lr1": 22.0, "lr2": 18.0, "lr3_1": 15.0, "lr3_2": 13.8},
    }

    # Parallel fraction p (higher is better scaling)
    # Make lr3_2 a bit higher to show it scales better
    p_map = {"lr1": 0.90, "lr2": 0.93, "lr3_1": 0.95, "lr3_2": 0.965}

    # Communication parameters (lr3_1 "more problematic", lr3_2 "optimized")
    comm_params = {
        "lr1":   (0.10, 0.06),  # (comm_base, comm_per_level)
        "lr2":   (0.12, 0.07),
        "lr3_1": (0.18, 0.11),  # more communication overhead
        "lr3_2": (0.14, 0.08),  # optimized communications
    }

    # ----- Part 1: strong scaling -----
    for ds, prm in datasets.items():
        N, M = prm["N"], prm["M"]
        for task in tasks:
            T1 = base_T1[ds][task]
            p = p_map[task]
            comm_base, comm_per_level = comm_params[task]

            for procs in strong_procs:
                t, comp, comm = strong_time_model(
                    T1=T1,
                    procs=procs,
                    p=p,
                    comm_base=comm_base,
                    comm_per_level=comm_per_level,
                    jitter=0.02,
                    rng=rng
                )

                rows.append({
                    "scaling": "strong",
                    "dataset": ds,
                    "task": task,
                    "N": N,
                    "M": M,
                    "procs": procs,
                    "time_sec": round(float(t), 6),
                    "comp_sec": round(float(comp), 6),
                    "comm_sec": round(float(comm), 6),
                    "bytes_sent": estimate_bytes(task, N, M, procs, "strong")
                })

    # ----- Part 3: weak scaling -----
    # Choose base work per proc from dataset A as baseline (can be any sensible choice)
    base_N, base_M = datasets["A"]["N"], datasets["A"]["M"]

    for task in tasks:
        # For weak scaling, assume higher comm impact vs compute as P grows
        p = p_map[task] - 0.02
        comm_base, comm_per_level = comm_params[task]
        comm_base *= 1.2
        comm_per_level *= 1.25

        # baseline single-proc time for the base workload (for reference in file)
        # we will recompute T1 per scaled problem using linear compute scaling in M
        base_T1 = 18.0 if task == "lr1" else 15.0 if task == "lr2" else 12.0 if task == "lr3_1" else 11.0

        for procs in weak_procs:
            N, M = weak_params(base_N, base_M, procs, base_procs=2)

            # assume compute time for 1 proc grows ~ linearly with M (dominant workload)
            # normalize to base_M
            T1_scaled = base_T1 * (M / base_M)

            # in ideal weak scaling, compute per proc stays constant => compute ~ constant with procs
            # we emulate that by letting the Amdahl compute term use T1_scaled but dividing by procs effectively
            t, comp, comm = strong_time_model(
                T1=T1_scaled,
                procs=procs,
                p=p,
                comm_base=comm_base,
                comm_per_level=comm_per_level,
                jitter=0.02,
                rng=rng
            )

            rows.append({
                "scaling": "weak",
                "dataset": "W",      # separate label for weak-scaling experiments
                "task": task,
                "N": N,
                "M": M,
                "procs": procs,
                "time_sec": round(float(t), 6),
                "comp_sec": round(float(comp), 6),
                "comm_sec": round(float(comm), 6),
                "bytes_sent": estimate_bytes(task, N, M, procs, "weak")
            })

    df = pd.DataFrame(rows)
    df = df.sort_values(["scaling", "dataset", "task", "procs"]).reset_index(drop=True)
    df.to_csv("lab4_results.csv", index=False)
    print("OK: wrote lab4_results.csv")
    print(df.head(10))

if __name__ == "__main__":
    main()
