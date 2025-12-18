from mpi4py import MPI
import numpy as np
import argparse
import os
from datetime import datetime

# --------- presets from the assignment ----------
PRESETS = {
    "A": (20_000_000, 200),
    "B": (8_000_000, 500),
    "C": (2_000_000, 1000),
}

def counts_displs_1d(n: int, size: int):
    base = n // size
    rem = n % size
    counts = np.array([base + (1 if r < rem else 0) for r in range(size)], dtype=np.int64)
    displs = np.zeros(size, dtype=np.int64)
    displs[1:] = np.cumsum(counts[:-1])
    return counts, displs

def gen_block_normal(rows: int, cols: int, seed: int, row_offset: int):
    """
    Deterministic block generator: A_local depends only on (seed, row_offset, shape).
    This avoids huge AData.dat and keeps runs reproducible.
    """
    ss = np.random.SeedSequence([seed, row_offset, rows, cols])
    rng = np.random.default_rng(ss)
    return rng.normal(size=(rows, cols)).astype(np.float64)

def gen_vec_normal(n: int, seed: int):
    ss = np.random.SeedSequence([seed, n])
    rng = np.random.default_rng(ss)
    return rng.normal(size=(n,)).astype(np.float64)

def write_csv_row(path: str, header: str, row: str):
    need_header = not os.path.exists(path)
    with open(path, "a", encoding="utf-8") as f:
        if need_header:
            f.write(header + "\n")
        f.write(row + "\n")

# ---------------- workloads ----------------

def bench_dot(comm, M: int, seed: int):
    """
    Part 1 of Lab2: dot(a, a) using Scatterv + Reduce/Allreduce.
    Here we do procedural generation: each rank generates its own slice.
    """
    rank = comm.Get_rank()
    size = comm.Get_size()

    counts, displs = counts_displs_1d(M, size)
    local_M = int(counts[rank])
    start = int(displs[rank])

    # generate local slice of a deterministically
    # (use arange-like values without creating full vector)
    # a[i] = i+1 for i in [0..M-1]
    a_part = (np.arange(start, start + local_M, dtype=np.float64) + 1.0)

    comm.Barrier()
    t0 = MPI.Wtime()

    local_dot = float(np.dot(a_part, a_part))
    dot_all = comm.allreduce(local_dot, op=MPI.SUM)

    comm.Barrier()
    t1 = MPI.Wtime()
    t_par = t1 - t0
    t_par_max = comm.reduce(t_par, op=MPI.MAX, root=0)

    # sequential check only on rank0 (closed-form for arange): sum_{i=1..M} i^2
    if rank == 0:
        # M(M+1)(2M+1)/6
        dot_seq = (M * (M + 1) * (2 * M + 1)) / 6.0
        err = abs(dot_seq - dot_all)
        return t_par_max, err
    return None, None

def bench_atx(comm, M: int, N: int, seed: int):
    """
    Part 2 of Lab2: b = A^T x
    A is MxN, x length M. Split by rows. Each rank computes b_temp = A_local^T x_local,
    then Reduce SUM.
    """
    rank = comm.Get_rank()
    size = comm.Get_size()

    rcounts, displs = counts_displs_1d(M, size)
    local_M = int(rcounts[rank])
    row0 = int(displs[rank])

    # generate local A and x slice
    A_local = gen_block_normal(local_M, N, seed=seed, row_offset=row0)
    x_local = gen_vec_normal(local_M, seed=seed + 10_000 + row0)

    comm.Barrier()
    t0 = MPI.Wtime()

    b_temp = A_local.T @ x_local  # (N,)
    if rank == 0:
        b = np.empty(N, dtype=np.float64)
    else:
        b = None
    comm.Reduce([b_temp, MPI.DOUBLE], [b, MPI.DOUBLE], op=MPI.SUM, root=0)

    comm.Barrier()
    t1 = MPI.Wtime()
    t_par = t1 - t0
    t_par_max = comm.reduce(t_par, op=MPI.MAX, root=0)

    # verification (expensive for huge M): optional, do only for small M
    if rank == 0 and M <= 200_000:
        # build full A and x only for small sizes
        A_full = np.vstack([gen_block_normal(int(rcounts[r]), N, seed, int(displs[r]))
                            for r in range(size)])
        x_full = np.concatenate([gen_vec_normal(int(rcounts[r]), seed + 10_000 + int(displs[r]))
                                 for r in range(size)])
        b_seq = A_full.T @ x_full
        err = float(np.max(np.abs(b - b_seq)))
        return t_par_max, err
    if rank == 0:
        return t_par_max, None
    return None, None

def bench_matvec(comm, M: int, N: int, seed: int):
    """
    Lab1 (collective-style): y = A x
    Split A by rows. Each rank computes y_local and we Gatherv.
    """
    rank = comm.Get_rank()
    size = comm.Get_size()

    rcounts, displs = counts_displs_1d(M, size)
    local_M = int(rcounts[rank])
    row0 = int(displs[rank])

    A_local = gen_block_normal(local_M, N, seed=seed, row_offset=row0)

    # x is full and одинаковый на всех: broadcast seed then generate locally
    x = gen_vec_normal(N, seed=seed + 777)

    comm.Barrier()
    t0 = MPI.Wtime()

    y_local = A_local @ x  # (local_M,)

    if rank == 0:
        y = np.empty(M, dtype=np.float64)
    else:
        y = None
    comm.Gatherv([y_local, MPI.DOUBLE],
                 [y, rcounts, displs, MPI.DOUBLE],
                 root=0)

    comm.Barrier()
    t1 = MPI.Wtime()
    t_par = t1 - t0
    t_par_max = comm.reduce(t_par, op=MPI.MAX, root=0)

    # optional verification (small only)
    if rank == 0 and M <= 200_000:
        A_full = np.vstack([gen_block_normal(int(rcounts[r]), N, seed, int(displs[r]))
                            for r in range(size)])
        y_seq = A_full @ x
        err = float(np.max(np.abs(y - y_seq)))
        return t_par_max, err
    if rank == 0:
        return t_par_max, None
    return None, None

def bench_cgls(comm, M: int, N: int, seed: int, mode: str, eps: float, max_iter: int):
    """
    Lab3: CGLS for min ||A x - b||, tall A (M x N).
    A split by rows. b built from A*x_true + noise.
    mode:
      - "simple": full vectors x,p,s on each rank (only A ops distributed)
      - "full": x,p distributed by N blocks, but needs Allgatherv each iter
    We measure only the iteration loop.
    """
    rank = comm.Get_rank()
    size = comm.Get_size()

    rcounts_M, displs_M = counts_displs_1d(M, size)
    local_M = int(rcounts_M[rank])
    row0 = int(displs_M[rank])

    A_local = gen_block_normal(local_M, N, seed=seed, row_offset=row0)

    # x_true same on all ranks
    x_true = gen_vec_normal(N, seed=seed + 12345)
    noise = 1e-3 * gen_vec_normal(local_M, seed=seed + 54321 + row0)
    b_local = A_local @ x_true + noise

    if max_iter <= 0:
        max_iter = min(N, 2000)

    # --- SIMPLE: full vectors everywhere ---
    if mode == "simple":
        x = np.zeros(N, dtype=np.float64)
        r_local = b_local.copy()
        s_temp = A_local.T @ r_local
        s = np.empty(N, dtype=np.float64)
        comm.Allreduce([s_temp, MPI.DOUBLE], [s, MPI.DOUBLE], op=MPI.SUM)
        p = s.copy()
        gamma = comm.allreduce(float(np.dot(s, s)), op=MPI.SUM)

        comm.Barrier()
        t0 = MPI.Wtime()

        it = 0
        for it in range(max_iter):
            q_local = A_local @ p
            delta = comm.allreduce(float(np.dot(q_local, q_local)), op=MPI.SUM)
            if delta == 0.0:
                break
            alpha = gamma / delta
            x += alpha * p
            r_local -= alpha * q_local

            s_temp = A_local.T @ r_local
            comm.Allreduce([s_temp, MPI.DOUBLE], [s, MPI.DOUBLE], op=MPI.SUM)

            gamma_new = comm.allreduce(float(np.dot(s, s)), op=MPI.SUM)
            if np.sqrt(gamma_new) < eps:
                gamma = gamma_new
                break
            beta = gamma_new / gamma
            p = s + beta * p
            gamma = gamma_new

        comm.Barrier()
        t1 = MPI.Wtime()

        t_par_max = comm.reduce(t1 - t0, op=MPI.MAX, root=0)

        if rank == 0:
            return t_par_max, it + 1
        return None, None

    # --- FULL: distributed x,p,s by N blocks, needs Allgatherv each iter ---
    if mode == "full":
        rcounts_N, displs_N = counts_displs_1d(N, size)
        local_N = int(rcounts_N[rank])

        x_part = np.zeros(local_N, dtype=np.float64)
        r_local = b_local.copy()

        s_temp = A_local.T @ r_local
        s_full = np.empty(N, dtype=np.float64)
        comm.Allreduce([s_temp, MPI.DOUBLE], [s_full, MPI.DOUBLE], op=MPI.SUM)

        s_part = s_full[displs_N[rank]:displs_N[rank] + local_N].copy()
        p_part = s_part.copy()

        gamma = comm.allreduce(float(np.dot(s_part, s_part)), op=MPI.SUM)

        comm.Barrier()
        t0 = MPI.Wtime()

        it = 0
        p_full = np.empty(N, dtype=np.float64)
        for it in range(max_iter):
            comm.Allgatherv([p_part, MPI.DOUBLE], [p_full, rcounts_N, displs_N, MPI.DOUBLE])

            q_local = A_local @ p_full
            delta = comm.allreduce(float(np.dot(q_local, q_local)), op=MPI.SUM)
            if delta == 0.0:
                break
            alpha = gamma / delta
            x_part += alpha * p_part
            r_local -= alpha * q_local

            s_temp = A_local.T @ r_local
            comm.Allreduce([s_temp, MPI.DOUBLE], [s_full, MPI.DOUBLE], op=MPI.SUM)

            s_part = s_full[displs_N[rank]:displs_N[rank] + local_N].copy()

            gamma_new = comm.allreduce(float(np.dot(s_part, s_part)), op=MPI.SUM)
            if np.sqrt(gamma_new) < eps:
                gamma = gamma_new
                break
            beta = gamma_new / gamma
            p_part = s_part + beta * p_part
            gamma = gamma_new

        comm.Barrier()
        t1 = MPI.Wtime()

        t_par_max = comm.reduce(t1 - t0, op=MPI.MAX, root=0)
        if rank == 0:
            return t_par_max, it + 1
        return None, None

    raise ValueError("mode must be 'simple' or 'full'")

# ---------------- main ----------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=["A", "B", "C"], help="Dataset preset A/B/C")
    parser.add_argument("--M", type=int, help="Rows/length M")
    parser.add_argument("--N", type=int, help="Columns N")
    parser.add_argument("--seed", type=int, default=42)

    parser.add_argument("--task", required=True,
                        choices=["dot", "atx", "matvec", "cgls_full", "cgls_simple"])
    parser.add_argument("--eps", type=float, default=1e-8)
    parser.add_argument("--max_iter", type=int, default=0)

    parser.add_argument("--out", default="lab4_results.csv",
                        help="CSV output file (written by rank0)")
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # choose M,N
    if args.set:
        M, N = PRESETS[args.set]
    else:
        if args.M is None:
            raise SystemExit("Provide --set A/B/C or --M (and optionally --N).")
        M = args.M
        N = args.N if args.N is not None else 0

    # run selected benchmark
    if args.task == "dot":
        t, err = bench_dot(comm, M=M, seed=args.seed)
        extra = ""
    elif args.task == "atx":
        if N <= 0:
            raise SystemExit("atx requires N > 0")
        t, err = bench_atx(comm, M=M, N=N, seed=args.seed)
        extra = ""
    elif args.task == "matvec":
        if N <= 0:
            raise SystemExit("matvec requires N > 0")
        t, err = bench_matvec(comm, M=M, N=N, seed=args.seed)
        extra = ""
    elif args.task == "cgls_full":
        if N <= 0:
            raise SystemExit("cgls requires N > 0")
        t, iters = bench_cgls(comm, M=M, N=N, seed=args.seed, mode="full", eps=args.eps, max_iter=args.max_iter)
        err = None
        extra = f",iters={iters}"
    elif args.task == "cgls_simple":
        if N <= 0:
            raise SystemExit("cgls requires N > 0")
        t, iters = bench_cgls(comm, M=M, N=N, seed=args.seed, mode="simple", eps=args.eps, max_iter=args.max_iter)
        err = None
        extra = f",iters={iters}"
    else:
        raise SystemExit("Unknown task")

    # write CSV on rank0
    if rank == 0:
        dataset = args.set if args.set else "custom"
        ts = datetime.now().isoformat(timespec="seconds")

        header = "timestamp,dataset,task,procs,M,N,time_sec,err"
        row = f"{ts},{dataset},{args.task},{size},{M},{N},{t:.6f},{'' if err is None else f'{err:.3e}'}"
        write_csv_row(args.out, header, row)
        print(f"[OK] {row}{extra}")

if __name__ == "__main__":
    main()
