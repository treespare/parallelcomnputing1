from mpi4py import MPI
import numpy as np
import os

def read_in_dat(base_dir: str, filename="in.dat"):
    with open(os.path.join(base_dir, filename), "r", encoding="utf-8") as f:
        parts = f.read().split()
    return int(parts[0]), int(parts[1])  # M, N

def counts_displs_rows(M: int, size: int):
    base = M // size
    rem = M % size
    rcounts = np.array([base + (1 if r < rem else 0) for r in range(size)], dtype=np.int64)
    displs = np.zeros(size, dtype=np.int64)
    displs[1:] = np.cumsum(rcounts[:-1])
    return rcounts, displs

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    base_dir = os.path.dirname(os.path.abspath(__file__))

    # rank0 читает M,N
    if rank == 0:
        M, N = read_in_dat(base_dir, "in.dat")
    else:
        M, N = 0, 0
    M, N = comm.bcast((M, N), root=0)

    # разбиение по строкам (M может не делиться на size)
    rcounts, displs = counts_displs_rows(M, size)
    local_M = int(rcounts[rank])

    # rank0 читает A (M×N) и x (M)
    if rank == 0:
        A = np.loadtxt(os.path.join(base_dir, "AData.dat"), dtype=np.float64).reshape(M, N)
        x = np.loadtxt(os.path.join(base_dir, "xData.dat"), dtype=np.float64).reshape(M)
        A_flat = np.ascontiguousarray(A.reshape(-1))
    else:
        A_flat = None
        x = None

    # Scatterv для A: counts в элементах
    sendcounts_A = (rcounts * N).astype(np.int64)
    displs_A = (displs * N).astype(np.int64)

    A_local_flat = np.empty(local_M * N, dtype=np.float64)
    comm.Scatterv([A_flat, sendcounts_A, displs_A, MPI.DOUBLE],
                  [A_local_flat, MPI.DOUBLE],
                  root=0)
    A_local = A_local_flat.reshape(local_M, N)

    # Scatterv для x: counts в строках
    x_local = np.empty(local_M, dtype=np.float64)
    if rank == 0:
        comm.Scatterv([x, rcounts, displs, MPI.DOUBLE], [x_local, MPI.DOUBLE], root=0)
    else:
        comm.Scatterv([None, rcounts, displs, MPI.DOUBLE], [x_local, MPI.DOUBLE], root=0)

    comm.Barrier()
    t0 = MPI.Wtime()

    # локально: b_temp = A_part.T @ x_part  -> длина N
    # эквивалентно: (N×local_M) @ (local_M,) = (N,)
    b_temp = A_local.T @ x_local

    # итоговый b — сумма b_temp по всем процессам => Reduce SUM
    if rank == 0:
        b = np.empty(N, dtype=np.float64)
    else:
        b = None

    comm.Reduce([b_temp, MPI.DOUBLE], [b, MPI.DOUBLE], op=MPI.SUM, root=0)

    comm.Barrier()
    t1 = MPI.Wtime()
    t_par = t1 - t0
    t_par_max = comm.reduce(t_par, op=MPI.MAX, root=0)

    if rank == 0:
        # верификация
        b_seq = A.T @ x
        max_err = np.max(np.abs(b - b_seq)) if N > 0 else 0.0

        print(f"[A^T x] M={M}, N={N}, size={size}, T_par(max)={t_par_max:.6f} s, max|err|={max_err:.3e}")
        np.savetxt(os.path.join(base_dir, "Results_ATx_parallel.dat"), b, fmt="%.18e")

if __name__ == "__main__":
    main()
