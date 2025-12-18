from mpi4py import MPI
import numpy as np
import os

def counts_displs_1d(M: int, size: int):
    base = M // size
    rem = M % size
    counts = np.array([base + (1 if r < rem else 0) for r in range(size)], dtype=np.int64)
    displs = np.zeros(size, dtype=np.int64)
    displs[1:] = np.cumsum(counts[:-1])
    return counts, displs

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # Задай длину вектора тут (можно поменять)
    M = 1_000_000

    # counts/displs для Scatterv
    counts, displs = counts_displs_1d(M, size)
    local_M = int(counts[rank])

    # rank0 генерирует данные
    if rank == 0:
        a = np.arange(1, M + 1, dtype=np.float64)
    else:
        a = None

    a_part = np.empty(local_M, dtype=np.float64)

    # Scatterv: раздаём куски вектора
    comm.Scatterv([a, counts, displs, MPI.DOUBLE], [a_part, MPI.DOUBLE], root=0)

    comm.Barrier()
    t0 = MPI.Wtime()

    # локальная часть скалярного произведения
    local_dot = float(np.dot(a_part, a_part))

    # Вариант A: Reduce на rank0
    dot_reduce = comm.reduce(local_dot, op=MPI.SUM, root=0)

    # Вариант B: Allreduce на всех
    dot_all = comm.allreduce(local_dot, op=MPI.SUM)

    comm.Barrier()
    t1 = MPI.Wtime()
    t_par = t1 - t0
    t_par_max = comm.reduce(t_par, op=MPI.MAX, root=0)

    if rank == 0:
        dot_seq = float(np.dot(a, a))
        err_reduce = abs(dot_seq - dot_reduce)
        err_all = abs(dot_seq - dot_all)

        print(f"[DOT] M={M}, size={size}, T_par(max)={t_par_max:.6f} s")
        print(f"  seq      = {dot_seq:.6e}")
        print(f"  reduce   = {dot_reduce:.6e}, |err|={err_reduce:.3e}")
        print(f"  allreduce= {dot_all:.6e}, |err|={err_all:.3e}")

if __name__ == "__main__":
    main()
