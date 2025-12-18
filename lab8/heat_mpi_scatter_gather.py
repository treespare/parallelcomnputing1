import numpy as np
from mpi4py import MPI
from utils import make_grid, u_init, u_left, u_right, step_explicit, split_counts_displs, local_range_from_counts_displs

def solve_mpi_scatter_gather(eps=10**(-1.5), N=800, M=300_000):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    p = comm.Get_size()

    a, b = 0.0, 1.0
    t0, T = 0.0, 6.0
    x, t, h, tau = make_grid(a, b, t0, T, N, M)
    npoints = N + 1

    counts, displs = (split_counts_displs(npoints, p) if rank == 0 else (None, None))
    counts = comm.bcast(counts, root=0)
    displs = comm.bcast(displs, root=0)

    start_i, end_i = local_range_from_counts_displs(counts, displs, rank)
    local_n = end_i - start_i

    # глобальный начальный слой на root
    if rank == 0:
        u_global = np.array([u_init(xi) for xi in x], dtype=float)
        u_global[0] = u_left(t0)
        u_global[-1] = u_right(t0)
    else:
        u_global = None

    u_local = np.empty(local_n, dtype=float)
    comm.Scatterv([u_global, counts, displs, MPI.DOUBLE], u_local, root=0)

    # основной цикл: собрали весь слой -> обновили -> снова раскидали
    t_start = MPI.Wtime()
    for m in range(M):
        # Собрать на root весь u_global
        if rank == 0:
            u_global = np.empty(npoints, dtype=float)
        comm.Gatherv(u_local, [u_global, counts, displs, MPI.DOUBLE], root=0)

        # Root считает следующий слой полностью (по сути последовательный апдейт)
        # и снова рассылает. Это "наивная" версия Scatter/Gather.
        if rank == 0:
            u_next = step_explicit(u_global, eps, tau, h)
            tm1 = t[m+1]
            u_next[0] = u_left(tm1)
            u_next[-1] = u_right(tm1)
            u_global = u_next

        comm.Scatterv([u_global, counts, displs, MPI.DOUBLE], u_local, root=0)

    t_end = MPI.Wtime()

    # в конце соберем решение на root
    if rank == 0:
        u_final = np.empty(npoints, dtype=float)
    else:
        u_final = None
    comm.Gatherv(u_local, [u_final, counts, displs, MPI.DOUBLE], root=0)

    return (u_final, t_end - t_start) if rank == 0 else (None, None)

if __name__ == "__main__":
    u_final, elapsed = solve_mpi_scatter_gather()
    if u_final is not None:
        print(f"[MPI Scatter/Gather] time={elapsed:.6f} s  u_mid={u_final[len(u_final)//2]:.6f}")
