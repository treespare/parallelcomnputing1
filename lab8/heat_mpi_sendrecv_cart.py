import numpy as np
from mpi4py import MPI
from utils import make_grid, u_init, u_left, u_right, split_counts_displs, local_range_from_counts_displs

def solve_mpi_sendrecv_cart(eps=10**(-1.5), N=200, M=20_000):
    comm = MPI.COMM_WORLD
    p = comm.Get_size()
    rank = comm.Get_rank()

    # 1D топология
    comm_cart = comm.Create_cart(dims=[p], periods=[False], reorder=True)
    rank = comm_cart.Get_rank()
    left, right = comm_cart.Shift(direction=0, disp=1)

    a, b = 0.0, 1.0
    t0, T = 0.0, 6.0
    x, t, h, tau = make_grid(a, b, t0, T, N, M)
    npoints = N + 1

    counts, displs = (split_counts_displs(npoints, p) if rank == 0 else (None, None))
    counts = comm_cart.bcast(counts, root=0)
    displs = comm_cart.bcast(displs, root=0)

    start_i, end_i = local_range_from_counts_displs(counts, displs, rank)
    local_n = end_i - start_i

    # root готовит начальный слой
    if rank == 0:
        u0 = np.array([u_init(xi) for xi in x], dtype=float)
        u0[0] = u_left(t0)
        u0[-1] = u_right(t0)
    else:
        u0 = None

    u_local = np.empty(local_n, dtype=float)
    comm_cart.Scatterv([u0, counts, displs, MPI.DOUBLE], u_local, root=0)

    # ghost-слой: [ghostL | local | ghostR]
    u_prev = np.empty(local_n + 2, dtype=float)
    u_next = np.empty(local_n + 2, dtype=float)
    u_prev[1:-1] = u_local

    t_start = MPI.Wtime()
    for m in range(M):
        # 1) обмен граничными значениями (u_prev слой m)
        # отправляем левую реальную точку соседу слева, получаем ghostL от левого
        if left != MPI.PROC_NULL:
            comm_cart.Sendrecv(
                sendbuf=np.array(u_prev[1], dtype=np.float64), dest=left, sendtag=0,
                recvbuf=u_prev[0:1], source=left, recvtag=1
            )
        else:
            # если нет соседа слева, это глобальная граница x=a
            u_prev[0] = u_prev[1]

        if right != MPI.PROC_NULL:
            comm_cart.Sendrecv(
                sendbuf=np.array(u_prev[-2], dtype=np.float64), dest=right, sendtag=1,
                recvbuf=u_prev[-1:], source=right, recvtag=0
            )
        else:
            # глобальная граница x=b
            u_prev[-1] = u_prev[-2]

        # 2) считаем следующий слой на локальных точках
        # внутренние локальные индексы 1..local_n (в u_prev)
        # обновляем только те точки, которые НЕ являются глобальными границами
        u_next[:] = u_prev

        # глобальный индекс для локальной точки i_local (0..local_n-1) -> i_global = start_i + i_local
        # u_prev[1+i_local] соответствует глобальному i_global
        for i_local in range(local_n):
            i_global = start_i + i_local
            if i_global == 0:
                u_next[1+i_local] = u_left(t[m+1])
                continue
            if i_global == npoints - 1:
                u_next[1+i_local] = u_right(t[m+1])
                continue

            center = u_prev[1+i_local]
            up = u_prev[2+i_local]
            um = u_prev[i_local]

            d2 = (up - 2*center + um) / (h*h)
            d1 = (up - um) / (2*h)
            u_next[1+i_local] = center + eps*tau*d2 + tau*center*d1 + tau*(center**3)

        # 3) swap слоёв
        u_prev, u_next = u_next, u_prev

    t_end = MPI.Wtime()

    # собрать финальный слой
    u_local = u_prev[1:-1].copy()
    u_final = np.empty(npoints, dtype=float) if rank == 0 else None
    comm_cart.Gatherv(u_local, [u_final, counts, displs, MPI.DOUBLE], root=0)

    return (u_final, t_end - t_start) if rank == 0 else (None, None)

if __name__ == "__main__":
    u_final, elapsed = solve_mpi_sendrecv_cart()
    if u_final is not None:
        print(f"[MPI Sendrecv+Cart] time={elapsed:.6f} s  u_mid={u_final[len(u_final)//2]:.6f}")
