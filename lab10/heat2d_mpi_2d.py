import numpy as np
from mpi4py import MPI
from utils import *

def split_1d(n, p, r):
    base = n // p
    rem = n % p
    if r < rem:
        s = r * (base + 1)
        e = s + base + 1
    else:
        s = rem * (base + 1) + (r - rem) * base
        e = s + base
    return s, e

def solve_mpi_2d(eps=10**(-1.5), Nx=50, Ny=50, M=500):
    comm = MPI.COMM_WORLD
    size = comm.Get_size()

    # процессы образуют квадратную сетку
    p_row = int(np.sqrt(size))
    p_col = p_row
    assert p_row * p_col == size, "Число процессов должно быть квадратом"

    comm_cart = comm.Create_cart(
        dims=(p_row, p_col),
        periods=(False, False),
        reorder=True
    )

    rank = comm_cart.Get_rank()
    my_row, my_col = comm_cart.Get_coords(rank)

    x, y, t, hx, hy, tau = make_grid(Nx=Nx, Ny=Ny, M=M)

    # разбиение области
    xs, xe = split_1d(Nx+1, p_col, my_col)
    ys, ye = split_1d(Ny+1, p_row, my_row)

    nx = xe - xs
    ny = ye - ys

    # размеры с ghost-слоями
    nx_aux = nx + (2 if 0 < my_col < p_col-1 else 1)
    ny_aux = ny + (2 if 0 < my_row < p_row-1 else 1)

    u_prev = np.zeros((nx_aux, ny_aux), dtype=np.float64)
    u_next = np.zeros_like(u_prev)

    # инициализация
    for i in range(1, nx_aux-1):
        for j in range(1, ny_aux-1):
            gi = xs + i - 1
            gj = ys + j - 1
            u_prev[i, j] = u_init(x[gi], y[gj], eps)

    # соседи
    left, right = comm_cart.Shift(1, 1)
    down, up = comm_cart.Shift(0, 1)

    comm_cart.Barrier()
    t0 = MPI.Wtime()

    for m in range(M):
        # вычисления
        for i in range(1, nx_aux-1):
            for j in range(1, ny_aux-1):
                d2x = (u_prev[i+1,j] - 2*u_prev[i,j] + u_prev[i-1,j]) / hx**2
                d2y = (u_prev[i,j+1] - 2*u_prev[i,j] + u_prev[i,j-1]) / hy**2
                d1x = (u_prev[i+1,j] - u_prev[i-1,j]) / (2*hx)
                d1y = (u_prev[i,j+1] - u_prev[i,j-1]) / (2*hy)

                u_next[i,j] = u_prev[i,j] + tau * (
                    eps*(d2x + d2y)
                    + u_prev[i,j]*(d1x + d1y)
                    + u_prev[i,j]**3
                )

        # === обмен по x (строки) ===
        if left != MPI.PROC_NULL:
            comm_cart.Sendrecv(
                sendbuf=[u_next[1, :], ny_aux, MPI.DOUBLE],
                dest=left, sendtag=0,
                recvbuf=[u_next[0, :], ny_aux, MPI.DOUBLE],
                source=left, recvtag=MPI.ANY_TAG
            )

        if right != MPI.PROC_NULL:
            comm_cart.Sendrecv(
                sendbuf=[u_next[-2, :], ny_aux, MPI.DOUBLE],
                dest=right, sendtag=1,
                recvbuf=[u_next[-1, :], ny_aux, MPI.DOUBLE],
                source=right, recvtag=MPI.ANY_TAG
            )

        # === обмен по y (столбцы через временные буферы) ===
        if down != MPI.PROC_NULL:
            send = u_next[:, 1].copy()
            recv = np.empty(nx_aux, dtype=np.float64)
            comm_cart.Sendrecv(
                sendbuf=[send, nx_aux, MPI.DOUBLE],
                dest=down, sendtag=2,
                recvbuf=[recv, nx_aux, MPI.DOUBLE],
                source=down, recvtag=MPI.ANY_TAG
            )
            u_next[:, 0] = recv

        if up != MPI.PROC_NULL:
            send = u_next[:, -2].copy()
            recv = np.empty(nx_aux, dtype=np.float64)
            comm_cart.Sendrecv(
                sendbuf=[send, nx_aux, MPI.DOUBLE],
                dest=up, sendtag=3,
                recvbuf=[recv, nx_aux, MPI.DOUBLE],
                source=up, recvtag=MPI.ANY_TAG
            )
            u_next[:, -1] = recv

        u_prev, u_next = u_next, u_prev

    comm_cart.Barrier()
    t1 = MPI.Wtime()

    if rank == 0:
        print(f"[MPI 2D] P={size}, time={t1 - t0:.6f} s")

if __name__ == "__main__":
    solve_mpi_2d()

