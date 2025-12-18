import numpy as np
from mpi4py import MPI
from utils import *

def solve_mpi_1d(eps=10**(-1.5), Nx=50, Ny=50, M=500):
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    x, y, t, hx, hy, tau = make_grid(Nx=Nx, Ny=Ny, M=M)

    # разбиение по x
    counts = [(Nx+1)//size + (1 if r < (Nx+1)%size else 0) for r in range(size)]
    displs = np.cumsum([0]+counts[:-1])

    nx = counts[rank]
    nx_aux = nx + 2 if 0 < rank < size-1 else nx + 1

    u_prev = np.zeros((nx_aux, Ny+1))
    u_next = np.zeros_like(u_prev)

    # init
    for i in range(1, nx_aux-1):
        gi = displs[rank] + i - 1
        for j in range(Ny+1):
            u_prev[i,j] = u_init(x[gi], y[j], eps)

    comm.Barrier()
    t0 = MPI.Wtime()

    for m in range(M):
        for i in range(1, nx_aux-1):
            for j in range(1, Ny):
                d2x = (u_prev[i+1,j]-2*u_prev[i,j]+u_prev[i-1,j])/hx**2
                d2y = (u_prev[i,j+1]-2*u_prev[i,j]+u_prev[i,j-1])/hy**2
                d1x = (u_prev[i+1,j]-u_prev[i-1,j])/(2*hx)
                d1y = (u_prev[i,j+1]-u_prev[i,j-1])/(2*hy)
                u_next[i,j] = u_prev[i,j] + tau*(eps*(d2x+d2y)
                                + u_prev[i,j]*(d1x+d1y)
                                + u_prev[i,j]**3)

        # обмен по x
        if rank > 0:
            comm.Sendrecv(u_next[1,:], rank-1, recvbuf=u_next[0,:])
        if rank < size-1:
            comm.Sendrecv(u_next[-2,:], rank+1, recvbuf=u_next[-1,:])

        u_prev, u_next = u_next, u_prev

    comm.Barrier()
    t1 = MPI.Wtime()

    if rank == 0:
        print(f"[MPI 1D] P={size}, time={t1-t0:.6f} s")

if __name__ == "__main__":
    solve_mpi_1d()
