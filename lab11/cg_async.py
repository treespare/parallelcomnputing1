from mpi4py import MPI
import numpy as np

def split_1d(n, p, r):
    base = n // p
    rem = n % p
    if r < rem:
        s = r*(base+1); e = s+base+1
    else:
        s = rem*(base+1) + (r-rem)*base; e = s+base
    return s, e

def apply_A_local(x_loc, left_ghost, right_ghost, h):
    n = len(x_loc)
    Ax = np.empty_like(x_loc)
    invh2 = 1.0/(h*h)
    for i in range(n):
        xm = left_ghost if i == 0 else x_loc[i-1]
        xp = right_ghost if i == n-1 else x_loc[i+1]
        Ax[i] = (2*x_loc[i] - xm - xp) * invh2
    return Ax

def exchange_ghosts_async(comm, x_loc):
    rank = comm.Get_rank()
    p = comm.Get_size()
    left = rank-1 if rank > 0 else MPI.PROC_NULL
    right = rank+1 if rank < p-1 else MPI.PROC_NULL

    sendL = np.array(x_loc[0], dtype=np.float64)
    sendR = np.array(x_loc[-1], dtype=np.float64)
    recvL = np.array(0.0, dtype=np.float64)
    recvR = np.array(0.0, dtype=np.float64)

    reqs = []
    if left != MPI.PROC_NULL:
        reqs.append(comm.Irecv(recvL, source=left, tag=1))
        reqs.append(comm.Isend(sendL, dest=left, tag=0))
    if right != MPI.PROC_NULL:
        reqs.append(comm.Irecv(recvR, source=right, tag=0))
        reqs.append(comm.Isend(sendR, dest=right, tag=1))

    MPI.Request.Waitall(reqs)

    return (float(recvL) if left != MPI.PROC_NULL else 0.0,
            float(recvR) if right != MPI.PROC_NULL else 0.0)

def cg_async(N=20_000, maxit=200, tol=1e-8):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    p = comm.Get_size()

    s, e = split_1d(N, p, rank)
    nloc = e - s
    h = 1.0/(N+1)

    x = np.zeros(nloc, dtype=np.float64)
    b = np.ones(nloc, dtype=np.float64)

    leftg, rightg = exchange_ghosts_async(comm, x)
    Ax = apply_A_local(x, leftg, rightg, h)
    r = b - Ax
    pvec = r.copy()

    rr_local = np.dot(r, r)
    rr = comm.allreduce(rr_local, op=MPI.SUM)

    it = 0
    while it < maxit and rr > tol*tol:
        leftg, rightg = exchange_ghosts_async(comm, pvec)
        Ap = apply_A_local(pvec, leftg, rightg, h)

        pAp_local = np.dot(pvec, Ap)
        pAp = comm.allreduce(pAp_local, op=MPI.SUM)

        alpha = rr / pAp
        x += alpha * pvec
        r -= alpha * Ap

        rr_new_local = np.dot(r, r)
        rr_new = comm.allreduce(rr_new_local, op=MPI.SUM)

        beta = rr_new / rr
        pvec = r + beta * pvec
        rr = rr_new
        it += 1

    if rank == 0:
        print(f"[CG async] it={it} rr={rr:.3e}")

if __name__ == "__main__":
    cg_async()
