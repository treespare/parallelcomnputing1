import time
import numpy as np
from mpi4py import MPI

from utils import make_grid, u_init, u_left, u_right
from thomas import thomas


def split_ranges(n, p, r):
    base = n // p
    rem = n % p
    if r < rem:
        s = r * (base + 1)
        e = s + base + 1
    else:
        s = rem * (base + 1) + (r - rem) * base
        e = s + base
    return s, e


def scatter_vec(v, comm):
    rank = comm.Get_rank()
    p = comm.Get_size()
    n = len(v) if rank == 0 else None
    n = comm.bcast(n, root=0)

    counts = np.array([split_ranges(n, p, r)[1] - split_ranges(n, p, r)[0] for r in range(p)], dtype=np.int32)
    displs = np.array([split_ranges(n, p, r)[0] for r in range(p)], dtype=np.int32)

    s, e = split_ranges(n, p, rank)
    loc = np.empty(e - s, dtype=np.float64)

    comm.Scatterv([v if rank == 0 else None, counts, displs, MPI.DOUBLE], loc, root=0)
    return loc, (counts, displs, n)


def gather_vec(loc, meta, comm):
    counts, displs, n = meta
    rank = comm.Get_rank()
    out = np.empty(n, dtype=np.float64) if rank == 0 else None
    comm.Gatherv(loc, [out, counts, displs, MPI.DOUBLE], root=0)
    return out


def scatter_tridiag(a, b, c, d, comm):
    """
    a,b,c,d - глобальные на root (a,c длины n-1; b,d длины n)
    Возвращает локальные la,lb,lc,ld + meta + (start,end)
    """
    rank = comm.Get_rank()
    p = comm.Get_size()
    n = len(b) if rank == 0 else None
    n = comm.bcast(n, root=0)

    start, end = split_ranges(n, p, rank)
    ln = end - start

    counts = np.array([split_ranges(n, p, r)[1] - split_ranges(n, p, r)[0] for r in range(p)], dtype=np.int32)
    displs = np.array([split_ranges(n, p, r)[0] for r in range(p)], dtype=np.int32)
    meta = (counts, displs, n)

    lb = np.empty(ln, dtype=np.float64)
    ld = np.empty(ln, dtype=np.float64)
    comm.Scatterv([b if rank == 0 else None, counts, displs, MPI.DOUBLE], lb, root=0)
    comm.Scatterv([d if rank == 0 else None, counts, displs, MPI.DOUBLE], ld, root=0)

    la = np.empty(max(ln - 1, 0), dtype=np.float64)
    lc = np.empty(max(ln - 1, 0), dtype=np.float64)

    if ln > 1:
        if rank == 0:
            la[:] = a[start:end-1]
            lc[:] = c[start:end-1]
            for r in range(1, p):
                s, e = split_ranges(n, p, r)
                if e - s > 1:
                    comm.Send(a[s:e-1], dest=r, tag=100 + r)
                    comm.Send(c[s:e-1], dest=r, tag=200 + r)
        else:
            comm.Recv(la, source=0, tag=100 + rank)
            comm.Recv(lc, source=0, tag=200 + rank)

    return la, lb, lc, ld, meta, start, end


def spike_solve_tridiag(a, b, c, d, comm):
    """
    SPIKE solver для трёхдиагональной СЛАУ.
    Возвращает x на root, иначе None.
    """
    rank = comm.Get_rank()
    p = comm.Get_size()

    la, lb, lc, ld, meta, start, end = scatter_tridiag(a, b, c, d, comm)
    ln = end - start
    n = meta[2]

    # alpha = связь с левым блоком (A[start, start-1]) => global lower at index start-1
    # beta  = связь с правым блоком (A[end-1, end])    => global upper at index end-1
    if rank == 0:
        alphas = np.zeros(p, dtype=np.float64)
        betas = np.zeros(p, dtype=np.float64)
        for r in range(p):
            s, e = split_ranges(n, p, r)
            alphas[r] = a[s-1] if s > 0 else 0.0
            betas[r] = c[e-1] if e < n else 0.0
    else:
        alphas = betas = None

    alpha = comm.scatter(alphas, root=0)
    beta = comm.scatter(betas, root=0)

    # локальные 3 решения
    y = thomas(la, lb, lc, ld)

    e1 = np.zeros(ln, dtype=np.float64); e1[0] = 1.0
    v = thomas(la, lb, lc, e1)

    en = np.zeros(ln, dtype=np.float64); en[-1] = 1.0
    w = thomas(la, lb, lc, en)

    pack = np.array([y[0], y[-1], v[0], v[-1], w[0], w[-1], alpha, beta], dtype=np.float64)
    packs = comm.gather(pack, root=0)

    u = None
    if rank == 0:
        P = p
        m = 2 * P
        Mred = np.zeros((m, m), dtype=np.float64)
        rhs = np.zeros(m, dtype=np.float64)

        for k in range(P):
            yL, yR, vL, vR, wL, wR, ak, bk = packs[k]
            rowL = 2*k
            rowR = 2*k + 1

            # Lk + ak*vL*R_{k-1} + bk*wL*L_{k+1} = yL
            Mred[rowL, 2*k] = 1.0
            rhs[rowL] = yL
            if k-1 >= 0:
                Mred[rowL, 2*(k-1)+1] = ak * vL
            if k+1 < P:
                Mred[rowL, 2*(k+1)] = bk * wL

            # Rk + ak*vR*R_{k-1} + bk*wR*L_{k+1} = yR
            Mred[rowR, 2*k+1] = 1.0
            rhs[rowR] = yR
            if k-1 >= 0:
                Mred[rowR, 2*(k-1)+1] = ak * vR
            if k+1 < P:
                Mred[rowR, 2*(k+1)] = bk * wR

        u = np.linalg.solve(Mred, rhs)

    u = comm.bcast(u, root=0)
    prevR = u[2*(rank-1)+1] if rank > 0 else 0.0
    nextL = u[2*(rank+1)] if rank < p-1 else 0.0

    x_loc = y - alpha*prevR*v - beta*nextL*w

    x = gather_vec(x_loc, meta, comm)
    return x


# --- ROS1 pieces (как в seq, но на root формируем глобальные диагонали/правую часть) ---

def f_rhs(y_int, t, h, N, eps):
    n = N - 1
    out = np.empty(n, dtype=np.float64)
    ul = u_left(t)
    ur = u_right(t)

    out[0] = (eps*(y_int[1] - 2*y_int[0] + ul)/h**2
              + y_int[0]*(y_int[1] - ul)/(2*h)
              + y_int[0]**3)
    for i in range(1, n-1):
        out[i] = (eps*(y_int[i+1] - 2*y_int[i] + y_int[i-1])/h**2
                  + y_int[i]*(y_int[i+1] - y_int[i-1])/(2*h)
                  + y_int[i]**3)
    out[n-1] = (eps*(ur - 2*y_int[n-1] + y_int[n-2])/h**2
                + y_int[n-1]*(ur - y_int[n-2])/(2*h)
                + y_int[n-1]**3)
    return out

def diagonal_preparation(y_int, t, h, N, eps, tau, alpha):
    n = N - 1
    a = np.empty(n-1, dtype=np.float64)
    b = np.empty(n, dtype=np.float64)
    c = np.empty(n-1, dtype=np.float64)

    ul = u_left(t)
    ur = u_right(t)

    b[0] = 1.0 - alpha*tau*(-2*eps/h**2 + (y_int[1] - ul)/(2*h) + 3*y_int[0]**2)
    c[0] = -alpha*tau*(eps/h**2 + y_int[0]/(2*h))
    for i in range(1, n-1):
        a[i-1] = -alpha*tau*(eps/h**2 - y_int[i]/(2*h))
        b[i]   = 1.0 - alpha*tau*(-2*eps/h**2 + (y_int[i+1] - y_int[i-1])/(2*h) + 3*y_int[i]**2)
        c[i]   = -alpha*tau*(eps/h**2 + y_int[i]/(2*h))
    a[n-2] = -alpha*tau*(eps/h**2 - y_int[n-1]/(2*h))
    b[n-1] = 1.0 - alpha*tau*(-2*eps/h**2 + (ur - y_int[n-2])/(2*h) + 3*y_int[n-1]**2)
    return a, b, c


def solve_ros1_mpi(N=200, M=300, T=2.0, eps=10**(-1.5), alpha=0.5):
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()

    x, t, h, tau = make_grid(N=N, M=M, T=T)

    # y на root (внутренние)
    if rank == 0:
        y = np.array([u_init(xi) for xi in x[1:-1]], dtype=np.float64)
    else:
        y = None

    comm.Barrier()
    t0 = MPI.Wtime()

    for m in range(M):
        tm = t[m]

        if rank == 0:
            rhs = f_rhs(y, tm + tau/2, h, N, eps)
            a, b, c = diagonal_preparation(y, tm, h, N, eps, tau, alpha)
        else:
            rhs = a = b = c = None

        w = spike_solve_tridiag(a, b, c, rhs, comm)

        if rank == 0:
            y = y + tau * w

    comm.Barrier()
    t1 = MPI.Wtime()

    if rank == 0:
        u_full = np.empty(N+1, dtype=np.float64)
        u_full[0] = u_left(t[-1])
        u_full[-1] = u_right(t[-1])
        u_full[1:-1] = y
        return x, u_full, (t1 - t0)
    return None, None, None


if __name__ == "__main__":
    x, uT, elapsed = solve_ros1_mpi()
    if uT is not None:
        print(f"[ROS1 MPI] time={elapsed:.6f} s  u_mid={uT[len(uT)//2]:.6f}")
