import numpy as np
from mpi4py import MPI
import time
import argparse

from thomas_seq import thomas
from utils import generate_system


def split_ranges(n, p, r):
    base = n // p
    rem = n % p
    if r < rem:
        start = r * (base + 1)
        end = start + base + 1
    else:
        start = rem * (base + 1) + (r - rem) * base
        end = start + base
    return start, end  # [start, end)


def scatter_tridiag(a, b, c, d, comm):
    """
    Рассылаем трёхдиагональную СЛАУ по блокам.
    Возвращаем локальные la,lb,lc,ld + глобальные start/end + n.
    """
    rank = comm.Get_rank()
    size = comm.Get_size()

    n = len(b) if rank == 0 else None
    n = comm.bcast(n, root=0)

    start, end = split_ranges(n, size, rank)
    ln = end - start

    # b,d через Scatterv
    lb = np.empty(ln, dtype=np.float64)
    ld = np.empty(ln, dtype=np.float64)

    counts = np.array([split_ranges(n, size, r)[1] - split_ranges(n, size, r)[0]
                       for r in range(size)], dtype=np.int32)
    displs = np.array([split_ranges(n, size, r)[0] for r in range(size)], dtype=np.int32)

    comm.Scatterv([b if rank == 0 else None, counts, displs, MPI.DOUBLE], lb, root=0)
    comm.Scatterv([d if rank == 0 else None, counts, displs, MPI.DOUBLE], ld, root=0)

    # a,c локальные (между локальными i и i+1)
    la = np.empty(max(ln - 1, 0), dtype=np.float64)
    lc = np.empty(max(ln - 1, 0), dtype=np.float64)

    if ln > 1:
        if rank == 0:
            la[:] = a[start:end - 1]
            lc[:] = c[start:end - 1]
            for r in range(1, size):
                s, e = split_ranges(n, size, r)
                lnr = e - s
                if lnr > 1:
                    comm.Send(a[s:e - 1].astype(np.float64, copy=False), dest=r, tag=100 + r)
                    comm.Send(c[s:e - 1].astype(np.float64, copy=False), dest=r, tag=200 + r)
        else:
            comm.Recv(la, source=0, tag=100 + rank)
            comm.Recv(lc, source=0, tag=200 + rank)

    return la, lb, lc, ld, start, end, n


def gather_vector(x_local, comm, n):
    rank = comm.Get_rank()
    size = comm.Get_size()

    counts = np.array([split_ranges(n, size, r)[1] - split_ranges(n, size, r)[0]
                       for r in range(size)], dtype=np.int32)
    displs = np.array([split_ranges(n, size, r)[0] for r in range(size)], dtype=np.int32)

    x_global = np.empty(n, dtype=np.float64) if rank == 0 else None
    comm.Gatherv(x_local, [x_global, counts, displs, MPI.DOUBLE], root=0)
    return x_global


def solve_tridiag_spike_mpi(a, b, c, d, comm):
    """
    SPIKE/Partitioned Thomas:
    Каждый процесс решает 3 локальные СЛАУ:
      A_k y = d_k
      A_k v = e1
      A_k w = en
    Затем rank0 собирает редуцированную систему на 2P неизвестных (границы блоков)
    и решает её (она маленькая, решаем плотным solve).
    После чего каждый процесс восстанавливает свой x_k.
    """
    rank = comm.Get_rank()
    size = comm.Get_size()

    # 1) scatter
    la, lb, lc, ld, start, end, n = scatter_tridiag(a, b, c, d, comm)
    ln = end - start

    # Глобальные коэффициенты связи блока с соседями:
    # alpha = a[start-1] (влияние x[start-1] на первое уравнение блока), если start>0
    # beta  = c[end-1]   (влияние x[end]     на последнее уравнение блока), если end<n
    alpha = 0.0
    beta = 0.0
    if rank == 0:
        alpha = 0.0
        beta = c[end - 1] if end < n else 0.0
    else:
        # alpha и beta отправим с rank0 (чтобы не рассылать a,c полностью)
        pass

    # Рассылаем alpha/beta всем процессам (они зависят от start/end, проще через root расчёт)
    if rank == 0:
        alphas = np.zeros(size, dtype=np.float64)
        betas = np.zeros(size, dtype=np.float64)
        for r in range(size):
            s, e = split_ranges(n, size, r)
            alphas[r] = a[s - 1] if s > 0 else 0.0
            betas[r] = c[e - 1] if e < n else 0.0
    else:
        alphas = None
        betas = None

    alpha = comm.scatter(alphas, root=0)
    beta = comm.scatter(betas, root=0)

    # 2) локальные решения
    # y = A_k^{-1} d_k
    y = thomas(la, lb, lc, ld)

    # v = A_k^{-1} e1
    e1 = np.zeros(ln, dtype=np.float64)
    e1[0] = 1.0
    v = thomas(la, lb, lc, e1)

    # w = A_k^{-1} en
    en = np.zeros(ln, dtype=np.float64)
    en[-1] = 1.0
    w = thomas(la, lb, lc, en)

    # Вытаскиваем только то, что нужно для редуцированной системы
    yL, yR = y[0], y[-1]
    vL, vR = v[0], v[-1]
    wL, wR = w[0], w[-1]

    local_pack = np.array([yL, yR, vL, vR, wL, wR, alpha, beta], dtype=np.float64)
    packs = comm.gather(local_pack, root=0)

    # 3) rank0 собирает и решает редуцированную систему на 2*size неизвестных
    # неизвестные u = [L0, R0, L1, R1, ..., L_{P-1}, R_{P-1}]
    u = None
    if rank == 0:
        P = size
        m = 2 * P
        M = np.zeros((m, m), dtype=np.float64)
        rhs = np.zeros(m, dtype=np.float64)

        # helper to access packed values
        def pk(k):
            yL, yR, vL, vR, wL, wR, alpha_k, beta_k = packs[k]
            return yL, yR, vL, vR, wL, wR, alpha_k, beta_k

        for k in range(P):
            yLk, yRk, vLk, vRk, wLk, wRk, alphak, betak = pk(k)

            # Eq for Lk:  Lk + alphak*vLk * R_{k-1} + betak*wLk * L_{k+1} = yLk
            rowL = 2 * k
            M[rowL, 2 * k] = 1.0
            rhs[rowL] = yLk
            if k - 1 >= 0:
                M[rowL, 2 * (k - 1) + 1] = alphak * vLk
            if k + 1 < P:
                M[rowL, 2 * (k + 1)] = betak * wLk

            # Eq for Rk:  Rk + alphak*vRk * R_{k-1} + betak*wRk * L_{k+1} = yRk
            rowR = 2 * k + 1
            M[rowR, 2 * k + 1] = 1.0
            rhs[rowR] = yRk
            if k - 1 >= 0:
                M[rowR, 2 * (k - 1) + 1] = alphak * vRk
            if k + 1 < P:
                M[rowR, 2 * (k + 1)] = betak * wRk

        u = np.linalg.solve(M, rhs)

    u = comm.bcast(u, root=0)

    # 4) восстановление локального решения:
    # x_k = y_k - alpha_k * x_prevR * v_k - beta_k * x_nextL * w_k
    prevR = u[2 * (rank - 1) + 1] if rank > 0 else 0.0
    nextL = u[2 * (rank + 1)] if rank < size - 1 else 0.0

    x_local = y - alpha * prevR * v - beta * nextL * w

    # 5) сбор полного решения на rank0
    x_global = gather_vector(x_local, comm, n)
    return x_global


def rel_error(x, y):
    return np.linalg.norm(x - y) / (np.linalg.norm(y) + 1e-15)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--check", action="store_true", help="сравнить MPI с последовательным thomas")
    parser.add_argument("--bench", action="store_true", help="замерить время MPI/SEQ и посчитать speedup/eff")
    args = parser.parse_args()

    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # Генерация на rank0
    if rank == 0:
        a, b, c, d = generate_system(args.n, seed=args.seed)
    else:
        a = b = c = d = None

    # --- замер MPI ---
    comm.Barrier()
    t0 = time.perf_counter()
    x_mpi = solve_tridiag_spike_mpi(a, b, c, d, comm)
    comm.Barrier()
    t1 = time.perf_counter()
    t_mpi = t1 - t0

    if rank == 0:
        print(f"[MPI] n={args.n}, P={size}, time={t_mpi:.6f} s")

    if args.check and rank == 0:
        # последовательное решение (быстрое, O(n))
        x_seq = thomas(a, b, c, d)
        e = rel_error(x_mpi, x_seq)
        print(f"[CHECK] rel_error(MPI, SEQ) = {e:.3e}")

    if args.bench and rank == 0:
        # последовательное время
        t2 = time.perf_counter()
        _ = thomas(a, b, c, d)
        t3 = time.perf_counter()
        t_seq = t3 - t2

        speedup = t_seq / t_mpi
        eff = speedup / size

        print(f"[SEQ] time={t_seq:.6f} s")
        print(f"[SPEEDUP] S={speedup:.3f}")
        print(f"[EFF]     E={eff:.3f}")


if __name__ == "__main__":
    main()
