from mpi4py import MPI
import numpy as np
import os

def read_in_dat(base_dir: str, filename="in.dat"):
    with open(os.path.join(base_dir, filename), "r", encoding="utf-8") as f:
        p = f.read().split()
    return int(p[0]), int(p[1])  # M, N

def counts_displs_1d(n: int, size: int):
    base = n // size
    rem = n % size
    counts = np.array([base + (1 if r < rem else 0) for r in range(size)], dtype=np.int64)
    displs = np.zeros(size, dtype=np.int64)
    displs[1:] = np.cumsum(counts[:-1])
    return counts, displs

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    base_dir = os.path.dirname(os.path.abspath(__file__))

    # --- Чтение размеров ---
    if rank == 0:
        M, N = read_in_dat(base_dir, "in.dat")
    else:
        M, N = 0, 0
    M, N = comm.bcast((M, N), root=0)

    # --- Разбиения ---
    rcounts_M, displs_M = counts_displs_1d(M, size)   # по строкам
    rcounts_N, displs_N = counts_displs_1d(N, size)   # по компонентам x
    local_M = int(rcounts_M[rank])
    local_N = int(rcounts_N[rank])

    # --- Чтение A и b на rank0 + Scatterv ---
    if rank == 0:
        A = np.loadtxt(os.path.join(base_dir, "AData.dat"), dtype=np.float64).reshape(M, N)
        b = np.loadtxt(os.path.join(base_dir, "bData.dat"), dtype=np.float64).reshape(M)
        A_flat = np.ascontiguousarray(A.reshape(-1))
    else:
        A = None
        b = None
        A_flat = None

    sendcounts_A = (rcounts_M * N).astype(np.int64)
    displs_A = (displs_M * N).astype(np.int64)

    A_local_flat = np.empty(local_M * N, dtype=np.float64)
    comm.Scatterv([A_flat, sendcounts_A, displs_A, MPI.DOUBLE],
                  [A_local_flat, MPI.DOUBLE],
                  root=0)
    A_local = A_local_flat.reshape(local_M, N)

    b_local = np.empty(local_M, dtype=np.float64)
    comm.Scatterv([b, rcounts_M, displs_M, MPI.DOUBLE],
                  [b_local, MPI.DOUBLE],
                  root=0)

    # --- Инициализация CGLS ---
    # x распределённый
    x_part = np.zeros(local_N, dtype=np.float64)

    # r = b - A x ; при x=0 -> r=b
    r_local = b_local.copy()

    # s = A^T r (полный N через Allreduce суммы вкладов)
    s_temp = A_local.T @ r_local                      # (N,)
    s_full = np.empty(N, dtype=np.float64)
    comm.Allreduce([s_temp, MPI.DOUBLE], [s_full, MPI.DOUBLE], op=MPI.SUM)

    # распределённый s_part
    s_part = s_full[displs_N[rank]:displs_N[rank] + local_N].copy()

    # p = s
    p_part = s_part.copy()

    # gamma = s^T s
    gamma_local = float(np.dot(s_part, s_part))
    gamma = comm.allreduce(gamma_local, op=MPI.SUM)

    # параметры остановки
    eps = 1e-8
    max_iter = min(N, 2000)

    # --- Ядро: измеряем только цикл ---
    comm.Barrier()
    t0 = MPI.Wtime()

    it = 0
    for it in range(max_iter):
        # p_full нужен для A_local @ p_full
        p_full = np.empty(N, dtype=np.float64)
        comm.Allgatherv([p_part, MPI.DOUBLE],
                        [p_full, rcounts_N, displs_N, MPI.DOUBLE])

        # q = A p  (локально M)
        q_local = A_local @ p_full

        # delta = q^T q
        delta_local = float(np.dot(q_local, q_local))
        delta = comm.allreduce(delta_local, op=MPI.SUM)

        if delta == 0.0:
            break

        alpha = gamma / delta

        # x = x + alpha p  (только своя часть)
        x_part += alpha * p_part

        # r = r - alpha q  (локально)
        r_local -= alpha * q_local

        # s = A^T r  (полный через Allreduce)
        s_temp = A_local.T @ r_local
        comm.Allreduce([s_temp, MPI.DOUBLE], [s_full, MPI.DOUBLE], op=MPI.SUM)

        s_part = s_full[displs_N[rank]:displs_N[rank] + local_N].copy()

        gamma_new_local = float(np.dot(s_part, s_part))
        gamma_new = comm.allreduce(gamma_new_local, op=MPI.SUM)

        # критерий ранней остановки по ||A^T r|| (в CGLS это стандартный индикатор)
        if np.sqrt(gamma_new) < eps:
            gamma = gamma_new
            break

        beta = gamma_new / gamma
        p_part = s_part + beta * p_part
        gamma = gamma_new

    comm.Barrier()
    t1 = MPI.Wtime()
    t_par = t1 - t0
    t_par_max = comm.reduce(t_par, op=MPI.MAX, root=0)

    # --- Собираем x на rank0 ---
    if rank == 0:
        x = np.empty(N, dtype=np.float64)
    else:
        x = None

    comm.Gatherv([x_part, MPI.DOUBLE],
                 [x, rcounts_N, displs_N, MPI.DOUBLE],
                 root=0)

    # --- Верификация на rank0 ---
    if rank == 0:
        # Решение через lstsq
        x_np = np.linalg.lstsq(A, b, rcond=None)[0]
        max_err = np.max(np.abs(x - x_np))
        rel_err = np.linalg.norm(x - x_np) / (np.linalg.norm(x_np) + 1e-30)

        print(f"[CGLS FULL] M={M}, N={N}, size={size}, iters={it+1}, T_core(max)={t_par_max:.6f} s")
        print(f"  max|x-x_np|={max_err:.3e}, rel||x-x_np||={rel_err:.3e}")

        np.savetxt(os.path.join(base_dir, "Results_CGLS_full.dat"), x, fmt="%.18e")

if __name__ == "__main__":
    main()
