from mpi4py import MPI
import numpy as np
import os
import math
import sys


def auxiliary_arrays_determination(L: int, num: int):
    base = L // num
    rem = L % num
    rcounts = np.array([base + (1 if i < rem else 0) for i in range(num)], dtype=np.int64)
    displs = np.zeros(num, dtype=np.int64)
    displs[1:] = np.cumsum(rcounts[:-1])
    return rcounts, displs


def read_in_dat(base_dir: str):
    with open(os.path.join(base_dir, "in.dat"), "r", encoding="utf-8") as f:
        M, N = map(int, f.read().split())
    return M, N


def load_A_block_2d(comm, num_row, num_col, my_row, my_col,
                    rcounts_M, displs_M, rcounts_N, displs_N,
                    M_part, N_part, base_dir):
    """
    (Оставлено как у тебя) — простая схема:
    rank0 читает A_full и отправляет полосы на (i,0), дальше Scatterv по строке.
    """
    rank = comm.Get_rank()

    if rank == 0:
        M = int(np.sum(rcounts_M))
        N = int(np.sum(rcounts_N))
        A_full = np.loadtxt(os.path.join(base_dir, "AData.dat"), dtype=np.float64).reshape(M, N)
    else:
        A_full = None

    # row-root (i,0)
    if my_col == 0:
        row_block = np.empty((M_part, int(np.sum(rcounts_N))), dtype=np.float64)
        if rank == 0 and my_row == 0:
            row_block[:, :] = A_full[displs_M[0]:displs_M[0] + rcounts_M[0], :]
        else:
            if rank != 0:
                comm.Recv([row_block, MPI.DOUBLE], source=0, tag=2000 + my_row)
    else:
        row_block = None

    if rank == 0:
        for i in range(1, num_row):
            rows_i = int(rcounts_M[i])
            buf = np.ascontiguousarray(A_full[displs_M[i]:displs_M[i] + rows_i, :])
            dest = i * num_col + 0
            comm.Send([buf, MPI.DOUBLE], dest=dest, tag=2000 + i)

    comm_row = comm.Split(color=my_row, key=rank)

    sendcounts_A = (rcounts_N * M_part).astype(np.int64)
    displs_A = np.zeros(num_col, dtype=np.int64)
    displs_A[1:] = np.cumsum(sendcounts_A[:-1])

    if my_col == 0:
        packed = np.concatenate([
            np.ascontiguousarray(row_block[:, displs_N[j]:displs_N[j] + rcounts_N[j]]).ravel()
            for j in range(num_col)
        ])
    else:
        packed = None

    A_part_flat = np.empty(M_part * N_part, dtype=np.float64)
    comm_row.Scatterv([packed, sendcounts_A, displs_A, MPI.DOUBLE],
                      [A_part_flat, MPI.DOUBLE],
                      root=0)
    comm_row.Free()

    return A_part_flat.reshape(M_part, N_part)


def scatter_xN_to_first_row(comm_row0, my_row, N_part, x_full, rcounts_N, displs_N):
    x_part = np.empty(N_part, dtype=np.float64)
    if my_row == 0:
        comm_row0.Scatterv([x_full, rcounts_N, displs_N, MPI.DOUBLE],
                           [x_part, MPI.DOUBLE],
                           root=0)
    return x_part


def scatter_bM_to_first_col(comm_col0, my_col, M_part, b_full, rcounts_M, displs_M):
    b_part = np.empty(M_part, dtype=np.float64)
    if my_col == 0:
        comm_col0.Scatterv([b_full, rcounts_M, displs_M, MPI.DOUBLE],
                           [b_part, MPI.DOUBLE],
                           root=0)
    return b_part


def matvec_Ax_2d(A_part, x_part, comm_row, M_part):
    """
    q = A @ x
    x_part уже есть у каждого процесса (после Bcast по столбцам).
    Reduce по строке => q_part на row_root (col==0, т.е. row_rank==0).
    """
    b_temp = A_part @ x_part  # (M_part,)
    row_rank = comm_row.Get_rank()
    if row_rank == 0:
        q_part = np.empty(M_part, dtype=np.float64)
    else:
        q_part = None
    comm_row.Reduce([b_temp, MPI.DOUBLE], [q_part, MPI.DOUBLE], op=MPI.SUM, root=0)
    return q_part  # None на не-root в строке


def matvec_ATr_2d(A_part, r_part, comm_row, comm_col, my_col, M_part, N_part):
    """
    s = A^T @ r
    1) r_part есть только на (i,0) => Bcast по строке (root=0 в comm_row)
    2) локально s_temp_part = A_part.T @ r_buf
    3) Reduce по столбцу => s_part на (0,j) (root=0 в comm_col)
    """
    r_buf = np.empty(M_part, dtype=np.float64)
    if my_col == 0:
        r_buf[:] = r_part
    comm_row.Bcast([r_buf, MPI.DOUBLE], root=0)

    s_temp_part = A_part.T @ r_buf  # (N_part,)

    col_rank = comm_col.Get_rank()
    if col_rank == 0:
        s_part = np.empty(N_part, dtype=np.float64)
    else:
        s_part = None
    comm_col.Reduce([s_temp_part, MPI.DOUBLE], [s_part, MPI.DOUBLE], op=MPI.SUM, root=0)
    return s_part  # None вне первой строки


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    p = int(math.isqrt(size))
    if p * p != size:
        if rank == 0:
            print("ERROR: numprocs must be a perfect square (1,4,9,16,...)")
        MPI.Finalize()
        sys.exit(1)

    num_row = num_col = p
    my_row = rank // num_col
    my_col = rank % num_col

    comm_row = comm.Split(color=my_row, key=rank)
    comm_col = comm.Split(color=my_col, key=rank)

    base_dir = os.path.dirname(os.path.abspath(__file__))

    # ---- M,N ----
    if rank == 0:
        M, N = read_in_dat(base_dir)
    else:
        M, N = 0, 0
    M, N = comm.bcast((M, N), root=0)

    # ---- разбиения по сетке ----
    rcounts_M, displs_M = auxiliary_arrays_determination(M, num_row)
    rcounts_N, displs_N = auxiliary_arrays_determination(N, num_col)

    M_part = int(rcounts_M[my_row])
    N_part = int(rcounts_N[my_col])

    # ---- A_part ----
    A_part = load_A_block_2d(comm, num_row, num_col, my_row, my_col,
                             rcounts_M, displs_M, rcounts_N, displs_N,
                             M_part, N_part, base_dir)

    # ---- спец-коммуникаторы для первой строки и первого столбца ----
    comm_row0 = comm.Split(color=(0 if my_row == 0 else MPI.UNDEFINED), key=rank)  # (0,j)
    comm_col0 = comm.Split(color=(0 if my_col == 0 else MPI.UNDEFINED), key=rank)  # (i,0)

    # ---- b распределяем по первому столбцу ----
    if rank == 0:
        b_full = np.loadtxt(os.path.join(base_dir, "bData.dat"), dtype=np.float64).reshape(M)
    else:
        b_full = None

    if my_col == 0:
        b_part = scatter_bM_to_first_col(comm_col0, my_col, M_part, b_full, rcounts_M, displs_M)
        r_part = b_part.copy()  # r = b - A x, x=0 => r=b
    else:
        r_part = None

    # ---- x_part только на первой строке (распределён по столбцам) ----
    if rank == 0:
        x_full0 = np.zeros(N, dtype=np.float64)
    else:
        x_full0 = None

    if my_row == 0:
        x_part = scatter_xN_to_first_row(comm_row0, my_row, N_part, x_full0, rcounts_N, displs_N)
    else:
        x_part = None

    # ---- Инициализация CGLS ----
    # s = A^T r  => s_part на первой строке
    s_part = matvec_ATr_2d(A_part, r_part, comm_row, comm_col, my_col, M_part, N_part)

    if my_row == 0:
        p_part = s_part.copy()
        gamma_local = float(np.dot(s_part, s_part))
        gamma = comm_row0.allreduce(gamma_local, op=MPI.SUM)  # только первая строка
    else:
        p_part = None
        gamma = None

    eps = 1e-8
    max_iter = min(N, 2000)

    comm.Barrier()
    t0 = MPI.Wtime()

    it = 0
    for it in range(max_iter):
        # 1) p_part вниз по столбцам (в каждом столбце root = (0,j) => comm_col root=0)
        p_buf = np.empty(N_part, dtype=np.float64)
        if my_row == 0:
            p_buf[:] = p_part
        comm_col.Bcast([p_buf, MPI.DOUBLE], root=0)

        # 2) q = A p  => q_part на (i,0)
        q_part = matvec_Ax_2d(A_part, p_buf, comm_row, M_part)

        # 3) delta = q^T q только в первом столбце
        if my_col == 0:
            delta_local = float(np.dot(q_part, q_part))
            delta = comm_col0.allreduce(delta_local, op=MPI.SUM)  # только col0
        else:
            delta = None

        # ---- строго: распространяем delta без COMM_WORLD ----
        # delta нужно всем процессам в столбце j, чтобы процессы первой строки могли вычислить alpha.
        # делаем: в col0 delta есть на (0,0), а в остальных столбцах корневой (0,j) получит delta через Reduce с root=0? нет.
        # проще и строго: доставим delta в первую строку через comm_row0.Bcast от (0,0),
        # затем разошлём по каждому столбцу через comm_col.Bcast от (0,j).

        # Шаг A: донести delta до первой строки (только процессы my_row==0)
        if my_row == 0:
            # delta на (0,0) известна, на (0,j!=0) пока None
            delta_row = delta if (my_col == 0) else 0.0
            delta_row = comm_row0.bcast(delta_row, root=0)  # root=(0,0)
        else:
            delta_row = 0.0

        # Шаг B: разослать delta вниз по каждому столбцу от процесса (0,j)
        delta_val = delta_row
        delta_val = comm_col.bcast(delta_val, root=0)

        if delta_val == 0.0:
            break

        # 4) alpha = gamma / delta вычисляем на первой строке и распространяем по строкам/столбцам без COMM_WORLD
        if my_row == 0:
            alpha_row = gamma / delta_val
        else:
            alpha_row = 0.0

        # сначала по столбцу поднимаем/опускаем alpha от (0,j)
        alpha_val = comm_col.bcast(alpha_row, root=0)

        # 5) x = x + alpha p (на первой строке)
        if my_row == 0:
            x_part += alpha_val * p_part

        # 6) r = r - alpha q (на первом столбце)
        if my_col == 0:
            r_part -= alpha_val * q_part

        # 7) s = A^T r (на первой строке)
        s_part = matvec_ATr_2d(A_part, r_part, comm_row, comm_col, my_col, M_part, N_part)

        # 8) gamma_new на первой строке
        if my_row == 0:
            gamma_new_local = float(np.dot(s_part, s_part))
            gamma_new = comm_row0.allreduce(gamma_new_local, op=MPI.SUM)

            if np.sqrt(gamma_new) < eps:
                gamma = gamma_new
                break

            beta = gamma_new / gamma
            p_part = s_part + beta * p_part
            gamma = gamma_new

    comm.Barrier()
    t1 = MPI.Wtime()
    t_core = t1 - t0
    t_core_max = comm.reduce(t_core, op=MPI.MAX, root=0)

    # ---- Собираем x на rank0 (только из первой строки) ----
    if my_row == 0:
        if rank == 0:
            x_full = np.empty(N, dtype=np.float64)
        else:
            x_full = None
        comm_row0.Gatherv([x_part, MPI.DOUBLE],
                          [x_full, rcounts_N, displs_N, MPI.DOUBLE],
                          root=0)
    else:
        x_full = None

    if rank == 0:
        print(f"[CGLS 2D STRICT] M={M}, N={N}, size={size}, iters={it+1}, T_core(max)={t_core_max:.6f} s")
        np.savetxt(os.path.join(base_dir, "Results_CGLS_2D_strict.dat"), x_full, fmt="%.18e")

        # ===== ВЕРИФИКАЦИЯ (по заданию) =====
        A_check = np.loadtxt(os.path.join(base_dir, "AData.dat"), dtype=np.float64).reshape(M, N)
        b_check = np.loadtxt(os.path.join(base_dir, "bData.dat"), dtype=np.float64).reshape(M)
        x_np = np.linalg.lstsq(A_check, b_check, rcond=None)[0]

        rel_err = np.linalg.norm(x_full - x_np) / (np.linalg.norm(x_np) + 1e-30)
        max_err = np.max(np.abs(x_full - x_np))
        print(f"[VERIFY] rel_err={rel_err:.3e}, max_err={max_err:.3e}")

    # cleanup
    if comm_row0 != MPI.COMM_NULL:
        comm_row0.Free()
    if comm_col0 != MPI.COMM_NULL:
        comm_col0.Free()
    comm_row.Free()
    comm_col.Free()


if __name__ == "__main__":
    main()
