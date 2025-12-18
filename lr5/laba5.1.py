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


def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    # ===== Этап 1.1: квадратное число процессов =====
    p = int(math.isqrt(size))
    if p * p != size:
        if rank == 0:
            print("ERROR: numprocs must be a perfect square (1,4,9,16,...)")
        MPI.Finalize()
        sys.exit(1)

    num_row = num_col = p
    my_row = rank // num_col
    my_col = rank % num_col

    # ===== Этап 1.2: коммуникаторы строк и столбцов =====
    comm_row = comm.Split(color=my_row, key=rank)  # одна строка сетки
    comm_col = comm.Split(color=my_col, key=rank)  # один столбец сетки

    row_rank = comm_row.Get_rank()  # 0..num_col-1
    col_rank = comm_col.Get_rank()  # 0..num_row-1

    base_dir = os.path.dirname(os.path.abspath(__file__))

    # ===== Этап 1.3: чтение M,N и рассылка =====
    if rank == 0:
        M, N = read_in_dat(base_dir)
    else:
        M, N = 0, 0
    M, N = comm.bcast((M, N), root=0)

    # rcounts/displs считаем строго на rank0
    if rank == 0:
        rcounts_M, displs_M = auxiliary_arrays_determination(M, num_row)
        rcounts_N, displs_N = auxiliary_arrays_determination(N, num_col)
    else:
        rcounts_M = displs_M = None
        rcounts_N = displs_N = None

    # --- строго по заданию: распределяем N_part ---
    if my_row == 0:
        N_part = np.array(0, dtype=np.int64)
        comm_row.Scatter([rcounts_N, MPI.LONG], [N_part, MPI.LONG], root=0)
        N_part = int(N_part)
    else:
        N_part = 0
    N_part = comm_col.bcast(N_part, root=0)  # вниз по столбцам

    # --- строго по заданию: распределяем M_part ---
    if my_col == 0:
        M_part = np.array(0, dtype=np.int64)
        comm_col.Scatter([rcounts_M, MPI.LONG], [M_part, MPI.LONG], root=0)
        M_part = int(M_part)
    else:
        M_part = 0
    M_part = comm_row.bcast(M_part, root=0)  # по строкам

    # displs/rcounts нужны всем (для Scatterv/Gatherv). Разошлём через Bcast.
    if rank != 0:
        rcounts_M = np.empty(num_row, dtype=np.int64)
        displs_M = np.empty(num_row, dtype=np.int64)
        rcounts_N = np.empty(num_col, dtype=np.int64)
        displs_N = np.empty(num_col, dtype=np.int64)

    comm.Bcast([rcounts_M, MPI.LONG], root=0)
    comm.Bcast([displs_M, MPI.LONG], root=0)
    comm.Bcast([rcounts_N, MPI.LONG], root=0)
    comm.Bcast([displs_N, MPI.LONG], root=0)

    # ===== Этап 1.4: распределение A через временные группы и comm.Create =====
    # локальный блок A_part: (M_part x N_part)
    A_part = np.empty((M_part, N_part), dtype=np.float64)

    if rank == 0:
        A_full = np.loadtxt(os.path.join(base_dir, "AData.dat"), dtype=np.float64).reshape(M, N)
    else:
        A_full = None

    world_group = comm.Get_group()

    # Идём по столбцам сетки процессов: для каждого j создаём временный коммуникатор столбца
    for j in range(num_col):
        # мировые ранги процессов столбца j: j, j+num_col, j+2*num_col, ...
        start = j
        end = j + (num_row - 1) * num_col
        group_temp = world_group.Range_incl([(start, end, num_col)])
        comm_temp = comm.Create(group_temp)

        if comm_temp != MPI.COMM_NULL:
            # Внутри comm_temp ранги 0..num_row-1 соответствуют строкам 0..num_row-1
            # В этом comm_temp root=0 — мировой ранг start (=j), то есть процесс (0,j).
            # Нужно разослать каждому процессу i блок размером rcounts_M[i] x rcounts_N[j].

            # sendcounts/displs в элементах (double)
            sendcounts = (rcounts_M * rcounts_N[j]).astype(np.int64)  # длина num_row
            displs_e = np.zeros(num_row, dtype=np.int64)
            displs_e[1:] = np.cumsum(sendcounts[:-1])

            # Подготовка sendbuf на корне comm_temp (процесс (0,j))
            if comm_temp.Get_rank() == 0:
                if rank == 0:
                    # rank0 формирует sendbuf напрямую из A_full
                    sendbuf = np.concatenate([
                        np.ascontiguousarray(
                            A_full[
                                displs_M[i]:displs_M[i] + rcounts_M[i],
                                displs_N[j]:displs_N[j] + rcounts_N[j]
                            ]
                        ).ravel()
                        for i in range(num_row)
                    ])
                else:
                    # корень (0,j) получает sendbuf от rank0
                    sendbuf = np.empty(int(np.sum(sendcounts)), dtype=np.float64)
                    comm.Recv([sendbuf, MPI.DOUBLE], source=0, tag=5000 + j)
            else:
                sendbuf = None

            # rank0 отправляет корню (0,j) данные для j>0
            if rank == 0 and j != 0:
                tmp = np.concatenate([
                    np.ascontiguousarray(
                        A_full[
                            displs_M[i]:displs_M[i] + rcounts_M[i],
                            displs_N[j]:displs_N[j] + rcounts_N[j]
                        ]
                    ).ravel()
                    for i in range(num_row)
                ])
                comm.Send([tmp, MPI.DOUBLE], dest=j, tag=5000 + j)

            recvbuf = np.empty(M_part * N_part, dtype=np.float64)

            comm_temp.Scatterv([sendbuf, sendcounts, displs_e, MPI.DOUBLE],
                               [recvbuf, MPI.DOUBLE],
                               root=0)

            # Этот comm_temp относится к столбцу j, поэтому только процессы с my_col==j забирают блок
            if my_col == j:
                A_part[:, :] = recvbuf.reshape(M_part, N_part)

            comm_temp.Free()

        group_temp.Free()

    world_group.Free()

    # ===== Этап 1.4: распределение x через comm_row.Scatterv (первая строка) + comm_col.Bcast =====
    if rank == 0:
        x_full = np.loadtxt(os.path.join(base_dir, "xData.dat"), dtype=np.float64).reshape(N)
    else:
        x_full = None

    x_part = np.empty(N_part, dtype=np.float64)

    if my_row == 0:
        comm_row.Scatterv([x_full, rcounts_N, displs_N, MPI.DOUBLE],
                          [x_part, MPI.DOUBLE],
                          root=0)

    # всем в столбце нужен x_part своего столбца: корень в comm_col — процесс (0,j) => col_rank==0
    comm_col.Bcast([x_part, MPI.DOUBLE], root=0)

    # ===== Этап 1.5: локальные вычисления + Reduce по строкам + Gatherv по первому столбцу =====
    b_part_temp = A_part @ x_part  # (M_part,)

    if row_rank == 0:
        b_part = np.empty(M_part, dtype=np.float64)
    else:
        b_part = None

    comm_row.Reduce([b_part_temp, MPI.DOUBLE],
                    [b_part, MPI.DOUBLE],
                    op=MPI.SUM,
                    root=0)

    # Собираем итоговый b на процессе 0 через comm_col в первом столбце
    if my_col == 0:
        if rank == 0:
            b = np.empty(M, dtype=np.float64)
        else:
            b = None

        comm_col.Gatherv([b_part, MPI.DOUBLE],
                         [b, rcounts_M, displs_M, MPI.DOUBLE],
                         root=0)

        if rank == 0:
            print("[L5 2D MATVEC STRICT] OK, saved Results_matvec_2d_strict.dat")
            np.savetxt(os.path.join(base_dir, "Results_matvec_2d_strict.dat"), b, fmt="%.18e")

    comm_row.Free()
    comm_col.Free()


if __name__ == "__main__":
    main()
