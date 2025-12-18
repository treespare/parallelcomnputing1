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


# ----------------- ТОР-операции на Sendrecv_replace -----------------

def torus_allreduce_sum_scalar(comm_cart, dims, coords, val: float) -> float:
    """
    Ручной allreduce(SUM) для скаляра на торе:
    1) кольцо по строке (лево/право) -> у всех в строке сумма
    2) кольцо по столбцу (верх/низ)  -> у всех глобальная сумма
    """
    p_row, p_col = dims

    # соседи
    up, down = comm_cart.Shift(0, 1)
    left, right = comm_cart.Shift(1, 1)

    # --- 1) суммирование по строке ---
    acc = float(val)
    buf = np.array(acc, dtype=np.float64)

    for _ in range(p_col - 1):
        comm_cart.Sendrecv_replace(buf, dest=right, source=left)
        acc += float(buf)

    # --- 2) суммирование по столбцу ---
    buf = np.array(acc, dtype=np.float64)
    acc2 = float(buf)

    for _ in range(p_row - 1):
        comm_cart.Sendrecv_replace(buf, dest=down, source=up)
        acc2 += float(buf)

    return acc2


def row_allreduce_sum_vector(comm_cart, dims, vec: np.ndarray) -> np.ndarray:
    """
    Сумма по строке тор-сетки через Sendrecv_replace.
    Результат (сумма по всем столбцам строки) будет у КАЖДОГО процесса строки.
    """
    _, p_col = dims
    left, right = comm_cart.Shift(1, 1)

    acc = vec.copy()
    buf = vec.copy()

    for _ in range(p_col - 1):
        comm_cart.Sendrecv_replace(buf, dest=right, source=left)
        acc += buf

    return acc


def col_allreduce_sum_vector(comm_cart, dims, vec: np.ndarray) -> np.ndarray:
    """
    Сумма по столбцу тор-сетки через Sendrecv_replace.
    Результат (сумма по всем строкам столбца) будет у КАЖДОГО процесса столбца.
    """
    p_row, _ = dims
    up, down = comm_cart.Shift(0, 1)

    acc = vec.copy()
    buf = vec.copy()

    for _ in range(p_row - 1):
        comm_cart.Sendrecv_replace(buf, dest=down, source=up)
        acc += buf

    return acc


def row_ring_bcast_from_col0(comm_cart, dims, coords, buf: np.ndarray) -> np.ndarray:
    """
    "Broadcast" по строке от процесса с col=0 (в каждой строке).
    Реализация через ring Sendrecv_replace.
    """
    _, p_col = dims
    my_row, my_col = coords

    left, right = comm_cart.Shift(1, 1)

    root_col = 0
    saved = None
    if my_col == root_col:
        saved = buf.copy()

    tmp = buf.copy()
    # num_col-1 шагов достаточно, но root перезатирается -> восстановим
    for _ in range(p_col - 1):
        comm_cart.Sendrecv_replace(tmp, dest=right, source=left)
        buf[:] = tmp

    if my_col == root_col:
        buf[:] = saved
    return buf


def col_ring_bcast_from_row0(comm_cart, dims, coords, buf: np.ndarray) -> np.ndarray:
    """
    "Broadcast" по столбцу от процесса с row=0 (в каждом столбце).
    Реализация через ring Sendrecv_replace.
    """
    p_row, _ = dims
    my_row, my_col = coords

    up, down = comm_cart.Shift(0, 1)

    root_row = 0
    saved = None
    if my_row == root_row:
        saved = buf.copy()

    tmp = buf.copy()
    for _ in range(p_row - 1):
        comm_cart.Sendrecv_replace(tmp, dest=down, source=up)
        buf[:] = tmp

    if my_row == root_row:
        buf[:] = saved
    return buf


# ----------------- Раздача данных 2D (как в ЛР5, но с cart) -----------------

def load_A_block_2d_cart(comm_cart, dims, coords, rcounts_M, displs_M, rcounts_N, displs_N,
                         M_part, N_part, base_dir):
    """
    Раздаём A блоками (M_part x N_part) по 2D-сетке.
    Используем временные коммуникаторы по столбцам (j фиксирован),
    root каждого столбца — процесс (0,j).
    """
    rank = comm_cart.Get_rank()
    p_row, p_col = dims
    my_row, my_col = coords

    if rank == 0:
        M = int(np.sum(rcounts_M))
        N = int(np.sum(rcounts_N))
        A_full = np.loadtxt(os.path.join(base_dir, "AData.dat"), dtype=np.float64).reshape(M, N)
    else:
        A_full = None

    A_part = np.empty((M_part, N_part), dtype=np.float64)

    cart_group = comm_cart.Get_group()

    for j in range(p_col):
        # список cart-рангов процессов столбца j
        col_ranks = [comm_cart.Get_cart_rank((i, j)) for i in range(p_row)]
        group_temp = cart_group.Incl(col_ranks)
        comm_temp = comm_cart.Create(group_temp)

        if comm_temp != MPI.COMM_NULL:
            # внутри comm_temp ранги 0..p_row-1 соответствуют i=0..p_row-1
            # root comm_temp rank=0 соответствует coords(0,j)
            sendcounts = (rcounts_M * rcounts_N[j]).astype(np.int64)  # len=p_row
            displs_e = np.zeros(p_row, dtype=np.int64)
            displs_e[1:] = np.cumsum(sendcounts[:-1])

            if comm_temp.Get_rank() == 0:
                if rank == 0:
                    sendbuf = np.concatenate([
                        np.ascontiguousarray(
                            A_full[
                                displs_M[i]:displs_M[i] + rcounts_M[i],
                                displs_N[j]:displs_N[j] + rcounts_N[j]
                            ]
                        ).ravel()
                        for i in range(p_row)
                    ])
                else:
                    # root (0,j) получит буфер от cart rank 0
                    sendbuf = np.empty(int(np.sum(sendcounts)), dtype=np.float64)
                    comm_cart.Recv([sendbuf, MPI.DOUBLE], source=0, tag=8100 + j)
            else:
                sendbuf = None

            if rank == 0 and j != 0:
                tmp = np.concatenate([
                    np.ascontiguousarray(
                        A_full[
                            displs_M[i]:displs_M[i] + rcounts_M[i],
                            displs_N[j]:displs_N[j] + rcounts_N[j]
                        ]
                    ).ravel()
                    for i in range(p_row)
                ])
                root_cart_rank = comm_cart.Get_cart_rank((0, j))
                comm_cart.Send([tmp, MPI.DOUBLE], dest=root_cart_rank, tag=8100 + j)

            recvbuf = np.empty(M_part * N_part, dtype=np.float64)
            comm_temp.Scatterv([sendbuf, sendcounts, displs_e, MPI.DOUBLE],
                               [recvbuf, MPI.DOUBLE],
                               root=0)

            if my_col == j:
                A_part[:, :] = recvbuf.reshape(M_part, N_part)

            comm_temp.Free()

        group_temp.Free()

    cart_group.Free()
    return A_part


# ----------------- Основные матвек-операции под ЛР6 -----------------

def matvec_Ax_cart(A_part, x_part, comm_cart, dims):
    """
    q = A @ x
    1) локально: tmp = A_part @ x_part  (размер M_part)
    2) горизонтальное суммирование по строке через Sendrecv_replace
       => q_part есть у всех процессов строки
    """
    tmp = A_part @ x_part
    q = row_allreduce_sum_vector(comm_cart, dims, tmp)
    return q


def matvec_ATr_cart(A_part, r_part_col0, comm_cart, dims, coords, M_part, N_part):
    """
    s = A^T @ r
    1) r_part есть только в col=0 -> ring-bcast по строке от col0 (каждая строка)
    2) локально: s_temp = A_part.T @ r_buf  (размер N_part)
    3) вертикальное суммирование по столбцу через Sendrecv_replace
       => s_part есть у всех процессов столбца
    """
    my_row, my_col = coords

    r_buf = np.zeros(M_part, dtype=np.float64)
    if my_col == 0:
        r_buf[:] = r_part_col0
    r_buf = row_ring_bcast_from_col0(comm_cart, dims, coords, r_buf)

    s_temp = A_part.T @ r_buf
    s = col_allreduce_sum_vector(comm_cart, dims, s_temp)
    return s


# ----------------- CGLS (схема как в ЛР5, но редукции через тор) -----------------

def main():
    world = MPI.COMM_WORLD
    world_rank = world.Get_rank()
    world_size = world.Get_size()

    # проверка квадратности
    p = int(math.isqrt(world_size))
    if p * p != world_size:
        if world_rank == 0:
            print("ERROR: number of processes must be a perfect square")
        sys.exit(1)

    dims = (p, p)
    periods = (True, True)

    # ===== Этап 2.1: Create_cart вместо Split =====
    comm_cart = world.Create_cart(dims=dims, periods=periods, reorder=True)
    cart_rank = comm_cart.Get_rank()
    coords = comm_cart.Get_coords(cart_rank)

    base_dir = os.path.dirname(os.path.abspath(__file__))

    # root в cart: (0,0)
    root_cart = comm_cart.Get_cart_rank((0, 0))

    # читаем M,N на root_cart
    if cart_rank == root_cart:
        M, N = read_in_dat(base_dir)
    else:
        M, N = 0, 0
    M, N = comm_cart.bcast((M, N), root=root_cart)

    # разбиения по строкам/столбцам сетки
    rcounts_M, displs_M = auxiliary_arrays_determination(M, dims[0])
    rcounts_N, displs_N = auxiliary_arrays_determination(N, dims[1])

    my_row, my_col = coords
    M_part = int(rcounts_M[my_row])
    N_part = int(rcounts_N[my_col])

    # A_part
    A_part = load_A_block_2d_cart(comm_cart, dims, coords,
                                  rcounts_M, displs_M, rcounts_N, displs_N,
                                  M_part, N_part, base_dir)

    # b_full читаем на root_cart и распределяем по первому столбцу (col=0) через Scatterv на COMM_CART-группе col0
    # Для простоты: b_part хранится только у col0, остальные держат None/0.
    if cart_rank == root_cart:
        b_full = np.loadtxt(os.path.join(base_dir, "bData.dat"), dtype=np.float64).reshape(M)
    else:
        b_full = None

    # создаём список cart ranks для col0
    col0_ranks = [comm_cart.Get_cart_rank((i, 0)) for i in range(dims[0])]
    group_col0 = comm_cart.Get_group().Incl(col0_ranks)
    comm_col0 = comm_cart.Create(group_col0)

    if my_col == 0:
        b_part = np.empty(M_part, dtype=np.float64)
        comm_col0.Scatterv([b_full, rcounts_M, displs_M, MPI.DOUBLE],
                           [b_part, MPI.DOUBLE],
                           root=0)
        r_part = b_part.copy()  # x=0 => r=b
    else:
        b_part = None
        r_part = None

    # x_part: стартовый x=0 только в row0 (row=0) разложен по столбцам,
    # затем ring-bcast вниз по столбцам (row0 -> весь столбец)
    x_part = np.zeros(N_part, dtype=np.float64)
    if my_row == 0:
        # только на (0,j) нужный блок
        x_part[:] = 0.0
    x_part = col_ring_bcast_from_row0(comm_cart, dims, coords, x_part)

    # -------- Инициализация CGLS --------
    s_part = matvec_ATr_cart(A_part, r_part, comm_cart, dims, coords, M_part, N_part)

    # p = s (на row0), но чтобы не городить отдельные коммуникаторы,
    # держим p_part у всех (это не запрещено ЛР6, ключ — коммуникации редукций)
    p_part = s_part.copy()

    # gamma = s^T s (скаляр), считаем локально, global sum через тор
    gamma_local = float(np.dot(s_part, s_part)) if my_row == 0 else 0.0
    gamma = torus_allreduce_sum_scalar(comm_cart, dims, coords, gamma_local)

    eps = 1e-8
    max_iter = min(N, 2000)

    comm_cart.Barrier()
    t0 = MPI.Wtime()

    it = 0
    for it in range(max_iter):
        # A p
        # p_part должен быть доступен везде в столбце => bcast от row0 по столбцу
        p_buf = p_part.copy() if my_row == 0 else np.zeros(N_part, dtype=np.float64)
        p_buf = col_ring_bcast_from_row0(comm_cart, dims, coords, p_buf)

        q_part = matvec_Ax_cart(A_part, p_buf, comm_cart, dims)  # размер M_part у всех в строке

        # delta = q^T q (только столбец 0 имеет "правильный" q по смыслу r-длины),
        # но можно сделать как: у col0 считаем, у остальных 0, и global sum через тор.
        delta_local = 0.0
        if my_col == 0:
            delta_local = float(np.dot(q_part, q_part))
        delta = torus_allreduce_sum_scalar(comm_cart, dims, coords, delta_local)

        if delta == 0.0:
            break

        # alpha = gamma / delta (скаляр у всех)
        alpha = gamma / delta

        # x = x + alpha p   (обновлять нужно только на row0, но можно хранить на всех)
        if my_row == 0:
            x_part += alpha * p_part
        # согласуем x_part вниз по столбцу (row0 -> весь столбец)
        x_part = col_ring_bcast_from_row0(comm_cart, dims, coords, x_part)

        # r = r - alpha q   (r логически живёт в col0)
        if my_col == 0:
            r_part -= alpha * q_part  # q_part у col0 корректной длины M_part

        # s = A^T r
        s_part = matvec_ATr_cart(A_part, r_part, comm_cart, dims, coords, M_part, N_part)

        # gamma_new = s^T s
        gamma_new_local = float(np.dot(s_part, s_part)) if my_row == 0 else 0.0
        gamma_new = torus_allreduce_sum_scalar(comm_cart, dims, coords, gamma_new_local)

        if math.sqrt(gamma_new) < eps:
            gamma = gamma_new
            break

        beta = gamma_new / gamma

        if my_row == 0:
            p_part = s_part + beta * p_part

        # согласуем p_part вниз по столбцу
        p_part = col_ring_bcast_from_row0(comm_cart, dims, coords, p_part)

        gamma = gamma_new

    comm_cart.Barrier()
    t1 = MPI.Wtime()
    t_core = t1 - t0
    t_core_max = comm_cart.allreduce(t_core, op=MPI.MAX)  # можно оставить, но если хочешь — тоже заменим вручную

    # ---- Сбор x на root_cart: собираем только row0 блоки по столбцам ----
    # Проще всего: root_cart просто прочитает xPart у процессов row0 через COMM_WORLD Gather по cart рангу?
    # Делаем аккуратно: создаём группу row0 и Gatherv внутри неё.
    row0_ranks = [comm_cart.Get_cart_rank((0, j)) for j in range(dims[1])]
    group_row0 = comm_cart.Get_group().Incl(row0_ranks)
    comm_row0 = comm_cart.Create(group_row0)

    if my_row == 0:
        if cart_rank == root_cart:
            x_full = np.empty(N, dtype=np.float64)
        else:
            x_full = None
        comm_row0.Gatherv([x_part, MPI.DOUBLE],
                          [x_full, rcounts_N, displs_N, MPI.DOUBLE],
                          root=0)
    else:
        x_full = None

    if cart_rank == root_cart:
        print(f"[L6 CGLS CART] M={M}, N={N}, procs={world_size}, iters={it+1}, T_core(max)={t_core_max:.6f} s")
        np.savetxt(os.path.join(base_dir, "Results_CGLS_CART.dat"), x_full, fmt="%.18e")

        # Верификация (как в ЛР5)
        A_check = np.loadtxt(os.path.join(base_dir, "AData.dat"), dtype=np.float64).reshape(M, N)
        b_check = np.loadtxt(os.path.join(base_dir, "bData.dat"), dtype=np.float64).reshape(M)
        x_np = np.linalg.lstsq(A_check, b_check, rcond=None)[0]

        rel_err = np.linalg.norm(x_full - x_np) / (np.linalg.norm(x_np) + 1e-30)
        max_err = np.max(np.abs(x_full - x_np))
        print(f"[VERIFY] rel_err={rel_err:.3e}, max_err={max_err:.3e}")

        # Для батника удобно:
        print(f"size={world_size} time={t_core_max}")

    # cleanup
    if comm_row0 != MPI.COMM_NULL:
        comm_row0.Free()
    if comm_col0 != MPI.COMM_NULL:
        comm_col0.Free()
    group_row0.Free()
    group_col0.Free()
    comm_cart.Free()


if __name__ == "__main__":
    main()
