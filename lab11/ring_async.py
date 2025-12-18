from mpi4py import MPI
import numpy as np

def dummy_compute(iters=2_000_000):
    # "псевдо-вычисления" чтобы показать overlap (CPU-bound)
    x = 0.0
    for i in range(iters):
        x += (i % 7) * 1e-12
    return x

def main():
    comm = MPI.COMM_WORLD
    p = comm.Get_size()
    rank = comm.Get_rank()

    n = 10  # по заданию: массив 10 элементов
    sendbuf = (np.arange(n, dtype=np.int32) + 1000*rank)
    recvbuf = np.empty(n, dtype=np.int32)

    # кольцо: отправляем влево, получаем справа (как в примере)
    dest = rank - 1 if rank > 0 else p - 1
    src  = rank + 1 if rank < p - 1 else 0

    reqs = [MPI.REQUEST_NULL, MPI.REQUEST_NULL]
    reqs[0] = comm.Isend([sendbuf, n, MPI.INT], dest=dest, tag=0)
    reqs[1] = comm.Irecv([recvbuf, n, MPI.INT], source=src, tag=0)

    # перекрытие: считаем "что-то" пока сеть работает
    _ = dummy_compute(iters=300_000)

    MPI.Request.Waitall(reqs)

    # печать аккуратно по очереди
    for r in range(p):
        comm.Barrier()
        if rank == r:
            print(f"[rank {rank}] sent to {dest}: {sendbuf[:3]}...  got from {src}: {recvbuf[:3]}...")
        comm.Barrier()

if __name__ == "__main__":
    main()
