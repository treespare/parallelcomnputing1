from mpi4py import MPI
import numpy as np

def main():
    comm = MPI.COMM_WORLD
    p = comm.Get_size()
    rank = comm.Get_rank()

    n = 10
    a = (np.arange(n, dtype=np.int32) + 1000*rank)   # данные, которые "передаем"
    a_recv = np.empty(n, dtype=np.int32)

    dest = (rank + 1) % p
    src  = (rank - 1) % p

    reqs = [MPI.REQUEST_NULL, MPI.REQUEST_NULL]
    reqs[0] = comm.Send_init([a, n, MPI.INT], dest=dest, tag=0)
    reqs[1] = comm.Recv_init([a_recv, n, MPI.INT], source=src, tag=0)

    steps = 10
    for _ in range(steps):
        MPI.Prequest.Startall(reqs)
        MPI.Request.Waitall(reqs)
        # обновление данных для следующего круга
        a[:] = a_recv

    # в конце у всех значение должно сдвинуться на steps по кольцу
    # печатаем
    for r in range(p):
        comm.Barrier()
        if rank == r:
            print(f"[rank {rank}] final head={a[:3]}...")
        comm.Barrier()

if __name__ == "__main__":
    main()
