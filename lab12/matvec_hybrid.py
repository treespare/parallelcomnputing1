from mpi4py import MPI
import numpy as np
import time
import os

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    if rank == 0:
        print("OMP_NUM_THREADS =", os.environ.get("OMP_NUM_THREADS"))

    # размер достаточно большой, но не убивает ВМ
    N = 4000

    # каждый MPI-процесс работает со своей частью
    rows_per_proc = N // size
    A_part = np.random.rand(rows_per_proc, N)
    x = np.random.rand(N)

    comm.Barrier()
    t0 = time.time()

    # numpy.dot -> BLAS -> многопоточность
    y_part = A_part.dot(x)

    comm.Barrier()
    t1 = time.time()

    if rank == 0:
        print(f"[MATVEC] size={size}, time={t1 - t0:.4f} s")

if __name__ == "__main__":
    main()
