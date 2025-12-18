from mpi4py import MPI
import numpy as np
import os

def read_in_dat(filename):
    base_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base_dir, filename), "r", encoding="utf-8") as f:
        parts = f.read().split()
    return int(parts[0]), int(parts[1])

def main():
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()

    base_dir = os.path.dirname(os.path.abspath(__file__))

    if rank == 0:
        M, N = read_in_dat("in.dat")
    else:
        M, N = 0, 0

    M, N = comm.bcast((M, N), root=0)

    counts = np.array([M // size + (1 if i < M % size else 0) for i in range(size)])
    displs = np.insert(np.cumsum(counts), 0, 0)[0:-1]

    local_M = counts[rank]

    if rank == 0:
        A = np.loadtxt(os.path.join(base_dir, "AData.dat")).reshape(M, N)
        x = np.loadtxt(os.path.join(base_dir, "xData.dat")).reshape(N)
        A_flat = A.flatten()
    else:
        x = np.empty(N)
        A_flat = None

    comm.Bcast(x, root=0)

    sendcounts = counts * N
    displs_A = displs * N

    A_local_flat = np.empty(local_M * N)
    comm.Scatterv([A_flat, sendcounts, displs_A, MPI.DOUBLE],
                  A_local_flat, root=0)

    A_local = A_local_flat.reshape(local_M, N)

    comm.Barrier()
    t0 = MPI.Wtime()

    b_local = A_local @ x

    comm.Barrier()
    t1 = MPI.Wtime()

    local_time = t1 - t0
    max_time = comm.reduce(local_time, op=MPI.MAX, root=0)

    if rank == 0:
        b = np.empty(M)
    else:
        b = None

    comm.Gatherv(b_local, [b, counts, displs, MPI.DOUBLE], root=0)

    if rank == 0:
        print(f"[SCATTERV/GATHERV] size={size}, time={max_time:.6f} s")
        np.savetxt(os.path.join(base_dir, "Results_parallel_collective.dat"), b)

if __name__ == "__main__":
    main()
