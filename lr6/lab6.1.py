# lab6.1_cart_basics.py
from mpi4py import MPI
import numpy as np
import math
import sys

def main():
    comm = MPI.COMM_WORLD
    size = comm.Get_size()
    rank = comm.Get_rank()

    p = int(math.isqrt(size))
    if p * p != size:
        if rank == 0:
            print("ERROR: number of processes must be a perfect square")
        sys.exit(1)

    dims = (p, p)
    periods = (True, True)

    comm_cart = comm.Create_cart(dims=dims, periods=periods, reorder=True)

    cart_rank = comm_cart.Get_rank()
    coords = comm_cart.Get_coords(cart_rank)

    print(f"[CART] world_rank={rank}, cart_rank={cart_rank}, coords={coords}")

    nbr_up, nbr_down = comm_cart.Shift(0, 1)
    nbr_left, nbr_right = comm_cart.Shift(1, 1)

    print(
        f"[NEIGH] cart_rank={cart_rank}, "
        f"up={nbr_up}, down={nbr_down}, "
        f"left={nbr_left}, right={nbr_right}"
    )

    a = np.array(rank, dtype=np.float64)
    steps = dims[1]

    for _ in range(steps):
        comm_cart.Sendrecv_replace(
            a,
            dest=nbr_right,
            source=nbr_left
        )

    print(f"[RING] cart_rank={cart_rank}, sum={a}")

    comm_cart.Free()

if __name__ == "__main__":
    main()
