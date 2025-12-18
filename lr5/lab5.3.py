# lab5.3.py
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

def main():
    filename = "times_lab5.txt"

    data = defaultdict(list)

    with open(filename, "r") as f:
        for line in f:
            if not line.strip():
                continue
            parts = line.strip().split()
            p = int(parts[0].split("=")[1])
            t = float(parts[1].split("=")[1])
            data[p].append(t)

    procs = sorted(data.keys())
    avg_times = np.array([np.mean(data[p]) for p in procs])

    # Speedup относительно минимального числа процессов
    T1 = avg_times[0]
    speedup = T1 / avg_times
    efficiency = speedup / procs

    print("Processes:", procs)
    print("Avg times:", avg_times)
    print("Speedup:", speedup)
    print("Efficiency:", efficiency)

    # ----- ГРАФИКИ -----
    plt.figure()
    plt.plot(procs, avg_times, marker="o")
    plt.xlabel("Processes")
    plt.ylabel("Time (s)")
    plt.title("Execution Time (Strong Scaling)")
    plt.grid()
    plt.savefig("lab5_time.png", dpi=150)

    plt.figure()
    plt.plot(procs, speedup, marker="o")
    plt.xlabel("Processes")
    plt.ylabel("Speedup")
    plt.title("Speedup")
    plt.grid()
    plt.savefig("lab5_speedup.png", dpi=150)

    plt.figure()
    plt.plot(procs, efficiency, marker="o")
    plt.xlabel("Processes")
    plt.ylabel("Efficiency")
    plt.title("Efficiency")
    plt.grid()
    plt.savefig("lab5_efficiency.png", dpi=150)

    plt.show()

if __name__ == "__main__":
    main()
