# lab6.3.py
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

def parse_times(filename: str):
    data = defaultdict(list)
    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            # ожидаем "size=... time=..."
            parts = s.split()
            if len(parts) < 2:
                continue
            if not parts[0].startswith("size=") or not parts[1].startswith("time="):
                continue
            p = int(parts[0].split("=", 1)[1])
            t = float(parts[1].split("=", 1)[1])
            data[p].append(t)
    return data

def main():
    fname = "times_lab6.txt"
    data = parse_times(fname)

    if not data:
        print(f"[lab6.3] No valid data found in {fname}.")
        print("Expected lines like: size=4 time=0.12345")
        return

    procs = sorted(data.keys())
    avg_times = np.array([np.mean(data[p]) for p in procs], dtype=np.float64)
    std_times = np.array([np.std(data[p]) for p in procs], dtype=np.float64)

    T_ref = avg_times[0]
    speedup = T_ref / avg_times
    efficiency = speedup / np.array(procs, dtype=np.float64)

    print("procs:", procs)
    print("avg_times:", avg_times)
    print("std_times:", std_times)
    print("speedup:", speedup)
    print("efficiency:", efficiency)

    # --- Time ---
    plt.figure()
    plt.errorbar(procs, avg_times, yerr=std_times, marker="o", capsize=4)
    plt.xlabel("Processes")
    plt.ylabel("Time (s)")
    plt.title("Lab6: Execution Time (Strong Scaling)")
    plt.grid(True)
    plt.savefig("lab6_time.png", dpi=150)

    # --- Speedup ---
    plt.figure()
    plt.plot(procs, speedup, marker="o")
    plt.xlabel("Processes")
    plt.ylabel("Speedup")
    plt.title("Lab6: Speedup")
    plt.grid(True)
    plt.savefig("lab6_speedup.png", dpi=150)

    # --- Efficiency ---
    plt.figure()
    plt.plot(procs, efficiency, marker="o")
    plt.xlabel("Processes")
    plt.ylabel("Efficiency")
    plt.title("Lab6: Efficiency")
    plt.grid(True)
    plt.savefig("lab6_efficiency.png", dpi=150)

    plt.show()

if __name__ == "__main__":
    main()
