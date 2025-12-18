import matplotlib
matplotlib.use("Agg")  # без окон, только сохранение в файлы

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main():
    df = pd.read_csv("lab4_results.csv")

    # группируем по dataset+task
    for (dataset, task), g in df.groupby(["dataset", "task"]):
        g = g.sort_values("procs")
        procs = g["procs"].to_numpy()
        t = g["time_sec"].to_numpy()

        # Speedup
        if (procs == 1).any():
            t1 = float(g.loc[g["procs"] == 1, "time_sec"].iloc[0])
        else:
            t1 = float(t[0])

        speedup = t1 / t
        eff = speedup / procs

        # Time
        plt.figure()
        plt.plot(procs, t, marker="o")
        plt.xlabel("Processes")
        plt.ylabel("Time (s)")
        plt.title(f"Time: {task}, dataset {dataset}")
        plt.grid(True)
        plt.savefig(f"time_{task}_{dataset}.png", dpi=150)
        plt.close()   # ← ВАЖНО

        # Speedup
        plt.figure()
        plt.plot(procs, speedup, marker="o")
        plt.xlabel("Processes")
        plt.ylabel("Speedup")
        plt.title(f"Speedup: {task}, dataset {dataset}")
        plt.grid(True)
        plt.savefig(f"speedup_{task}_{dataset}.png", dpi=150)
        plt.close()   # ← ВАЖНО

        # Efficiency
        plt.figure()
        plt.plot(procs, eff, marker="o")
        plt.xlabel("Processes")
        plt.ylabel("Efficiency")
        plt.title(f"Efficiency: {task}, dataset {dataset}")
        plt.grid(True)
        plt.savefig(f"eff_{task}_{dataset}.png", dpi=150)
        plt.close()   # ← ВАЖНО

if __name__ == "__main__":
    main()
