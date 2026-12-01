import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Get the directory where this script lives and build the path to data/mystery_system.csv
script_dir = os.path.dirname(os.path.abspath(__file__))
default_filepath = os.path.join(script_dir, "data", "mystery_system.csv")


def load_and_plot_mystery_system(filepath=default_filepath):
    """
    Load data/mystery_system.csv, subtract the mean velocity, and plot the
    time series with error bars (Task A.4).
    """
    # Load the CSV file (columns: time [days], velocity [m/s], uncertainty [m/s])
    df = pd.read_csv(filepath)

    t_obs = df.iloc[:, 0].to_numpy()
    v_raw = df.iloc[:, 1].to_numpy()
    sigma = df.iloc[:, 2].to_numpy()

    # Step A.4: Subtract the mean velocity before fitting
    v_mean = np.mean(v_raw)
    v_centered = v_raw - v_mean

    print(f"Loaded {len(t_obs)} observations from '{filepath}'")
    print(f"Time span: {t_obs.min():.2f} to {t_obs.max():.2f} days")
    print(f"Mean velocity subtracted: {v_mean:.4f} m/s")
    print(f"Centered velocity range: {v_centered.min():.2f} to {v_centered.max():.2f} m/s")

    # Plot the mean-subtracted radial velocity time series
    plt.figure(figsize=(10, 4.5))
    plt.errorbar(
        t_obs,
        v_centered,
        yerr=sigma,
        fmt="o",
        color="black",
        markersize=4,
        elinewidth=1,
        alpha=0.85,
        label=f"Observations (N={len(t_obs)}, $\\sigma$={sigma[0]} m/s)"
    )
    plt.axhline(0, color="gray", linestyle="--", linewidth=1, alpha=0.7)
    plt.xlabel("Time [days]")
    plt.ylabel("Mean-Subtracted Radial Velocity [m/s]")
    plt.title(f"Mystery System Radial Velocity Data (Mean Subtracted: {v_mean:.2f} m/s)")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()

    return t_obs, v_centered, sigma


if __name__ == "__main__":
    t_obs, v_centered, sigma = load_and_plot_mystery_system()