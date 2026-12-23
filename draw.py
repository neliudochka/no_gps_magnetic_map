import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import griddata
from scipy.spatial import QhullError


def plot_heatmap(
    df,
    value_col="Total field anomaly [nT]",
    resolution=0.1,
    method="linear",
    show_points=False
):
    import logging

    logging.getLogger("matplotlib").setLevel(logging.WARNING)
    x_col = "Longitude [°]"
    y_col = "Latitude [°]"

    # Keep only valid coordinates and measurements
    points = df[[x_col, y_col, value_col]].copy()
    points = points.replace([np.inf, -np.inf], np.nan).dropna()

    # Merge duplicate coordinates
    points = points.groupby([x_col, y_col], as_index=False)[value_col].mean()

    x = points[x_col].to_numpy()
    y = points[y_col].to_numpy()
    z = points[value_col].to_numpy()


    if len(points) < 3:
        raise ValueError("At least 3 valid points are required.")

    # Create regular grid in meters
    print(f"X: {x.min()} ... {x.max()}")
    print(f"Y: {y.min()} ... {y.max()}")

    xi = np.arange(x.min(), x.max() + resolution, resolution)
    yi = np.arange(y.min(), y.max() + resolution, resolution)
    X, Y = np.meshgrid(xi, yi)

    fig, ax = plt.subplots(figsize=(12, 9))

    try:
        # Interpolate scattered measurements
        Z = griddata(
            (x, y), z,
            (X, Y),
            method=method
        )

        mesh = ax.pcolormesh(
            X, Y, Z,
            shading="auto",
            cmap="RdYlBu_r",
            vmin = -15,
            vmax = 15
        )

        fig.colorbar(mesh, ax=ax, label=value_col)

    except QhullError:
        # Fallback for collinear measurements
        scatter = ax.scatter(
            x, y,
            c=z,
            cmap="RdYlBu_r",
            s=20
        )
        fig.colorbar(scatter, ax=ax, label=value_col)

    if show_points:
        ax.scatter(
            x, y,
            s=3,
            c="black",
            alpha=0.35,
            label="Measurement points"
        )
        ax.legend()

    ax.set_xlabel("X (m) — Longitude")
    ax.set_ylabel("Y (m) — Latitude")
    ax.set_title(f"Magnetic heatmap: {value_col}")

    ax.set_aspect("equal")
    ax.grid(alpha=0.2)

    plt.tight_layout()
    plt.savefig("interp")
