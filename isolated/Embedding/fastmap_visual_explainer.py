from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUTPUT_DIR = Path(__file__).resolve().parent / "visuals"
OUTPUT_DIR.mkdir(exist_ok=True)


def pairwise_distances(points: np.ndarray) -> np.ndarray:
    diff = points[:, None, :] - points[None, :, :]
    return np.linalg.norm(diff, axis=2)


def choose_farthest_pair(distances: np.ndarray) -> tuple[int, int]:
    mask = np.triu(np.ones_like(distances, dtype=bool), k=1)
    i, j = np.argwhere(mask)[np.argmax(distances[mask])]
    return int(i), int(j)


def fastmap(distances: np.ndarray, k: int):
    n = distances.shape[0]
    coords = np.zeros((n, k))
    history = []
    current = distances.copy()

    for axis in range(k):
        a, b = choose_farthest_pair(current)
        pivot_distance = current[a, b]
        axis_values = np.zeros(n)

        if pivot_distance > 0:
            for i in range(n):
                axis_values[i] = (
                    current[a, i] ** 2 + pivot_distance ** 2 - current[b, i] ** 2
                ) / (2 * pivot_distance)

        coords[:, axis] = axis_values
        residual = np.zeros_like(current)
        for i in range(n):
            for j in range(i + 1, n):
                squared = current[i, j] ** 2 - (axis_values[i] - axis_values[j]) ** 2
                residual[i, j] = residual[j, i] = np.sqrt(max(0.0, squared))

        history.append(
            {
                "axis": axis,
                "pivots": (a, b),
                "pivot_distance": pivot_distance,
                "input_distances": current.copy(),
                "axis_values": axis_values.copy(),
                "residual_distances": residual.copy(),
            }
        )
        current = residual

    return coords, history


def add_labels(ax, points: np.ndarray, color: str = "black", offset=(0.06, 0.06)):
    for idx, (x, y) in enumerate(points):
        ax.text(x + offset[0], y + offset[1], f"P{idx}", fontsize=10, color=color)


def save_original_points(points: np.ndarray):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(points[:, 0], points[:, 1], s=120, color="#1f77b4")
    add_labels(ax, points)
    ax.set_title("Sample Points Behind The Distance Matrix")
    ax.set_xlabel("Original x")
    ax.set_ylabel("Original y")
    ax.grid(alpha=0.3)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_original_points.png", dpi=180)
    plt.close(fig)


def save_axis_projection(points: np.ndarray, axis_info: dict, file_name: str, title: str):
    a, b = axis_info["pivots"]
    axis_values = axis_info["axis_values"]

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(11, 4.5))

    ax_left.scatter(points[:, 0], points[:, 1], s=120, color="#9ecae1")
    ax_left.scatter(
        points[[a, b], 0], points[[a, b], 1], s=180, color=["#d62728", "#2ca02c"]
    )
    add_labels(ax_left, points)
    ax_left.plot(
        [points[a, 0], points[b, 0]],
        [points[a, 1], points[b, 1]],
        linestyle="--",
        color="#555555",
        linewidth=1.5,
    )
    ax_left.set_title("Chosen pivots in the distance space")
    ax_left.set_aspect("equal", adjustable="box")
    ax_left.grid(alpha=0.3)

    y = np.zeros_like(axis_values)
    ax_right.axhline(0, color="#777777", linewidth=1)
    ax_right.scatter(axis_values, y, s=120, color="#1f77b4")
    ax_right.scatter(
        [axis_values[a], axis_values[b]], [0, 0], s=180, color=["#d62728", "#2ca02c"]
    )
    for idx, x in enumerate(axis_values):
        ax_right.text(x + 0.04, 0.03, f"P{idx}", fontsize=10)
    ax_right.set_title("Projected coordinates on this FastMap axis")
    ax_right.set_xlabel("x(i)")
    ax_right.set_yticks([])
    ax_right.grid(axis="x", alpha=0.3)

    fig.suptitle(
        f"{title}\nPivot pair: P{a} and P{b}, pivot distance = {axis_info['pivot_distance']:.2f}",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / file_name, dpi=180)
    plt.close(fig)


def save_residual_heatmaps(original: np.ndarray, residual: np.ndarray):
    vmax = max(np.max(original), np.max(residual))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    for ax, matrix, title in [
        (axes[0], original, "Distances before axis 1"),
        (axes[1], residual, "Residual distances after axis 1"),
    ]:
        image = ax.imshow(matrix, cmap="viridis", vmin=0, vmax=vmax)
        ax.set_title(title)
        ax.set_xlabel("Point index")
        ax.set_ylabel("Point index")
    fig.colorbar(image, ax=axes, shrink=0.85)
    fig.suptitle("FastMap removes the explained part of the distance each round")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "03_residual_heatmaps.png", dpi=180)
    plt.close(fig)


def save_final_embedding(coords: np.ndarray, history: list[dict]):
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(coords[:, 0], coords[:, 1], s=130, color="#ff7f0e")
    add_labels(ax, coords)
    ax.grid(alpha=0.3)
    ax.set_xlabel("FastMap axis 1")
    ax.set_ylabel("FastMap axis 2")
    ax.set_title(
        "Final 2D FastMap embedding\n"
        f"Axis 1 pivots: P{history[0]['pivots'][0]} and P{history[0]['pivots'][1]}, "
        f"Axis 2 pivots: P{history[1]['pivots'][0]} and P{history[1]['pivots'][1]}"
    )
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_final_fastmap_embedding.png", dpi=180)
    plt.close(fig)


def compute_radii(coords: np.ndarray, adjacency: np.ndarray):
    n = coords.shape[0]
    small_radius = np.full(n, np.nan)
    large_radius = np.full(n, np.nan)

    distances = pairwise_distances(coords)

    for i in range(n):
        neighbor_distances = []
        non_neighbor_distances = []
        for j in range(n):
            if i == j:
                continue
            if adjacency[i, j] == 1:
                neighbor_distances.append(distances[i, j])
            else:
                non_neighbor_distances.append(distances[i, j])

        if neighbor_distances:
            small_radius[i] = max(neighbor_distances)
        if non_neighbor_distances:
            large_radius[i] = min(non_neighbor_distances)

    return small_radius, large_radius


def save_radii_visual(coords: np.ndarray, adjacency: np.ndarray, small_radius: np.ndarray, large_radius: np.ndarray):
    fig, ax = plt.subplots(figsize=(7, 5.8))

    for i in range(coords.shape[0]):
        x, y = coords[i]
        if not np.isnan(large_radius[i]):
            ax.add_patch(
                plt.Circle(
                    (x, y),
                    large_radius[i],
                    color="#d62728",
                    alpha=0.08,
                    fill=True,
                )
            )
            ax.add_patch(
                plt.Circle(
                    (x, y),
                    large_radius[i],
                    color="#d62728",
                    alpha=0.45,
                    fill=False,
                    linewidth=1.2,
                    linestyle="--",
                )
            )
        if not np.isnan(small_radius[i]):
            ax.add_patch(
                plt.Circle(
                    (x, y),
                    small_radius[i],
                    color="#2ca02c",
                    alpha=0.35,
                    fill=False,
                    linewidth=1.8,
                )
            )

    for i in range(coords.shape[0]):
        for j in range(i + 1, coords.shape[0]):
            if adjacency[i, j] == 1:
                ax.plot(
                    [coords[i, 0], coords[j, 0]],
                    [coords[i, 1], coords[j, 1]],
                    color="#7f7f7f",
                    linewidth=1,
                    alpha=0.7,
                )

    ax.scatter(coords[:, 0], coords[:, 1], s=130, color="#1f77b4", zorder=3)
    add_labels(ax, coords)
    ax.set_xlabel("FastMap axis 1")
    ax.set_ylabel("FastMap axis 2")
    ax.set_title(
        "Radii on top of the FastMap embedding\n"
        "Green = farthest neighbor distance, red dashed = nearest non-neighbor distance"
    )
    ax.grid(alpha=0.3)
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "05_radii_on_embedding.png", dpi=180)
    plt.close(fig)


def save_radii_bars(small_radius: np.ndarray, large_radius: np.ndarray):
    indices = np.arange(len(small_radius))
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.bar(indices - 0.18, small_radius, width=0.36, color="#2ca02c", label="smallRadius")
    ax.bar(indices + 0.18, large_radius, width=0.36, color="#d62728", label="largeRadius")
    ax.set_xticks(indices)
    ax.set_xticklabels([f"P{i}" for i in indices])
    ax.set_ylabel("Radius in embedding space")
    ax.set_title("Per-node radii derived from embedded distances")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "06_radii_bar_chart.png", dpi=180)
    plt.close(fig)


def save_summary(history: list[dict], coords: np.ndarray):
    summary_lines = [
        "FastMap explainer summary",
        "",
        "How to read the visuals:",
        "1. Pick two far apart objects as pivots.",
        "2. Compute each object's coordinate on the current axis with the triangle formula.",
        "3. Remove the explained component from every pairwise distance.",
        "4. Repeat on the residual distances for the next axis.",
        "",
    ]
    for step in history:
        a, b = step["pivots"]
        summary_lines.append(
            f"Axis {step['axis'] + 1}: pivots = P{a}, P{b}; pivot distance = {step['pivot_distance']:.4f}"
        )
        summary_lines.append(
            "Coordinates: "
            + ", ".join(f"P{i}={value:.4f}" for i, value in enumerate(step["axis_values"]))
        )
        summary_lines.append("")

    summary_lines.append("Final 2D coordinates:")
    for i, point in enumerate(coords):
        summary_lines.append(f"P{i}: ({point[0]:.4f}, {point[1]:.4f})")

    (OUTPUT_DIR / "fastmap_summary.txt").write_text("\n".join(summary_lines), encoding="ascii")


def append_radii_summary(small_radius: np.ndarray, large_radius: np.ndarray):
    lines = [
        "",
        "Radii interpretation:",
        "smallRadius = farthest embedded neighbor of a node.",
        "largeRadius = nearest embedded non-neighbor of a node.",
        "A clean gap between them means the embedding separates neighbors from non-neighbors well.",
        "",
        "Per-node radii:",
    ]
    for i, (small, large) in enumerate(zip(small_radius, large_radius)):
        lines.append(f"P{i}: smallRadius={small:.4f}, largeRadius={large:.4f}")

    with (OUTPUT_DIR / "fastmap_summary.txt").open("a", encoding="ascii") as handle:
        handle.write("\n".join(lines))


def main():
    # The pictures start from actual 2D points only to make the geometry intuitive.
    # FastMap itself uses only the pairwise distance matrix.
    sample_points = np.array(
        [
            [0.0, 0.0],
            [1.2, 2.4],
            [3.9, 1.0],
            [5.2, 3.1],
            [6.8, 0.2],
            [8.0, 2.5],
        ]
    )

    distances = pairwise_distances(sample_points)
    coords, history = fastmap(distances, k=2)
    adjacency = np.array(
        [
            [0, 1, 0, 0, 0, 0],
            [1, 0, 1, 1, 0, 0],
            [0, 1, 0, 1, 1, 0],
            [0, 1, 1, 0, 1, 1],
            [0, 0, 1, 1, 0, 1],
            [0, 0, 0, 1, 1, 0],
        ],
        dtype=int,
    )
    small_radius, large_radius = compute_radii(coords, adjacency)

    save_original_points(sample_points)
    save_axis_projection(sample_points, history[0], "02_axis1_projection.png", "Step 1: project onto the first FastMap axis")
    save_residual_heatmaps(history[0]["input_distances"], history[0]["residual_distances"])
    save_axis_projection(coords, history[1], "04_axis2_projection.png", "Step 2: run the same idea on the residual distances")
    save_final_embedding(coords, history)
    save_radii_visual(coords, adjacency, small_radius, large_radius)
    save_radii_bars(small_radius, large_radius)
    save_summary(history, coords)
    append_radii_summary(small_radius, large_radius)

    print(f"Saved visuals to {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
