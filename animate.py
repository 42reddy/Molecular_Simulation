#!/usr/bin/env python3
"""Animate benzene MD trajectory from XYZ file."""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d import Axes3D
import sys


def read_xyz(filename):
    """Read XYZ trajectory file and return list of frames."""
    frames = []

    with open(filename, 'r') as f:
        lines = f.readlines()

    i = 0

    while i < len(lines):
        n_atoms = int(lines[i].strip())
        i += 1

        comment = lines[i].strip()
        i += 1

        atoms = []
        positions = []

        for _ in range(n_atoms):
            parts = lines[i].strip().split()

            atoms.append(parts[0])

            positions.append([
                float(parts[1]),
                float(parts[2]),
                float(parts[3])
            ])

            i += 1

        frames.append({
            'atoms': atoms,
            'positions': np.array(positions),
            'comment': comment
        })

    return frames


def animate_trajectory(
    filename,
    interval=50,
    dt_fs=0.01,
    n_save=100
):
    """Animate an XYZ trajectory."""

    frames = read_xyz(filename)

    if not frames:
        print("No frames found in file!")
        return

    n_atoms = frames[0]['positions'].shape[0]

    print(
        f"Loaded {len(frames)} frames "
        f"with {n_atoms} atoms"
    )


    initial_positions = frames[0]['positions']

    all_positions = np.vstack([
        frame['positions']
        for frame in frames
    ])

    global_min = all_positions.min(axis=0)
    global_max = all_positions.max(axis=0)

    print("\nTrajectory extent:")
    print("min:", global_min)
    print("max:", global_max)
    print("range:", global_max - global_min)

    # Maximum displacement from initial configuration
    max_displacement = 0.0

    for frame in frames:
        displacement = (
            frame['positions'] -
            initial_positions
        )

        max_displacement = max(
            max_displacement,
            np.linalg.norm(
                displacement,
                axis=1
            ).max()
        )

    print(
        f"Maximum displacement from initial frame: "
        f"{max_displacement:.6f} Å"
    )


    # Figure
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection='3d')

    # Use molecule-centered coordinates for visualization
    center = initial_positions.mean(axis=0)

    # Determine molecular size
    initial_extent = (
        initial_positions.max(axis=0) -
        initial_positions.min(axis=0)
    )

    # Give only a modest margin.
    # This makes small vibrations visible.
    radius = max(initial_extent.max() * 0.8, 3.0)

    ax.set_xlim(
        center[0] - radius,
        center[0] + radius
    )

    ax.set_ylim(
        center[1] - radius,
        center[1] + radius
    )

    ax.set_zlim(
        center[2] - radius,
        center[2] + radius
    )

    ax.set_xlabel('X (Å)')
    ax.set_ylabel('Y (Å)')
    ax.set_zlabel('Z (Å)')



    # Separate atom types
    atoms = np.array(frames[0]['atoms'])

    c_mask = atoms == 'C'
    h_mask = atoms == 'H'

    scatter_c = ax.scatter(
        [],
        [],
        [],
        c='black',
        s=200,
        marker='o',
        label='C'
    )

    scatter_h = ax.scatter(
        [],
        [],
        [],
        c='lightgray',
        s=100,
        marker='o',
        label='H'
    )

    ax.legend(loc='upper right')

    title = ax.set_title('')

    time_text = ax.text2D(
        0.05,
        0.95,
        '',
        transform=ax.transAxes
    )

    displacement_text = ax.text2D(
        0.05,
        0.91,
        '',
        transform=ax.transAxes
    )


    def update(frame_idx):

        positions = frames[frame_idx]['positions']

        c_pos = positions[c_mask]
        h_pos = positions[h_mask]

        scatter_c._offsets3d = (
            c_pos[:, 0],
            c_pos[:, 1],
            c_pos[:, 2]
        )

        scatter_h._offsets3d = (
            h_pos[:, 0],
            h_pos[:, 1],
            h_pos[:, 2]
        )

        # Time represented by this frame
        time_fs = frame_idx * n_save * dt_fs
        time_ps = time_fs / 1000.0

        # Maximum atomic displacement
        displacement = (
            positions -
            initial_positions
        )

        max_disp = np.linalg.norm(
            displacement,
            axis=1
        ).max()

        title.set_text(
            f'Benzene MD — Frame '
            f'{frame_idx + 1}/{len(frames)}'
        )

        time_text.set_text(
            f'Time: {time_ps:.4f} ps'
        )

        displacement_text.set_text(
            f'Max displacement: {max_disp:.4f} Å'
        )

        return (
            scatter_c,
            scatter_h,
            title,
            time_text,
            displacement_text
        )

    anim = FuncAnimation(
        fig,
        update,
        frames=len(frames),
        interval=interval,
        blit=False,
        repeat=True
    )

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':

    if len(sys.argv) < 2:
        xyz_file = 'md_sim/trajectory.xyz'
    else:
        xyz_file = sys.argv[1]

    try:
        animate_trajectory(
            xyz_file,
            interval=5,
            dt_fs=0.01,
            n_save=100
        )

    except FileNotFoundError:
        print(
            f"Error: File '{xyz_file}' not found"
        )
        sys.exit(1)

    except Exception as e:
        print(f"Error: {e}")
        sys.exit(1)


frames = read_xyz("md_sim/trajectory.xyz")

r0 = frames[0]["positions"]

for i in [0, 1, 2, 5, 10, 50, 100, len(frames)-1]:
    if i >= len(frames):
        continue

    dr = frames[i]["positions"] - r0

    print(
        i,
        "max displacement =",
        np.linalg.norm(dr, axis=1).max(),
        "Å"
    )
