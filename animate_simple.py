#!/usr/bin/env python3
"""Simple text-based animation of benzene trajectory."""

import sys
import time

def read_xyz(filename):
    """Read XYZ trajectory file."""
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
        for j in range(n_atoms):
            parts = lines[i].strip().split()
            atoms.append(parts[0])
            pos = [float(parts[1]), float(parts[2]), float(parts[3])]
            positions.append(pos)
            i += 1

        frames.append({'atoms': atoms, 'positions': positions, 'comment': comment})

    return frames

def get_c_c_distances(frame):
    """Calculate all C-C distances in the frame."""
    positions = frame['positions']
    atoms = frame['atoms']
    c_indices = [i for i, a in enumerate(atoms) if a == 'C']

    distances = []
    for i in range(len(c_indices)):
        for j in range(i+1, len(c_indices)):
            idx_i = c_indices[i]
            idx_j = c_indices[j]
            dx = positions[idx_i][0] - positions[idx_j][0]
            dy = positions[idx_i][1] - positions[idx_j][1]
            dz = positions[idx_i][2] - positions[idx_j][2]
            dist = (dx*dx + dy*dy + dz*dz) ** 0.5
            distances.append(dist)

    return distances

def get_c_c_c_angles(frame):
    """Calculate C-C-C angles in the ring."""
    positions = frame['positions']
    atoms = frame['atoms']
    c_indices = [i for i, a in enumerate(atoms) if a == 'C']

    angles = []
    for c in range(6):
        i = c_indices[c]
        j = c_indices[(c+1) % 6]
        k = c_indices[(c+2) % 6]

        v1 = [positions[i][d] - positions[j][d] for d in range(3)]
        v2 = [positions[k][d] - positions[j][d] for d in range(3)]

        dot = sum(v1[d]*v2[d] for d in range(3))
        norm1 = (sum(x*x for x in v1)) ** 0.5
        norm2 = (sum(x*x for x in v2)) ** 0.5

        if norm1 > 0 and norm2 > 0:
            cos_angle = dot / (norm1 * norm2)
            cos_angle = max(-1, min(1, cos_angle))
            angle_rad = (cos_angle ** 2 + (1 - cos_angle**2)) ** 0.5  # More stable acos
            if cos_angle >= 0:
                angle_rad = (1 - cos_angle**2) ** 0.5
                angle_deg = 180.0 / 3.14159265359 * (3.14159265359 / 2 - (angle_rad / (1 + abs(cos_angle))))
            else:
                angle_deg = 180.0 / 3.14159265359 * (3.14159265359 / 2 + (angle_rad / (1 + abs(cos_angle))))
            angles.append(angle_deg)

    return angles

def animate(filename, step_interval=1):
    """Animate trajectory with structural info."""
    frames = read_xyz(filename)

    print(f"Loaded {len(frames)} frames\n")

    for frame_idx in range(0, len(frames), step_interval):
        frame = frames[frame_idx]

        # Clear screen
        print("\033[2J\033[H", end='')

        # Header
        time_ps = frame_idx * 0.005  # dt=0.0001fs, n_save=50 → 0.005ps per frame
        print(f"{'='*60}")
        print(f"Frame {frame_idx} | Time: {time_ps:.3f} ps")
        print(f"{'='*60}\n")

        # Show C-C bond distances
        c_c_dists = get_c_c_distances(frame)
        c_c_short = [d for d in c_c_dists if d < 1.6]  # Ring bonds
        c_c_long = [d for d in c_c_dists if d > 2.0]   # Cross-ring distances

        print(f"Ring C-C distances (should be ~1.40 Å):")
        if c_c_short:
            print(f"  Mean: {sum(c_c_short)/len(c_c_short):.4f} Å, Min: {min(c_c_short):.4f}, Max: {max(c_c_short):.4f}")

        # Show positions of carbons
        print(f"\nCarbon positions:")
        c_indices = [i for i, a in enumerate(frame['atoms']) if a == 'C']
        for i, idx in enumerate(c_indices[:3]):
            pos = frame['positions'][idx]
            print(f"  C{i}: ({pos[0]:7.3f}, {pos[1]:7.3f}, {pos[2]:7.3f})")

        # Show displacement from initial
        if frame_idx == 0:
            initial_positions = frame['positions']
        else:
            disp = []
            for i in range(len(frame['positions'])):
                dx = frame['positions'][i][0] - initial_positions[i][0]
                dy = frame['positions'][i][1] - initial_positions[i][1]
                dz = frame['positions'][i][2] - initial_positions[i][2]
                dist = (dx*dx + dy*dy + dz*dz) ** 0.5
                disp.append(dist)
            avg_disp = sum(disp) / len(disp)
            print(f"\nAverage displacement from start: {avg_disp:.4f} Å")

        print(f"\n{'─'*60}")

        # Wait for next frame
        if frame_idx < len(frames) - step_interval:
            time.sleep(0.5)

if __name__ == '__main__':
    try:
        animate('md_sim/trajectory.xyz', step_interval=10)
    except FileNotFoundError:
        print("Error: trajectory.xyz not found")
        sys.exit(1)
