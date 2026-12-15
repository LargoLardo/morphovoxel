"""Render a checkpoint's tree growing from one cell, colored by material.

    .venv/bin/python scripts/render_growth.py runs/<run> docs/assets/growth.png

Inference only: grows the run's own genome (style 42, fire seed 100042) on the CPU.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from morphovoxel.genomes import tree_genome_tensor
from morphovoxel.lab import LabSession
from morphovoxel.seeding import seed_state

COLORS = {1: "#6d4c41", 2: "#c8a27c", 3: "#5cb85c"}  # trunk and roots, branches, leaves


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--steps", default="0,4,8,12,16,24,1024")
    parser.add_argument("--checkpoint", default="latest.pt")
    args = parser.parse_args()
    steps = [int(step) for step in args.steps.split(",")]

    session = LabSession.from_run(args.run, requested_device="cpu", requested_checkpoint=args.checkpoint)
    genes = tree_genome_tensor([replace(session.active_tree_genome, style_seed=42)])
    torch.manual_seed(100042)
    state = seed_state(1, session.shape[0], session.layout, dimensions=3)
    frames = {0: state.clone()}
    with torch.inference_mode():
        conditioning = (session.model.prepare_conditioning(genes, session.context)
                        if session.context is not None else None)
        for step in range(1, max(steps) + 1):
            state = session.model(state, genes, context=session.context, prepared_conditioning=conditioning)
            if step in steps:
                frames[step] = state.clone()

    size = session.shape[0]
    figure = plt.figure(figsize=(1.9 * len(steps), 2.5))
    for index, step in enumerate(steps):
        occupied = frames[step][0, session.layout.occupancy].numpy() > .5
        materials = frames[step][0, session.layout.material_slice].argmax(0).numpy()
        # Axis 0 is vertical with the top at index 0; matplotlib wants (x, y, z-up).
        occupied, materials = (np.flip(array, 0).transpose(2, 1, 0) for array in (occupied, materials))
        colors = np.full(occupied.shape, COLORS[1], dtype=object)
        for label, color in COLORS.items():
            colors[materials == label] = color
        axis = figure.add_subplot(1, len(steps), index + 1, projection="3d")
        axis.voxels(occupied, facecolors=colors, edgecolor="#1b1b1b", linewidth=.25)
        margin = size * 2.5 / 16
        axis.set_xlim(margin, size - margin)
        axis.set_ylim(margin, size - margin)
        axis.set_zlim(1, size)  # up to the grid's top: a full crown reaches it
        axis.set_box_aspect((11, 11, 15), zoom=1.25)
        axis.view_init(elev=18, azim=-60)
        axis.set_axis_off()
        axis.set_title(f"step {step:,}", color="#8b949e", fontsize=12, y=-.06)
    figure.subplots_adjust(left=0, right=1, top=1.08, bottom=.04, wspace=-.08)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=150, transparent=True)


if __name__ == "__main__":
    main()
