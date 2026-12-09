# Project context

Current scope: a finished **16³ weeping-tree prototype**, preserving base growth
while improving gene shapes and live transitions. The latest evidence is in the
README's Results section and [reports/ablations.md](reports/ablations.md); the
prototype gates are in `morphovoxel/benchmark.py`. Run bounded, documented
experiments; do not weaken evaluation or base-retention gates, or change the
benchmark protocol, to obtain a pass.

Use the existing virtual environment. Commit code before launching experiments so
the commit identifies the code used. Do not modify running workers' code. Run the
relevant pytest checks for code changes. The ordinary dashboard is
`python -m morphovoxel.ui` at http://localhost:8765.
