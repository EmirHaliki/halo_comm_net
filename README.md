# halo_comm_net

Open-source Python simulation pipeline for **Computational Modeling and Topological Optimization of Communication Networks for Type-III Civilizations in the Galactic Halo**.

## Overview
This repository reproduces all numerical ray-tracing calculations, weighted graph latency optimizations, energy-latency Pareto frontiers and Monte Carlo resilience simulations presented in the manuscript.

## Requirements
- Python 3.9+
- `numpy`
- `networkx`
- `matplotlib`

Install dependencies via pip:

```bash
pip install numpy networkx matplotlib
```

## Usage
Run the full simulation and figure generation pipeline:

```bash
python simulate_halo_net.py
```

The script outputs the numerical summary to the console and generates high-resolution (300 DPI) figures for:
- 3D ray-traced chord vs. halo perimeter SNR and 2D extinction map (`fig2_raytracing_snr.png`)
- Global latency scaling and energy-latency Pareto frontier (`fig4_latency_pareto.png`)
- Monte Carlo connectivity survival under spatial jitter and edge failures (`fig5_mc_resilience.png`)

## License
MIT License
