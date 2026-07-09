# Double Pendulum Chaos Simulator

An interactive Python simulation of the **double pendulum**, demonstrating one of the most iconic examples of **deterministic chaos**. The simulator uses a high-accuracy **4th-order Runge–Kutta (RK4)** integrator and allows users to experiment with initial conditions to observe the sensitive dependence on starting states.

---

## Features

- Interactive mouse dragging to set initial conditions
- Real-time double pendulum simulation
- Chaos demonstration mode (two nearly identical pendulums)
- Time-fading motion trails
- Dark Observatory and Blackboard visual themes
- Adjustable simulation speed
- Adjustable trail length
- Link parameter mode for comparing pendulums
- Reset to saved initial conditions

---

## Physics

The simulation models a **Lagrangian double pendulum** with **linear air drag**.

**Numerical Integrator**

- Classical Runge–Kutta 4th Order (RK4)
- Physical timestep:
  ```
  dt = 1 / 1200 s
  ```

---

## Controls

| Key | Action |
|------|--------|
| **Drag Bob** | Set initial condition (simulation pauses while dragging) |
| **Space** | Play / Pause |
| **R** | Reset to stored initial conditions |
| **C** | Chaos Demo (Δθ₁ = 0.001° between left and right pendulums) |
| **T** | Toggle theme (Dark Observatory ↔ Blackboard) |
| **L** | Toggle Link Parameters (mirror left pendulum parameters to right) |
| **↑ / ↓** | Increase / decrease simulation speed |
| **[ / ]** | Shorten / lengthen trail |

---

## Running the Simulator

Open a terminal inside the project folder and run:

```bash
python sim.py
```

---

## Purpose

This project was built to visualize:

- Deterministic chaos
- Sensitive dependence on initial conditions
- Numerical integration using RK4
- Classical mechanics through the Lagrangian formulation

It is intended as both an educational tool and a visually engaging demonstration of nonlinear dynamics.

---

## Future Plans

Potential additions include:

- Energy plots
- Phase-space visualization
- Poincaré sections
- Multi-pendulum ensembles
- Exportable animations

---

## License

Feel free to use, modify, and learn from this project.
