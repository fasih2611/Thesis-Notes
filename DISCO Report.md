---
tags:
  - machine-learning
  - generative-models
  - flow-matching
  - differential-geometry
  - optimal-transport
paper_title: "DISCO: Diverse Sampling Via Conservative Field"
authors: Abdullah Iftikhar, Syeda Rida Fatima (LUMS)
date_created: 2026-06-07
status:
---

# DISCO: Diverse Sampling Via Conservative Field

## Executive Summary & Key Claims
The paper investigates the geometric properties of the velocity fields learned by **Flow Matching (FM)** and Continuous Normalizing Flows (CNFs), establishing an explicit relationship between the geometric nature of the field and the phenomenon of **mode collapse / mode dominance**.

1. **Geometric Diagnosis:** Mode collapse correlates directly with the learned velocity field losing its rotational components, transforming locally into a highly **conservative (gradient-like)** flow inside data basins.
2. **Failure of Training-Time Regularization:** Enforcing rotational constraints during training via a Jacobian asymmetry penalty (`AsymReg`) fails because it modifies the Single-Particle Marginal distributions, causing severe mode-mixing and a drop in precision/fidelity.
3. **Sampling-Time Resolution:** The diversity deficit can be rigorously repaired at inference time via **Rotational Guidance**—injecting an external, divergence-free drift constructed from an *anti-symmetric matrix Stein operator* that alters joint particle trajectories while leaving individual marginals invariant.

---

## Mathematical Framework & Concepts

### The Meaning of a "Conservative" Field
In Flow Matching, the model attempts to learn a time-dependent vector field $v_\theta(x, t)$ to transport a simple source distribution $p_0$ into a complex target distribution $p_1$. 

If the velocity field is **conservative**, it satisfies:
$$v_\theta(x, t) = -\nabla_x \Phi(x, t)$$
where $\Phi(x, t)$ is a scalar potential landscape. 

* **Physical Analogy:** A particle behaves like a ball rolling straight down a hill. The field contains no rotational components (**zero curl**: $\nabla \times v_\theta = 0$).
* **ML Connection:** Score-based diffusion models ($s_\theta(x,t) = \nabla_x \log p_t(x)$) are inherently conservative by definition. Standard Flow Matching marginalizes over straight paths, but under mode collapse, the network simplifies the landscape into deep contraction basins, turning the field locally conservative.

### The Diagnostic Metric: Jacobian Asymmetry
To track this phenomenon, the report treats the anti-symmetric part of the velocity field's Jacobian matrix as a scale-free, pointwise geometric diagnostic of non-conservative behavior:

$$\mathcal{A}(x, t) = \frac{1}{2} \left( \nabla_x v_\theta(x, t) - \left[\nabla_x v_\theta(x, t)\right]^\top \right)$$

* **Collapse State:** Inside over-produced modes, $\mathcal{A}(x, t) \to 0$, revealing an entirely irrotational gradient flow pulling all surrounding mass into the same sink.

---

##  [[The Fokker-Planck Equation]] & The Divergence Free Loophole

The empirical distribution of particles evolving under a deterministic sampling ODE satisfies the pure continuity variant of the **Fokker-Planck Equation (FPE)**:

$$\frac{\partial p(x, t)}{\partial t} + \nabla_x \cdot \big( p(x, t) v_\theta(x, t) \big) = 0$$

If we inject an auxiliary guidance force $\psi(x, t)$ into the sampling path such that $v_{\text{total}} = v_\theta + \psi$, the modified FPE becomes:
$$\frac{\partial p}{\partial t} + \nabla_x \cdot \big( p \cdot v_\theta \big) + \nabla_x \cdot \big( p \cdot \psi \big) = 0$$

To guarantee **Marginal Preservation** (ensuring the generated image quality and target distribution profiles are not distorted or blurred), the auxiliary field must occupy the null space of the divergence operator:

$$\nabla_x \cdot \big( p(x, t) \psi(x, t) \big) = 0$$

Fields satisfying this are **solenoidal**. They act like an incompressible fluid—generating localized vortexes or shearing torques that alter individual trajectories without shifting the underlying spatial density profile.

---

## Per-Particle Rotational Guidance Mechanism

The authors implement an interacting batch formulation across $B$ particles $\{x_1, \dots, x_B\} \subset \mathbb{R}^D$ using a symmetric, positive-definite **Stein RBF Kernel** $k(x, x') = \exp\left(-\frac{\|x-x'\|_2^2}{2\sigma_t^2}\right)$.

The complete, fully expanded guidance force acting on particle $i$ at time $t$ is defined as:

$$\psi_{\text{rot}}(x_i, t) = \frac{1}{B} \sum_{j=1}^{B} \Big[ \underbrace{k(x_j, x_i) M(x_j, t) s_\theta(x_j, t)}_{\text{Force 1: Rotational Alignment}} + \underbrace{M(x_j, t) \nabla_{x_j} k(x_j, x_i)}_{\text{Force 2: Kernel-Driven Shear}} + \underbrace{k(x_j, x_i) \big(\nabla_{x_j} \cdot M(x_j, t)\big)}_{\text{Force 3: Contextual Drift}} \Big]$$

### Matrix Architecture
The dynamic, state-dependent anti-symmetric matrix $M(x_j, t) \in \mathbb{R}^{D \times D}$ ($M^\top = -M$) is engineered via the outer product of the baseline velocity $v_\theta$ and the score vector $g(x_j, t) = s_\theta(x_j, t)$:

$$M(x_j, t) = \gamma \cdot \Big( v_\theta(x_j, t) g(x_j, t)^\top - g(x_j, t) v_\theta(x_j, t)^\top \Big)$$
*Where $\gamma$ scales guidance intensity ($wg$).*

### Mechanical Breakdown of Interacting Rotation
1. **Force 1 (Orthogonal Deflection):** Multiplying the score function by $M$ strips away the parallel gradient descent vector component, replacing it with a force strictly perpendicular to the plane of the mode basin. It converts a linear plunge into an orbital trajectory.
2. **Force 2 (The RBF Shearing Torque):** The gradient of the RBF kernel provides the direct radial line connecting particle $i$ and neighbor $j$:
   $$\nabla_{x_j} k(x_j, x_i) = -\frac{1}{\sigma_t^2} k(x_j, x_i) (x_j - x_i)$$
   When this radial line is multiplied by the skew-symmetric matrix $M(x_j, t)$, **the straight push/pull line is rotated by 90 degrees**. Instead of pushing each other apart (which alters density), nearby particles exert equal and opposite *shearing torques*, causing them to orbit around one another like binary star systems.

---

##  Critical Analysis

| Strengths                                                                                                                                                                         | Vulnerabilities & Limitations                                                                                                                                                                                                                                         |
| :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :-------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Mathematical Precision:** The proof that $\nabla \cdot (p \psi_{\text{rot}}) = 0$ via skew-symmetry is absolute. It provides a robust alternative to heuristic guidance tricks. | **Causal Direction Confused:** A conservative field is likely a *symptom* of mode collapse (simplification of density), not the upstream biological cause of it.                                                                                                      |
| **Training Critique Validated:** Demonstrates clearly why penalizing field curl during training forces mode-mixing, deteriorating sample precision.                               | **Curse of High Dimensionality:** In hyper-dimensional data spaces ($D \gg 10^4$), particles become mutually orthogonal. The RBF kernel weights $k(x_i, x_j)$ drop exponentially to zero, threatening to evaporate the batch interaction without aggressive tuning.   |
| **No Mass Leakage:** Successfully handles diversity expansion while maintaining support boundaries better than naive particle repulsion methods.                                  | **The "Empty Space" Dilemma:** Rotational guidance can only move particles along existing density contours. If a model has completely failed to learn a mode during training ($p(x_{\text{missing}}) = 0$), sampling-time rotation cannot generate it out of nothing. |

---

## Empirical Comparison Summary

* **Synthetic Support (GMM & Two-Moons):** Rotational Guidance matches diversity metrics while keeping off-support mass leakage low ($0.5\% \to 3.0\%$). Particle Guidance baselines spike off-support leakage up to $18.0\%$.
* **CIFAR-10 Image Generation:** Rotational guidance successfully scales up distribution coverage/recall ($0.474 \to 0.564$) while preserving sample precision ($0.77 \to 0.72$). Traditional particle guidance compromises precision drastically ($0.69 \to 0.56$).