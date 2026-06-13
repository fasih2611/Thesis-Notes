
## The Fundamental Equation

The Fokker-Planck Equation (FPE)—historically known as the Kolmogorov Forward Equation—describes the time evolution of the probability density function $p(\mathbf{x}, t)$ of a position vector $\mathbf{x} \in \mathbb{R}^d$.

For a general stochastic differential equation (SDE) defined by:

$$\mathrm{d}\mathbf{x}_t = \mathbf{f}(\mathbf{x}_t, t)\mathrm{d}t + g(t)\mathrm{d}\mathbf{w}_t$$

Where $\mathbf{f}(\mathbf{x}_t, t)$ is the drift coefficient and $g(t)$ is the diffusion coefficient driving a standard Wiener process (Brownian motion) $\mathbf{w}_t$, the corresponding FPE is written as:

$$\frac{\partial p(\mathbf{x}, t)}{\partial t} = \underbrace{-\nabla \cdot \Big( p(\mathbf{x}, t) \mathbf{f}(\mathbf{x}, t) \Big)}_{\text{Drift (Advection) Term}} + \underbrace{\frac{1}{2} g(t)^2 \nabla^2 p(\mathbf{x}, t)}_{\text{Diffusion Term}}$$


- **The Time Derivative ($\frac{\partial p}{\partial t}$):** The local rate of change of probability density at a fixed point in space.
- **The Drift Term ($-\nabla \cdot (p\mathbf{f})$):** Represents deterministic movement. A vector field $\mathbf{f}$ pushes the probability mass around like fluid currents carrying dye.
- **The Diffusion Term ($\frac{1}{2} g(t)^2 \nabla^2 p$):** Represents stochastic spreading. The Laplacian operator $\nabla^2$ smooths out density gradients, forcing probability mass to spread from areas of high concentration to low concentration (akin to heat dissipation).

## Probability Fluid Dynamics & The Continuity Equation

To grasp the FPE intuitively, it helps to look at it through the lens of fluid mechanics. Total probability mass must be conserved (it must integrate to $1.0$ at any time step $t$). This conservation law is governed by a **Continuity Equation**:

$$\frac{\partial p(\mathbf{x}, t)}{\partial t} + \nabla \cdot \mathbf{J}(\mathbf{x}, t) = 0$$

Where $\mathbf{J}(\mathbf{x}, t)$ is the **probability current vector field** (the direction and amount of probability mass flowing through a unit area per unit time).

By comparing this to the FPE, we can explicitly isolate the probability current $\mathbf{J}$:

$$\mathbf{J}(\mathbf{x}, t) = p(\mathbf{x}, t)\mathbf{f}(\mathbf{x}, t) - \frac{1}{2}g(t)^2 \nabla p(\mathbf{x}, t)$$

### The Zero-Diffusion Special Case (Flow Matching Regime)

In standard Flow Matching or when analyzing the deterministic Probability Flow ODE of a diffusion model, the stochastic diffusion coefficient is zero ($g(t) = 0$). The FPE collapses cleanly into the **deterministic Continuity Equation**:

$$\frac{\partial \rho(\mathbf{z}, t)}{\partial t} + \nabla \cdot \big(\rho(\mathbf{z}, t) \mathbf{v}(\mathbf{z}, t)\big) = 0$$

Expanding this divergence term using the product rule reveals the structural impact of the velocity field on the density path:

$$\frac{\partial \rho}{\partial t} + \underbrace{\mathbf{v} \cdot \nabla \rho}_{\text{Advection}} + \underbrace{\rho (\nabla \cdot \mathbf{v})}_{\text{Compression/Expansion}} = 0$$

- $\mathbf{v} \cdot \nabla \rho$: Changes in density due to the shift in position along a spatial gradient.
- $\rho (\nabla \cdot \mathbf{v})$: Changes in density due to the convergence or divergence of the vector field arrows themselves. If $\nabla \cdot \mathbf{v} < 0$, the vector field is contracting, causing the local density $\rho$ to skyrocket.

## Regularity Conditions & Mathematical Pathologies

For the FPE/Continuity Equation to be valid and possess a unique, stable solution throughout a generative model's trajectory ($t \in [0, 1]$), the velocity/drift field must satisfy strict mathematical criteria known as **Cauchy-Lipschitz regularity conditions**.

If a neural network learns an unconstrained velocity field, it can inadvertently introduce severe pathologies:

| **Pathology**           | **Mathematical Cause**                                                | **Visual/Generative Artifact**                                                   | **Impact on FPE**                                            |
| ----------------------- | --------------------------------------------------------------------- | -------------------------------------------------------------------------------- | ------------------------------------------------------------ |
| **Density Shocks**      | Exploding negative divergence ($\nabla \cdot \mathbf{v} \to -\infty$) | Infinite density spikes, collapsing features into sharp, unnatural pixel lines.  | Breaks smooth differentiability of $p(\mathbf{x}, t)$.       |
| **Trajectory Crossing** | Non-Lipschitz continuous field (Discontinuous vectors)                | Blurry geometric artifacts, structural ambiguity (e.g., checkerboard artifacts). | Violates uniqueness of the characteristic curves of the PDE. |
| **Exploding Scatters**  | Exploding positive divergence ($\nabla \cdot \mathbf{v} \to +\infty$) | Ghosting, faded patterns, and washed-out image regions.                          | Massive dilution of probability mass along the path.         |


## The Bridge Between FPE and Score-Based Models

One of the most elegant breakthroughs in generative ML is the realization that a stochastic FPE can be mapped identically to a deterministic Continuity Equation. This is the foundation of the **Probability Flow ODE** (Song et al., 2020).

Let's rewrite the stochastic probability current $\mathbf{J}$:

$$\mathbf{J} = p \mathbf{f} - \frac{1}{2}g(t)^2 \nabla p$$

We can algebraically force this into a purely deterministic advection form ($\mathbf{J} = p \mathbf{v}_{\text{ode}}$) by factoring out the density $p$:

$$\mathbf{J} = p \left( \mathbf{f} - \frac{1}{2}g(t)^2 \frac{\nabla p}{p} \right)$$

Using the calculus identity $\nabla \ln p = \frac{\nabla p}{p}$, we get:

$$\mathbf{J} = p \underbrace{\left( \mathbf{f} - \frac{1}{2}g(t)^2 \nabla \ln p(\mathbf{x}, t) \right)}_{\mathbf{v}_{\text{ode}}(\mathbf{x}, t)}$$

### The Revelation

This algebraic manipulation proves that the exact same density evolution $p(\mathbf{x}, t)$ generated by a chaotic, noisy SDE can be matched _identically_ by a clean, deterministic ODE field running on:

$$\mathbf{v}_{\text{ode}}(\mathbf{x}, t) = \mathbf{f}(\mathbf{x}, t) - \frac{1}{2}g(t)^2 \nabla \ln p(\mathbf{x}, t)$$

Where $\nabla \ln p(\mathbf{x}, t)$ is the **Score Function**. This is the exact mathematical link that allows us to train models with noise (Diffusion/SDEs) but sample from them using deterministic trajectories (Flow Matching/ODEs).
