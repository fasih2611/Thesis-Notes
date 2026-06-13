

[**Source:** Zhang et al., CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Zhang_Stable_Mean_Flow_Lyapunov-Inspired_One-Step_Flow_Matching_CVPR_2026_paper.pdf)

**Core Problem Addressed:** Trajectory drift, exploding sensitivities, and numerical instability in _one-step_ compressed flow/diffusion generation.

## The One-Step Pathological Bottleneck

Standard Flow Matching (and continuous-time Diffusion) models generate samples by integrating an Ordinary Differential Equation (ODE) across multiple steps ($t \in [0, 1]$):

$$\dot{\mathbf{z}} = \mathbf{u}_\theta(\mathbf{z}, t)$$

When we attempt to collapse this multi-step trajectory into a single, direct inference step (e.g., Mean Flow Matching, [[Consistency Models]]):

$$\mathbf{z}_1 \approx \mathbf{z}_0 + \mathbf{u}_\theta(\mathbf{z}_0)$$

The learned transport map $\mathbf{u}_\theta$ often becomes mathematically chaotic. Tiny perturbations in initial noise space $\mathbf{z}_0$ explode exponentially by $t=1$. In dynamical systems terms, the neural network learns a mapping with a massive **Lipschitz constant**.

- **Consequences:** Geometric artifacts, high sensitivity to initial noise seeds, and severe degradation in generation quality due to compounding numerical precision errors.

## The Solution: Lyapunov-Inspired Regularization

To fix this, the paper implants a **Lyapunov stability condition** directly into the training loss as a hinge-style regularizer.

### The Physics Analog

In classical control theory, proving system stability usually requires finding a scalar **Lyapunov function** $V(\mathbf{z})$—a generalized "energy landscape"—that satisfies:

1. $V(\mathbf{z}) > 0 \quad \forall \mathbf{z} \neq \mathbf{z}^*$ (Strictly positive energy)
    
2. $\dot{V}(\mathbf{z}) \leq 0$ (Energy must dissipate or remain constant over time)
    

If $\dot{V} \leq 0$, the system behaves like a marble rolling to the bottom of a stable bowl, rather than balancing precariously on an upside-+down bowl.

### Adapting to Flow Trajectories

We don't just care about a single point converging to an equilibrium; we care about **neighboring trajectories staying bounded together**. Let $\mathbf{z}(t)$ and $\tilde{\mathbf{z}}(t)$ be two adjacent paths starting from close noise vectors.

Define the Lyapunov candidate function as the squared Euclidean distance between these trajectories:

$$V(t) = \|\mathbf{z}(t) - \tilde{\mathbf{z}}(t)\|^2$$

For the generation flow to be **locally non-expansive**, the spatial distance between these trajectories must not grow over time. We strictly require:

$$\dot{V}(t) \leq 0$$

Expanding this via the chain rule and substituting the network's velocity field $\mathbf{v}$:

$$\dot{V}(t) = 2 \langle \mathbf{z}(t) - \tilde{\mathbf{z}}(t), \mathbf{v}(\mathbf{z}(t), t) - \mathbf{v}(\tilde{\mathbf{z}}(t), t) \rangle \leq 0$$

The paper implements this as a **hinge loss penalty**. If the inner product goes positive (indicating spatial stretching/trajectory divergence), the network gets penalized.
# Algorithm
![[Pasted image 20260613005243.png]]
## Mathematical Implications on the Vector Field

### A. Impact on Divergence ($\nabla \cdot \mathbf{v}$)

Applying the Mean Value Theorem to the stability condition connects it directly to the Jacobian matrix of the vector field ($J = \nabla_{\mathbf{z}} \mathbf{v}$). The Lyapunov regularizer implicitly bounds the maximum eigenvalue ($\lambda_{\max}$) of the symmetric part of the Jacobian:

$$J_s = \frac{1}{2}(J + J^T) \preceq \alpha \mathbf{I}$$

Because matrix trace is invariant under basis change, the sum of these bounded eigenvalues equals the trace of the Jacobian, which is explicitly the **divergence**:

$$\nabla \cdot \mathbf{v} = \text{Tr}(J) = \text{Tr}(J_s) = \sum_{i=1}^d \lambda_i \leq d \cdot \alpha$$

- **Structural capping of positive divergence:** It stops the vector field from exhibiting explosive expansion regions ($\nabla \cdot \mathbf{v} \gg 0$).
    
- **Preserves contractive dynamics:** It still permits negative divergence ($\nabla \cdot \mathbf{v} < 0$), allowing the diffuse Gaussian noise to condense onto the dense, lower-dimensional real data manifold.
    

### B. Compatibility with Fokker-Planck/Continuity Densities

Does this regularizer break the density evolution conditions required by the Fokker-Planck Equation?

**No. It actively preserves them.**

The zero-diffusion Fokker-Planck (Continuity) Equation states:

$$\frac{\partial \rho}{\partial t} + \mathbf{v} \cdot \nabla \rho + \rho (\nabla \cdot \mathbf{v}) = 0$$

Standard Flow Matching relies on a smooth probability path. If a neural network learns an unconstrained, high-divergence vector field, it causes density "shocks" (singularities or infinite spikes where trajectories cross). By clipping the upper bounds of the Jacobian's eigenvalues, the Lyapunov term keeps $\nabla \cdot \mathbf{v}$ bounded, ensuring the Cauchy-Lipschitz conditions hold and the density path remains smooth, unique, and well-behaved.

### C. Is the Field Conservative?

**No. The learned velocity field is explicitly non-conservative.**

A vector field is conservative if it is the gradient of a scalar potential ($\mathbf{v} = \nabla \Phi$), meaning its curl is zero ($\nabla \times \mathbf{v} = \mathbf{0}$) and it cannot form loops, spirals, or vortices.

The Lyapunov constraint restricts the _symmetric_ part of the Jacobian ($J_s$), which controls scaling and stretching. It leaves the _anti-symmetric_ part ($J_a = \frac{1}{2}(J - J^T)$)—which dictates curl, vorticity, and rotation—completely unconstrained.
[[DISCO Report|This is supported by the findings in the DISCO report]]

# Self Notes
Connecting this to the DISCO report, it appears rather than enforce some conditioning on the probability densities via guidance doesn't work that well due to violating the [[The Fokker-Planck Equation|FPE]], it appears to be that mechanisms that instead of changing the values of those densities, choose to work within that paradigm to ensure the "stability" of the network training, such as in this case capping the positive divergence of the field, work well.