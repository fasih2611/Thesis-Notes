

**Source Material:** [Alexx Thiery's Notes on Reverse Diffusion](https://alexxthiery.github.io/notes/reverse_and_tweedie/reverse_and_tweedie.html)

## 1. The Forward Process (OU Process)

Consider a standard forward stochastic differential equation (SDE) defined on a scalar diffusion process:

$$\begin{equation} dX_t = \mu(X_t)dt + \sigma dW_t \end{equation}$$

Where $\mu(X_t)$ represents the deterministic drift, $\sigma$ is the diffusion coefficient, and $dW_t$ is standard Brownian motion. If we discretize this process over an infinitesimally small time step $\delta \ll 1$ using a forward Euler scheme, we get the explicit update formula:

$$\begin{equation} X_{t + \delta} = X_t + \mu(X_t)\delta + \sigma \sqrt{\delta}n \quad \text{where } n \sim \mathcal{N}(0, 1) \end{equation}$$

> [!info] The Source of Asymmetry
> 
> Notice that $X_{t+\delta}$ is explicitly constructed as a function of the noise vector $n$. This setup introduces a strict directionality to information flow through time.
> 
> - In the forward direction, $X_t$ and $n$ are independent: $X_t \perp n$.
>     
> - Looking backward from the future state, the noise vector and the subsequent position share mutual information: $X_{t+\delta} \not\perp n$.
>     

## 2. Reversing a Diffusion via Bayes' Law

To reverse the trajectory, we want to solve for the transition probability moving backward in time: $\mathbb{P}(X_t \in dx \mid X_{t+\delta} = x_{t+\delta})$. Using Bayes' theorem, we can evaluate this conditional distribution proportionally:

$$\begin{equation} \mathbb{P}(X_t \in dx \mid x_{t+\delta}) \propto p_t(x) \, \mathbb{P}(X_{t+\delta} \in dx_{t+\delta} \mid X_t = x) \end{equation}$$

Substituting the Gaussian transition density from our forward step discretization, the relation becomes:

$$\begin{equation} \mathbb{P}(X_t \in dx \mid x_{t+\delta}) \propto p_t(x) \exp \left\{ -\frac{\left(x_{t+\delta} - [x + \mu(x)\delta]\right)^2}{2\sigma^2 \delta} \right\} \end{equation}$$

To simplify this product, we perform a first-order Taylor approximation on the marginal log-density $p_t(x)$ expanded directly around the future point $x_{t+\delta}$:

$$\begin{equation} p_t(x) \approx p_t(x_{t+\delta}) \exp \left( \left\langle \nabla \log p_t(x_{t+\delta}), (x - x_{t+\delta}) \right\rangle \right) \end{equation}$$

> [!math] Understanding the Taylor Expansion
> 
> Expressing the density as an exponential allows us to absorb the prior distribution $p_t(x)$ straight into the exponent of the Gaussian transition term. This aligns the terms into a single quadratic form, turning the reverse step into a clean, trackable Gaussian distribution.

## 3. The Continuous-Time Reverse SDE

By plugging the log-density approximation back into the transition formula, expanding the terms, and dropping any higher-order error terms smaller than $\mathcal{O}(\delta)$, the transition probability collapses into a localized Gaussian form:

$$\begin{equation} \mathbb{P}(X_t \in dx \mid x_{t+\delta}) \propto \exp \left\{ -\frac{\left(x - [x_{t+\delta} - \mu(x_{t+\delta})\delta + \sigma^2 \nabla \log p_t(x_{t+\delta})\delta]\right)^2}{2\sigma^2 \delta} \right\} \end{equation}$$

This distribution explicitly reveals the mean and variance of our backward step. Taking the limit as $\delta \to 0$ yields the continuous-time time-reversed SDE tracking backward from terminal time $T$:

$$\begin{equation} dX^\leftarrow_t = -\mu(X^\leftarrow_t)dt + \sigma^2 \nabla \log p_{T-t}(X^\leftarrow_t)dt + \sigma dB_t \end{equation}$$

Where $dB_t$ is a backward Brownian motion.

> [!important] Key Takeaway
> 
> The true time-reversal does **not** simply flip the sign of the forward drift to $-\mu(X)dt$. Doing so would assume the noise at the future state was independent of its position.
> 
> To correct for this dependency, Bayes' rule forces the emergence of the **score function** $\nabla \log p_{T-t}(X^\leftarrow_t)$. This term acts as an adversarial vector field, providing a deterministic velocity boost that physically guides the reverse paths back toward high-density regions of the original data distribution.