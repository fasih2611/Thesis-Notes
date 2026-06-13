Authored by Yang Song (Shocker! Guy who made all great papers in the field found in great paper)
[Slide from this lecture ](https://www.youtube.com/watch?v=g5pOMF3EDXo)
[Paper](https://arxiv.org/abs/2303.01469)
# Core Idea

It uses the same ODE formulation as flow matching does however there are [[#Training|2 different ways of training them]] and some additional constraints
- Create a 1 to 1 mapping between the Noise $x_T$ and the data point $x_0$ 
- $f_\theta(x_t,t) = f_\theta(x_t^`,t^`)$ where $x_t^` , t^`$ are different points in the noising process
- A Boundary Condition $f_\theta(x_0,\epsilon) =x_0$ where epsilon is just a tiny number (around 0.002 in the original paper)
![[Pasted image 20260610223003.png|697]]
> [!important]
> ![[Pasted image 20260610223650.png]]

# Training

Distill a pretrained model and for that model solve the above equation using teacher model
$\arg\min\limits_{\theta} \|f_\theta(x_t^`,t^`) - f_\theta(x_t,t)\|^2_2$ where you get this "previous point" via an ODE Solver  
OR
![[Pasted image 20260610225323.png]]
# Sampling
You can also generate a sample, inject some noise back into the sample then generate again using the partially noised image to improve sample quality.

![[Pasted image 20260610223232.png]]

# Problems

The scratch training method "generates" the next point by adding noise however the added noise is not guaranteed (in fact it'll almost never) be on the 1-1 mapping ODE trajectory to $x_0$.  
Check page 6 of the paper for more details