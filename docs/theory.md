# OUTCROP: Mathematical Formulation & Theoretical Analysis

**Title:** *OUTCROP: Geological-Map Inspired Subspace Optimization and Fault-Aware Loss Landscape Analysis*  
**Status:** Complete Theoretical Foundation (Ready for Paper Sections 3–5 & Appendix A)

---

## 1. Motivation: From Topographic Contours to Geological Outcrop Maps

Classical loss-landscape visualization and first-order optimization treat a neural network loss function $L : \mathbb{R}^d \to \mathbb{R}$ as a **topographic elevation map**, relying solely on scalar height contours $L(\theta)$ and local slopes $\nabla L(\theta)$. In structural geology, topographic elevation alone is ambiguous: two terrains with identical contours can hide completely different subsurface rock geometries (tilted strata, folded synclines, anticline crests, or sharp fault planes). A **geological map** resolves this ambiguity by overlaying topographic elevation contours with **stratigraphic outcrop boundaries** (where distinct subsurface lithological units intersect the surface) and applying geometric inversion—specifically the **Three-Point Problem**, **Strike–Dip decomposition**, and **Fault/Unconformity detection**—to reconstruct subsurface structure from sparse planar measurements.

In over-parameterized neural networks with piecewise-linear activations (e.g., ReLU) or sharp attention/normalization nonlinearities, parameter space $\mathbb{R}^d$ is similarly partitioned into distinct functional regimes (activation polytopes / linear regions). Traversing parameter space along an optimization trajectory crosses both smooth curvature troughs (*synclines*) and abrupt regime boundaries or steep loss cliffs (*fault planes*). **OUTCROP** (*Outcrop-Guided Subspace Optimization*) formalizes this analogy mathematically inside a tractable, online orthonormal 2D trajectory subspace.

---

## 2. Dynamic 2D Geological Cross-Section $\mathcal{P}_t$

Computing full $d \times d$ curvature or solving the $d$-dimensional hyperplane inversion requires $O(d)$ probes and $O(d^2)$ storage—intractable for $d \in [10^5, 10^8]$. OUTCROP circumvents the curse of dimensionality by restricting geometric inversion to an online orthonormal 2D cross-section $\mathcal{P}_t \subset \mathbb{R}^d$ anchored at the current iterate $\theta_t$:

$$\mathcal{P}_t = \left\{ \theta_t + \alpha u_{1,t} + \beta u_{2,t} \;:\; (\alpha, \beta) \in \mathbb{R}^2 \right\}, \qquad U_t = [u_{1,t},\; u_{2,t}] \in \mathbb{R}^{d \times 2}.$$

### 2.1 Online Sign-Consistent Orthonormal Frame Construction
Let $g_t = \nabla L(\theta_t; \mathcal{B}_t) \in \mathbb{R}^d$ denote the stochastic (or exact) gradient at step $t$, and let $m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t$ be the coherent first-moment trajectory trend (reusing the base optimizer's momentum / Adam first moment). We construct $U_t = [u_{1,t}, u_{2,t}]$ via sign-aligned Modified Gram-Schmidt:

1. **Coherent Axis ($u_{1,t}$):**
   $$u_{1,t} = \frac{m_t}{\|m_t\|_2 + \epsilon}.$$
2. **Orthogonal Residual ($r_t$):**
   $$r_t = g_t - (g_t^\top u_{1,t}) u_{1,t}.$$
3. **Sign Alignment & Smooth Frame Tracking ($u_{2,t}$):**
   Because $g_t$ oscillates in sign across narrow valley walls, raw normalization of $r_t$ would flip the sign of $u_{2,t}$ on alternating iterations. Given the previous second basis vector $u_{2,t-1}$, we align the residual orientation:
   $$\hat{r}_t = \begin{cases} -r_t & \text{if } t > 1 \text{ and } r_t^\top u_{2,t-1} < 0, \\ r_t & \text{otherwise.} \end{cases}$$
   If $\|\hat{r}_t\|_2 > \epsilon_{\text{orth}}$, we smoothly blend with $u_{2,t-1}$ using frame inertia $\beta_u \in [0, 1)$ and re-orthogonalize against $u_{1,t}$:
   $$w_t = \beta_u u_{2,t-1} + (1 - \beta_u) \frac{\hat{r}_t}{\|\hat{r}_t\|_2 + \epsilon}, \qquad \tilde{w}_t = w_t - (w_t^\top u_{1,t}) u_{1,t}, \qquad u_{2,t} = \frac{\tilde{w}_t}{\|\tilde{w}_t\|_2 + \epsilon}.$$
   If $\|\tilde{w}_t\|_2 \le \epsilon_{\text{orth}}$ (degenerate collinear trajectory), we fall back to $u_{2,t-1}$ orthogonalized against $u_{1,t}$ or disable anisotropic rotation ($\rho_t = 1$) for step $t$.

**Lemma 1 (Exact Orthonormality & Orthogonal Decomposition).**  
Whenever $\|m_t\|_2 > \epsilon$ and $\|\tilde{w}_t\|_2 > \epsilon_{\text{orth}}$, the columns of $U_t = [u_{1,t}, u_{2,t}]$ satisfy $\|u_{1,t}\|_2 = 1$, $\|u_{2,t}\|_2 = 1$, and $u_{1,t}^\top u_{2,t} = 0$ (up to floating-point precision $O(\epsilon_{\text{mach}})$). Consequently, $P_{U_t} = U_t U_t^\top$ and $P_{\perp, t} = I_d - U_t U_t^\top$ are orthogonal projections partitioning every vector $p \in \mathbb{R}^d$ into $p = P_{U_t} p + P_{\perp, t} p$ with $\|p\|_2^2 = \|P_{U_t} p\|_2^2 + \|P_{\perp, t} p\|_2^2$.

*Proof.* Immediate from the construction $\tilde{w}_t^\top u_{1,t} = w_t^\top u_{1,t} - (w_t^\top u_{1,t})(u_{1,t}^\top u_{1,t}) = 0$ and unit-norm scaling. $\square$

---

## 3. Dual-Field Outcrop Loss Landscape Formalism

For diagnostic landscape analysis (implemented in `src/outcrop_mapper.py`), we evaluate a 2D geological cross-section $\theta(\alpha, \beta) = \theta_0 + \alpha e_1 + \beta e_2$ over a grid $(\alpha_i, \beta_j)_{i,j=1}^N$ using a fixed deterministic probe batch $\mathcal{B}_{\text{probe}}$:

1. **Topographic Elevation Field (Loss Contours):**
   $$L(\alpha_i, \beta_j) = \frac{1}{|\mathcal{B}_{\text{probe}}|} \sum_{(x, y) \in \mathcal{B}_{\text{probe}}} \ell(f_{\theta(\alpha_i, \beta_j)}(x), y).$$

2. **Stratigraphic Boundary Field (Outcrop Density $\mathcal{S}$):**
   For a network with $M$ monitored pre-activation units across $\mathcal{B}_{\text{probe}}$, define the binary activation polytope code $a(\theta) = \mathbb{I}[\text{pre-act}(\theta; \mathcal{B}_{\text{probe}}) > 0] \in \{0, 1\}^M$. Between any two parameter points $\theta_a, \theta_b$, define the pairwise stratigraphic transition intensity:
   $$\mathcal{S}(\theta_a, \theta_b) = \underbrace{\frac{1}{M} \|a(\theta_a) - a(\theta_b)\|_1}_{\text{Activation Polytope Hamming Density } \mathcal{S}_{\text{act}}} + \gamma_{\text{dir}} \underbrace{\frac{1 - \cos(g(\theta_a), g(\theta_b))}{2}}_{\text{Gradient Directional Turn } \mathcal{S}_{\text{dir}}}.$$
   On the 2D grid, the local stratigraphic outcrop density at $(i, j)$ is the mean transition intensity to its four-connected grid neighbors $\mathcal{N}(i, j)$:
   $$\mathcal{S}(i, j) = \frac{1}{|\mathcal{N}(i, j)|} \sum_{(p, q) \in \mathcal{N}(i, j)} \mathcal{S}\!\left(\theta(\alpha_i, \beta_j),\, \theta(\alpha_p, \beta_q)\right).$$
   For smooth analytic functions without ReLU activations, $\mathcal{S}_{\text{act}} \equiv 0$ and $\mathcal{S}$ reduces to directional regime turning $\mathcal{S}_{\text{dir}}$.

3. **Local Fault-Plane Field ($\mathcal{F}$):**
   Quantifies non-smooth cliff / gradient jump severity at each grid cell:
   $$\mathcal{F}(i, j) = \frac{1}{|\mathcal{N}(i, j)|} \sum_{(p, q) \in \mathcal{N}(i, j)} \left[ \left(1 - \cos(g_{i,j}, g_{p,q})\right) + \log\!\left(1 + \frac{\|g_{i,j} - g_{p,q}\|_2}{\min(\|g_{i,j}\|_2, \|g_{p,q}\|_2) + \epsilon}\right) \right].$$

Overlaying contours of $L$, heatmaps/isolines of $\mathcal{S}$, and highlighted fault traces $\mathcal{F} > \tau$ yields an **Outcrop Map** exposing three canonical structural regimes:
- **Syncline Trough:** Elongated elliptical loss contours with low $\mathcal{S}$ along the valley axis (strike) and high curvature/oscillation across the walls (dip).
- **Anticline Saddle Ridge:** Hyperbolic saddle contours with one positive and one negative principal curvature ($\lambda_{\text{strike}} < 0 < \lambda_{\text{dip}}$).
- **Fault Plane / Unconformity:** Concentrated ridge of elevated $\mathcal{S}$ and $\mathcal{F}$ marking abrupt polytope crossings or steep loss cliffs where gradient direction and magnitude change discontinuously.

---

## 4. Subspace Three-Point Strike–Dip Estimator & Anisotropic Update

### 4.1 Noise-Filtered Trajectory Secants
At step $t \ge 2$, let the parameter displacement and raw gradient difference be:
$$s_t = \theta_t - \theta_{t-1}, \qquad y_t = g_t - g_{t-1}.$$
Under stochastic mini-batch gradients $g_t = \nabla L(\theta_t) + \xi_t$ with zero-mean i.i.d. noise $\text{Cov}(\xi_t) = \Sigma$, raw $y_t = \nabla L(\theta_t) - \nabla L(\theta_{t-1}) + (\xi_t - \xi_{t-1})$ amplifies noise variance by $2\times$. Applying an identical exponential moving average ($\beta_c \in [0, 1)$) to both displacements and gradient differences:
$$\bar{s}_t = \beta_c \bar{s}_{t-1} + (1 - \beta_c) s_t, \qquad \bar{y}_t = \beta_c \bar{y}_{t-1} + (1 - \beta_c) y_t$$
preserves exact quadratic secant relations while telescoping the noise differences!

**Lemma 2 (Exact Quadratic Preservation & Telescoping Variance Reduction).**  
For any quadratic $L(\theta) = \frac{1}{2} \theta^\top H \theta + b^\top \theta$ observed with i.i.d. additive zero-mean gradient noise $\xi_k$ ($\mathbb{E}[\|\xi_k\|_2^2] = \sigma^2$), the EMA-filtered secant pair satisfies $\bar{y}_t = H \bar{s}_t + \tilde{\xi}_t$ with asymptotic noise power:
$$\lim_{t \to \infty} \mathbb{E}\!\left[\|\tilde{\xi}_t\|_2^2\right] = \frac{2 (1 - \beta_c)^2}{1 + \beta_c} \sigma^2.$$
For example, at $\beta_c = 0.8$, variance drops from $2\sigma^2$ to $0.0444\sigma^2$ ($45\times$ variance reduction), while $\beta_c = 0$ recovers exact unsmoothed secants.

*Proof.* By linearity, $y_k = H s_k + (\xi_k - \xi_{k-1})$, so $\bar{y}_t - H \bar{s}_t = (1 - \beta_c) \sum_{k=1}^t \beta_c^{t-k} (\xi_k - \xi_{k-1})$. Re-indexing the telescoping sum yields:
$$\tilde{\xi}_t = (1 - \beta_c)\xi_t - (1 - \beta_c)^2 \sum_{j=1}^{t-1} \beta_c^{j-1} \xi_{t-j} - (1 - \beta_c)\beta_c^{t-1}\xi_0.$$
By independence of $\{\xi_k\}$, summing squared coefficients gives:
$$\mathbb{E}[\|\tilde{\xi}_t\|_2^2] \xrightarrow{t \to \infty} \sigma^2 \left[(1 - \beta_c)^2 + \frac{(1 - \beta_c)^4}{1 - \beta_c^2}\right] = \sigma^2 (1 - \beta_c)^2 \left[1 + \frac{1 - \beta_c}{1 + \beta_c}\right] = \frac{2(1 - \beta_c)^2}{1 + \beta_c}\sigma^2. \quad \square$$

*(Memory note: in our $O(r\cdot d)$ implementation, we apply smoothing directly in the $2\times 2$ projected subspace via basis-rotated EMA normal equations below, requiring only 4 auxiliary tensors `g_prev`, `s_prev`, `u1_state`, `u2_state` in $\mathbb{R}^d$, i.e., $2r \cdot d = 4d$ floats for $r=2$.)*

### 4.2 Closed-Form 2D Three-Point Curvature Inversion
Project $(s_t, y_t)$ onto the current orthonormal 2D geological cross-section $U_t = [u_{1,t}, u_{2,t}]$:
$$\tilde{s}_t = U_t^\top s_t \in \mathbb{R}^2, \qquad \tilde{y}_t = U_t^\top y_t \in \mathbb{R}^2.$$
We seek the symmetric $2 \times 2$ projected curvature tensor $H_{\mathcal{P}} = \begin{pmatrix} h_{11} & h_{12} \\ h_{12} & h_{22} \end{pmatrix}$, parameterized by $h = [h_{11}, h_{12}, h_{22}]^\top \in \mathbb{R}^3$. Each secant step $(\tilde{s}_t, \tilde{y}_t)$ imposes two linear constraints:
$$A_t h = \tilde{y}_t, \qquad A_t = \begin{pmatrix} \tilde{s}_{t,1} & \tilde{s}_{t,2} & 0 \\ 0 & \tilde{s}_{t,1} & \tilde{s}_{t,2} \end{pmatrix} \in \mathbb{R}^{2 \times 3}.$$
Two consecutive non-collinear secant pairs—equivalently **three trajectory points** $(\theta_{t-2}, \theta_{t-1}, \theta_t)$, directly analogous to the geological **Three-Point Problem**—yield 4 equations in 3 unknowns. Because the 2D frame $U_{t-1} \to U_t$ rotates smoothly along curved valleys, we compute the exact $2 \times 2$ transition matrix $Q_t = U_t^\top U_{t-1} \in \mathbb{R}^{2 \times 2}$ and exact subspace overlap $c_{\text{plane}} = \frac{1}{2}\|Q_t\|_F^2 \in [0, 1]$. Under $H_{\text{old}} = Q_t^\top H_{\text{new}} Q_t$, the symmetric vector transforms linearly as $h_{\text{old}} = T(Q_t^\top) h_{\text{new}}$, giving the exact frame-transformed prior normal equations $G_{\text{rot}} = T(Q_t^\top)^\top G_{t-1} T(Q_t^\top)$ and $b_{\text{rot}} = T(Q_t^\top)^\top b_{t-1}$. We then update the scale-invariant exponentially-weighted $3 \times 3$ normal equations:
$$G_t = \beta_H^{\text{eff}} G_{\text{rot}} + (1 - \beta_H^{\text{eff}}) \frac{A_t^\top A_t}{\|\tilde{s}_t\|_2^2 + \epsilon} \in \mathbb{R}^{3 \times 3}, \qquad b_t = \beta_H^{\text{eff}} b_{\text{rot}} + (1 - \beta_H^{\text{eff}}) \frac{A_t^\top \tilde{y}_t}{\|\tilde{s}_t\|_2^2 + \epsilon} \in \mathbb{R}^3,$$
where $\beta_H^{\text{eff}} = \beta_H \cdot c_{\text{plane}}$. Using scalar Rayleigh curvature $\bar{\lambda}_t = \text{EMA}\!\left(\frac{\tilde{s}_t^\top \tilde{y}_t}{\|\tilde{s}_t\|_2^2 + \epsilon}\right)$ as an isotropic Tikhonov prior $h_{\text{iso}} = [\bar{\lambda}_t, 0, \bar{\lambda}_t]^\top$, we solve the $3 \times 3$ system:
$$\hat{h}_t = (G_t + \mu_H I_3)^{-1}\!\left(b_t + \mu_H h_{\text{iso}}\right).$$

### 4.3 Closed-Form Strike and Dip Extraction
The symmetric $2 \times 2$ matrix $\hat{H}_{\mathcal{P}, t} = \begin{pmatrix} \hat{h}_{11} & \hat{h}_{12} \\ \hat{h}_{12} & \hat{h}_{22} \end{pmatrix}$ admits exact closed-form eigenvalues $\lambda_{\text{dip}} \ge \lambda_{\text{strike}}$ and eigenvectors:
$$\bar{\mu} = \frac{\hat{h}_{11} + \hat{h}_{22}}{2}, \qquad \Delta = \sqrt{\left(\frac{\hat{h}_{11} - \hat{h}_{22}}{2}\right)^2 + \hat{h}_{12}^2}, \qquad \lambda_{\text{dip}} = \bar{\mu} + \Delta, \quad \lambda_{\text{strike}} = \bar{\mu} - \Delta,$$
$$\theta_{\text{dip}} = \frac{1}{2} \operatorname{atan2}(2\hat{h}_{12},\; \hat{h}_{11} - \hat{h}_{22}), \qquad e_{\text{dip}} = \begin{pmatrix} \cos\theta_{\text{dip}} \\ \sin\theta_{\text{dip}} \end{pmatrix}, \qquad e_{\text{strike}} = \begin{pmatrix} -\sin\theta_{\text{dip}} \\ \cos\theta_{\text{dip}} \end{pmatrix}.$$
Lifting back into $\mathbb{R}^d$ yields the unit **Dip** vector (steep valley wall normal) and unit **Strike** vector (flat valley floor / saddle escape tangent):
$$\hat{d}_t = e_{\text{dip}, 1} u_{1,t} + e_{\text{dip}, 2} u_{2,t}, \qquad \hat{k}_t = e_{\text{strike}, 1} u_{1,t} + e_{\text{strike}, 2} u_{2,t}.$$

### 4.4 Confidence-Gated Anisotropic Preconditioning
To ensure stochastic mini-batch noise never injects spurious anisotropy, we compute the instantaneous subspace secant fit quality:
$$R_t^2 = \operatorname{clip}\!\left(1 - \frac{\|\hat{H}_{\mathcal{P}, t}\tilde{s}_t - \tilde{y}_t\|_2^2}{\|\tilde{y}_t\|_2^2 + \epsilon},\; 0,\; 1\right), \qquad \bar{R}_t^2 = \beta_r \bar{R}_{t-1}^2 + (1 - \beta_r) R_t^2.$$
Define the effective local anisotropy ratio:
$$\rho_t = \begin{cases} \operatorname{clip}\!\left(\sqrt{\frac{\max(\lambda_{\text{dip}}, \epsilon)}{\max(\lambda_{\text{strike}}, \epsilon_{\text{curv}})}},\; 1,\; \rho_{\max}\right) & \text{if } \lambda_{\text{dip}} > \epsilon_{\text{curv}} \text{ and } \lambda_{\text{strike}} > 0, \\ \rho_{\max} & \text{if } \lambda_{\text{dip}} > \epsilon_{\text{curv}} \text{ and } \lambda_{\text{strike}} \le 0 \text{ (anticline saddle)}, \\ 1 & \text{otherwise.} \end{cases}$$
Let $p_t \in \mathbb{R}^d$ be the base optimizer step direction (SGD+Momentum direction or AdamW preconditioned update $\hat{m}_t / (\sqrt{\hat{v}_t} + \epsilon_{\text{adam}})$). Decompose $p_t$ orthogonally as:
$$p_{\text{dip}} = (p_t^\top \hat{d}_t)\hat{d}_t, \qquad p_{\text{strike}} = (p_t^\top \hat{k}_t)\hat{k}_t, \qquad p_{\perp} = p_t - p_{\text{dip}} - p_{\text{strike}}.$$
Let $\text{coh}_t = \operatorname{clip}\!\left(\frac{(p_t^\top \hat{k}_t)(m_t^\top \hat{k}_t)}{|p_t^\top \hat{k}_t|\,|m_t^\top \hat{k}_t| + \epsilon},\; 0,\; 1\right)$ measure directional coherence along the strike axis (preventing amplification of sign-reversing noise along strike). The confidence-gated anisotropic scaling factors are:
$$\alpha_{\text{dip}, t} = 1 - \bar{R}_t^2 \left(1 - \max(\alpha_{\text{dip}}^{\min},\; \rho_t^{-\gamma_d})\right) \in [\alpha_{\text{dip}}^{\min}, 1],$$
$$\alpha_{\text{strike}, t} = 1 + \bar{R}_t^2 \cdot \text{coh}_t \left(\min(\alpha_{\text{strike}}^{\max},\; \rho_t^{\gamma_s}) - 1\right) \in [1, \alpha_{\text{strike}}^{\max}].$$
The Strike–Dip preconditioned step is:
$$p_t^{\text{SD}} = \alpha_{\text{dip}, t} \, p_{\text{dip}} + \alpha_{\text{strike}, t} \, p_{\text{strike}} + p_{\perp}.$$
Notice the clean limiting behaviors:
- When $\bar{R}_t^2 \to 0$ (noise-dominated regime) or $\rho_t \to 1$ (isotropic basin), $\alpha_{\text{dip}, t} \to 1, \alpha_{\text{strike}, t} \to 1 \implies p_t^{\text{SD}} = p_t$ (exact recovery of base optimizer).
- When $\bar{R}_t^2 \to 1$ and $\rho_t \gg 1$ (anisotropic syncline valley), dip oscillation is damped by $\rho_t^{-\gamma_d}$ while coherent strike motion is accelerated by $\rho_t^{\gamma_s}$.

---

## 5. Dimensionless Fault Index & Event-Triggered Fault-Aware Trust Region

Smooth curvature models fail catastrophically across non-smooth loss cliffs, gradient spikes, or dense activation-polytope unconformities. We define three dimensionless fault indicators at step $t$:

1. **Angular Gradient Reversal ($\phi_t \in [0, 2]$):**
   $$\phi_t = 1 - \frac{g_t^\top g_{t-1}}{\|g_t\|_2 \|g_{t-1}\|_2 + \epsilon}.$$
2. **Relative Gradient Norm Spike ($\zeta_t \ge 0$):**
   With lagged EMA gradient norm $\bar{n}_{t-1} = \text{EMA}(\|g\|_2)$ updated *after* fault evaluation:
   $$\zeta_t = \max\!\left(0,\; \frac{\|g_t\|_2}{\bar{n}_{t-1} + \epsilon} - 1\right).$$
3. **Stratigraphic / Loss Discontinuity ($\psi_t \ge 0$):**
   Combining relative upward loss jump (when scalar loss $L_t$ is supplied) and optional stratigraphic flip intensity $\mathcal{S}_{\text{act}, t}$ (or subspace secant residual):
   $$\psi_{\text{loss}, t} = \max\!\left(0,\; \frac{L_t - L_{t-1}}{\bar{\Delta}_{t-1} + \epsilon} - 1\right), \qquad \psi_t = \psi_{\text{loss}, t} + \mathcal{S}_{\text{act}, t}.$$

The composite **Fault Index** $F_t$ and its EMA tracker $\bar{F}_t$ are:
$$F_t = w_{\text{ang}} \phi_t + w_{\text{norm}} \log(1 + \zeta_t) + w_{\text{strata}} \log(1 + \psi_t), \qquad \bar{F}_t = \beta_f \bar{F}_{t-1} + (1 - \beta_f) F_t.$$
Let $F_t^{\text{eff}} = \max(F_t, \bar{F}_t)$ (catching both instantaneous cliffs via $F_t$ and persistent jagged valleys via $\bar{F}_t$).

**Fault-Aware Trust-Region Remediation:**  
When $F_t^{\text{eff}} > \tau_{\text{fault}}$ (an event-triggered fault):
1. **Adaptive Fault Damping & Anti-Poisoning Gradient Gate:**
   $$\gamma_{\text{fault}, t} = \max\!\left(\gamma_{\min},\; \frac{1}{1 + \lambda_{\text{fault}} (F_t^{\text{eff}} - \tau_{\text{fault}})}\right), \qquad \kappa_{\text{gate}, t} = \min\!\left(\gamma_{\text{fault}, t},\; \frac{r_{\text{tr}} \bar{n}_{t-1}}{\|g_t\|_2 + \epsilon}\right).$$
   Scaling the gradient entering the momentum / Adam moment accumulator by $\kappa_{\text{gate}, t}$ prevents a single cliff spike from poisoning subsequent steps, while suppressing strike acceleration ($\alpha_{\text{strike}, t} = 1$) and decaying curvature confidence ($\bar{R}_t^2 \leftarrow 0.25 \bar{R}_t^2$, skipping smooth secant accumulation across the fault discontinuity—an *unconformity reset*).
2. **Trust-Region Displacement Cap:**
   Let $\bar{\delta}_{t-1}$ be the lagged EMA of accepted step norms $\|\Delta \theta\|_2$ (updated gently on fault steps). Form tentative step $\Delta_t = -\eta_t \gamma_{\text{fault}, t} p_t^{\text{SD}}$; if $\|\Delta_t\|_2 > r_{\text{tr}} \bar{\delta}_{t-1}$ (for $t > t_{\text{warmup}}$), rescale onto the trust-region sphere:
   $$\Delta_t \leftarrow \Delta_t \cdot \frac{r_{\text{tr}} \bar{\delta}_{t-1}}{\|\Delta_t\|_2 + \epsilon}.$$
3. **Acute Reversal Momentum Damping:**
   If $\phi_t > 1.2$ ($\cos(g_t, g_{t-1}) < -0.2$), scale momentum decay by $\gamma_{\text{fault}, t}$ and damp the dip-aligned momentum component to prevent stale pre-cliff momentum from propelling the iterate over the fault wall.

---

## 6. Theoretical Analysis & Full Proofs

### Proposition 1 (Syncline Valley Effective Condition Number Reduction & Rotational Invariance)

**Statement.** Consider a $2$D rotated quadratic syncline valley
$$L(\theta) = \frac{1}{2} \theta^\top H \theta, \qquad H = R(\phi)^\top \operatorname{diag}(\lambda_{\min}, \lambda_{\max}) R(\phi),$$
with rotation angle $\phi \in [0, 2\pi)$, eigenvalues $0 < \lambda_{\min} < \lambda_{\max}$, and condition number $\kappa = \lambda_{\max} / \lambda_{\min} > 1$. Let $\rho = \min(\sqrt{\kappa}, \rho_{\max})$ and exponents $\gamma_d, \gamma_s \in (0, 1]$ with $\gamma_d + \gamma_s \le 2$. Consider deterministic OUTCROP-SGD ($\beta_1 = 0$ or small momentum, $\beta_H \to 0$, $\mu_H \to 0$) after two non-collinear initial steps $(\theta_0, \theta_1, \theta_2)$ with coherent strike progress ($\text{coh}_t = 1$). Then:

1. **(Exact 3-Point Subspace Recovery)** The 3-point estimator recovers $\hat{H}_{\mathcal{P}, t} = U_t^\top H U_t$ exactly, giving $\bar{R}_t^2 = 1$, $\hat{d}_t = \pm v_{\max}$, and $\hat{k}_t = \pm v_{\min}$, where $v_{\max}, v_{\min}$ are the exact eigenvectors of $H$ for all rotation angles $\phi$.
2. **(Effective Condition Number Reduction)** The Strike–Dip preconditioned operator $M_t = \alpha_{\text{dip}} \hat{d}_t \hat{d}_t^\top + \alpha_{\text{strike}} \hat{k}_t \hat{k}_t^\top$ commutes with $H$, and the preconditioned Hessian $M_t H$ has eigenvalues $\lambda_{\text{eff, max}} = \rho^{-\gamma_d} \lambda_{\max}$ and $\lambda_{\text{eff, min}} = \rho^{\gamma_s} \lambda_{\min}$, reducing the effective condition number strictly from $\kappa$ to:
   $$\kappa_{\text{eff}} = \frac{\max(\lambda_{\text{eff, max}}, \lambda_{\text{eff, min}})}{\min(\lambda_{\text{eff, max}}, \lambda_{\text{eff, min}})} = \rho^{-(\gamma_d + \gamma_s)} \kappa \quad (\text{for } \rho^{\gamma_d + \gamma_s} \le \kappa).$$
   In particular, for $\gamma_d = \gamma_s = 1$, $\kappa_{\text{eff}} = \max(1, \kappa / \rho_{\max}^2)$.
3. **(Convergence Rate & Stability Horizon)** Under optimal fixed step size $\eta^* = \frac{2}{\lambda_{\text{eff, max}} + \lambda_{\text{eff, min}}}$, OUTCROP-SGD achieves linear energy contraction
   $$L(\theta_{t+1}) \le \left(\frac{\kappa_{\text{eff}} - 1}{\kappa_{\text{eff}} + 1}\right)^2 L(\theta_t),$$
   strictly improving upon standard gradient descent's $\left(\frac{\kappa - 1}{\kappa + 1}\right)^2$, while widening the maximum stable step size by factor $\rho^{\gamma_d}$:
   $$\eta_{\max}^{\text{OUTCROP}} = \frac{2}{\alpha_{\text{dip}} \lambda_{\max}} = \rho^{\gamma_d} \, \eta_{\max}^{\text{GD}}.$$
4. **(Rotational Advantage over Diagonal Preconditioners)** At $\phi = \pi/4$, the diagonal of $H$ is isotropic: $\operatorname{diag}(H) = \frac{\lambda_{\max} + \lambda_{\min}}{2} I_2$, so any static diagonal Hessian/second-moment preconditioner leaves the condition number unchanged ($\kappa_{\text{diag}} = \kappa$), whereas OUTCROP achieves $\kappa_{\text{eff}} = \rho^{-(\gamma_d + \gamma_s)} \kappa$ identically for every $\phi \in [0, 2\pi)$.

**Proof.**
*Part 1.* Because $U_t \in \mathbb{R}^{2 \times 2}$ has orthonormal columns by Lemma 1, $U_t$ is orthogonal ($U_t U_t^\top = I_2$). On the quadratic $L(\theta) = \frac{1}{2}\theta^\top H \theta$, every secant pair satisfies $y_k = g_k - g_{k-1} = H(\theta_k - \theta_{k-1}) = H s_k$. Left-multiplying by $U_t^\top$ and inserting $U_t U_t^\top = I_2$:
$$\tilde{y}_k = U_t^\top H U_t (U_t^\top s_k) = H_{\mathcal{P}} \tilde{s}_k, \qquad H_{\mathcal{P}} := U_t^\top H U_t.$$
Let $h^* = [(H_{\mathcal{P}})_{11}, (H_{\mathcal{P}})_{12}, (H_{\mathcal{P}})_{22}]^\top$. Then $A_k h^* = \tilde{y}_k$ holds identically for $k \in \{t-1, t\}$. Consider the stacked matrix $A = [A_{t-1}^\top, A_t^\top]^\top \in \mathbb{R}^{4 \times 3}$. Suppose $A v = 0$ for $v = [v_1, v_2, v_3]^\top$, meaning the symmetric $2 \times 2$ matrix $V = \begin{pmatrix} v_1 & v_2 \\ v_2 & v_3 \end{pmatrix}$ satisfies $V \tilde{s}_{t-1} = 0$ and $V \tilde{s}_t = 0$. Since $\tilde{s}_{t-1}, \tilde{s}_t \in \mathbb{R}^2$ are linearly independent, they span $\mathbb{R}^2$, forcing $V = 0$ and hence $v = 0$. Thus $A$ has full column rank 3, $G_t = \sum_k w_k A_k^\top A_k / \|\tilde{s}_k\|_2^2 \succ 0$, and as $\mu_H \to 0$ the normal equation solution satisfies $\hat{h}_t = h^*$ exactly. Consequently $\hat{H}_{\mathcal{P}, t} = U_t^\top H U_t$, yielding residual $\|\hat{H}_{\mathcal{P}, t} \tilde{s}_t - \tilde{y}_t\|_2 = 0 \implies R_t^2 = 1$. Because orthogonal similarity preserves spectrum and transforms eigenvectors via $U_t$, the eigenvalues of $\hat{H}_{\mathcal{P}, t}$ are exactly $\lambda_{\text{dip}} = \lambda_{\max}$ and $\lambda_{\text{strike}} = \lambda_{\min}$, with lifted eigenvectors $\hat{d}_t = U_t e_{\text{dip}} = \pm v_{\max}$ and $\hat{k}_t = U_t e_{\text{strike}} = \pm v_{\min}$.

*Part 2.* Since $H = \lambda_{\max} v_{\max} v_{\max}^\top + \lambda_{\min} v_{\min} v_{\min}^\top$ and $M_t = \alpha_{\text{dip}} v_{\max} v_{\max}^\top + \alpha_{\text{strike}} v_{\min} v_{\min}^\top$ share the same orthonormal eigenbasis $\{v_{\max}, v_{\min}\}$, they commute and
$$M_t H = (\alpha_{\text{dip}} \lambda_{\max}) v_{\max} v_{\max}^\top + (\alpha_{\text{strike}} \lambda_{\min}) v_{\min} v_{\min}^\top.$$
Substituting $\alpha_{\text{dip}} = \rho^{-\gamma_d}$ and $\alpha_{\text{strike}} = \rho^{\gamma_s}$ (valid when $\bar{R}_t^2 = 1$, $\text{coh}_t = 1$, and within bounds $[\alpha_{\text{dip}}^{\min}, \alpha_{\text{strike}}^{\max}]$):
$$\frac{\lambda_{\text{eff, max}}}{\lambda_{\text{eff, min}}} = \frac{\rho^{-\gamma_d} \lambda_{\max}}{\rho^{\gamma_s} \lambda_{\min}} = \rho^{-(\gamma_d + \gamma_s)} \kappa.$$
Since $\rho \le \sqrt{\kappa}$ and $\gamma_d + \gamma_s \le 2$, $\rho^{\gamma_d + \gamma_s} \le \kappa$, so $\lambda_{\text{eff, max}} \ge \lambda_{\text{eff, min}} > 0$ and $\kappa_{\text{eff}} = \rho^{-(\gamma_d + \gamma_s)} \kappa$.

*Part 3.* Writing $\theta_{t+1} = (I_2 - \eta M_t H)\theta_t$ in the eigenbasis $\{v_{\max}, v_{\min}\}$, the coordinate update multiplies the two eigen-components by $1 - \eta \lambda_{\text{eff, max}}$ and $1 - \eta \lambda_{\text{eff, min}}$. Stability requires $|1 - \eta \lambda_{\text{eff, max}}| < 1 \iff 0 < \eta < \frac{2}{\lambda_{\text{eff, max}}} = \frac{2}{\alpha_{\text{dip}} \lambda_{\max}} = \rho^{\gamma_d} \eta_{\max}^{\text{GD}}$. Minimizing $\max(|1 - \eta \lambda_{\text{eff, max}}|, |1 - \eta \lambda_{\text{eff, min}}|)$ over $\eta$ yields $\eta^* = \frac{2}{\lambda_{\text{eff, max}} + \lambda_{\text{eff, min}}}$ with spectral contraction factor $\frac{\kappa_{\text{eff}} - 1}{\kappa_{\text{eff}} + 1}$, whence
$$L(\theta_{t+1}) = \frac{1}{2} \|H^{1/2} (I_2 - \eta^* M_t H) \theta_t\|_2^2 \le \left(\frac{\kappa_{\text{eff}} - 1}{\kappa_{\text{eff}} + 1}\right)^2 L(\theta_t).$$

*Part 4.* At $\phi = \pi/4$, $R(\pi/4) = \frac{1}{\sqrt{2}}\begin{pmatrix} 1 & -1 \\ 1 & 1 \end{pmatrix}$, giving
$$H = \frac{1}{2}\begin{pmatrix} \lambda_{\max} + \lambda_{\min} & \lambda_{\max} - \lambda_{\min} \\ \lambda_{\max} - \lambda_{\min} & \lambda_{\max} + \lambda_{\min} \end{pmatrix}.$$
Both diagonal entries equal $\frac{1}{2}(\lambda_{\max} + \lambda_{\min})$, so any diagonal scaling matrix $D = c I_2$ derived from $\operatorname{diag}(H)$ is a scalar multiple of the identity and leaves $\kappa(D^{-1} H) = \kappa(H) = \kappa$. Conversely, Part 1–2 hold identically for every $\phi \in [0, 2\pi)$ because $U_t$ is orthogonally invariant. $\square$

---

### Proposition 2 (Fault-Cliff Overshoot Stability Bound)

**Statement.** Consider a 1D (or 1D cross-fault projection) loss landscape consisting of a smooth quadratic basin perturbed by a localized logistic fault cliff of height $H_c > 0$ and steepness $k > 0$ centered at $z_0 > 0$:
$$L(z) = \frac{1}{2}\mu z^2 + H_c \, \sigma\!\left(k(z - z_0)\right), \qquad \sigma(u) = \frac{1}{1 + e^{-u}}, \qquad \mu > 0.$$
Suppose an iterate approaching from the upper terrace ($z > z_0$) has smooth pre-cliff gradient EMA $\bar{n}_{t-1} \le G_{\text{basin}}$ and smooth step-norm EMA $\bar{\delta}_{t-1} = \eta \bar{n}_{t-1}$ (with smooth basin step size $\eta < 2/\mu$), and lands at the fault face $z_t = z_0$. Then:

1. **(Unguarded GD Cliff Instability)** Standard gradient descent takes displacement $|\Delta z_t^{\text{GD}}| = \eta \left(\mu z_0 + \frac{1}{4} k H_c\right)$, which overshoots past a target corridor $[-R, z_0]$ (for any fixed safety radius $R > 0$) whenever
   $$\eta > \eta_{\text{cliff}}^{\text{GD}}(k) := \frac{z_0 + R}{\mu z_0 + \frac{1}{4} k H_c} = O\!\left(\frac{1}{k H_c}\right) \xrightarrow{k \to \infty} 0.$$
2. **(Guaranteed Fault Detection)** Whenever cliff steepness satisfies
   $$k > k_{\text{crit}} := \frac{4 G_{\text{basin}}}{H_c} \exp\!\left(\frac{\tau_{\text{fault}}}{w_{\text{norm}}}\right),$$
   the Fault Index strictly exceeds the threshold: $F_t > \tau_{\text{fault}}$.
3. **(Steepness-Independent Overshoot Bound for OUTCROP)** Under OUTCROP's Fault-Aware Trust-Region Step with trust-region multiplier $r_{\text{tr}} > 0$, for **all** $k > k_{\text{crit}}$ the post-cliff displacement is bounded independently of cliff steepness $k$:
   $$|\Delta z_t^{\text{OUTCROP}}| \le \min\!\left(\gamma_{\text{fault}, t} \, \eta \left(\mu z_0 + \frac{1}{4} k H_c\right),\; r_{\text{tr}} \bar{\delta}_{t-1}\right) \le r_{\text{tr}} \eta G_{\text{basin}}.$$
   Hence the iterate remains strictly inside the bounded safe corridor $[z_0 - r_{\text{tr}} \eta G_{\text{basin}},\; z_0]$ for arbitrarily steep cliffs ($k \to \infty$), widening the safe learning-rate horizon from $O(1/(k H_c))$ to $\eta \le \min\!\left(\frac{2}{\mu},\; \frac{z_0 + R}{r_{\text{tr}} G_{\text{basin}}}\right)$—independent of $k$.

**Proof.**
*Part 1.* Differentiating $L(z)$ yields $g(z) = \mu z + k H_c \sigma(k(z-z_0))(1 - \sigma(k(z-z_0)))$. At $z_t = z_0$, $\sigma(0) = \frac{1}{2}$, so $g(z_0) = \mu z_0 + \frac{1}{4} k H_c > 0$. Unguarded GD moves to $z_{t+1}^{\text{GD}} = z_0 - \eta g(z_0)$, which violates $z_{t+1}^{\text{GD}} \ge -R$ iff $\eta (\mu z_0 + \frac{1}{4} k H_c) > z_0 + R \iff \eta > \eta_{\text{cliff}}^{\text{GD}}(k)$.

*Part 2.* Since $g(z_0) > \frac{1}{4} k H_c$ and $\bar{n}_{t-1} \le G_{\text{basin}}$ (with $\epsilon \ll G_{\text{basin}}$), the relative gradient spike satisfies:
$$1 + \zeta_t = \frac{|g(z_0)|}{\bar{n}_{t-1} + \epsilon} > \frac{k H_c}{4 G_{\text{basin}}}.$$
Because $\phi_t \ge 0$ and $\psi_t \ge 0$, the Fault Index satisfies:
$$F_t \ge w_{\text{norm}} \log(1 + \zeta_t) > w_{\text{norm}} \log\!\left(\frac{k H_c}{4 G_{\text{basin}}}\right) > w_{\text{norm}} \cdot \frac{\tau_{\text{fault}}}{w_{\text{norm}}} = \tau_{\text{fault}}$$
whenever $k > k_{\text{crit}}$.

*Part 3.* Because $F_t^{\text{eff}} \ge F_t > \tau_{\text{fault}}$, the Fault-Aware Trust Region triggers deterministically. First, adaptive damping scales the step by $\gamma_{\text{fault}, t} \in [\gamma_{\min}, 1)$. Second, the trust-region sphere projection enforces $|\Delta z_t^{\text{OUTCROP}}| \le r_{\text{tr}} \bar{\delta}_{t-1} = r_{\text{tr}} \eta \bar{n}_{t-1} \le r_{\text{tr}} \eta G_{\text{basin}}$. Therefore $z_{t+1}^{\text{OUTCROP}} = z_0 - |\Delta z_t^{\text{OUTCROP}}| \ge z_0 - r_{\text{tr}} \eta G_{\text{basin}} \ge -R$ whenever $\eta \le \frac{z_0 + R}{r_{\text{tr}} G_{\text{basin}}}$, which has zero dependence on $k$ or $H_c$. $\square$

---

## 7. Complexity & Overhead Analysis

Let $d = \sum_i |\theta_i|$ denote the total number of trainable scalar parameters and $r = 2$ the subspace rank.

| Resource | SGD+Momentum | AdamW | SAM-SGD | OUTCROP-SGD ($r=2$) | OUTCROP-AdamW ($r=2$) |
|----------|--------------|-------|---------|---------------------|-----------------------|
| Extra Optimizer State (floats) | $1d$ | $2d$ | $2d$ | $5d$ ($m_t$ + 4 OUTCROP buffers) | $6d$ ($m_t, v_t$ + 4 OUTCROP buffers) |
| OUTCROP Incremental Memory | — | — | $+1d$ | $+4d = O(r \cdot d)$ | $+4d = O(r \cdot d)$ |
| Subspace Linear Algebra | — | — | — | $3\times 3$ solve + $2\times 2$ eig: $O(1)$ | $3\times 3$ solve + $2\times 2$ eig: $O(1)$ |
| Extra Vector Ops per Step | $O(d)$ | $O(d)$ | $O(d)$ | $\approx 14d$ FLOPs (dot products & axpy) | $\approx 14d$ FLOPs |
| Forward/Backward Passes / Step | $1$ | $1$ | $2$ (always) | $1$ (default) / $1 + p_{\text{trig}}$ (with probe) | $1$ (default) / $1 + p_{\text{trig}}$ (with probe) |

- **Exact Memory Overhead:** OUTCROP stores exactly 4 persistent parameter-sized tensors (`g_prev`, `s_prev`, `u1_state`, `u2_state`) corresponding to $2r \cdot d = 4d$ floats ($O(r \cdot d)$ with $r=2$), plus 15 scalar floats for the frame-rotated $3\times 3$ normal equations and EMA fault/confidence trackers. On PreAct-ResNet-18 ($d \approx 11.17\text{M}$), this adds $\approx 179\text{ MB}$ in FP32 ($1.45\%$ of an RTX 3060's $12\text{ GB}$ VRAM).
- **Amortized Compute Overhead:** On normal non-fault steps (probability $1 - p_{\text{trig}}$), OUTCROP executes zero extra forward/backward passes, performing only $O(d)$ fused vector reductions and an $O(1)$ $3\times 3$ scalar solve. Even if an optional event-triggered closure probe is enabled upon $F_t > \tau_{\text{fault}}$ (observed rate $p_{\text{trig}} \ll 1$), expected passes per step are $1 + p_{\text{trig}}$—substantially lower than SAM's unconditional $2.0\times$ pass cost—and strictly $1.0\times$ in default telemetry mode.
