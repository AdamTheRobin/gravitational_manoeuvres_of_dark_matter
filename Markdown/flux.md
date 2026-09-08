# Formal Derivation of the Normalised Momentum Impact Matrix

## 1. Objective

We seek to derive the $3 \times 2$ normalised momentum impact matrix, $\mathbf{J}$, resulting from a mono-energetic particle distribution interacting with a reference frame. This matrix represents the forward-directed flux ($j=1$) and the effective impact force from the backward-directed flux ($j=2$) for each spatial component ($i=1, 2, 3$).

## 2. Definitions

Let the particle velocity be $\vec{v} = (v_x, v_y, v_z)^T$. The analysis is conducted in a reference frame moving with velocity $U$ along the $x$-axis. The core vector of interest (the "payload" and conditional argument) is:

$$\vec{g}(\vec{v}) = \begin{pmatrix} v_x - U \\ v_y \\ v_z \end{pmatrix}$$

The particles are constrained to a mono-energetic velocity shell, defined by the distribution $\delta(\|\vec{v}\| - V)$, where $V$ is the constant speed.

The $3 \times 2$ matrix integrand, $\mathbf{F}(\vec{v})$, is constructed as the Hadamard product (element-wise product, $\circ$) of the payload/impact vector and the conditional Heaviside matrix. We utilise the tensor product ($\otimes$) to elegantly construct these matrices from $\vec{g}(\vec{v})$:

$$\mathbf{F}(\vec{v}) = \left( \vec{g}(\vec{v}) \otimes (1, -1) \right) \circ \Theta\left( \vec{g}(\vec{v}) \otimes (1, -1) \right)$$

Where $\Theta$ is the Heaviside step function, applied element-wise. Explicitly, the integrand matrix is:

$$\mathbf{F}(\vec{v}) = \begin{pmatrix} (v_x - U)\Theta(v_x - U) & -(v_x - U)\Theta(U - v_x) \\ v_y \Theta(v_y) & -v_y \Theta(-v_y) \\ v_z \Theta(v_z) & -v_z \Theta(-v_z) \end{pmatrix}$$

The final normalised matrix $\mathbf{J}$ is the integral of $\mathbf{F}(\vec{v})$ over the velocity shell, normalised by the shell's surface area, $4\pi V^2$:

$$\mathbf{J} = \frac{1}{4\pi V^2} \iiint_{\mathbb{R}^3} \mathbf{F}(\vec{v}) \cdot \delta(\|\vec{v}\| - V) \, d^3v$$

## 3. Calculation of Components

The integral is evaluated using spherical coordinates ($d^3v = v^2 \sin\theta \, dv \, d\theta \, d\phi$). The $\delta$-function simplifies the radial integral, effectively setting $v=V$ and reducing the normalisation factor to $\frac{1}{4\pi}$.

### 3.1. Universal $y$ and $z$ Components

The $y$ and $z$ components of the integrand are independent of $U$. We calculate the element $J_{2,1}$ (y-component, forward flux):

$$J_{2,1} = \frac{1}{4\pi V^2} \iiint v_y \Theta(v_y) \delta(v-V) \, d^3v$$
$$J_{2,1} = \frac{V^3}{4\pi V^2} \int_0^{2\pi} \int_0^\pi ( \sin\theta \sin\phi ) \Theta(\sin\phi) \sin\theta \, d\theta \, d\phi$$
$$J_{2,1} = \frac{V}{4\pi} \left( \int_0^\pi \sin\phi \, d\phi \right) \left( \int_0^\pi \sin^2\theta \, d\theta \right) = \frac{V}{4\pi} (2) (\frac{\pi}{2}) = \frac{V}{4}$$

By symmetry, the $z$-component $J_{3,1}$ yields the same result.
We now calculate $J_{2,2}$ (y-component, backward impact):

$$J_{2,2} = \frac{1}{4\pi V^2} \iiint -v_y \Theta(-v_y) \delta(v-V) \, d^3v$$
$$J_{2,2} = \frac{-V}{4\pi} \left( \int_\pi^{2\pi} \sin\phi \, d\phi \right) \left( \int_0^\pi \sin^2\theta \, d\theta \right) = \frac{-V}{4\pi} (-2) (\frac{\pi}{2}) = \frac{V}{4}$$

Thus, all $y$ and $z$ components of the impact matrix are identical:
$$J_{2,1} = J_{2,2} = J_{3,1} = J_{3,2} = \frac{V}{4}$$

### 3.2. Regime-Dependent $x$ Components

The $x$-components depend on the ratio of $U$ to $V$. We adopt the coordinate system $v_x = V \cos\theta$.

#### 3.2.1. Subsonic Flow ($|U| < V$)

In this regime, the condition $v_x = U$ is met at $\theta_c = \arccos(U/V)$.

* **Forward Flux ($J_{1,1}$):** $\int (V \cos\theta - U) \Theta(V \cos\theta - U)$. The condition $\Theta=1$ holds for $\theta \in [0, \theta_c]$.
    $$J_{1,1} = \frac{1}{4\pi} \int_0^{2\pi} \int_0^{\theta_c} (V \cos\theta - U) \sin\theta \, d\theta \, d\phi$$
    $$J_{1,1} = \frac{2\pi}{4\pi} \int_1^{U/V} (Vu - U) (-du) = \frac{1}{2} \left[ \frac{Vu^2}{2} - Uu \right]_{U/V}^1 = \frac{(V-U)^2}{4V}$$

* **Backward Impact ($J_{1,2}$):** $\int -(V \cos\theta - U) \Theta(U - V \cos\theta)$. The condition $\Theta=1$ holds for $\theta \in [\theta_c, \pi]$.
    $$J_{1,2} = \frac{-1}{4\pi} \int_0^{2\pi} \int_{\theta_c}^{\pi} (V \cos\theta - U) \sin\theta \, d\theta \, d\phi$$
    $$J_{1,2} = \frac{-1}{2} \int_{U/V}^{-1} (Vu - U) (-du) = \frac{-1}{2} \left[ \frac{Vu^2}{2} - Uu \right]_{-1}^{U/V} = \frac{(V+U)^2}{4V}$$

The complete matrix for **Subsonic Flow ($|U| < V$)** is:
$$\mathbf{J}_{sub} = \begin{pmatrix} \frac{(V-U)^2}{4V} & \frac{(V+U)^2}{4V} \\ \frac{V}{4} & \frac{V}{4} \\ \frac{V}{4} & \frac{V}{4} \end{pmatrix}$$

---

#### 3.2.2. Supersonic Flow ($|U| > V$)

In this regime, the condition $v_x = U$ is never met.

* **Case A: $U > V$**
    * $J_{1,1}$: $\Theta(v_x - U)$ is always $0$. Thus, $J_{1,1} = 0$.
    * $J_{1,2}$: $\Theta(U - v_x)$ is always $1$. The integral is over the full sphere.
        $$J_{1,2} = \frac{1}{4\pi V^2} \iiint (U - v_x) \delta(v-V) \, d^3v = \frac{4\pi U V^2}{4\pi V^2} = U$$

* **Case B: $U < -V$**
    * $J_{1,1}$: $\Theta(v_x - U)$ is always $1$.
        $$J_{1,1} = \frac{1}{4\pi V^2} \iiint (v_x - U) \delta(v-V) \, d^3v = \frac{-4\pi U V^2}{4\pi V^2} = -U$$
    * $J_{1,2}$: $\Theta(U - v_x)$ is always $0$. Thus, $J_{1,2} = 0$.

Both supersonic cases can be combined using $\text{abs}(U)$. The matrix for **Supersonic Flow ($|U| > V$)** is:
$$\mathbf{J}_{super} = \begin{pmatrix} \frac{-U+|U|}{2} & \frac{U+|U|}{2} \\ \frac{V}{4} & \frac{V}{4} \\ \frac{V}{4} & \frac{V}{4} \end{pmatrix}$$

This correctly yields $\begin{pmatrix} 0 & U \end{pmatrix}$ for $U>V$ and $\begin{pmatrix} -U & 0 \end{pmatrix}$ for $U<-V$ in the first row.

---

### 3.2.3. Complete Function (Simple Sum)

We can define a total flux $J_{sum}$ as the simple algebraic sum of all 6 elements in the matrix:

$$J_{sum} = J_{1,1} + J_{1,2} + J_{2,1} + J_{2,2} + J_{3,1} + J_{3,2}$$

The sum of the $y$ and $z$ components is $J_{y,sum} + J_{z,sum} = (V/4 + V/4) + (V/4 + V/4) = V$.
The sum of the $x$ components (derived in 3.2.1 and 3.2.2 for $U \ge 0$) is:
* $J_{x,sum} = \frac{(V-U)^2}{4V} + \frac{(V+U)^2}{4V} = \frac{V^2+U^2}{2V}$ (for $0 \le U < V$)
* $J_{x,sum} = 0 + U = U$ (for $U \ge V$)

The total sum $J_{sum} = J_{x,sum} + V$. This can be written compactly for $U \ge 0$ as:
$$J_{sum}(V,U \ge 0) = V + \Theta(U-V) U + \Theta(V-U) \frac{V^2 + U^2}{2V}$$

*(Note: The Python code below calculates the sum of **absolute values** $\sum |J_{ij}|$, which is a different metric representing the total magnitude of interaction.)*