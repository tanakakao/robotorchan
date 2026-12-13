# Physical data assimilation

Let the state at time $t_i$ be $x_i$, with transition $g_i$ and observation
map $h_i$. The discrete model is

$$
x_i=g_i(x_{i-1})+w_i,\qquad y_i=h_i(x_i)+v_i.
$$

The independent zero-mean Gaussian noises have covariances $Q_i$ and $R$.
The initial Gaussian prior is defined at the first observation time.

The extended Kalman filter (EKF) approximates the predicted moments by
evaluating the transition at the previous filtered mean $m$ and linearizing
with its Jacobian $A$:

$$
m^-=g_i(m),\qquad P^-=APA^T+Q_i.
$$

With observation Jacobian $H$ evaluated at $m^-$, the innovation covariance
is $S=HP^-H^T+R$ and the gain is $K=P^-H^TS^{-1}$.
The updated mean and Joseph covariance are

$$
m^+=m^-+K(y_i-h_i(m^-)),\qquad
P^+=(I-KH)P^-(I-KH)^T+KRK^T.
$$

Missing sensor components are omitted from the innovation, Jacobian and
noise covariance. A fully missing row performs prediction only.

## Joint state and parameter estimation

Augment the state with physical parameters and specify their prior
covariance, transition and process noise explicitly. A static parameter
has an identity transition and zero process noise. Its cross-covariance
with measured states enables learning from measurements. This does not
guarantee identifiability: weak excitation or confounded parameters
can prevent reliable estimation.

`robotorchan.physics.extended_kalman_filter` returns the existing
`KalmanResult`. The existing RTS smoother can use these linearized
moments when predicted covariances are nonsingular; smoothing is not
causal and must not be used for past-only evaluation.

For linear dynamics the update is exact under the stated Gaussian
assumptions. Nonlinear dynamics give only a local approximation.
Strong nonlinearities and multimodal states may require particle
filtering, available through the existing temporal API. All callbacks
must be differentiable with respect to state where Jacobians are
required, and all values must use consistent physical units.
Process noise is a discrete covariance, not a continuous diffusion
intensity. For linear SDEs, use the existing PhysicalLinearDynamics
discretization to obtain the transition and covariance.

This initial implementation does not perform GP discrepancy learning,
ensemble filtering, variational assimilation or cross-domain transfer.
