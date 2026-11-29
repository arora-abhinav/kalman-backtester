"""Hedge-ratio estimators: static OLS and a Kalman filter.

Both work on prices *normalised to 1.0 on the first formation day* (y/y0, x/x0), which
puts alpha and beta on the same O(1) scale so the Kalman noise parameter `delta` means
the same thing for every pair. A normalised beta converts to shares of x per share of y
as  beta * y0 / x0.

Model:  y_t = alpha_t + beta_t * x_t + e_t
  static: alpha, beta fixed, fitted by OLS on the formation window.
  Kalman: [beta_t, alpha_t] follow a random walk with covariance delta/(1-delta) * I.
"""
import numpy as np


def ols(y: np.ndarray, x: np.ndarray) -> tuple[float, float, np.ndarray]:
    """Fit y = alpha + beta*x. Returns (alpha, beta, residuals)."""
    X = np.column_stack([np.ones_like(x), x])
    (alpha, beta), *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(alpha), float(beta), y - alpha - beta * x


def kalman(y: np.ndarray, x: np.ndarray, delta: float, obs_var: float,
           init_var: float = 1.0) -> dict[str, np.ndarray]:
    """Kalman filter for a time-varying regression of y on x.

    Returns, for every day t:
      beta_prior, alpha_prior  - estimates using data up to t-1 only
      beta_post,  alpha_post   - estimates after also seeing day t
      spread                   - y_t - (alpha_prior + beta_prior * x_t), the one-step
                                 forecast error; built from t-1 estimates so the spread
                                 on day t is never fitted to day t itself
    """
    n = len(y)
    W = delta / (1.0 - delta) * np.eye(2)       # state noise
    theta = np.zeros(2)                         # [beta, alpha]
    P = init_var * np.eye(2)                    # diffuse-ish start
    out = {k: np.empty(n) for k in
           ("beta_prior", "alpha_prior", "beta_post", "alpha_post", "spread")}
    for t in range(n):
        R = P + W                               # predict
        H = np.array([x[t], 1.0])
        out["beta_prior"][t], out["alpha_prior"][t] = theta
        err = y[t] - H @ theta
        Q = H @ R @ H + obs_var
        K = R @ H / Q                           # update
        theta = theta + K * err
        P = R - np.outer(K, H) @ R
        out["beta_post"][t], out["alpha_post"][t] = theta
        out["spread"][t] = err
    return out
