from __future__ import annotations

import numpy as np


class WorldKalmanFilter:
    """Linear constant-acceleration Kalman filter in metric conveyor coordinates F_C.

    State vector x = [x, y, vx, vy, ax, ay]^T (meters, m/s, m/s^2).
    """

    def __init__(
        self,
        init_pos: np.ndarray,
        init_vel: np.ndarray | None = None,
        q_pos: float = 0.004,
        q_vel: float = 0.08,
        q_acc: float = 0.40,
        r_pos: float = 0.006,
    ) -> None:
        self.x = np.zeros(6, dtype=np.float64)
        self.x[0:2] = init_pos[:2]
        if init_vel is not None:
            self.x[2:4] = init_vel[:2]

        self.P = np.diag([0.02, 0.02, 0.25, 0.25, 0.50, 0.50]).astype(np.float64)
        self.q_pos = q_pos
        self.q_vel = q_vel
        self.q_acc = q_acc
        self.R = np.diag([r_pos ** 2, r_pos ** 2]).astype(np.float64)
        self.H = np.array(
            [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0, 0.0, 0.0]],
            dtype=np.float64,
        )

    def predict(
        self,
        dt_s: float,
        belt_vel_prior: np.ndarray | None = None,
        belt_prior_weight: float = 0.0,
    ) -> np.ndarray:
        if dt_s <= 0.0:
            return self.x.copy()
        dt = float(dt_s)
        dt2 = 0.5 * dt * dt

        F = np.array(
            [
                [1.0, 0.0, dt, 0.0, dt2, 0.0],
                [0.0, 1.0, 0.0, dt, 0.0, dt2],
                [0.0, 0.0, 1.0, 0.0, dt, 0.0],
                [0.0, 0.0, 0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 0.0, 0.0, 0.75, 0.0],  # acceleration damping prevents overshoot
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.75],
            ],
            dtype=np.float64,
        )
        Q = np.diag(
            [
                (self.q_pos * dt) ** 2 + 1e-7,
                (self.q_pos * dt) ** 2 + 1e-7,
                (self.q_vel * dt) ** 2 + 1e-6,
                (self.q_vel * dt) ** 2 + 1e-6,
                (self.q_acc * dt) ** 2 + 1e-5,
                (self.q_acc * dt) ** 2 + 1e-5,
            ]
        )
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

        # Weak belt-prior velocity regularization only during coasting if explicitly requested
        if belt_vel_prior is not None and belt_prior_weight > 0.0:
            w = float(np.clip(belt_prior_weight, 0.0, 0.5))
            self.x[2:4] = (1.0 - w) * self.x[2:4] + w * belt_vel_prior[:2]
            self.x[4:6] *= 0.5
        return self.x.copy()

    def mahalanobis_distance(self, meas_pos: np.ndarray) -> float:
        y = meas_pos[:2] - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        try:
            S_inv = np.linalg.inv(S)
            d2 = float(y.T @ S_inv @ y)
            return float(np.sqrt(max(0.0, d2)))
        except np.linalg.LinAlgError:
            return float(np.linalg.norm(y) / 0.02)

    def update(self, meas_pos: np.ndarray, meas_noise_scale: float = 1.0) -> np.ndarray:
        z = meas_pos[:2]
        y = z - self.H @ self.x
        R_eff = self.R * (meas_noise_scale ** 2)
        S = self.H @ self.P @ self.H.T + R_eff
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(6) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ R_eff @ K.T
        return self.x.copy()
