"""Single end-to-end PyTorch sleep + optional feedback predictor.

Inputs: current nightly sleep deviations and (optionally) up to five earlier
(sleep deviations, alertness) pairs. No personal IDs at inference.

All values in study feature units: hours / percentage points / hours.
"""
from pathlib import Path
from typing import Optional
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

FEATURES = ('sleep_period_delta_h', 'sleep_efficiency_delta_pp', 'wake_time_delta_h')
TARGET = 'morning_alertness_0_100'
MAX_HISTORY = 5


class UnifiedSleepNet(nn.Module):
    """One joint model: learned cold-start sleep response and learned feedback response.

    Both pieces are trained together, share gradients, and are stored in one checkpoint.
    No second calibration estimator or model-selection switch exists in inference.
    """
    def __init__(self, max_history=MAX_HISTORY):
        super().__init__()
        self.max_history = max_history
        self.sleep_path = nn.Sequential(
            nn.Linear(3, 32), nn.SiLU(),
            nn.Linear(32, 16), nn.SiLU(),
            nn.Linear(16, 1)
        )
        # A shared learned representation of individual prior (night, feedback) examples.
        self.context_encoder = nn.Sequential(
            nn.Linear(5, 24), nn.SiLU(),
            nn.Linear(24, 16), nn.SiLU()
        )
        # Learns how the sleep pattern and feedback examples jointly affect the estimate.
        self.interaction = nn.Sequential(
            nn.Linear(3 + 16 + 2, 32), nn.SiLU(),
            nn.Linear(32, 16), nn.SiLU(),
            nn.Linear(16, 1)
        )
        self.log_prior_strength = nn.Parameter(torch.tensor(0.9))
        nn.init.zeros_(self.interaction[-1].weight)
        nn.init.zeros_(self.interaction[-1].bias)

    def forward(self, current, past_sleep, past_rating, mask):
        """Normalized tensors; shapes (B,3), (B,H,3), (B,H), (B,H)."""
        base = self.sleep_path(current).squeeze(-1)  # learned sleep-only prediction, incl. n=0
        n = mask.sum(dim=1)
        denom = n.clamp(min=1.)
        # Learn the predicted effect of prior sleep via SAME shared sleep network.
        history_expected = self.sleep_path(past_sleep).squeeze(-1)
        residual = (past_rating - history_expected) * mask
        mean_residual = residual.sum(dim=1) / denom
        per_example = torch.cat([past_sleep, past_rating.unsqueeze(-1), residual.unsqueeze(-1)], dim=-1)
        encoded = self.context_encoder(per_example)
        pooled = (encoded * mask.unsqueeze(-1)).sum(dim=1) / denom.unsqueeze(-1)
        joint = torch.cat([
            current, pooled, mean_residual.unsqueeze(-1), torch.log1p(n).unsqueeze(-1)
        ], dim=-1)
        nonlinear_adjustment = self.interaction(joint).squeeze(-1)
        # Smooth learned prior. No feedback -> gate 0 -> still uses learned sleep_path.
        kappa = F.softplus(self.log_prior_strength) + 0.05
        gate = n / (n + kappa)
        return base + gate * (mean_residual + nonlinear_adjustment)


class SleepAlertnessPredictor:
    """One public API for cold-start and personalized predictions.

    Example:
      predictor = SleepAlertnessPredictor('unified_sleep.pt')
      predictor.predict([0.5, -1.0, 0.25])
      predictor.predict([0.5, -1.0, 0.25], history=[
          ([0.2, 1.1, -0.3], 77), ([0.1, -0.9, 0.15], 83)])
    """
    def __init__(self, checkpoint_path):
        checkpoint = torch.load(Path(checkpoint_path), map_location='cpu', weights_only=True)
        self.x_mean = np.asarray(checkpoint['x_mean'], dtype=np.float32)
        self.x_scale = np.asarray(checkpoint['x_scale'], dtype=np.float32)
        self.y_mean = float(checkpoint['y_mean'])
        self.y_scale = float(checkpoint['y_scale'])
        self.model = UnifiedSleepNet(max_history=int(checkpoint['max_history']))
        self.model.load_state_dict(checkpoint['model_state'])
        self.model.eval()

    @staticmethod
    def _sleep(v):
        v = np.asarray(v, dtype=np.float32)
        if v.shape != (3,) or not np.isfinite(v).all():
            raise ValueError('Sleep must be exactly 3 finite values: duration Δh, efficiency Δpp, wake Δh')
        return v

    def predict(self, sleep, history=None):
        today = self._sleep(sleep)
        history = [] if history is None else list(history)
        H = self.model.max_history
        past_x = np.zeros((H,3), dtype=np.float32)
        past_y = np.zeros(H, dtype=np.float32)
        past_m = np.zeros(H, dtype=np.float32)
        # Provide history ordered oldest->newest; if longer, use the most recent H.
        for i, item in enumerate(history[-H:]):
            if isinstance(item, dict):
                old_x, old_y = item['sleep'], item['alertness']
            else:
                old_x, old_y = item
            old_x = self._sleep(old_x)
            old_y = float(old_y)
            if not np.isfinite(old_y) or not 0 <= old_y <= 100:
                raise ValueError('Historical alertness must be in [0,100]')
            past_x[i] = (old_x - self.x_mean) / self.x_scale
            past_y[i] = (old_y-self.y_mean) / self.y_scale
            past_m[i] = 1.
        standardized = (today-self.x_mean)/self.x_scale
        with torch.inference_mode():
            output = self.model(torch.from_numpy(standardized[None]),
                                torch.from_numpy(past_x[None]), torch.from_numpy(past_y[None]),
                                torch.from_numpy(past_m[None])).item()
        return float(np.clip(output*self.y_scale + self.y_mean, 0, 100))
