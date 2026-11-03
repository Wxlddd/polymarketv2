"""P(Up) for the daily market: Binance BTCUSDT 1m close at 12:00 ET vs the previous day's.

Alternatives to the Merton pricer, which is built for a 5-minute horizon on tick data:
  - brownian: normal with the trailing-hour vol (the baseline)
  - fhs:      filtered historical simulation, bootstrapping vol-standardised 1m returns, which
              keeps the fat tails and the vol clustering that a normal throws away
Both take closed 1m closes and the live price. scratch/daily_bt.py compares them (and the
market itself) on 124 resolved days; fhs had the lowest Brier at most horizons.
"""
import math
from typing import Optional, Sequence

import numpy as np

VOL_WINDOW = 60          # minutes of returns behind the current vol
HIST_MIN = 4320          # minutes (3 days) of returns the residuals are drawn from
N_SIMS = 3000


def _sigma(lr: np.ndarray) -> float:
    return float(np.std(lr[-VOL_WINDOW:])) or 1e-5


class DailyModel:
    """Residuals are rebuilt only when a new closed candle arrives (`update`)."""

    def __init__(self, kind: str = "fhs", seed: int = 7):
        self.kind = kind
        self.rng = np.random.default_rng(seed)
        self.lr = np.zeros(0)
        self.z = np.zeros(0)

    def update(self, closes: Sequence[float]) -> None:
        self.lr = np.diff(np.log(np.asarray(closes[-(HIST_MIN + VOL_WINDOW + 1):], dtype=float)))
        if self.kind != "fhs" or len(self.lr) <= VOL_WINDOW + 1:
            return
        c = np.concatenate(([0.0], np.cumsum(self.lr)))
        c2 = np.concatenate(([0.0], np.cumsum(self.lr ** 2)))
        n = np.arange(VOL_WINDOW, len(self.lr))
        m = (c[n] - c[n - VOL_WINDOW]) / VOL_WINDOW
        sd = np.sqrt(np.maximum((c2[n] - c2[n - VOL_WINDOW]) / VOL_WINDOW - m * m, 1e-12))
        z = self.lr[n] / sd
        self.z = z / z.std()

    def p_up(self, spot: float, strike: float, tau_min: float) -> Optional[float]:
        """tau_min counts to the END of the resolving candle (expiry + 1 minute)."""
        if len(self.lr) < VOL_WINDOW + 1 or spot <= 0 or strike <= 0:
            return None
        s = _sigma(self.lr)
        x = math.log(spot / strike)
        if self.kind == "brownian" or len(self.z) == 0:
            return 0.5 * (1 + math.erf(x / (s * math.sqrt(tau_min)) / math.sqrt(2)))
        n = max(1, round(tau_min))
        sims = self.rng.choice(self.z, size=(N_SIMS, n)).sum(axis=1) * s * math.sqrt(tau_min / n)
        return float(np.mean(x + sims > 0))


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    closes = 77000 * np.exp(np.cumsum(rng.normal(0, 0.0004, 5000)))
    for kind in ("brownian", "fhs"):
        m = DailyModel(kind)
        m.update(closes)
        s = float(closes[-1])
        far_up, atm, far_dn = m.p_up(s * 1.02, s, 5), m.p_up(s, s, 5), m.p_up(s * 0.98, s, 5)
        assert far_up > 0.99 and far_dn < 0.01 and 0.4 < atm < 0.6, (kind, far_up, atm, far_dn)
        assert m.p_up(s * 1.001, s, 30) < m.p_up(s * 1.001, s, 5), kind   # more time, less certain
    print("daily_model ok")
