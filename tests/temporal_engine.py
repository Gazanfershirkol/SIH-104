from collections import deque


class TemporalEvidenceEngine:
    """
    Converts noisy frame/window-level spoof scores
    into a more stable temporal spoof-evidence score.

    This is a prototype evidence smoother, NOT a calibrated
    probability estimator.
    """

    def __init__(
        self,
        history_size=5,
        decay=0.70,
        suspicious_threshold=55.0,
    ):
        self.history_size = history_size
        self.decay = decay
        self.suspicious_threshold = suspicious_threshold

        self.history = deque(
            maxlen=history_size
        )

    def reset(self):
        self.history.clear()

    def add(self, spoof_risk):
        spoof_risk = float(
            max(0.0, min(100.0, spoof_risk))
        )

        self.history.append(spoof_risk)

        return self.get_state()

    def get_state(self):

        if not self.history:
            return {
                "smoothed_risk": 0.0,
                "suspicious_windows": 0,
                "history_size": 0,
                "persistent_suspicion": False,
            }

        values = list(self.history)

        # --------------------------------------------------
        # Weighted temporal average
        #
        # Recent observations receive more weight.
        # --------------------------------------------------

        weights = []

        for i in range(len(values)):
            age = len(values) - 1 - i

            weight = self.decay ** age

            weights.append(weight)

        weighted_sum = sum(
            value * weight
            for value, weight in zip(values, weights)
        )

        total_weight = sum(weights)

        smoothed_risk = (
            weighted_sum / total_weight
        )

        # --------------------------------------------------
        # Count suspicious windows
        # --------------------------------------------------

        suspicious_windows = sum(
            value >= self.suspicious_threshold
            for value in values
        )

        # --------------------------------------------------
        # Persistence rule
        #
        # Require at least 3 suspicious observations
        # in the recent history.
        # --------------------------------------------------

        persistent_suspicion = (
            len(values) >= 3
            and suspicious_windows >= 3
        )

        return {
            "smoothed_risk": round(
                smoothed_risk,
                2
            ),

            "suspicious_windows":
                suspicious_windows,

            "history_size":
                len(values),

            "persistent_suspicion":
                persistent_suspicion,
        }


if __name__ == "__main__":

    engine = TemporalEvidenceEngine()

    test_sequence = [
        10,
        15,
        12,
        20,
        18,
    ]

    print("Temporal Evidence Engine Test")
    print("=" * 50)

    for score in test_sequence:

        result = engine.add(score)

        print(
            f"Input: {score:6.2f} | "
            f"Smoothed: "
            f"{result['smoothed_risk']:6.2f} | "
            f"Suspicious: "
            f"{result['suspicious_windows']} | "
            f"Persistent: "
            f"{result['persistent_suspicion']}"
        )