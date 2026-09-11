from collections import deque


class TemporalRiskEngine:

    def __init__(self, window_size=3):
        self.window_size = window_size
        self.history = deque(maxlen=window_size)

    def reset(self):
        """Start a fresh call/session."""
        self.history.clear()

    def update(self, raw_risk):

        raw_risk = float(raw_risk)

        raw_risk = max(
            0.0,
            min(100.0, raw_risk)
        )

        self.history.append(raw_risk)

        smoothed_risk = sum(
            self.history
        ) / len(self.history)

        return round(smoothed_risk, 2)

    def get_level(self, risk):

        if risk <= 30:
            return "LOW"

        elif risk <= 60:
            return "MEDIUM"

        elif risk <= 80:
            return "HIGH"

        else:
            return "CRITICAL"

    def analyze(self, raw_risk):

        smoothed_risk = self.update(raw_risk)

        level = self.get_level(
            smoothed_risk
        )

        return {
            "raw_risk": round(raw_risk, 2),
            "smoothed_risk": smoothed_risk,
            "risk_level": level,
        }


if __name__ == "__main__":

    engine = TemporalRiskEngine(
        window_size=3
    )

    print("Session 1")
    print("=" * 50)

    for score in [20, 75, 30]:

        result = engine.analyze(score)

        print(
            f"Raw: {result['raw_risk']:>6.2f} | "
            f"Smoothed: {result['smoothed_risk']:>6.2f} | "
            f"Level: {result['risk_level']}"
        )

    print("\nResetting session...")

    engine.reset()

    print("\nSession 2")
    print("=" * 50)

    for score in [99.75]:

        result = engine.analyze(score)

        print(
            f"Raw: {result['raw_risk']:>6.2f} | "
            f"Smoothed: {result['smoothed_risk']:>6.2f} | "
            f"Level: {result['risk_level']}"
        )
