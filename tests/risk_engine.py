import math


class RiskEngine:
    """
    Prototype risk engine for VoxShield.

    AASIST provides a bona-fide vs spoof logit margin.
    Higher margin = more bona fide.
    Lower/negative margin = more spoof-like.

    IMPORTANT:
    The resulting 0-100 value is a prototype risk score,
    NOT a calibrated probability.
    """

    def __init__(self):
        pass

    def margin_to_risk(self, margin):
        """
        Convert AASIST margin into a 0-100 prototype risk score.

        Large positive margin -> low risk
        Large negative margin -> high risk
        """

        # Logistic transformation.
        # Negative margin => higher risk.
        risk = 1.0 / (1.0 + math.exp(margin))

        return risk * 100.0

    def get_level(self, risk):
        if risk <= 30:
            return "LOW"
        elif risk <= 60:
            return "MEDIUM"
        elif risk <= 80:
            return "HIGH"
        else:
            return "CRITICAL"

    def analyze(self, margin):
        risk = self.margin_to_risk(margin)
        level = self.get_level(risk)

        if level == "LOW":
            action = "Continue normally"
        elif level == "MEDIUM":
            action = "Request additional verification"
        elif level == "HIGH":
            action = "Pause sensitive action and verify caller"
        else:
            action = "Block sensitive action and escalate"

        return {
            "risk_score": round(risk, 2),
            "risk_level": level,
            "recommended_action": action,
        }


if __name__ == "__main__":
    engine = RiskEngine()

    test_margins = [
        11.338,
        -6.003,
    ]

    for margin in test_margins:
        result = engine.analyze(margin)

        print("\nMargin:", margin)
        print("Risk score:", result["risk_score"])
        print("Risk level:", result["risk_level"])
        print("Action:", result["recommended_action"])
