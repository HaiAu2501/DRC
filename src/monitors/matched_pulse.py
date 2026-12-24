from src.monitors.bayes_risk import BayesRiskMonitor


class MatchedPulseMonitor(BayesRiskMonitor):
    """Fixed one-actuator pulses with matched-signature observations.

    Serves as the no-transport control for EG-MPT. It shares the
    full-channel inference, score, calibration, and online budget of the other
    matched active methods while using standard symmetric actuator pulses.
    """
