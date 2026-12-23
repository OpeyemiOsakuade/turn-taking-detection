from dataclasses import dataclass
import math

@dataclass
class TurnPolicy:
    """Incremental decision policy. No model or audio dependency."""
    threshold: float = 0.5
    consecutive: int = 1
    min_context: float = 1.0
    min_pause: float = 0.0

    def __post_init__(self):
        if not math.isfinite(self.threshold) or self.threshold < 0 or self.consecutive < 1 or min(self.min_context,self.min_pause)<0:
            raise ValueError("Invalid policy")
        self.reset()

    def reset(self):
        self.count = 0
        self.ended = False

    def eligible(self, elapsed, speech_seen=False, speech_active=False, silence=0.0):
        return elapsed >= self.min_context and (self.min_pause == 0 or
            (speech_seen and not speech_active and silence >= self.min_pause))

    def update(self, probability, elapsed, speech_seen=False, speech_active=False, silence=0.0):
        if self.ended: return "TURN_ENDED"
        if not self.eligible(elapsed,speech_seen,speech_active,silence):
            self.count = 0
            return "HOLD"
        if probability is None or not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Eligible prediction must be a probability")
        self.count = self.count + 1 if probability >= self.threshold else 0
        if self.count >= self.consecutive:
            self.ended = True
            return "YIELD"
        return "HOLD"
