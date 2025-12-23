
from typing import Dict, Tuple

from deepface import DeepFace


def analyze_emotion(
    image_path: str,
    detector_backend: str = "opencv",
) -> Tuple[str, float, Dict[str, float]]:
    """
    Run DeepFace emotion analysis on a single image and return:
    - dominant emotion (str)
    - face confidence (float)
    - emotion distribution dict (emotion -> score)
    """

    result = DeepFace.analyze(
        img_path=image_path,
        actions=["emotion"],
        detector_backend=detector_backend,
    )

    if isinstance(result, list):
        result = result[0]

    emotions = result.get("emotion", {}) or {}
    dominant = result.get("dominant_emotion", "unknown")
    confidence = float(result.get("face_confidence", 0.0))

    emotions = {k: float(v) for k, v in emotions.items()}

    return dominant, confidence, emotions
