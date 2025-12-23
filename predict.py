import sys
from emotion_core import analyze_emotion

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py path/to/image.jpg")
        raise SystemExit(1)

    image_path = sys.argv[1]
    dominant, confidence, emotions = analyze_emotion(
        image_path=image_path,
        detector_backend="opencv",
    )

    print(f"Dominant emotion: {dominant}")
    print(f"Face confidence: {confidence:.2f}")
    print("Emotion distribution:")
    for name, value in emotions.items():
        print(f"  - {name}: {value:.2f}")
