import sys
from emotion_core import analyze_emotion


from PyQt5.QtWidgets import (
    QApplication,
    QWidget,
    QVBoxLayout,
    QHBoxLayout,
    QPushButton,
    QLabel,
    QFileDialog,
    QTextEdit,
    QComboBox,
    QProgressBar,
    QGroupBox,
    QMessageBox,
)
from PyQt5.QtGui import QPixmap
from PyQt5.QtCore import Qt


EMOTIONS = ["happy", "neutral", "surprise", "sad", "fear", "angry", "disgust"]
DETECTOR_BACKENDS = ["opencv", "retinaface", "mediapipe", "mtcnn"]  


class EmotionApp(QWidget):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Emotion AI - Facial Emotion Recognition")
        self.resize(800, 600)

        self.last_result_text = ""
        self.current_image_path = None

        main_layout = QVBoxLayout()

        info_label = QLabel(
            "Upload a face image and the model will estimate the dominant emotion.\n"
            "You can also choose the face detector backend and save the analysis as a text file."
        )
        info_label.setWordWrap(True)
        main_layout.addWidget(info_label)

        self.image_label = QLabel("No image loaded.")
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setFixedHeight(220)
        self.image_label.setStyleSheet("border: 1px solid #cccccc;")
        main_layout.addWidget(self.image_label)

        
        backend_layout = QHBoxLayout()
        backend_label = QLabel("Face detector backend:")
        self.backend_combo = QComboBox()
        self.backend_combo.addItems(DETECTOR_BACKENDS)
        self.backend_combo.setCurrentText("opencv")  

        backend_layout.addWidget(backend_label)
        backend_layout.addWidget(self.backend_combo)
        backend_layout.addStretch()
        main_layout.addLayout(backend_layout)

        # Butonlar 
        button_layout = QHBoxLayout()
        self.analyze_button = QPushButton("Select Image and Analyze")
        self.analyze_button.clicked.connect(self.select_and_analyze)

        self.save_button = QPushButton("Save Results to File")
        self.save_button.clicked.connect(self.save_results)

        button_layout.addWidget(self.analyze_button)
        button_layout.addWidget(self.save_button)
        main_layout.addLayout(button_layout)

        bottom_layout = QHBoxLayout()

        self.result_box = QTextEdit()
        self.result_box.setReadOnly(True)
        bottom_layout.addWidget(self.result_box, stretch=2)

        bars_group = QGroupBox("Emotion distribution (%)")
        bars_layout = QVBoxLayout()

        self.emotion_bars = {}
        for emo in EMOTIONS:
            row = QHBoxLayout()
            label = QLabel(emo.capitalize() + ":")
            bar = QProgressBar()
            bar.setRange(0, 100)
            bar.setValue(0)
            row.addWidget(label)
            row.addWidget(bar)
            bars_layout.addLayout(row)
            self.emotion_bars[emo] = bar

        bars_group.setLayout(bars_layout)
        bottom_layout.addWidget(bars_group, stretch=1)

        main_layout.addLayout(bottom_layout)

        self.setLayout(main_layout)

    def select_and_analyze(self):
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Select an image",
            "",
            "Image Files (*.jpg *.jpeg *.png *.bmp *.webp);;All Files (*)",
        )

        if not file_path:
            return  

        self.current_image_path = file_path

        pixmap = QPixmap(file_path)
        if pixmap.isNull():
            self.image_label.setText("Failed to load image.")
        else:
            scaled = pixmap.scaled(
                self.image_label.width(),
                self.image_label.height(),
                Qt.KeepAspectRatio,
                Qt.SmoothTransformation,
            )
            self.image_label.setPixmap(scaled)

        self.result_box.setText(f"Selected file:\n{file_path}\n\nAnalyzing...")

        try:
            backend = self.backend_combo.currentText()

            dominant, confidence, emotions = analyze_emotion(
                image_path=file_path,
                detector_backend=backend,
            )

            lines = []
            lines.append(f"Selected file:\n{file_path}\n")
            lines.append(f"Detector backend: {backend}")
            lines.append(f"Dominant emotion: {dominant}")
            lines.append(f"Face detection confidence: {confidence:.2f}\n")
            lines.append("Emotion distribution:")

            for emo in EMOTIONS:
                self.emotion_bars[emo].setValue(0)

            for name, score in sorted(
                emotions.items(), key=lambda x: float(x[1]), reverse=True
            ):
                value = float(score)
                lines.append(f"  • {name}: {value:.2f}%")
                if name in self.emotion_bars:
                    self.emotion_bars[name].setValue(int(round(value)))

            text_result = "\n".join(lines)
            self.last_result_text = text_result
            self.result_box.setText(text_result)

        except Exception as e:
            self.last_result_text = ""
            self.result_box.setText(f"An error occurred:\n{e}")

    def save_results(self):
        if not self.last_result_text:
            QMessageBox.information(
                self,
                "No results",
                "There is no analysis result to save yet.",
            )
            return

        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "Save results as",
            "emotion_analysis.txt",
            "Text Files (*.txt);;All Files (*)",
        )

        if not file_path:
            return

        try:
            with open(file_path, "w", encoding="utf-8") as f:
                f.write(self.last_result_text)
            QMessageBox.information(
                self,
                "Saved",
                f"Results have been saved to:\n{file_path}",
            )
        except Exception as e:
            QMessageBox.critical(
                self,
                "Error",
                f"Failed to save file:\n{e}",
            )


def main():
    app = QApplication(sys.argv)
    window = EmotionApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
