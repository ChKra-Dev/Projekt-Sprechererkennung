# AST-Sprechererkennung

>⚠️ Status: Studentisches Projekt (Work in Progress) 
> Dieses Repository zeigt den aktuellen Entwicklungsstand eines Projekts aus dem [5 Semester/ WS2025/26].

Ein Prototyp zur Sprecher-Identifikation in Video-Feeds. 
Das System erkennt Gesichter in einem Live-Kamerabild oder einer Videodatei, weist ihnen eine eindeutige ID zu und analysiert mithilfe einer Kombination aus Voice-Activity-Detection (VAD) und Mundbewegung, ob die jeweilige Person spricht.

## Features
- **Live-Analyse**: Verarbeitung eines Kamera-Feeds.
- **Video-Analyse**: Verarbeitung von Videodateien.
- **Flexibilität**: Wahlweise rein visuelle Erkennung oder Audio+Video (VAD).
- **Evaluierungsskript**: Vergleich der Programmauswertungen mit einer Ground-Truth-Datei.

## Setup

1. Repository klonen
2. Virtuelle Umgebung mit Python 3.12 erstellen (Mediapipe aktuell nicht in 3.13 verfügbar)
3. Umgebung aktivieren: `.\.venv\Scripts\activate`
4. Abhängigkeiten installieren: `pip install -r requirements.txt`
5. Projekt installieren: `pip install -e .`

**Optional für AMD GPU (DirectML):**
`pip install torch-directml`
`pip install torchvision==0.19.1 torchaudio==2.4.1`

## Benutzung

Die Anwendung wird als Modul aus dem Hauptverzeichnis gestartet. **Standardmäßig startet das Programm Headless und ohne Audio.**

**Live-Analyse (Headless, Video-Only)**
```bash
python -m ast_sprechererkennung.main
ast-projekt
```

**Mit Visualisierung (GUI)**
```bash
python -m ast_sprechererkennung.main -v
ast-projekt -v 
```

**Vollständige Analyse (GUI + Audio/VAD)**
```bash
python -m ast_sprechererkennung.main -v -a
ast-projekt -v -a 
```

**Analyse einer Videodatei mit Simulation**
```bash
python -m ast_sprechererkennung.main -f ./resources/test_footage/Lanz1.mp4 -v -s
ast-projekt -f ./resources/test_footage/Lanz1.mp4 -v -s
```

**Erstellen eines testbaren Outputs**
```bash
ast-projekt -f ./resources/test_footage/Lanz1.mp4 -t ./resources/predicted/Lanz1-pred.json
```

### Evaluieren
Mit dem `evaluate.py`-Skript kann eine Prediction mit einer Ground-Truth-Datei (Validation) verglichen werden.
Die Ground-Truth-Datei enthält in diesem Fall Timestamps, wann Personen im jeweiligen Video sprechen und ob sie im Bild zu sehen sind.

```bash
python scripts/evaluate.py --validation resources/validated/Lanz3.json --prediction resources/predicted/Lanz3-pred.json
```

## Change-Log
- [x] **Mathematik-Refaktor:** Umstellung auf LLR (Log-Likelihood Ratio) und Sigmoid-Normalisierung.
- [x] **Hysterese:** Implementierung von Schmitt-Trigger (Threshold On/Off) für stabilere Status-Wechsel.
- [x] **Modularisierung:** Saubere Trennung in `io_devices`, `processing` und `utility`.
- [x] **Dynamic Weights:** Audio-Gewichtung wird nur eingerechnet, wenn Audio aktiv und verfügbar ist.
- [x] **Graceful Shutdown:** SIGINT-Handling für sauberes Beenden im Headless-Modus.

## Mathematik
Das System nutzt die Wahrscheinlichkeitsdichtefunktion (PDF) einer Gaußverteilung:
1. **Motion-Score:** Berechnung der StdDev der Mundöffnung (MAR) über 0.6s.
2. **LLR:** $ln(P(Sprechend) / P(Schweigend))$.
3. **Fusion:** Gewichtete Summe (Motion 2.0, Audio 1.0, Open 0.1).
4. **Hysterese:** Status ON bei > 0.60, Status OFF bei < 0.30.

## TODO
- Performance Ausgabe mit:
  - Durchschnittliche Rechendauer der Pipeline
  - Durchschnittliche Rechendauer der einzelnen Pipeline-Komponenten
- ONNX vs. PyTorch
  - Besonderes Augenmerk auf Performance CPU/GPU
- Komponenten Alternativen
  - Detector
    - Yolo
  - FaceID
    - ArcFace: MobileResnetV1
  - Landmarker
    - Tasks-API
- Performance Verbesserung:
  - FaceID nur alle X Frames verwenden
  - Detector nur alle X Frames verwenden
- Ergebnis Verbesserung:
  - Winner takes all: Nur der höchste Confidence Wert erhält "sprechend". Annahme: Menschen sprechen nicht durcheinander
  - Audio als Gate: keine Sprache, keine Erkennung notwendig / möglich!
