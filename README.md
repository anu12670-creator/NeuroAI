# 🧠 NeuroAI – AI-Powered EEG Seizure Detection Research System

## Overview

NeuroAI is an AI-powered EEG seizure detection research prototype that analyzes electroencephalogram (EEG) recordings and identifies potentially suspicious seizure-related intervals using a deep learning model.

The system uses EEG recordings in EDF format and a Convolutional Neural Network (CNN) to classify EEG signal windows.

**Important:** This project is for research and educational purposes only. It is not a medical diagnostic tool and must not be used for clinical decisions.

## Key Features

- Upload EEG recordings in EDF format.
- Validate EEG channel configuration and sampling frequency.
- Analyze EEG signals using a trained CNN model.
- Detect potentially suspicious EEG intervals.
- Visualize EEG waveforms and detection timelines.
- Display model prediction scores.
- Perform basic signal-quality checks.
- Generate downloadable CSV reports.
- Generate professional PDF analysis reports.

## Technologies Used

- Python
- TensorFlow / Keras
- MNE-Python
- NumPy and Pandas
- Scikit-learn
- Matplotlib
- Streamlit
- ReportLab

## Dataset

This project uses the CHB-MIT Scalp EEG Database available through PhysioNet.

Dataset source: https://physionet.org/content/chbmit/1.0.0/

The dataset contains EEG recordings from patients with epilepsy.

## Model Information

- Model: 1D Convolutional Neural Network (CNN)
- Input sampling frequency: 256 Hz
- EEG analysis window: 10 seconds
- Prediction threshold: 0.470
- Model file: `models/neuroai_v3_best.keras`
- Normalization file: `models/neuroai_v3_normalization.npz`

## Evaluation Results

The following results are from the project's existing V3 evaluation.

| Metric | Result |
|---|---:|
| Precision | 7.34% |
| Recall | 91.19% |
| F1-score | 13.59% |
| PR-AUC | 0.609 |
| True positives | 145 |
| False positives | 1,830 |
| True negatives | 1,611 |
| False negatives | 14 |

### Event-Level Evaluation

- Recordings evaluated: 10
- Actual seizure events: 8
- Strictly detected events: 6
- Strictly missed events: 2
- Strict event sensitivity: 75%
- False-alarm episodes: 145
- Average false alarms: 14.5 per recording-hour

### Important Research Findings

- The model achieved high window-level recall.
- Precision remains low because of a high false-positive rate.
- Performance varies between patients.
- CHB05 recordings contributed substantially to false-positive predictions.
- Strict event-level evaluation showed that some seizure events were missed.

These results highlight the need for further model improvement and independent validation.

## Project Structure

```text
NeuroAI/
│
├── app.py
├── app_with_pdf.py
│
├── models/
│   ├── neuroai_v3_best.keras
│   └── neuroai_v3_normalization.npz
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── evaluate_neuroai_v3.py
│   ├── evaluate_neuroai_v3_final.py
│   ├── evaluate_event_level_v3.py
│   └── other analysis scripts
│
├── results/
│   ├── neuroai_v3_final_test_metrics.csv
│   ├── v3_event_level_recordings.csv
│   ├── v3_event_level_strict_events.csv
│   ├── v3_false_positives_by_patient.csv
│   └── other evaluation results
│
└── README.md
```

## Installation

Clone the repository:

```bash
git clone https://github.com/anu12670-creator/NeuroAI.git
cd NeuroAI
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install streamlit tensorflow mne numpy pandas scikit-learn matplotlib reportlab
```

## Run the Application

```bash
streamlit run app.py
```

Open the local Streamlit URL displayed in your terminal.

## Future Improvements

- Reduce false-positive predictions.
- Improve patient-independent model generalization.
- Improve strict event-level seizure detection.
- Explore advanced deep learning architectures.
- Improve signal-quality assessment and explainability.
- Perform more extensive validation on independent EEG recordings.

## Disclaimer

NeuroAI is an experimental research prototype. Its predictions are not medical diagnoses. The model has demonstrated substantial false-positive rates and may miss seizure events. It must not be used to make clinical decisions or replace qualified medical professionals.

## Author

**Anurag Sita**

GitHub: https://github.com/anu12670-creator

LinkedIn: https://linkedin.com/in/anu-anurag-ba73b4264/
