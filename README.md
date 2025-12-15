# Person Identification from EEG Signals using Hybrid CNN + RNN

**Author:** Rahma Dawi
**Subject:** Neural Networks & Deep Learning
**Architecture:** Hybrid CRNN (Convolutional Recurrent Neural Network)

## 📌 Project Overview

The objective of this project is to develop a robust biometric identification system capable of distinguishing between individuals based solely on their **EEG (Electroencephalogram)** brainwave patterns.

Unlike traditional biometrics (fingerprints, face ID), brainwaves offer **"liveness" detection** and are extremely difficult to forge. This project utilizes a **Hybrid Deep Learning Model (CNN + RNN)** to extract spatial, spectral, and temporal features from resting-state EEG signals to successfully identify **109 different subjects** (the complete PhysioNet dataset).

## 🧠 Dataset

We utilized the **PhysioNet EEG Motor Movement/Imagery Dataset**.

* **Focus:** Resting State recordings (Runs 1 & 2: Eyes Open and Eyes Closed).

* **Neural Fingerprint:** The system leverages individual differences in the **Alpha Rhythm (8–12 Hz)**, which serves as a unique, stable biometric marker.

* **Scale:** The model was trained and tested on the **full dataset of 109 subjects**, demonstrating exceptional scalability.

## ⚙️ Methodology

### 1. Preprocessing Pipeline

Raw EEG signals are noisy and non-stationary. We implemented a memory-efficient pipeline to handle the large dataset:

* **Filtering:** FIR Bandpass filter (1Hz – 40Hz) to isolate Delta, Theta, Alpha, and Beta bands while removing mains noise.

* **Segmentation:** Continuous signals were sliced into **1-second non-overlapping epochs** to maximize training data.

* **Normalization:** Z-score normalization applied for training stability.

* **Feature Engineering:** **STFT (Short-Time Fourier Transform)** was used to convert 1D signals into **Spectrograms** (Time-Frequency images), allowing the CNN to "see" brainwave patterns.

* **Optimization:** Data was cast to `float32` to fit the entire 109-subject dataset into memory.

### 2. Model Architecture: Hybrid CRNN

The model combines the strengths of two neural network types:

* **CNN (Convolutional Neural Network):** Extracts spatial and spectral features from the spectrogram images.

* **RNN (Recurrent Neural Network - LSTM):** Processes the temporal sequence of these features to capture how brainwaves evolve over time.

## 📊 Results

The model achieved state-of-the-art performance on the test set of **109 subjects**:

| Metric | Score | 
 | ----- | ----- | 
| **Accuracy** | **97%** | 
| **Macro F1-Score** | **0.97** | 
| **Weighted F1-Score** | **0.97** | 

*The system demonstrated high precision and recall across almost all 109 classes, confirming that resting-state EEG is a viable, scalable biometric for large populations.*

### **References**
1.  **La Rocca, D., Campisi, P., Vegso, B., Cserti, P., Kozmann, G., Babiloni, F., & De Vico Fallani, F.** (2014). *Human Brain Distinctiveness Based on EEG Spectral Coherence Connectivity*. IEEE Transactions on Biomedical Engineering, 61(9), 2406-2412.
2.  **Thenmoli, M., & Manogar, E.** (2024). *Analysis of EEG Signals Between Motor Imaginary Tasks and Rest Condition for Biometric Application*. International Journal of Integrated Engineering, 16(1), 318-327.
3.  **Choi, G. Y., Choi, S. I., & Hwang, H. J.** (2018). *Individual identification based on resting-state EEG*. In 2018 6th International Conference on Brain-Computer Interface (BCI) (pp. 1-4). IEEE.
4.  **Schalk, G., McFarland, D.J., Hinterberger, T., Birbaumer, N., & Wolpaw, J.R.** (2004). *BCI2000: A General-Purpose Brain-Computer Interface (BCI) System*. IEEE Transactions on Biomedical Engineering, 51(6), 1034-1043.

## 🛠️ Dependencies

To run this project, you need the following Python libraries:

```bash
pip install mne tensorflow scikit-learn matplotlib seaborn numpy