# Digital Twin Internals (Low-Level)

This document details the internal logic of the anomaly detection system powered by the Digital Twin (DT).

## 1. Anomaly Detection Algorithms

The system implements multiple unsupervised methods to detect deviations between original radio measurements and DT-generated baselines.

### A. CNN Autoencoder (Reconstruction-based)
- **Architecture**:
  - Input: $9 \times 9$ grid measurements.
  - Encoder: `Conv2D(64, 3x3)` $\rightarrow$ `MaxPooling2D(2, 2)`.
  - Decoder: `UpSampling2D(3, 3)` $\rightarrow$ `Conv2D(1, 1x1)`.
- **Logic**:
  - Reconstruction Error ($E$) = $\sqrt{\text{mean}((X - \hat{X})^2)}$.
  - Threshold ($\tau$) = $\mu_E + n\sigma_E$ (Calculated during training on normal data).
  - Decision: $E > \tau \implies \text{Anomaly}$.

### B. Unsupervised Density (KDE-based)
- **Logic**:
  - Estimates the Probability Density Function (PDF) of measurement differences using Kernel Density Estimation (KDE) with a 'scott' bandwidth.
  - Compares the PDF of a new sample ($P_s$) against the baseline normal PDF ($P_b$) using the **Wasserstein Distance** ($W$).
  - Decision: $W(P_s, P_b) > \text{threshold}$.

### C. DBSCAN (Density-based)
- **Logic**:
  - Groups core samples into clusters in the measurement space.
  - For a new measurement, it finds the Euclidean distance to the nearest core sample.
  - Threshold ($\epsilon$): Dynamically calculated as the 90th percentile of nearest-neighbor distances in the training set.

## 2. Data Processing Pipeline

### Grid Sub-Processing
To handle spatial data, the system implements a `sub_processing_2D` function:
1. Divide the $40 \times 40$ coverage area into grid cells based on `grid_size`.
2. Apply a statistic (`max` or `mean`) within each sub-grid (using a resolution factor of 2).
3. Flatten the resulting spatial features for classification.

### Measurement Differencing
The core anomaly signal is derived from the delta calculation:
$$\text{Diff} = \text{Observed Measurements} - \text{DT Predicted Measurements}$$
By working with residuals, the models become agnostic to the specific environment geometry and focus purely on jammer-induced perturbations.
