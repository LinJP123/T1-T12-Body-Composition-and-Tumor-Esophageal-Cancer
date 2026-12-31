# SMAT-TC | Predicting Treatment Response in Esophageal Cancer Using CT-Derived Body Composition and Clinical Features

This study examines whether adding CT-derived features of skeletal muscle and adipose tissue to tumor imaging and clinical variables improves the prediction of pathological complete response (pCR) after neoadjuvant therapy in patients with esophageal cancer.

## Study Design

The study includes patients from two centers. The cohort from Center 1 was used for model training and internal validation. The cohort from Center 2 was reserved for independent external testing.

![Two-center study workflow and SMAT-TC model architecture](./workflow.png)

**Figure 1.** Panel A shows cohort allocation and model evaluation. Panel B illustrates the SMAT-TC architecture. Panels C–E detail the image encoder, clinical encoder, and multimodal fusion module, respectively.

## Model Overview

SMAT-TC uses three imaging branches to extract features from the same CT volume. The tumor branch characterizes the primary lesion, while the skeletal muscle and adipose tissue branches capture body composition. Each branch pairs the CT volume with its corresponding segmentation mask and processes the pair using a separate 3D Vision Transformer (ViT).

A dedicated encoder processes clinical variables. The fusion module uses self-attention to learn relationships among the four feature sets. The classifier then estimates the probability of pCR for each patient.

The study compares four models to assess the predictive value of each source of information.

| Model | Inputs | Objective |
| --- | --- | --- |
| Clinical | Clinical variables | Establish a clinical baseline |
| Tumor | CT and tumor mask | Assess the predictive value of tumor imaging |
| SM-AT | CT with masks for skeletal muscle and adipose tissue | Assess the predictive value of CT-derived body composition |
| SMAT-TC | Tumor imaging, body composition, and clinical variables | Evaluate the combined predictive value of all modalities |

## Model Evaluation and Visualization

The study compares models in terms of discrimination, calibration, and clinical net benefit. The code supports exporting patient-level predictions and generating Grad-CAM heatmaps to highlight regions associated with the prediction in each imaging branch.

## Repository Structure

| File or directory | Description |
| --- | --- |
| `configs/` | Configurations for the four models and independent external testing |
| `preprocessing/` | CT, segmentation mask, and body composition data preparation |
| `data/` | Patient record matching and data loading |
| `models/` | Image encoders, clinical encoder, and fusion module |
| `multimodal_risk_network.py` | Multimodal prediction network |
| `train.py` | Model training and internal validation |
| `predict.py` | Independent external testing and prediction export |
| `visualize_gradcam.py` | Grad-CAM visualization for the imaging branches |

This project was developed for research purposes.

## License

This project is licensed under the [MIT License](LICENSE).
