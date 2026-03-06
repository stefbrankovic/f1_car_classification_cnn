# Formula 1 Car Image Classification using CNN

## 1. Overview

This project focuses on <u>classifying images of Formula 1 cars into 8 different teams</u>. The task is challenging because F1 cars share similar aerodynamic shapes, and the distinguishing features are subtle details such as livery colors, sponsor logos, and minor design elements.  

The main goal is to design a **Convolutional Neural Network** (CNN) capable of recognizing these cars accurately, and to analyze the factors leading to misclassifications.

---
## 2. Dataset

- **Source**: Kaggle https://www.kaggle.com/datasets/vesuvius13/formula-one-cars/data , by @vesuvius13 (Sagar Khanna)
- **Total images**: 2,486 images of 8 F1 teams:
  - AlphaTauri, Ferrari, McLaren, Mercedes, Racing Point, Red Bull Racing, Renault and Williams
- **Dataset issues**:
  - 235 files were corrupted or incompatible with TensorFlow functions
  - Classes are **unbalanced** (e.g., AlphaTauri has significantly fewer images)

- **Dataset sample**:  
  ![Sample Images](images/pregled_slucjani_uzorak.png)

- Distribution of data by classes, before cleaning:  
![Starting Distribution](images/distribucija_pre.png)
---
## 3. Data Preprocessing

- **Cleaning:** Removed incompatible and corrupted files  
- **Splitting:** Train (64%), Validation (16%) and Test (20%) sets  
- **Augmentation:**  
  - Horizontal flip (notice that vertical flip wouldn't make much sense)
  - Rotation up to 10%  
  - Zoom and brightness adjustments  
- **Class weighting:** Less represented classes were given higher weights, using `class_weight.compute_class_weight` in TensorFlow to compensate

Distibution of data by classes, after cleaning:  
![Distribution after](images/distribucija_posle.png)

Example of variations created by using augmentation technics:  
![Augmentation Examples](images/augmentacija.png)

---
## Model Architecture

The CNN model is based on **MobileNetV2**, a lightweight and efficient architecture developed by Google (2018) for mobile and resource-constrained environments. MobileNetV2 was pretrained on **ImageNet** (1.4 million images, 1,000 classes), which provides strong feature extraction capabilities even on relatively small datasets.

### MobileNetV2 Key Features
- **Depthwise Separable Convolutions**:  
  Each color channel (R, G, B) is convolved separately and then combined.  
  - Reduces the number of computations by ~9x compared to standard convolutions  
- **Inverted Residuals and Linear Bottlenecks**:  
  - Uses skip connections to preserve information across layers  
  - Replaces ReLU with linear activation in narrow layers to prevent information loss  

### Custom Modifications
To adapt MobileNetV2 to the F1 car classification problem, we added several layers:

1. **GlobalAveragePooling2D** - reduces the spatial dimensions of the feature maps to a single vector, summarizing feature activations.  
2. **Batch Normalization** - normalizes outputs to stabilize and accelerate training.  
3. **Dropout (0.4)** - randomly disables 40% of neurons during training to prevent overfitting.  
4. **Dense Softmax Output Layer (8 classes)** - maps features to the 8 F1 team categories.

### Parameter Summary
| Parameter type        | Number       |
|----------------------|-------------|
| Total parameters     | 4,711,130   |
| Trainable parameters | 1,218,888   |
| Non-trainable params | 1,054,464   |

This architecture provides an optimal balance between **accuracy** and **computational efficiency**, making it suitable for small datasets with subtle differences, like Formula 1 cars.  

---

### Training Strategy 
The model was trained in **two phases**:

1. **Transfer Learning**
   - MobileNetV2 base layers are "frozen"
   - Only newly added layers are trained
   - Learning rate: 0.001

2. **Fine-Tuning**
   - Last 20 layers of MobileNetV2 "unfrozen"
   - Learning rate reduced to 0.0001
   - Allows the network to specialize in subtle differences between teams, without losing general visual features learned on ImageNet

---
- **EarlyStopping** used to prevent overfitting
- **Data augmentation** applied during training for robustness

Accuracy and loss functions during training (25 epcohs):  
![Accuracy and Loss](images/acc_loss.png)

---
## Performance Evaluation

The model was evaluated on the **test set** using standard classification metrics. The dataset contains 8 F1 car classes, and accuracy alone is insufficient to understand performance nuances, so we also compute **precision, recall, F1-score**, and analyze the **confusion matrix**.

### Metrics Summary

| Class                 | Precision | Recall | F1-score | Support |
|----------------------|-----------|--------|----------|---------|
| AlphaTauri F1 car     | 0.50      | 0.78   | 0.61     | 18      |
| Ferrari F1 car        | 0.85      | 0.90   | 0.87     | 49      |
| McLaren F1 car        | 0.68      | 0.49   | 0.57     | 53      |
| Mercedes F1 car       | 0.92      | 0.53   | 0.68     | 45      |
| Racing Point F1 car   | 0.93      | 0.81   | 0.86     | 31      |
| Red Bull Racing F1 car| 0.68      | 0.96   | 0.80     | 49      |
| Renault F1 car        | 0.82      | 0.75   | 0.78     | 36      |
| Williams F1 car       | 0.74      | 0.85   | 0.79     | 53      |

- **Overall Accuracy**: 0.75  
- **Macro Average F1-score**: 0.74  
- **Weighted Average F1-score**: 0.75  

> Metrics indicate strong performance for teams with unique color palettes (Racing Point, Ferrari) and weaker performance for teams with similar liveries (McLaren, Mercedes, Williams).

---

### Confusion Matrix

The confusion matrix provides a detailed view of **where the model makes mistakes**:

Confusion Matrix:  
![Confusion Matrix](images/matrica_konfuzije.png)


> Observations from the confusion matrix:  
> - **McLaren vs Red Bull**: Misclassified 9 times due to overlapping orange/red/yellow tones.  
> - **Mercedes vs Williams**: Low recall for Mercedes (53%) caused by similar silver/blue tones.  
> - **AlphaTauri**: Despite being the smallest class, recall is high (78%) thanks to class weighting.  
> - Model performs best on teams with **distinctive color schemes**, e.g., Racing Point (93% accuracy) and Ferrari (85%).

---

### Analysis of Misclassifications

1. **Color similarity and sponsorship patterns**:  
   Teams sharing color palettes (e.g. Williams, Mercedes) are more prone to confusion.  
2. **Lighting conditions**:  
   Brightness and contrast variations sometimes cause misclassification (e.g. McLaren orange interpreted as red → Ferrari, or as yellow → Renault, due to changes in brighteness).  
3. **Effectiveness of class weighting**:  
   Compensates for smaller class sizes, especially AlphaTauri, improving recall without generating synthetic images.  

---

### Visual Examples

![Example Predictions](images/predikcije_primeri.png)  
> Random test images with predicted vs true labels, illustrating successes and failures in classification.

---
## How to Run
1. Install dependencies:
```bash
pip install -r requirements.txt
```
2. Open notebook.ipynb in Jupyter Notebook or VS Code Jupyter extension.

3. Run all cells sequentially.

4. Outputs (plots, confusion matrix, metrics) will be generated in results/ folder.

## Project Structure
f1_car_classification_cnn/

- README.md 

- notebook.ipynb      # Jupyter notebook with full code

- requirements.txt    # used Python libraries 

- images/             # Sample images and plots 

- results/            # Outputs


