# 🤟 Real-Time Sign Language Recognition using CNN

<p>
  <img src="https://img.shields.io/badge/Language-Python-3776AB?logo=python&logoColor=white"/>
  <img src="https://img.shields.io/badge/Deep%20Learning-PyTorch-EF4B4B?logo=pytorch&logoColor=white"/>
  <img src="https://img.shields.io/badge/Model-CNN-blue"/>
  <img src="https://img.shields.io/badge/Task-Image%20Classification-green"/>
  <img src="https://img.shields.io/badge/Data-Computer%20Vision-orange"/>
  <img src="https://img.shields.io/badge/Visualization-Matplotlib%20%7C%20Seaborn-11557C"/>
</p>

---

## 🚀 Building an AI System for Sign Language Recognition

This project presents a **deep learning-based computer vision system** for recognizing American Sign Language (ASL) hand gestures using a **Convolutional Neural Network (CNN)**.

The model is trained on the Sign Language MNIST dataset and achieves **98.93% accuracy**, demonstrating strong performance in multi-class gesture classification.

---

## 💡 Project Type

This project represents an **end-to-end deep learning pipeline** for computer vision-based gesture recognition, covering data preprocessing, model development, evaluation, and analysis.

It is designed to simulate a **real-world AI system for accessibility applications**.

---

## 🎯 Why This Project Matters

Millions of people rely on sign language for communication, yet real-time interpretation systems are not always available.

Key challenges:
- Lack of automated interpretation tools  
- Dependence on human interpreters  
- Limited accessibility  

This project demonstrates how AI can:
- Recognize hand gestures automatically  
- Convert gestures into text  
- Enable scalable assistive communication systems  

---

## 📊 Project Snapshot

- **Dataset:** Sign Language MNIST  
- **Task:** Multi-class Image Classification  
- **Classes:** 24 (A–Y excluding J)  
- **Model:** Convolutional Neural Network (CNN)  
- **Accuracy:** **98.93%**  
- **Framework:** PyTorch  

---

## 🔄 System Pipeline

```
Input Image
     ↓
Data Preprocessing
     ↓
CNN Model
     ↓
Feature Extraction
     ↓
Classification Layer
     ↓
Predicted Sign Label
```

---

## 🏗️ Model Architecture

```
Input Image (28x28)
        ↓
Conv → ReLU → BatchNorm
        ↓
Max Pooling
        ↓
Conv → ReLU → BatchNorm
        ↓
Max Pooling
        ↓
Conv → ReLU → BatchNorm
        ↓
Max Pooling
        ↓
Fully Connected Layers
        ↓
Softmax Output (24 Classes)
```

---

## ⚙️ Approach

### 1. Data Processing
- Loaded dataset from CSV  
- Reshaped into 28×28 grayscale images  
- Normalized pixel values  
- Applied augmentation (rotation, translation)  

### 2. Model Development
- Custom CNN in PyTorch  
- 3 convolutional blocks  
- Dropout for regularization  

### 3. Training Strategy
- Loss: CrossEntropyLoss  
- Optimizer: Adam  
- Epochs: 10  

---

## 📊 Results & Evaluation

### 🔹 Performance Metrics
- **Accuracy:** 98.93%  
- Precision / Recall / F1: ~0.98–1.00  

---

### 📊 Confusion Matrix
![Confusion Matrix](images/confusion_matrix.png)

**Interpretation:**  
Strong diagonal dominance indicates high classification accuracy. Minor confusion exists between visually similar gestures such as M/N and P/Q.

---

### 🖼️ Sample Predictions
![Sample Predictions](images/sample_predictions.png)

**Interpretation:**  
Predicted labels closely match actual labels, demonstrating strong feature extraction and generalization.

---

### 📊 Key Results

- Achieved **98.93% accuracy** on test dataset  
- Maintained **high precision, recall, and F1-score (~0.99)**  
- Minimal misclassification across 24 gesture classes  
- Strong generalization on unseen test samples  

---

## 📊 Analysis & Insights

- CNN captures spatial hand features effectively  
- Data augmentation improves robustness  
- Errors occur mainly in similar gesture classes  

---

## 💼 Real-World Impact

- Real-time sign language translation  
- Assistive communication tools  
- Educational applications  
- Accessibility systems  

---

## ⚠️ Limitations

- Confusion between similar gestures  
- Sensitive to lighting/orientation  
- Only static gesture support  

---

## 🔮 Future Improvements

- Real-time webcam integration  
- Dynamic gesture recognition  
- Mobile/web deployment  
- Advanced architectures  

---

## 📁 Repository Structure

```
sign-language-recognition-cnn/
│
├── README.md
├── sign_language_recognition.ipynb
├── sign_language_recognition.py
├── sign_language_recognition_report.pdf
├── sign_language_recognition_presentation.pdf
│
├── images/
│   ├── confusion_matrix.png
│   ├── sample_predictions.png
│
└── data/
    ├── sign_mnist_train.csv
    └── sign_mnist_test.csv
```

---

## ▶️ How to Run

1. Clone the repository
```bash
git clone https://github.com/sucharitha1812/sign-language-recognition-cnn
cd sign-language-recognition-cnn
```

2. Install dependencies
```bash
pip install torch torchvision pandas numpy matplotlib seaborn scikit-learn
```

3. Run the notebook
```bash
jupyter notebook sign_language_recognition.ipynb
```

---

## 📂 Dataset

- **Dataset:** Sign Language MNIST  
- **Source:** Kaggle  
- Contains grayscale images representing 24 static hand gestures  
- Each image is 28×28 pixels  

---

## 📌 Key Contributions

- Developed a CNN-based model for multi-class sign language classification  
- Achieved **98.93% accuracy** with strong generalization across 24 gesture classes  
- Implemented data preprocessing, augmentation, and evaluation pipeline  
- Analyzed model performance using confusion matrix and classification metrics   

---

## ✅ Conclusion

This project demonstrates how CNNs can be used to build accurate and scalable sign language recognition systems. With high accuracy and strong generalization, the model provides a solid foundation for real-world AI accessibility solutions.


