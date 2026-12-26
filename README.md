# ANN Bank Classification

Hands-on PyTorch binary-classification project.

## Dataset
Download the Bank Marketing / Bank Deposit dataset from Kaggle and place the CSV at:
`data/raw/bank.csv`

## Start
1. Create and activate a Python virtual environment.
2. Install dependencies: `pip install -r requirements.txt`
3. Open `notebooks/01_eda.ipynb` in Jupyter or VS Code.

The `src/`, `checkpoints/`, and `outputs/` folders will be populated as the lab progresses.
# Bank Marketing Subscription Prediction — PyTorch ANN

## Project Overview

This project uses an Artificial Neural Network (ANN) built with PyTorch to predict whether a bank customer will subscribe to a term deposit.

It is a binary classification problem with two possible outcomes:

- `1` — Customer subscribes.
- `0` — Customer does not subscribe.

The project demonstrates a complete deep learning workflow, from data preprocessing and model training to evaluation, saving, loading, and inference.

## Dataset

- **Dataset:** Bank Marketing Dataset
- **Source:** Kaggle
- **Total Samples:** 11,162
- **Target Column:** `deposit`
- **Task:** Binary Classification

## Technologies Used

- Python
- PyTorch
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Jupyter Notebook

## Project Structure

```text
ann_bank_classification/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── notebooks/
│   └── 01_eda.ipynb
│
├── src/
│
├── checkpoints/
│   ├── bank_ann.pth
│   └── preprocessor.pkl
│
├── outputs/
│   └── plots/
│
├── requirements.txt
└── README.md
```

## Data Preprocessing

The following preprocessing techniques were applied:

1. Checked missing values and duplicate records.
2. Separated input features and target variable.
3. Split the dataset into training, validation, and testing sets.
4. Applied `StandardScaler` to numerical features.
5. Applied `OneHotEncoder` to categorical features.
6. Converted the processed data into PyTorch tensors.

### Dataset Split

| Dataset | Samples | Percentage |
|---|---:|---:|
| Training | 7,254 | 65% |
| Validation | 1,675 | 15% |
| Testing | 2,233 | 20% |

The fitted preprocessing transformer was saved using Joblib.

**Note:** The current trained model uses the `duration` feature and 42 encoded input features. Therefore, its intended prediction scenario is after the customer interaction, when call duration is available.

## ANN Architecture

The model was implemented using PyTorch's `nn.Module` and `nn.Sequential`.

```text
Input Layer: 42 Features
       |
       v
Linear (42 → 64)
       |
      ReLU
       |
       v
Linear (64 → 32)
       |
      ReLU
       |
       v
Linear (32 → 1)
       |
       v
Output Logit
```

### Training Configuration

| Component | Configuration |
|---|---|
| Loss Function | BCEWithLogitsLoss |
| Optimizer | Adam |
| Learning Rate | 0.001 |
| Batch Size | 32 |
| Activation | ReLU |
| Regularization Strategy | Early Stopping |

## Model Evaluation

The trained model was evaluated on the held-out test dataset.

| Metric | Score |
|---|---:|
| Accuracy | 84.73% |
| Precision | 81.70% |
| Recall | 87.33% |
| F1 Score | 84.42% |

### Confusion Matrix

| | Predicted No | Predicted Yes |
|---|---:|---:|
| Actual No | 968 | 207 |
| Actual Yes | 134 | 924 |

The model achieved an accuracy of approximately 84.73% on the test dataset.

## Model Saving and Loading

The trained model weights were saved using:

```python
torch.save(
    model.state_dict(),
    "checkpoints/bank_ann.pth"
)
```

The preprocessing transformer was saved using:

```python
import joblib

joblib.dump(
    transformer,
    "checkpoints/preprocessor.pkl"
)
```

Both artifacts were successfully reloaded and tested.

## Inference Pipeline

The inference pipeline performs the following steps:

1. Loads raw customer data.
2. Applies the saved preprocessing transformer.
3. Converts processed data into a PyTorch tensor.
4. Loads the trained ANN weights.
5. Generates a prediction probability.
6. Converts the probability into a binary prediction using a 0.5 threshold.

Example prediction:

```text
Subscription Probability: 45.55%
Prediction: No
```

## Key Learning Outcomes

Through this project, I gained practical experience with:

- Building custom PyTorch Dataset classes.
- Using DataLoader for batch processing.
- Designing ANN architectures with `nn.Module`.
- Implementing training and validation loops.
- Using `BCEWithLogitsLoss`.
- Optimizing models with Adam.
- Understanding overfitting.
- Implementing early stopping.
- Evaluating classification models.
- Analyzing incorrect predictions.
- Saving and loading model weights.
- Saving and reusing preprocessing pipelines.
- Building an end-to-end inference pipeline.

## Future Improvements

- Experiment with different ANN architectures.
- Apply regularization techniques such as Dropout and Weight Decay.
- Tune hyperparameters.
- Compare different classification thresholds.
- Improve generalization performance.

## Author

**Deep Learning Engineering — Hands-on PyTorch Project**

