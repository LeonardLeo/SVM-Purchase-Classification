# Support Vector Machines (SVM)

Customer purchase classification using two support vector machine configurations. The radial basis function (RBF) kernel and a fifth-degree polynomial kernel are used to examine nonlinear decision boundaries in age and estimated salary.

## Data and evaluation

The `Social_Network_Ads.csv` dataset contains 400 observations, split into 300 training and 100 test records. The target is `Purchased` (0 or 1).

The scripts report accuracy, error rate, class-0 precision and recall, and ten-fold cross-validation accuracy. Training and test decision regions are plotted with Matplotlib.

## Usage

```bash
python -m pip install numpy pandas matplotlib scikit-learn
cd "svm"
python "SVM.py"
python "Kernel SVM.py"
```

*June 2022 | Machine learning fundamentals. The historical code standardises features before the split, so its evaluation is exploratory rather than an independent performance estimate.*
