# Support Vector Machines (SVM)

Two support vector classifiers explore nonlinear decision boundaries for customer purchase decisions. One uses a radial basis function (RBF) kernel and the other a fifth-degree polynomial kernel.

## Data and evaluation

The included `Social_Network_Ads.csv` contains 400 records. Age and estimated salary are the inputs; `Purchased` is the binary target.

The data is split into 300 training and 100 test observations using a stratified split. Feature scaling is fitted within the model pipeline, including independently in each cross-validation fold. Ten-fold stratified cross-validation uses only the training set. The held-out test set is used to report accuracy, error rate, purchase-class precision and recall, and the confusion matrix.

## Usage

```bash
python -m pip install -r requirements.txt
python "svm/SVM.py"
python "svm/Kernel SVM.py"
```

The scripts print evaluation metrics and display training and test decision regions in the original feature units.

Run `python -m unittest -v` to check the evaluation and plots.
