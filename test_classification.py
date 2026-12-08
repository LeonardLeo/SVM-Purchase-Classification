"""Check the classifiers on the included 400-row dataset."""
import importlib.util
from pathlib import Path
import unittest

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parent
SCRIPTS = ["svm/SVM.py","svm/Kernel SVM.py"]


class ClassificationTests(unittest.TestCase):
    def test_models(self):
        for path in SCRIPTS:
            with self.subTest(script=path):
                spec = importlib.util.spec_from_file_location("classifier", ROOT / path)
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                X, y = mod.load_data()
                self.assertEqual(X.shape, (400, 2))
                self.assertEqual(set(y), {0, 1})
                X_train, X_test, y_train, y_test = mod.split_data(X, y)
                self.assertEqual((len(y_train), len(y_test)), (300, 100))
                self.assertLess(abs(y_train.mean() - y_test.mean()), 0.02)
                model = mod.build_model()
                result = mod.evaluate(model, X_train, X_test, y_train, y_test)
                predicted = model.predict(X_test)
                np.testing.assert_array_equal(result["confusion_matrix"],
                                               confusion_matrix(y_test, predicted, labels=[0, 1]))
                self.assertAlmostEqual(result["accuracy"], accuracy_score(y_test, predicted))
                self.assertAlmostEqual(result["accuracy"] + result["error_rate"], 1)
                self.assertAlmostEqual(result["precision"], precision_score(y_test, predicted, pos_label=1))
                self.assertAlmostEqual(result["recall"], recall_score(y_test, predicted, pos_label=1))
                if isinstance(model, Pipeline):
                    np.testing.assert_allclose(model.named_steps["standardscaler"].mean_,
                                               X_train.mean(axis=0))
                folds = list(mod.cv_splitter().split(X_train, y_train))
                cv = cross_validate(mod.build_model(), X_train, y_train, cv=folds,
                                    scoring="accuracy", return_estimator=True)
                self.assertAlmostEqual(result["cv_mean"], cv["test_score"].mean())
                self.assertAlmostEqual(result["cv_std"], cv["test_score"].std())
                if isinstance(model, Pipeline):
                    for (train, _), estimator in zip(folds, cv["estimator"]):
                        np.testing.assert_allclose(
                            estimator.named_steps["standardscaler"].mean_,
                            X_train[train].mean(axis=0))
                fig = mod.plot_decision_regions(model, X_train, X_test, y_train, y_test)
                fig.canvas.draw()
                self.assertEqual(len(fig.axes), 2)
                plt.close(fig)
                print(f"{path}: accuracy={result['accuracy']:.4f}, precision={result['precision']:.4f}, recall={result['recall']:.4f}, cv={result['cv_mean']:.4f}")


if __name__ == "__main__":
    unittest.main()
