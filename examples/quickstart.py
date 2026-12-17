from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

from clauq.conformal import SplitConformalClassifier
from clauq.metrics import set_report

X, y = load_digits(return_X_y=True)
X, xt, y, yt = train_test_split(X, y, random_state=42)
cp = SplitConformalClassifier(
    RandomForestClassifier(random_state=0), random_state=42
).fit(X, y)
mask = cp.predict_set(xt, alpha=0.1)
print("First prediction set", cp.classes_[mask[0]])
print(set_report(yt, mask, classes=cp.classes_))
