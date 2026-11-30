import numpy as np
import matplotlib.pyplot as plt
# import os
import h5py
from multiprocessing import Pool
from sklearn.model_selection import train_test_split
import time

SEED = 2026

print("Loading data...")
with h5py.File("../data/Galaxy10_DECals.h5", "r") as f:

    images = f["images"][:]
    labels = f["ans"][:]

print("Images shape:", images.shape)
print("Labels shape:", labels.shape)

print("Data loaded!")

print(type(images[0][0][0][0]))



# Split into train and test

from sklearn.model_selection import train_test_split

train_idx, test_idx = train_test_split(np.arange(labels.shape[0]), test_size=0.2)
train_images, train_labels, test_images, test_labels = images[train_idx], labels[train_idx], images[test_idx], labels[test_idx]


import numpy as np

def gini(y, classes):
    """Eq. (7.7): G = 1 - sum_k p_k^2."""
    p = np.array([np.mean(y == c) for c in classes])
    return 1.0 - np.sum(p**2)

def entropy(y, classes):
    """Eq. (7.8), with 0 log 0 = 0."""
    p = np.array([np.mean(y == c) for c in classes])
    p = p[p > 0]
    return -np.sum(p * np.log2(p))

def mse_impurity(y):
    """Eq. (7.12)."""
    return np.mean((y - y.mean())**2) if len(y) else 0.0


class Node:
    __slots__ = ("feature", "threshold", "left", "right", "value", "n")

    def __init__(self, value=None, n=0):
        self.feature = self.threshold = self.left = self.right = None
        self.value, self.n = value, n


class DecisionTree:
    """CART for regression and classification.

    task       : "classification" or "regression"
    criterion  : "gini" or "entropy" (classification only)
    max_features: if set, only m random features are tried at each split
                  (more only if none of them can split the node) -- this is
                  what turns bagging into a random forest.
    Zero-gain splits are allowed (XOR needs one); a node becomes a leaf only
    when no admissible split exists or a stopping rule fires.
    """

    def __init__(self, task="classification", criterion="gini", max_depth=None,
                 min_samples_split=2, min_samples_leaf=1, max_features=None,
                 rng=None):
        self.task, self.criterion = task, criterion
        self.max_depth = np.inf if max_depth is None else max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.rng = np.random.default_rng() if rng is None else rng

    def _impurity(self, y):
        if self.task == "regression":
            return mse_impurity(y)
        return (gini(y, self.classes_) if self.criterion == "gini"
                else entropy(y, self.classes_))

    def _leaf_value(self, y):
        if self.task == "regression":
            return y.mean()                              # the optimal constant
        counts = [np.sum(y == c) for c in self.classes_]
        return self.classes_[int(np.argmax(counts))]     # majority vote

    def _best_split(self, X, y):
        n, p = X.shape
        features = np.arange(p)
        if self.max_features is not None and self.max_features < p:
            features = self.rng.permutation(p)           # random forest: a fresh random order
        parent = self._impurity(y)
        best_gain, best_j, best_t = -np.inf, None, None  # any admissible split beats "none"
        for rank, j in enumerate(features):
            if (self.max_features is not None and rank >= self.max_features
                    and best_j is not None):
                break                                    # m features tried, one of them works
            xs = X[:, j]
            uniq = np.unique(xs)
            if len(uniq) < 2:
                continue
            for t in (uniq[:-1] + uniq[1:]) / 2.0:       # candidate midpoints
                mask = xs <= t
                nl, nr = mask.sum(), n - mask.sum()
                if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                    continue
                child = (nl / n) * self._impurity(y[mask]) + (nr / n) * self._impurity(y[~mask])
                gain = parent - child                    # Eq. (7.10)
                if gain > best_gain + 1e-12:
                    best_gain, best_j, best_t = gain, j, t
        return best_gain, best_j, best_t

    def _build(self, X, y, depth):
        node = Node(self._leaf_value(y), len(y))
        if (depth >= self.max_depth or len(y) < self.min_samples_split
                or len(np.unique(y)) == 1):
            return node
        gain, j, t = self._best_split(X, y)
        if j is None:                                    # no admissible split (gain 0 is fine)
            return node
        mask = X[:, j] <= t
        node.feature, node.threshold = j, t
        node.left = self._build(X[mask], y[mask], depth + 1)
        node.right = self._build(X[~mask], y[~mask], depth + 1)
        return node

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        if self.task == "classification":
            self.classes_ = np.unique(y)
        self.root_ = self._build(X, y, 0)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        out = []
        for x in X:
            node = self.root_
            while node.feature is not None:              # walk to a leaf
                node = node.left if x[node.feature] <= node.threshold else node.right
            out.append(node.value)
        return np.array(out)

    def depth(self):
        def d(node):
            return 0 if node.feature is None else 1 + max(d(node.left), d(node.right))
        return d(self.root_)

    def n_leaves(self):
        def c(node):
            return 1 if node.feature is None else c(node.left) + c(node.right)
        return c(self.root_)

X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], float)
y_xor = np.array([0, 1, 1, 0])
for crit in ["gini", "entropy"]:
    t = DecisionTree("classification", crit).fit(X_xor, y_xor)
    print(f"XOR, {crit:8s}: depth {t.depth()}, leaves {t.n_leaves()}, "
          f"training accuracy {np.mean(t.predict(X_xor) == y_xor):.2f}")


BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
SEED = 2026
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})



class BaggingClassifier:
    """Bootstrap aggregation of unpruned trees, with out-of-bag scoring."""

    def __init__(self, n_estimators=100, max_depth=None, min_samples_split = 2, max_features=None, min_samples_leaf=1,
                 rng=None):
        self.n_estimators, self.max_depth = n_estimators, max_depth
        self.min_samples_leaf = min_samples_split
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
        self.rng = np.random.default_rng(0) if rng is None else rng

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        n = len(y)
        self.classes_ = np.unique(y)
        self.trees_, self.oob_ = [], []
        for _ in range(self.n_estimators):
            idx = self.rng.integers(0, n, n)             # bootstrap resample
            self.oob_.append(np.setdiff1d(np.arange(n), idx))
            tree = DecisionTree("classification", "gini", max_depth=self.max_depth, min_samples_split = self.min_samples_split,
                                max_features=self.max_features, min_samples_leaf = self.min_samples_leaf, rng=self.rng)
            self.trees_.append(tree.fit(X[idx], y[idx]))
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        votes = np.stack([t.predict(X) for t in self.trees_])
        out = np.empty(X.shape[0], dtype=self.classes_.dtype)
        for i in range(X.shape[0]):                      # majority vote
            counts = [np.sum(votes[:, i] == c) for c in self.classes_]
            out[i] = self.classes_[int(np.argmax(counts))]
        return out

    def predict_proba(self, X):
        """Fraction of trees voting for each class (hard votes; scikit-learn
        averages the leaf class proportions instead)."""
        X = np.asarray(X, dtype=float)
        votes = np.stack([t.predict(X) for t in self.trees_])
        return np.column_stack([np.mean(votes == c, axis=0) for c in self.classes_])

    def oob_score(self, X, y):
        """Eq. (7.17): each point is scored by the trees that never saw it.
        X, y must be the training rows in their original order."""
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        tally = np.zeros((len(y), len(self.classes_)))
        for tree, oob in zip(self.trees_, self.oob_):
            if len(oob) == 0:
                continue
            pred = tree.predict(X[oob])
            for k, c in enumerate(self.classes_):
                tally[oob[pred == c], k] += 1
        seen = tally.sum(axis=1) > 0
        self.oob_coverage_ = seen.mean()                # fraction of rows with a vote
        vote = self.classes_[np.argmax(tally[seen], axis=1)]
        return np.mean(vote == y[seen])


class RandomForestClassifier(BaggingClassifier):
    """Bagging plus a random subset of m features at every split."""

    def __init__(self, n_estimators = 100, max_depth = None, min_samples_split = 2, max_features = "sqrt", min_samples_leaf = 1,
                 rng = None):
        super().__init__(n_estimators, max_depth, min_samples_split, None, min_samples_leaf, rng)
        self._mf = max_features

    def fit(self, X, y):
        p = np.asarray(X).shape[1]
        self.max_features = int(np.sqrt(p)) if self._mf == "sqrt" else self._mf
        return super().fit(X, y)  


def preprocess(imgs, size = 64):
    """Downsample (N, 256, 256, 3) -> (N, size, size, 3) by block-averaging, then flatten."""
    N, H, W, C = imgs.shape
    f = H // size                                   # e.g. 256 // 16 = 16
    small = imgs.reshape(N, size, f, size, f, C).mean(axis=(2, 4))   # (N, size, size, 3)
    return small.reshape(N, -1) / 255.0             # (N, size*size*3)

X_train = preprocess(train_images, size = 64)         # 64*64*3 = 12288 features
X_test  = preprocess(test_images,  size = 64)
print(X_train.shape, X_test.shape)

rng = np.random.default_rng(2026)
sub = rng.choice(len(X_train), 8000, replace=False)
X_tr, y_tr = X_train[sub], train_labels[sub]

#from astroNN.datasets.galaxy10 import galaxy10cls_lookup
classes = np.arange(10)

counts = np.bincount(train_labels.astype(int), minlength=10)

def predict_at_depth(tree, X, d):
    out = []
    for x in np.asarray(X, float):
        node, k = tree.root_, 0
        while node.feature is not None and k < d:
            node = node.left if x[node.feature] <= node.threshold else node.right
            k += 1
        out.append(node.value)
    return np.array(out)

# full = DecisionTree("classification", "gini", min_samples_leaf=1).fit(X_tr, y_tr)
# depths = range(1, full.depth() + 1)
# acc_tr = [np.mean(predict_at_depth(full, X_tr, d) == y_tr) for d in depths]
# acc_te = [np.mean(predict_at_depth(full, X_test, d) == test_labels) for d in depths]

# fig, ax = plt.subplots(figsize=(6, 4))
# ax.plot(depths, acc_tr, "o-", color=BLUE, label="train")
# ax.plot(depths, acc_te, "s-", color=RED, label="test")
# ax.axhline(counts.max() / counts.sum(), ls="--", color=GREY, label="majority baseline")
# ax.set_xlabel("max depth"); ax.set_ylabel("accuracy"); ax.legend(frameon=False)
# ax.set_title("Decision tree on Galaxy10 (16×16×3)")
# fig.tight_layout(); fig.savefig("tree_acc_vs_depth.pdf")

from sklearn.model_selection import StratifiedKFold

def cross_validate_decision_tree(X, y, leaf, depth, trees, n_splits, min_split):
    # y = np.array(y)
    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=2026)

    # fold_scores_train = []
    fold_scores_val = []

    n = 1
    for fold, (train_indices, val_indices) in enumerate(folds.split(X, y)):
        X_train_fold = X[train_indices]
        y_train_fold = y[train_indices]
        X_val_fold = X[val_indices]
        y_val_fold = y[val_indices]

        rng = np.random.default_rng(2026 + fold)

        full = RandomForestClassifier(max_depth = depth, min_samples_split = min_split, min_samples_leaf = leaf, n_estimators = trees, rng = rng)
        full.fit(X_train_fold, y_train_fold)


        y_pred_train = full.predict(X_train_fold)
        acc_train = np.mean(y_pred_train == y_train_fold)

        y_pred_val = full.predict(X_val_fold)
        acc_val = np.mean(y_pred_val == y_val_fold)

        # acc_tr = np.mean(predict_at_depth(full, X_train_fold, depth) == y_train_fold)
        # acc_val = np.mean(predict_at_depth(full, X_val_fold, depth) == y_val_fold)
        # acc_val = predict_at_depth(full, X_val_fold, depth) #think this is correct, this is the "test"-set of the k-fold cross validation, not the actual test data

        # full = DecisionTree("classification", "gini", max_depth = depth, min_samples_leaf = leaf).fit(X_train_fold, y_train_fold)
        # depths = range(1, full.depth() + 1)
        # acc_tr = [np.mean(predict_at_depth(full, X_train_fold, d) == y_train_fold) for d in depths]
        # acc_te = [np.mean(predict_at_depth(full, X_val_fold, d) == y_val_fold) for d in depths] #think this is correct, this is the "test"-set of the k-fold cross validation, not the actual test data
        # the test accuracy (acc_te) is the one we care about

        # fold_scores_train.append(acc_train)
        # print(f"Fold {n}, train score appended")
        fold_scores_val.append(acc_val)
        print(f"Fold {n}, validation score appended")


        n += 1
        # score = history["test_accuracy"][-1]
        # fold_scores.append(score)

        # print(f"Fold {fold + 1}: {score:.4f}")

    return np.mean(fold_scores_val), np.std(fold_scores_val, ddof=1) / np.sqrt(n_splits)


from multiprocessing import Pool
from itertools import product

cores_value = 4

# leaves = [5, 10, 15]
# depths = [2, 5, 8]
# trees = [50, 100, 150]

# n_split_values = [5, 10, 20, 50]
# leaves = [5, 15, 20]
# depths = [2, 8, 10, 15]
# trees = [150, 200, 250]

min_split_values = [50]
leaves = [1]
depths = [1]
trees = [1]


n_split = 3


train_file = f"../data/accuracy_kfold_crossval_train.txt"
val_file = f"../data/accuracy_kfold_crossval_test.txt"

results = []

def run_combination(args):
    X, y, leaf, dep, tree, n_splits, min_split = args
    t0 = time.time()
    print("run_combination arr started")
    arr = cross_validate_decision_tree(X, y, leaf, dep, tree, n_splits, min_split)
    print("run_combination arr ended")
    elapsed = time.time() - t0

    return leaf, dep, tree, min_split, arr, elapsed

def select(X, y, depths, leaves, trees, min_split_vals):
    print("selected started")
    save_accuracy = []
    save_parameters = []
    best_sd = []
    best_parameters = None
    best_accuracy = 0


    print("making combinations started")
    combinations = [(X, y, leaf, dep, tree, min_split)for leaf, dep, tree, min_split in product(depths, leaves, trees, min_split_vals)]
    print("making combinations done")

    counter = 0
    with Pool(cores_value) as pool:
        # Submit all combinations to the worker pool
        print("pool started")
        for leaf, dep, tree, min_split, arr, elapsed in pool.imap_unordered(run_combination, combinations):
            print(f"Values: mean={arr[0]:.4f}," f"SD={arr[1]:.4f}, "f"time: {elapsed:.0f} s", f"- For leaf = {leaf}, depth = {dep}, trees = {tree}, and min_splits = {min_split}")

            save_parameters.append((leaf, dep, tree, min_split))
            save_accuracy.append(arr[0])

            if arr[0] > best_accuracy:
                best_parameters = (leaf, dep, tree, min_split)
                best_accuracy = arr[0]
                best_sd = arr[1]

            counter +=1


    save_accuracy = np.array(save_accuracy)
    threshold = best_accuracy - best_sd
    eligible_indices = np.where(save_accuracy >= threshold)[0]
    eligible_parameters = [save_parameters[i] for i in eligible_indices]
                   

    print("Overall eligible parameters:")
    for i in eligible_indices:
        print(
            f"Eligible parameter: {save_parameters[i]}" f"with accuracy {save_accuracy[i]:.4f}")

    print(f"Best min_leaf: {best_parameters[0]}; " f"Best max_depth: {best_parameters[1]}; " f"Best number of trees: {best_parameters[2]}; " f"Best n_splits: {best_parameters[3]}")

    return best_parameters, best_accuracy, eligible_parameters

_, _, d, l, t, ms = select(X_tr, y_tr, depths, leaves, trees, min_split_values)
print(d, l, t, ms)