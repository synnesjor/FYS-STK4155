import numpy as np
import matplotlib.pyplot as plt
# import os
import h5py
from multiprocessing import Pool
from sklearn.model_selection import train_test_split
import time
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, balanced_accuracy_score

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

train_idx, test_idx = train_test_split(np.arange(labels.shape[0]), test_size=0.2, random_state = SEED)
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
                 min_samples_split = 2, min_samples_leaf=1, max_features=None,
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
plt.rcParams.update({"font.size": 10, "axes.spines.top": True, "axes.spines.right": True})


class BaggingClassifier:
    """Bootstrap aggregation of unpruned trees, with out-of-bag scoring."""

    def __init__(self, n_estimators=100, max_depth=None, min_samples_split = 2, max_features=None, min_samples_leaf=1,
                 rng=None):
        self.n_estimators, self.max_depth = n_estimators, max_depth
        self.min_samples_split = min_samples_split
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

    # def oob_score(self, X, y):
    #     """Eq. (7.17): each point is scored by the trees that never saw it.
    #     X, y must be the training rows in their original order."""
    #     X, y = np.asarray(X, dtype=float), np.asarray(y)
    #     tally = np.zeros((len(y), len(self.classes_)))
    #     for tree, oob in zip(self.trees_, self.oob_):
    #         if len(oob) == 0:
    #             continue
    #         pred = tree.predict(X[oob])
    #         for k, c in enumerate(self.classes_):
    #             tally[oob[pred == c], k] += 1
    #     seen = tally.sum(axis=1) > 0
    #     self.oob_coverage_ = seen.mean()                # fraction of rows with a vote
    #     vote = self.classes_[np.argmax(tally[seen], axis=1)]
    #     return np.mean(vote == y[seen])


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

cores_value = 60

min_split_values = [2, 20]
leaves = [5, 10, 15]
depths = [2, 5, 8]
trees = [50, 100, 150]

# min_split_values = [2, 5, 20, 50]
# leaves = [5, 15, 20]
# depths = [2, 8, 10, 15]
# trees = [150, 200, 250]

# min_split_values = [50]
# leaves = [1,2]
# depths = [1,2]
# trees = [1,2]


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

def select(X, y, depths, leaves, trees, n_split, min_split_vals):
    print("selected started")
    save_accuracy = []
    save_parameters = []
    best_sd = []
    best_parameters = None
    best_accuracy = 0


    print("making combinations started")
    combinations = [(X, y, leaf, dep, tree, n_split, min_split)for leaf, dep, tree, min_split in product(depths, leaves, trees, min_split_vals)]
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

    # return best_parameters, best_accuracy, eligible_parameters

# select(X_tr, y_tr, depths, leaves, trees, n_split, min_split_values)


full = RandomForestClassifier(max_depth = 15, min_samples_split = 20, min_samples_leaf = 2, n_estimators = 1, rng = rng)
# full = RandomForestClassifier(max_depth = 1, min_samples_split = 1, min_samples_leaf = 1, n_estimators = 2, rng = rng)

print("fitting")
full.fit(X_train, train_labels)

print("predicting")
y_pred_max = full.predict(X_test)

print(y_pred_max)
print(np.shape(y_pred_max))

names = ["Disturbed", "Merging", "Round Smooth", "In-between Round Smooth",
         "Cigar Shaped Smooth", "Barred Spiral", "Unbarred Tight Spiral",
         "Unbarred Loose Spiral", "Edge-on without Bulge", "Edge-on with Bulge"]

classes = np.arange(10)

print("making confusion matrix")
cm = confusion_matrix(test_labels, y_pred_max, labels=classes, normalize="true")
print("cm", cm)

print("plotting confusion mattix")
fig, ax = plt.subplots(figsize=(8, 7))
displayed_cm = ConfusionMatrixDisplay(cm, display_labels=names)
displayed_cm.plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=False)

# Change size of numeric values inside matrix cells
for text in displayed_cm.text_.ravel():
    text.set_fontsize(12)  # choose your desired size


plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
#ax.set_title(f"FFNN {architecture}, $\\gamma$={gamma}, $\\lambda$={lam}")
ax.tick_params(axis="both", labelsize=13)
ax.set_ylabel("True label", fontsize = 13)
ax.set_xlabel("Predicted label", fontsize = 13)
fig.tight_layout()
fig.savefig(f"test_confusion_matrix_random_forest_with_prec_and_everything_single_decision_tree.pdf")
# plt.show()

correct = (y_pred_max == test_labels).astype(float)

test_accuracy = np.mean(correct)
test_balanced_accuracy = balanced_accuracy_score(test_labels, y_pred_max)

# Spread of individual correct/incorrect outcomes
accuracy_sd = np.std(correct, ddof=1)

# Uncertainty / standard error of the accuracy estimate
accuracy_se = accuracy_sd / np.sqrt(len(correct))

print(f"Test accuracy: {test_accuracy:.4f} ({100 * test_accuracy:.2f}%)")
print(f"Accuracy SD: {accuracy_sd:.4f}")
print(f"Accuracy standard error: {accuracy_se:.4f} ({100 * accuracy_se:.2f}%)")
print(f"Test balanced accuracy: {test_balanced_accuracy:.4f}")


#-------------------------------------------------------------------------------------------------


from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.metrics import f1_score, precision_score, recall_score


y_pred = full.predict(X_test)
# predicted probability for each class, shape (n_test, 10)
probs = full.predict_proba(X_test)

precision_nan = precision_score(test_labels, y_pred, average = "weighted", zero_division = np.nan)
precision = precision_score(test_labels, y_pred, average = "weighted", zero_division = "warn")
recall = recall_score(test_labels, y_pred, average = "weighted")
f1 = f1_score(test_labels, y_pred, average = "weighted")

print("precision_nan is", precision_nan)
print("precision is", precision)
print("recall is", recall)
print("f1 is", f1)


print("shape probs", np.shape(probs))
# for each in probs:
#     print(each)
print("Prediction shape:", y_pred.shape)
print("Probability shape:", probs.shape)


correct = (y_pred_max == test_labels).astype(float)
test_accuracy = np.mean(correct)
test_balanced_accuracy = balanced_accuracy_score(test_labels, y_pred_max)

#Standard deviation
accuracy_sd = np.std(correct, ddof=1)

#Standard error
accuracy_se = accuracy_sd / np.sqrt(len(correct))

print(f"Test accuracy: {test_accuracy:.4f} ({100 * test_accuracy:.2f}%)")
print(f"Accuracy SD: {accuracy_sd:.4f}")
print(f"Accuracy standard error: {accuracy_se:.4f} ({100 * accuracy_se:.2f}%)")
print(f"Test balanced accuracy: {test_balanced_accuracy:.4f}")


classes = np.arange(10)

fig, axes = plt.subplots(2, 5, figsize=(16, 8), sharex=True, sharey=True)
for k, ax in zip(classes, axes.ravel()):
    y_true_k = (test_labels == k)                         # this class vs all others
    fpr, tpr, _ = roc_curve(y_true_k, probs[:, k])
    auc_k = roc_auc_score(y_true_k, probs[:, k])
    
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color="#9a9a96")   # random guessing
    ax.plot(fpr, tpr, lw=2, color="#2a78d6")
    ax.set_title(f"{names[k]}\nAUC = {auc_k:.2f}", fontsize=16)
    ax.set_aspect("equal")
    ax.tick_params(axis="both", labelsize=14)

for ax in axes[1]:
    ax.set_xlabel("false positive rate", fontsize = 16)
for ax in axes[:, 0]:
    ax.set_ylabel("true positive rate",fontsize = 16)
#fig.suptitle(f"One-vs-rest ROC curves, FFNN {architecture}, $\\gamma$={gamma}, $\\lambda$={lam}")
fig.tight_layout()
fig.savefig(f"test_roc_random_forest_with_prec_and_everything_single_decision_tree.pdf")
# plt.show()

# one summary number for the report
print(f"macro-average AUC: {roc_auc_score(test_labels, probs, multi_class='ovr', average='macro'):.3f}")

print("riktig")

#------------------------------------------------------------------------------------------------------------
