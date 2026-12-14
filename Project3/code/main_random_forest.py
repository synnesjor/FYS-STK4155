import numpy as np
import matplotlib.pyplot as plt
# import os
import h5py
import time
from sklearn.model_selection import train_test_split
from multiprocessing import Pool
from itertools import product
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.metrics import f1_score, precision_score, recall_score

SEED = 2026
cores_value = 1 #define how many cores to run the parallelisation on
n_split = 3 #define the number of splits for the k-fold cross-validation

#Decide whether to run the cross validation or not, and whether to run in parallel
cross_validation_parallel = False
cross_validation_standard = False


#Loading the data
print("Loading data...")
with h5py.File("../data/Galaxy10_DECals.h5", "r") as f:
    images = f["images"][:]
    labels = f["ans"][:]
print("Images shape:", images.shape)
print("Labels shape:", labels.shape)
print("Data loaded!")
print(type(images[0][0][0][0]))


# Split into train and test
train_idx, test_idx = train_test_split(np.arange(labels.shape[0]), test_size=0.2, random_state = SEED)
train_images, train_labels, test_images, test_labels = images[train_idx], labels[train_idx], images[test_idx], labels[test_idx]


# Functions needed for the decision trees, from Mortens algorithms
# These functions are used for the splitting of the data in the nodes of the decision tree. Our default would be the gini index, 
# but it is possible to use entropy or mse_impurity also.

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
    """
    One node in the decision tree
    """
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
    LLM tag: Claude helped debugging when we added variables for the k-fold cross validation.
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
            return y.mean()                        
        counts = [np.sum(y == c) for c in self.classes_]
        return self.classes_[int(np.argmax(counts))]     # majority vote

    def _best_split(self, X, y):
        n, p = X.shape
        features = np.arange(p)
        if self.max_features is not None and self.max_features < p:
            features = self.rng.permutation(p)         
        parent = self._impurity(y)
        best_gain, best_j, best_t = -np.inf, None, None  
        for rank, j in enumerate(features):
            if (self.max_features is not None and rank >= self.max_features
                    and best_j is not None):
                break                                   
            xs = X[:, j]
            uniq = np.unique(xs)
            if len(uniq) < 2:
                continue
            for t in (uniq[:-1] + uniq[1:]) / 2.0:    
                mask = xs <= t
                nl, nr = mask.sum(), n - mask.sum()
                if nl < self.min_samples_leaf or nr < self.min_samples_leaf:
                    continue
                child = (nl / n) * self._impurity(y[mask]) + (nr / n) * self._impurity(y[~mask])
                gain = parent - child                 
                if gain > best_gain + 1e-12:
                    best_gain, best_j, best_t = gain, j, t
        return best_gain, best_j, best_t

    def _build(self, X, y, depth):
        node = Node(self._leaf_value(y), len(y))
        if (depth >= self.max_depth or len(y) < self.min_samples_split
                or len(np.unique(y)) == 1):
            return node
        gain, j, t = self._best_split(X, y)
        if j is None:                                    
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



BLUE, RED, YELLOW, GREY, GREEN = "#004488", "#BB5566", "#DDAA33", "#777777", "#228833"
SEED = 2026
plt.rcParams.update({"font.size": 10, "axes.spines.top": True, "axes.spines.right": True})


class BaggingClassifier:
    """
    Bootstrap aggregation of unpruned trees.
    LLM tag: Claude helped debugging when we added variables for the k-fold cross validation.
    """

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



class RandomForestClassifier(BaggingClassifier):
    """
    Bagging plus a random subset of m features at every split.
    LLM tag: Claude helped debugging when we added variables for the k-fold cross validation.
    """

    def __init__(self, n_estimators = 100, max_depth = None, min_samples_split = 2, max_features = "sqrt", min_samples_leaf = 1,
                 rng = None):
        super().__init__(n_estimators, max_depth, min_samples_split, None, min_samples_leaf, rng)
        self._mf = max_features

    def fit(self, X, y):
        p = np.asarray(X).shape[1]
        self.max_features = int(np.sqrt(p)) if self._mf == "sqrt" else self._mf
        return super().fit(X, y)  


def preprocess(imgs, size = 64):
    """
    This function changes the resolution from the original 256 x 256 pixels to a chosen resolution. The resolution must be a number 256 can be divided by. 
    LLM TAG: ChatGPT wrote this snippet We chose the resolution, implemented, and tested it. 
    """
    N, H, W, C = imgs.shape
    f = H // size                                  
    small = imgs.reshape(N, size, f, size, f, C).mean(axis=(2, 4))   
    return small.reshape(N, -1) / 255.0            

#Generate preprocessed images
X_train = preprocess(train_images, size = 64)         # 64*64*3 = 12288 features
X_test  = preprocess(test_images,  size = 64)
print(X_train.shape, X_test.shape)


#For the k-fold cross-validation, choose a subset of the training images, considering time restraints. (The model is still trained on the full set.)
rng = np.random.default_rng(2026)
sub = rng.choice(len(X_train), 8000, replace=False)
X_tr, y_tr = X_train[sub], train_labels[sub]




def cross_validate_decision_tree(X, y, depth, leaf, trees, n_splits, min_split):
    """
    This function performes a stratified k-fold cross validation for the parameters max_depth, min_samples split,
    min_samples_leaf, and n_estimators. The mean accuracy and standard error is rturned. 
    """

    folds = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=2026)

   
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

        fold_scores_val.append(acc_val)
        print(f"Fold {n}, validation score appended")

    return np.mean(fold_scores_val), np.std(fold_scores_val, ddof=1) / np.sqrt(n_splits)



#-----------------------------------------------------------------------------------------------------------------------------------
#define the intervals to run the stratified k-fold cross validation over
# min_split_values = [2, 20]
# leaves = [5, 10, 15]
# depths = [2, 5, 8]
# trees = [50, 100, 150]

# min_split_values = [2, 5, 20, 50]
# leaves = [5, 15, 20]
# depths = [2, 8, 10, 15]
# trees = [150, 200, 250]

min_split_values = [50] #this is mostly used as a test, as it is a quicker way to test if our implementations are correct.
leaves = [1,2]
depths = [1,2]
trees = [1,2]
#-----------------------------------------------------------------------------------------------------------------------------------

results = []


if cross_validation_parallel:
    def run_combination(args):
        """
        This function runs the cross validation algortithm in cross_validation_tree, and takes the time.
        
        LLM tag: This snippet was written by ChatGPT, we implemented and tested it.
        """
        X, y, leaf, dep, tree, n_splits, min_split = args
        t0 = time.time()
        print("run_combination arr started")
        arr = cross_validate_decision_tree(X, y, leaf, dep, tree, n_splits, min_split)
        print("run_combination arr ended")
        elapsed = time.time() - t0

        return leaf, dep, tree, min_split, arr, elapsed


    def select_parameters(X, y, depths, leaves, trees, n_split, min_split_vals):
        """
        This function runs the k-fold cross validation in parallell, using pool. It makes all the combinations of the various 
        hyperparameter values we want to test, and runs the validaiton. 
        
        LLM tag: The sceleton for this code was written independently; ChatGPT helped with debugging, helped 
        implement the run_combinations function, and helped getting the correct parameters out.
        """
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


    select_parameters(X_tr, y_tr, depths, leaves, trees, n_split, min_split_values)

if cross_validation_standard:
    """
    This function runs the standard (not in parallell) k-fold cosss validation. We use it to tune the best hyperparameters. 
    """
    best_parameters = None
    best_accuracy = 0 
    save_parameters = []
    save_accuracy = []
    n_splits = n_split
    
    # the actual search
    for depth in depths:
        for leaf in leaves:
            for tree in trees:
                for min_split in min_split_values:
                    print(f"For depth: {depth}, leaf: {leaf}, trees: {tree}, min_split: {min_split}:")
                    t0 = time.time()
                    cv_mean, cv_sd = cross_validate_decision_tree(X_tr, y_tr, depth, leaf, tree, n_splits, min_split)
                    print(f"Values: mean={cv_mean:.4f}", f"SD={cv_sd:.4f}", f"time: ({round(time.time()-t0)} s)")
                    save_parameters.append((depth, leaf, tree, min_split))
                    save_accuracy.append(cv_mean)
                    if cv_mean > best_accuracy:
                        best_parameters = (depth, leaf, tree, min_split)
                        best_accuracy = cv_mean
                        threshold = cv_mean - cv_sd # Minus, since we want higher values
                
    
    # retrieving the acquired results
    save_accuracy = np.array(save_accuracy)
    within_one_sd = save_accuracy >= threshold
    eligible_indices = np.where(within_one_sd)[0]

    eligible_parameters = [save_parameters[i] for i in eligible_indices]

    print("Overall eligible parameters:")
    for i in eligible_indices:
        print(f"Eligible parameter: {save_parameters[i]} " f"with accuracy {save_accuracy[i]:.4f} ")

    print(f"Best depth: {best_parameters[0]}; Best leaf: {best_parameters[1]}; Best number of trees: {best_parameters[2]}; Best minimum split: {best_parameters[3]}")



#Train the full Random Forest model. Here, we use the full training set. 
full = RandomForestClassifier(max_depth = 15, min_samples_split = 20, min_samples_leaf = 2, n_estimators = 1, rng = rng) #use this when training the model
# full = RandomForestClassifier(max_depth = 5, min_samples_split = 5, min_samples_leaf = 2, n_estimators = 1, rng = rng) #for testing that code runs

#Fit the model to the training data
print("fitting")
full.fit(X_train, train_labels)

#Predict the test data
print("predicting")
y_pred_max = full.predict(X_test)

print(y_pred_max)
print(np.shape(y_pred_max))


#-----------------------------------------------------------------------------------------------------------------------------------------------
#Plot the confusion matrix
print("Making confusion matrix")

names = ["Disturbed", "Merging", "Round Smooth", "In-between Round Smooth",
         "Cigar Shaped Smooth", "Barred Spiral", "Unbarred Tight Spiral",
         "Unbarred Loose Spiral", "Edge-on without Bulge", "Edge-on with Bulge"]

classes = np.arange(10)

cm = confusion_matrix(test_labels, y_pred_max, labels=classes, normalize="true")

fig, ax = plt.subplots(figsize=(8, 7))
displayed_cm = ConfusionMatrixDisplay(cm, display_labels=names)
displayed_cm.plot(ax=ax, cmap="Blues", values_format=".2f", colorbar=False)

# Change size of numeric values inside matrix cells. ChatGPT helped with this snippet. 
for text in displayed_cm.text_.ravel():
    text.set_fontsize(12)  # choose your desired size

plt.setp(ax.get_xticklabels(), rotation=45, ha="right")
ax.tick_params(axis="both", labelsize=13)
ax.set_ylabel("True label", fontsize = 13)
ax.set_xlabel("Predicted label", fontsize = 13)
fig.tight_layout()
# fig.savefig(f"test_confusion_matrix_random_forest_with_prec_and_everything_single_decision_tree.pdf")
plt.show()
#-----------------------------------------------------------------------------------------------------------------------------------------------


# Calculate values to quantify model: test accuracy, balanced accuracy, standard deviation, standard error.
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
# Plot the ROC-curves

y_pred = full.predict(X_test)
probs = full.predict_proba(X_test)

precision_nan = precision_score(test_labels, y_pred, average = "weighted", zero_division = np.nan)
precision_nan_per_class = precision_score(test_labels, y_pred, average = None, zero_division = np.nan)
precision = precision_score(test_labels, y_pred, average = "weighted", zero_division = "warn")
precision_per_class = precision_score(test_labels, y_pred, average = None, zero_division = "warn")
recall = recall_score(test_labels, y_pred, average = "weighted")
f1 = f1_score(test_labels, y_pred, average = "weighted")
f1_per_class = f1_score(test_labels, y_pred, average = None)

#print values to quantify model
print("precision_nan is", precision_nan)
print("precision_nan per class is", precision_nan_per_class)
print("precision is", precision)
print("precision per class is is", precision_per_class)
print("recall is", recall)
print("f1 is", f1)
print("f1 per class is", f1_per_class)
print("shape probs", np.shape(probs))
print("Prediction shape:", y_pred.shape)
print("Probability shape:", probs.shape)



def count_nodes(node):
    """Returns (total nodes, leaves) below this node."""
    if node is None:
        return 0, 0
    left, right = getattr(node, "left", None), getattr(node, "right", None)
    if left is None and right is None:          # leaf
        return 1, 1
    nl, ll = count_nodes(left)
    nr, lr = count_nodes(right)
    return 1 + nl + nr, ll + lr

# Your forest: adapt "trees" and "root" to your attribute names
totals = [count_nodes(tree.root) for tree in forest.trees]
n_nodes  = sum(t[0] for t in totals)
n_leaves = sum(t[1] for t in totals)
print("nodes:", n_nodes, " leaves:", n_leaves,
      " mean nodes per tree:", n_nodes / len(totals))

# Single tree:
print(count_nodes(single_tree.root))




correct = (y_pred_max == test_labels).astype(float)
classes = np.arange(10)

fig, axes = plt.subplots(2, 5, figsize=(16, 8), sharex=True, sharey=True)
for k, ax in zip(classes, axes.ravel()):
    y_true_k = (test_labels == k)                       
    fpr, tpr, _ = roc_curve(y_true_k, probs[:, k])
    auc_k = roc_auc_score(y_true_k, probs[:, k])
    
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color="#9a9a96")  
    ax.plot(fpr, tpr, lw=2, color="#2a78d6")
    ax.set_title(f"{names[k]}\nAUC = {auc_k:.2f}", fontsize=16)
    ax.set_aspect("equal")
    ax.tick_params(axis="both", labelsize=14)

for ax in axes[1]:
    ax.set_xlabel("false positive rate", fontsize = 16)
for ax in axes[:, 0]:
    ax.set_ylabel("true positive rate",fontsize = 16)
fig.tight_layout()
# fig.savefig(f"test_roc_random_forest_with_prec_and_everything_single_decision_tree.pdf")
plt.show()

print(f"macro-average AUC: {roc_auc_score(test_labels, probs, multi_class='ovr', average='macro'):.3f}")

#------------------------------------------------------------------------------------------------------------
