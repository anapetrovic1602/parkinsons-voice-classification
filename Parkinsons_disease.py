import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.dummy import DummyClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold, cross_val_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore", category=UserWarning)  # MLP convergence warnings
Path("figures").mkdir(exist_ok=True)

N_SPLITS = 5      # folds per repeat
N_REPEATS = 10    # how many times the whole cross-validation is repeated with new fold assignment

# ---------------- 1. Load data ----------------
# The two duplicated columns (pandas renames the 2nd copy to ".1") are dropped.
df = pd.read_csv("19_parkinsons_dataset.csv").drop(columns=["MDVP:Jitter.1", "MDVP:Shimmer.1"])
y = df.pop("status").to_numpy()
X = df

# ---------------- 2. Patient IDs ----------------
# This CSV has no "name" column (original UCI: phon_R01_S01_1, ...), but the rows are ordered by
# patient: 31 patients, 6 or 7 consecutive recordings each. The group sizes below were
# reconstructed from the row order (consecutive recordings of one person have very similar
# feature values and the label never changes inside a person). A boundary can be off by a row
# or so, which can only cause a tiny leak, not a systematic one.
GROUP_SIZES = [6] * 11 + [6, 6, 6, 7, 6, 7, 7, 7, 7, 7, 7, 7, 7, 6, 6] + [6] * 5
patients = np.repeat(np.arange(len(GROUP_SIZES)), GROUP_SIZES)
assert len(patients) == len(X) == 195
assert all(len(set(y[patients == p])) == 1 for p in np.unique(patients)), "label changes inside a patient"
print(f"{len(X)} recordings, {len(np.unique(patients))} patients, {X.shape[1]} features, "
      f"{100 * y.mean():.1f}% Parkinson's recordings")

# ---------------- 3. Feature ranking (descriptive only) ----------------
# Computed on the whole dataset just to look at it; it is NOT used to select features for the models.
ig = pd.Series(mutual_info_classif(X, y, random_state=42), index=X.columns).sort_values(ascending=False)
top10 = ig.head(10).index
print("\nTop 10 features by information gain:")
print(ig.head(10).round(3))

plt.figure(figsize=(8, 6))
sns.heatmap(X[top10].corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Pearson Correlation Matrix (Top 10 Features)")
plt.tight_layout()
plt.savefig("figures/correlation_matrix.png", dpi=200)
plt.show()


# ---------------- 4. Models ----------------
def fit_lda_classifier(Xs_train, y_train, Xs_test):
    """Shrinkage LDA -> 1D projection -> threshold by weighted least squares.
    Returns the decision score (>= 0 means Parkinson's)."""
    lda = LDA(solver="eigen", shrinkage="auto").fit(Xs_train, y_train)
    p_train = lda.transform(Xs_train).ravel()
    p_test = lda.transform(Xs_test).ravel()
    t = np.where(y_train == 1, 1.0, -1.0)
    # class weights so that the minority (healthy) class counts as much as the majority
    w = np.where(y_train == 1, 0.5 / np.mean(y_train == 1), 0.5 / np.mean(y_train == 0))
    A = np.c_[p_train, np.ones(len(p_train))] * np.sqrt(w)[:, None]
    v, v0 = np.linalg.lstsq(A, t * np.sqrt(w), rcond=None)[0]
    return v * p_test + v0


def fit_tree(X_train, y_train, g_train, X_test):
    """Decision tree, depth chosen by grouped CV on the training part only."""
    depths = range(1, 11)
    inner = GroupKFold(n_splits=5)
    scores = [cross_val_score(DecisionTreeClassifier(max_depth=d, class_weight="balanced", random_state=42),
                              X_train, y_train, cv=inner, groups=g_train,
                              scoring="balanced_accuracy").mean() for d in depths]
    best = depths[int(np.argmax(scores))]
    tree = DecisionTreeClassifier(max_depth=best, class_weight="balanced", random_state=42).fit(X_train, y_train)
    return tree.predict_proba(X_test)[:, 1], best


def make_mlp(name):
    if name == "MLP - Small (2,)":
        return MLPClassifier(hidden_layer_sizes=(2,), max_iter=2000, random_state=42)
    if name == "MLP - Balanced (16, 8)":
        return MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=42)
    # large network, strong L2 penalty (no early stopping: its validation split would not be grouped by patient)
    return MLPClassifier(hidden_layer_sizes=(256, 256, 256), alpha=1.0, max_iter=2000, random_state=42)


MODEL_NAMES = ["Majority class (baseline)", "Linear Classifier (LDA)", "Decision Tree",
               "MLP - Small (2,)", "MLP - Balanced (16, 8)", "MLP - Large Regularized"]

# ---------------- 5. Repeated stratified grouped cross-validation ----------------
# Every fold keeps all recordings of a patient together and keeps the healthy/Parkinson's ratio similar.
# Outlier limits and the scaler are computed on the training part of each fold only.
all_rows = []
depths_chosen = []
lda_oof_scores = None  # out-of-fold LDA scores of the first repeat, used for the plot

for rep in range(N_REPEATS):
    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=rep)
    oof_prob = {m: np.zeros(len(y)) for m in MODEL_NAMES}   # score for "Parkinson's"
    oof_pred = {m: np.zeros(len(y), dtype=int) for m in MODEL_NAMES}

    for tr, te in cv.split(X, y, patients):
        X_tr, X_te, y_tr, g_tr = X.iloc[tr], X.iloc[te], y[tr], patients[tr]

        # outliers: Tukey limits from the training part only
        Q1, Q3 = X_tr.quantile(0.25), X_tr.quantile(0.75)
        IQR = Q3 - Q1
        low, high = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
        X_tr, X_te = X_tr.clip(low, high, axis=1), X_te.clip(low, high, axis=1)

        scaler = StandardScaler().fit(X_tr)
        Xs_tr, Xs_te = scaler.transform(X_tr), scaler.transform(X_te)

        dummy = DummyClassifier(strategy="most_frequent").fit(Xs_tr, y_tr)
        oof_pred["Majority class (baseline)"][te] = dummy.predict(Xs_te)
        oof_prob["Majority class (baseline)"][te] = dummy.predict(Xs_te)

        s = fit_lda_classifier(Xs_tr, y_tr, Xs_te)
        oof_prob["Linear Classifier (LDA)"][te] = s
        oof_pred["Linear Classifier (LDA)"][te] = (s >= 0).astype(int)

        p, d = fit_tree(X_tr, y_tr, g_tr, X_te)
        depths_chosen.append(d)
        oof_prob["Decision Tree"][te] = p
        oof_pred["Decision Tree"][te] = (p >= 0.5).astype(int)

        for name in MODEL_NAMES[3:]:
            p = make_mlp(name).fit(Xs_tr, y_tr).predict_proba(Xs_te)[:, 1]
            oof_prob[name][te] = p
            oof_pred[name][te] = (p >= 0.5).astype(int)

    if rep == 0:
        lda_oof_scores = oof_prob["Linear Classifier (LDA)"].copy()

    for name in MODEL_NAMES:
        yp = oof_pred[name]
        all_rows.append({
            "Model": name, "repeat": rep,
            "Accuracy (%)": 100 * accuracy_score(y, yp),
            "Balanced accuracy (%)": 100 * balanced_accuracy_score(y, yp),
            "Precision (%)": 100 * precision_score(y, yp, zero_division=0),
            "Sensitivity (%)": 100 * recall_score(y, yp),
            "Specificity (%)": 100 * recall_score(y, yp, pos_label=0),
            "ROC AUC": roc_auc_score(y, oof_prob[name]),
        })
    print(f"repeat {rep + 1}/{N_REPEATS} done")

# ---------------- 6. Results ----------------
raw = pd.DataFrame(all_rows)
cols = ["Accuracy (%)", "Balanced accuracy (%)", "Precision (%)", "Sensitivity (%)", "Specificity (%)", "ROC AUC"]
mean, std = raw.groupby("Model")[cols].mean(), raw.groupby("Model")[cols].std()
summary = mean.map(lambda v: f"{v:.2f}").astype(str) + " ± " + std.map(lambda v: f"{v:.2f}").astype(str)
summary = summary.loc[MODEL_NAMES]

print(f"\n{N_REPEATS} x {N_SPLITS}-fold patient-grouped CV (mean ± std over repeats):")
print(summary.to_string())
print("\nDecision tree depths chosen in the inner CV:",
      {int(k): int(v) for k, v in pd.Series(depths_chosen).value_counts().sort_index().items()})

# plot: LDA out-of-fold scores (repeat 0)
plt.figure(figsize=(8, 4.5))
for cls, color, label in [(0, "green", "Healthy (0)"), (1, "red", "Parkinson's (1)")]:
    sns.histplot(lda_oof_scores[y == cls], color=color, label=label, kde=True, stat="density", alpha=0.5)
plt.axvline(0, color="black", linestyle="--", linewidth=2, label="Decision threshold")
plt.title("Linear Classifier on 1D LDA Projection (out-of-fold scores)")
plt.xlabel("LDA score (>= 0 means Parkinson's)")
plt.legend()
plt.tight_layout()
plt.savefig("figures/lda_separability.png", dpi=200)
plt.show()

# plot: balanced accuracy with std
plot_df = mean.loc[MODEL_NAMES, ["Balanced accuracy (%)"]].copy()
plot_df["std"] = std.loc[MODEL_NAMES, "Balanced accuracy (%)"]
plot_df = plot_df.reset_index().sort_values("Balanced accuracy (%)", ascending=False)
plt.figure(figsize=(9, 4.5))
sns.barplot(data=plot_df, x="Balanced accuracy (%)", y="Model", hue="Model", palette="viridis", legend=False)
plt.errorbar(plot_df["Balanced accuracy (%)"], range(len(plot_df)), xerr=plot_df["std"],
             fmt="none", ecolor="black", capsize=3)
plt.axvline(50, color="gray", linestyle="--")
plt.xlim(0, 105)
for i, (val, sd) in enumerate(zip(plot_df["Balanced accuracy (%)"], plot_df["std"])):
    plt.text(val + sd + 1.5, i, f"{val:.1f}%", va="center")
plt.title("Balanced Accuracy Across Models (grouped CV, dashed = chance level)")
plt.tight_layout()
plt.savefig("figures/model_comparison.png", dpi=200)
plt.show()