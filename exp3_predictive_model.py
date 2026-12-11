"""
Experiment 3: Predictive Modeling for Student Performance
Student: Sourav Goswami (24BET10003)
Course : Educational Data Mining and Learning Analytics

Task  : predict whether a student passes (final grade G3 >= 10) or is at risk (G3 < 10).
Run   : python exp3_predictive_model.py      Output: ./outputs
"""
import os, joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, roc_curve, confusion_matrix)

OUT = "outputs"; os.makedirs(OUT, exist_ok=True)
sns.set_style("whitegrid"); SEED = 42
rng = np.random.default_rng(SEED)
log = []
def say(s=""): print(s); log.append(str(s))

# ------------------------------------------------------------------
# 1. DATASET (generated, same fields as the UCI student-performance data)
# ------------------------------------------------------------------
n = 395
ability = rng.normal(0, 1, n)
age = rng.choice([15, 16, 17, 18, 19, 20], n, p=[.2, .26, .25, .22, .05, .02])
Medu = np.clip(np.round(2.7 + .3*ability + rng.normal(0, 1, n)), 0, 4)
Fedu = np.clip(np.round(0.6*Medu + 1.1 + rng.normal(0, .9, n)), 0, 4)
studytime = np.clip(np.round(2 + .3*ability + rng.normal(0, .8, n)), 1, 4)
failures = np.clip(np.round(np.maximum(0, .55 - .45*ability + .15*(age-16) + rng.normal(0, .7, n))), 0, 3)
traveltime = rng.choice([1, 2, 3, 4], n, p=[.65, .27, .06, .02])
famrel = np.clip(np.round(rng.normal(4, .9, n)), 1, 5)
freetime = np.clip(np.round(rng.normal(3.2, 1, n)), 1, 5)
goout = np.clip(np.round(rng.normal(3.1, 1.1, n)), 1, 5)
Dalc = np.clip(np.round(1 + np.abs(rng.normal(0, .9, n)) + .1*(goout-3)), 1, 5)
Walc = np.clip(np.round(Dalc + .8 + .3*(goout-3) + rng.normal(0, .8, n)), 1, 5)
health = np.clip(np.round(rng.normal(3.5, 1.3, n)), 1, 5)
absences = np.clip(np.round(rng.gamma(1.4, 4.2, n) + .8*(age-16)), 0, 75)
school = rng.choice(["GP", "MS"], n, p=[.88, .12])
sex = rng.choice(["F", "M"], n)
address = rng.choice(["U", "R"], n, p=[.78, .22])
famsup = rng.choice(["yes", "no"], n, p=[.61, .39])
schoolsup = rng.choice(["yes", "no"], n, p=[.13, .87])
higher = np.where(rng.random(n) < 1/(1+np.exp(-(2.6 + .8*ability - .6*failures))), "yes", "no")
internet = rng.choice(["yes", "no"], n, p=[.83, .17])
romantic = rng.choice(["yes", "no"], n, p=[.33, .67])
core = 12.2 + 2.6*ability + .6*(studytime-2) - 1.1*failures - .04*absences - .25*(Walc-2.3) + .3*(Medu-2.7)
G1 = np.clip(np.round(core + rng.normal(0, 1.7, n)), 3, 19)
G2 = np.clip(np.round(.7*G1 + .3*core + rng.normal(0, 1.2, n) + .5), 0, 19)
G3 = np.clip(np.round(.15*G1 + .8*G2 + .5 + rng.normal(0, 1.3, n)), 0, 20)
drop = (rng.random(n) < .075) & (G2 < 12)          # students who left before the final exam
G3 = np.where(drop, 0, G3); absences = np.where(drop, 0, absences); G2 = np.where(drop & (rng.random(n) < .5), 0, G2)
df = pd.DataFrame(dict(school=school, sex=sex, age=age, address=address, Medu=Medu, Fedu=Fedu,
    traveltime=traveltime, studytime=studytime, failures=failures, schoolsup=schoolsup, famsup=famsup,
    higher=higher, internet=internet, romantic=romantic, famrel=famrel, freetime=freetime, goout=goout,
    Dalc=Dalc, Walc=Walc, health=health, absences=absences, G1=G1, G2=G2, G3=G3)).astype({c: int for c in
    ["age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences", "G1", "G2", "G3"]})
df["Pass"] = (df.G3 >= 10).astype(int)            # 1 = on track, 0 = at risk
df.to_csv(f"{OUT}/00_student_dataset.csv", index=False)
say("="*70); say("EXPERIMENT 3: PREDICTIVE MODELING FOR STUDENT PERFORMANCE"); say("="*70)
say(f"Students = {n}; features = {df.shape[1]-2} (+ G3 and Pass); pass = {df.Pass.sum()} ({df.Pass.mean()*100:.1f}%), at risk = {(1-df.Pass).sum()}")
say(df.describe().T[["mean", "std", "min", "max"]].round(2).to_string())

# ------------------------------------------------------------------
# 2. SPLIT: 80% train / 20% test, stratified on Pass
# ------------------------------------------------------------------
X_all = pd.get_dummies(df.drop(columns=["G3", "Pass"]), drop_first=True).astype(float)
y = df["Pass"]
Xtr_all, Xte_all, ytr, yte = train_test_split(X_all, y, test_size=.2, stratify=y, random_state=SEED)
pd.concat([Xtr_all, ytr], axis=1).to_csv(f"{OUT}/01_train_set.csv", index=False)
pd.concat([Xte_all, yte], axis=1).to_csv(f"{OUT}/01_test_set.csv", index=False)
say(f"\n[2] Train = {len(Xtr_all)} rows (pass {ytr.mean()*100:.1f}%), Test = {len(Xte_all)} rows (pass {yte.mean()*100:.1f}%)")

# ------------------------------------------------------------------
# 3. MODELS. Scenario A: all features.  Scenario B: early warning (no G1, G2)
# ------------------------------------------------------------------
cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
def build_models():
    tree = GridSearchCV(DecisionTreeClassifier(random_state=SEED),
                        {"max_depth": [2, 3, 4, 5, 6], "min_samples_leaf": [3, 5, 10, 20]}, cv=cv, scoring="f1")
    return {"Baseline (majority)": DummyClassifier(strategy="most_frequent"),
            "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=SEED)),
            "Decision Tree": tree,
            "Random Forest": RandomForestClassifier(300, min_samples_leaf=3, random_state=SEED)}
def run(scn, cols):
    Xtr, Xte = Xtr_all[cols], Xte_all[cols]; res, fitted = [], {}
    for name, m in build_models().items():
        m.fit(Xtr, ytr); p = m.predict(Xte)
        pr = m.predict_proba(Xte)[:, 1] if hasattr(m, "predict_proba") else p
        cvf = cross_val_score(m.best_estimator_ if name == "Decision Tree" else m, Xtr, ytr, cv=cv, scoring="f1").mean()
        res.append({"Scenario": scn, "Model": name, "Accuracy": accuracy_score(yte, p),
                    "Precision": precision_score(yte, p, zero_division=0), "Recall": recall_score(yte, p),
                    "F1": f1_score(yte, p), "Macro F1": f1_score(yte, p, average="macro"),
                    "At-risk F1": f1_score(yte, p, pos_label=0), "ROC AUC": roc_auc_score(yte, pr), "CV F1 (5-fold)": cvf})
        fitted[name] = m
    return pd.DataFrame(res), fitted
colsA = list(X_all.columns); colsB = [c for c in colsA if c not in ("G1", "G2")]
resA, fA = run("A: all features", colsA); resB, fB = run("B: early warning (no G1, G2)", colsB)
res = pd.concat([resA, resB]).round(3); res.to_csv(f"{OUT}/02_model_results.csv", index=False)
say("\n[3] Test-set results"); say(res.to_string(index=False))
say(f"\nBest tree parameters  A: {fA['Decision Tree'].best_params_}   B: {fB['Decision Tree'].best_params_}")
joblib.dump(fA["Random Forest"], f"{OUT}/model_random_forest_A.joblib")
joblib.dump(fB["Random Forest"], f"{OUT}/model_random_forest_B.joblib")

# ------------------------------------------------------------------
# 4. CONFUSION MATRICES (at risk = positive class for recall of at-risk)
# ------------------------------------------------------------------
rows = []
for scn, f, cols in [("A", fA, colsA), ("B", fB, colsB)]:
    for name in ["Logistic Regression", "Decision Tree", "Random Forest"]:
        tn, fp, fn, tp = confusion_matrix(yte, f[name].predict(Xte_all[cols])).ravel()   # 1 = pass
        rows.append({"Scenario": scn, "Model": name, "At risk caught": tn, "At risk missed": fp, "Pass wrongly flagged": fn, "Pass correct": tp,
                     "At-risk recall": tn/(tn+fp), "At-risk precision": tn/(tn+fn) if tn+fn else 0})
cmt = pd.DataFrame(rows).round(3); cmt.to_csv(f"{OUT}/03_confusion_matrices.csv", index=False)
say("\n[4] Confusion counts (the at-risk class is the one we most want to catch)"); say(cmt.to_string(index=False))

# ------------------------------------------------------------------
# 5. FEATURE IMPORTANCE
# ------------------------------------------------------------------
def importance(f, cols, scn):
    t = f["Decision Tree"].best_estimator_; rf = f["Random Forest"]; lr = f["Logistic Regression"][-1]
    pi = permutation_importance(rf, Xte_all[cols], yte, n_repeats=20, random_state=SEED, scoring="f1")
    return pd.DataFrame({"Tree importance": t.feature_importances_, "RF importance (MDI)": rf.feature_importances_,
                         "RF permutation (test F1 drop)": pi.importances_mean,
                         "LogReg standardised coef": lr.coef_[0]}, index=cols)
impA = importance(fA, colsA, "A").sort_values("RF importance (MDI)", ascending=False)
impB = importance(fB, colsB, "B").sort_values("RF importance (MDI)", ascending=False)
impA.round(4).to_csv(f"{OUT}/04_importance_A_all_features.csv"); impB.round(4).to_csv(f"{OUT}/04_importance_B_early_warning.csv")
say("\n[5] Top 8 features, scenario A (all features)"); say(impA.head(8).round(4).to_string())
say("\nTop 8 features, scenario B (early warning)"); say(impB.head(8).round(4).to_string())
corr = pd.concat([X_all, y], axis=1).corr()["Pass"].drop("Pass").sort_values(); corr.round(3).to_csv(f"{OUT}/05_correlation_with_pass.csv")

# ------------------------------------------------------------------
# 6. FIGURES
# ------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
sns.histplot(df.G3, bins=21, ax=ax[0], color="#34495e"); ax[0].axvline(10, color="red", ls="--"); ax[0].set_title("Final grade G3 (red = pass mark 10)")
ax[1].bar(["At risk (0)", "Pass (1)"], [(df.Pass == 0).sum(), (df.Pass == 1).sum()], color=["#e74c3c", "#2a9d8f"]); ax[1].set_title("Target classes")
plt.tight_layout(); plt.savefig(f"{OUT}/fig1_target.png", dpi=150); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for a, scn, d in zip(ax, ["A: all features", "B: early warning (no G1, G2)"], [resA, resB]):
    d2 = d[d.Model != "Baseline (majority)"].set_index("Model")[["Accuracy", "F1", "ROC AUC"]]
    d2.plot.bar(ax=a, rot=15, color=["#34495e", "#2a9d8f", "#e9c46a"]); a.set_title(scn); a.set_ylim(0, 1.18); a.legend(ncol=3, loc="upper center", fontsize=8)
plt.tight_layout(); plt.savefig(f"{OUT}/fig2_model_comparison.png", dpi=150); plt.close()

fig, ax = plt.subplots(2, 3, figsize=(12, 7))
for r, (scn, f, cols) in enumerate([("A", fA, colsA), ("B", fB, colsB)]):
    for c, name in enumerate(["Logistic Regression", "Decision Tree", "Random Forest"]):
        sns.heatmap(confusion_matrix(yte, f[name].predict(Xte_all[cols])), annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax[r, c],
                    xticklabels=["At risk", "Pass"], yticklabels=["At risk", "Pass"])
        ax[r, c].set_title(f"{name} ({scn})", fontsize=10); ax[r, c].set_xlabel("Predicted"); ax[r, c].set_ylabel("Actual")
plt.tight_layout(); plt.savefig(f"{OUT}/fig3_confusion_matrices.png", dpi=150); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for a, scn, f, cols in zip(ax, ["A: all features", "B: early warning"], [fA, fB], [colsA, colsB]):
    for name in ["Logistic Regression", "Decision Tree", "Random Forest"]:
        fp_, tp_, _ = roc_curve(yte, f[name].predict_proba(Xte_all[cols])[:, 1])
        a.plot(fp_, tp_, label=f"{name} (AUC {roc_auc_score(yte, f[name].predict_proba(Xte_all[cols])[:, 1]):.2f})")
    a.plot([0, 1], [0, 1], "k--"); a.set_title(scn); a.set_xlabel("False positive rate"); a.legend(fontsize=8)
ax[0].set_ylabel("True positive rate"); plt.tight_layout(); plt.savefig(f"{OUT}/fig4_roc.png", dpi=150); plt.close()

fig, ax = plt.subplots(1, 2, figsize=(12, 5))
for a, scn, imp in zip(ax, ["A: all features", "B: early warning (no G1, G2)"], [impA, impB]):
    t = imp.head(10)["RF importance (MDI)"][::-1]; a.barh(t.index, t.values, color="#2a9d8f"); a.set_title(f"Random Forest importance - {scn}", fontsize=10)
plt.tight_layout(); plt.savefig(f"{OUT}/fig5_feature_importance.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(7, 5))
c = impB.head(10)["LogReg standardised coef"][::-1]
ax.barh(c.index, c.values, color=["#2a9d8f" if v > 0 else "#e74c3c" for v in c.values])
ax.axvline(0, color="k"); ax.set_title("Logistic regression coefficients (B), green raises pass odds")
plt.tight_layout(); plt.savefig(f"{OUT}/fig6_logreg_coefficients.png", dpi=150); plt.close()

for scn, f, cols in [("A", fA, colsA), ("B", fB, colsB)]:
    fig, ax = plt.subplots(figsize=(13, 6))
    plot_tree(f["Decision Tree"].best_estimator_, feature_names=cols, class_names=["At risk", "Pass"], filled=True, rounded=True, fontsize=8, ax=ax)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig7_decision_tree_{scn}.png", dpi=150); plt.close()
with open(f"{OUT}/summary.txt", "w") as fh: fh.write("\n".join(log))
print("\nDone. Files saved in ./outputs")
