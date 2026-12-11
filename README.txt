Experiment 3 - Predictive Modeling for Student Performance
Sourav Goswami | 24BET10003

Run:  pip install numpy pandas matplotlib seaborn scikit-learn joblib
      python exp3_predictive_model.py     (results appear in ./outputs)

Task: classify students as On-track (G3 >= 10) or At-risk (G3 < 10).
Dataset: 395 generated students with the UCI student-performance fields (seed 42).
Split: 80% train (316) / 20% test (79), stratified on the target.
Models: Logistic Regression, Decision Tree (depth tuned by 5-fold CV), Random Forest, majority-class baseline.
Scenario A uses all features (including G1, G2). Scenario B is an early-warning model without G1 and G2.

outputs/: 00 dataset | 01 train and test sets | 02 model results | 03 confusion matrices
          04 feature importance (A and B) | 05 correlation with Pass | fig1-fig7 | summary.txt
          model_random_forest_A/B.joblib (saved models)
