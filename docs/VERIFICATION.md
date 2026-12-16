Verification record — MOSAIC 1.0.0
Verification performed in the build environment on 15 December 2026.
Passed
Python bytecode compilation: python -m compileall -q app.py train_model.py mosaic tests
Automated tests: pytest -q — 10 passed.
Model training: python train_model.py completed and wrote data/evaluation_report.json.
Curriculum JSON schema and unique IDs validated at load time.
Quiz scoring, local progress round-trip, invalid learner-ID rejection, short-answer handling, and BKT probability updates covered by tests.
Model evaluation result
Curated labelled reference/response examples: 72.
Stratified held-out test set: 18 examples (seed 42).
Decision Tree: accuracy 44.4%, macro-F1 0.442.
Lexical baseline: accuracy 38.9%, macro-F1 0.371.
The improvement is modest and the test set is very small. These figures are not evidence of educational validity or reliable real-world diagnosis. The response classifier should be treated as experimental. BKT parameters are illustrative defaults and have not been calibrated on learner data.
Not verified in this environment
The Streamlit package was not installed in the build environment, and network access prevented installing it. The app passed Python syntax compilation, but a live browser/UI launch and hosted deployment were not verified here. Install dependencies using pip install -r requirements.txt, then run streamlit run app.py on the target machine before recording the demo.
Compatibility note
The automated logic tests ran with Python 3.13.5, scikit-learn 1.8.0, NumPy 2.3.5, pandas 2.2.3, and Plotly 6.5.2. requirements.txt declares compatible version ranges rather than these exact build-environment versions.
