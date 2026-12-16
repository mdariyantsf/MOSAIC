Architecture
Design goal
MOSAIC separates curriculum content, deterministic assessment, model-based response-pattern estimation, and local progress storage. This makes it possible to inspect what each subsystem does and avoids presenting every output as if it came from a single opaque AI.
Runtime flow
app.py loads the curated lesson catalogue from data/curriculum.json.
A learner reads a concept explanation and answers fixed practice questions.
mosaic.learning.grade_quiz scores selected options against the answer key. This score is deterministic and is not produced by ML.
mosaic.mastery updates a per-concept Bayesian Knowledge Tracing (BKT) estimate from the binary quiz outcome. The learner sees the lowest estimates as practice priorities.
Optional free-text reflection is sent to mosaic.ai_engine.MosaicAI. The model combines a reference explanation and learner response into a transparent lexical feature vector and uses a depth-limited Decision Tree to estimate one of three response-pattern labels.
The notes helper compares word sets between pasted notes and concept explanations. Its overlap score is explicitly presented as lexical, not semantic.
mosaic.storage stores only quiz attempt metadata in a local JSON file under a pseudonymous learner ID.
Training and evaluation
train_model.py reads the hand-labelled CSV, creates a stratified 75/25 train/test split with seed 42, reports accuracy, macro-F1, per-class metrics and confusion matrix, then refits the deployable model on all labelled examples. mosaic.evaluation.compare_model_to_baseline evaluates the same fixed split against a simple word-overlap baseline. The small dataset and fixed split make this a reproducible engineering check, not a claim of generalisation.
Extending safely
Add curriculum content to data/curriculum.json; keep IDs unique and answer indices valid.
Add labelled examples to data/response_examples.csv only when labels are reviewed and their provenance is documented.
Re-run python train_model.py and pytest after changes.
Do not add student data to the training set without explicit informed consent, appropriate governance, and a documented evaluation protocol.
Preserve the separation between deterministic answer-key scores and uncertain ML estimates.
