#!/usr/bin/env python3
"""
One-time helper: convert models/classifier.joblib into app_data/classifier.json.

Run it once on the computer where the classifier was trained (it needs
scikit-learn and joblib), from the project root:

    python scripts/export_classifier.py

The JSON file holds only numbers, so the deployed web app can run the
classifier with NumPy and does not need the same scikit-learn version.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from src.classifier import QueryComplexityClassifier  # noqa: E402

src_path = os.path.join(ROOT, "models", "classifier.joblib")
dst_path = os.path.join(ROOT, "app_data", "classifier.json")

clf = QueryComplexityClassifier()
clf.load(src_path)
clf.export_json(dst_path)

# Sanity check: JSON version must give the same answers as the original.
check = QueryComplexityClassifier()
check.load_json(dst_path)
samples = [
    "Who wrote Hamlet?",
    "What is the capital city of the country where the Eiffel Tower is located?",
    "Were Scott Derrickson and Ed Wood of the same nationality?",
    "Which band released more albums, Oasis or Blur, and when did each form?",
]
mismatch = 0
for q in samples:
    a, b = clf.predict(q), check.predict(q)
    print(f"{a:10s} {b:10s} {q}")
    mismatch += a != b
print("OK - JSON classifier matches the original." if mismatch == 0 else f"WARNING: {mismatch} mismatches")
