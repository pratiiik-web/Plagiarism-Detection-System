import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from core.detector import detect_pairwise, detect_against_corpus

suspect = """
Machine learning models can identify patterns in large datasets without being
explicitly programmed for every rule. This ability to learn from data is what
separates it from traditional software. The stock market crashed yesterday
due to unexpected inflation reports.
"""

source_exact_copy = """
Machine learning models can identify patterns in large datasets without being
explicitly programmed for every rule.
"""

source_paraphrased = """
An ML system can spot recurring patterns within massive collections of data,
all without needing hand-coded instructions for each individual case.
"""

unrelated = """
The recipe calls for two cups of flour, a teaspoon of salt, and fresh basil
leaves chopped finely before baking at 400 degrees.
"""

print("=== TEST 1: Exact copy pairwise ===")
report = detect_pairwise(suspect, source_exact_copy, "Exact Source")
print(f"Overall score: {report.overall_score:.2%}")
for m in report.matches:
    print(f"  [{'MATCH' if m.is_match else '-----'}] fused={m.fused_score:.2f} sem={m.semantic_score:.2f} exact={m.exact_score:.2f}")
    print(f"    suspect: {m.suspect_sentence[:70]}")
    print(f"    matched: {m.matched_sentence[:70]}")

print("\n=== TEST 2: Paraphrased corpus (should catch via semantic layer) ===")
report = detect_against_corpus(suspect, {"Paraphrase Source": source_paraphrased, "Unrelated": unrelated})
print(f"Overall score: {report.overall_score:.2%}")
for m in report.matches:
    print(f"  [{'MATCH' if m.is_match else '-----'}] fused={m.fused_score:.2f} sem={m.semantic_score:.2f} exact={m.exact_score:.2f} source={m.source_name}")
    print(f"    suspect: {m.suspect_sentence[:70]}")
    print(f"    matched: {m.matched_sentence[:70]}")

print("\n=== TEST 3: Fully unrelated (should score ~0) ===")
report = detect_pairwise(suspect, unrelated, "Unrelated")
print(f"Overall score: {report.overall_score:.2%}")
