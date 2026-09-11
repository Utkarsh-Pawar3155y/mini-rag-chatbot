import json
with open("evaluation_results_phase8b.json", "r") as f:
    data = json.load(f)

print("=== Q001-Q003 ===")
for q in data["per_question_results"][:3]:
    print(q["id"] + ": status=" + q["actual_status"] + " recall@1=" + str(q["recall_at_1"]) + " recall@5=" + str(q["recall_at_5"]) + " first_relevant=" + str(q["first_relevant_rank"]) + " candidates=" + str(q["retrieved_candidates_count"]))

print("")
print("=== Q044-Q050 (unanswerable) ===")
targets = ["Q044","Q045","Q046","Q047","Q048","Q049","Q050"]
for q in data["per_question_results"]:
    if q["id"] in targets:
        print(q["id"] + ": expected=" + q["expected_status"] + " actual=" + q["actual_status"] + " candidates=" + str(q["retrieved_candidates_count"]))
