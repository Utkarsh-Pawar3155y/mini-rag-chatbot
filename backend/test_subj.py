import re

QUERY_SUBJECT_WORDS = {
    "gym": ["gym", "fitness", "workout"],
    "meal": ["meal", "meals", "food", "cafeteria", "canteen", "lunch"],
    "meals": ["meal", "meals", "food", "cafeteria", "canteen", "lunch"],
    "referral": ["referral", "referrer"],
    "stock": ["stock", "stocks", "esop", "equity", "shares", "share options"],
    "esop": ["esop", "stock", "equity", "shares"],
    "electricity": ["electricity", "power bill", "electric bill", "power allowance"],
    "car": ["car", "vehicle", "automobile", "company car"],
    "increment": ["increment", "hike", "appraisal percentage", "salary percentage"],
    "bonus": ["bonus", "performance bonus", "variable pay", "referral bonus"]
}

def check_subject_alignment(query, text):
    raw_q_words = re.findall(r"\b[a-zA-Z0-9_\-\$]+\b", query.lower())
    subjects_in_query = []
    for w in raw_q_words:
        if w in QUERY_SUBJECT_WORDS:
            subjects_in_query.append(w)
            
    if not subjects_in_query:
        return True # General query without specific unique subject
        
    text_lower = text.lower()
    for s in subjects_in_query:
        allowed_terms = QUERY_SUBJECT_WORDS[s]
        if any(term in text_lower for term in allowed_terms):
            return True
    return False

test_queries = [
    ("Does the company provide a gym membership discount?", "Second or subsequent deviation from attire"),
    ("What is the company work-from-home electricity allowance?", "The calculation of daily travel allowance will be done"),
    ("Does the company provide free meals?", "Employees can choose any of the flexible work options"),
    ("How many days of Earned Leave do employees get?", "18 working days per year w.e.f. 1st July 2026"),
    ("What are the WFH rules?", "Telecommuting is allowed for maximum 2 days per week")
]

for q, text in test_queries:
    aligned = check_subject_alignment(q, text)
    print(f"Aligned: {str(aligned):5s} | Q: {q}")
