import time
import requests
from concurrent.futures import ThreadPoolExecutor, as_completed

try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

# 1. Configuration
API_BASE = "https://mini-rag-chatbot-production-609b929b.up.railway.app"
# Or use "http://localhost:8080" if testing against a local backend
CONCURRENT_USERS = 15

# 15 Twisted, Scenario-Based Questions covering all 4 company policies
QUESTIONS = [
    # 1. Working Hours & Late Arrival (General Service Conditions)
    "If I arrive at the office after 10:45 AM on a Monday morning, can I still mark full day attendance if I stay late in the evening?",

    # 2. Marriage Leave Limitations (Leave Entitlement Policy)
    "I am getting married next month, can I take marriage leave a second time if I already took it once earlier in my career, and what proof is required?",

    # 3. Sick Leave Roll-over (Leave Entitlement Policy)
    "If I don't use any of my sick leave during this current leave cycle, does the balance accumulate and roll over to next year or will it lapse?",

    # 4. Notice Period Leave Restriction (Leave Entitlement Policy)
    "I have submitted my resignation letter and I am currently serving my 2-month notice period, can I exhaust my remaining 20 days of Earned Leave during this time?",

    # 5. Paternity Leave Childbirth Attachment (Leave Entitlement Policy)
    "My wife just gave birth on a Saturday, how many paid days off do I get as a male employee and can I attach them to the day of childbirth?",

    # 6. Bereavement Leave Coverage (Leave Entitlement Policy)
    "Does the company grant paid bereavement leave in the event of the death of an immediate family member?",

    # 7. Annual Leave Advance Notice (Leave Operating Procedure)
    "If I am planning a summer vacation and need to take annual leave, how many days in advance am I required to submit the application to my reporting manager?",

    # 8. Group Travel Bill Submission (Domestic Travel & Business Expenses)
    "When our entire project team travels together for an official client visit and dines together, who is responsible for paying and filing the expense report?",

    # 9. Travel Expense Claim Deadline (Domestic & Overseas Travel Policy)
    "I returned from an official domestic business tour last Tuesday, what is the exact deadline to submit my TRR travel expense statement?",

    # 10. Combining Business with Personal Travel (Domestic Travel Policy)
    "I'm taking my spouse along on an official overseas business tour and extending the weekend for personal sightseeing; can I claim their flight tickets and our joint hotel expenses?",

    # 11. Dress Code on Client Meeting Days (Company Service Policy)
    "Can I wear round-neck graphic t-shirts and casual shoes on Friday if I have an in-person meeting with a client scheduled that day?",

    # 12. Broadband Reimbursement Technical Requirements (Internet & Phone Memo)
    "My home broadband connection provides 10 Mbps wireless speed without a wired cable connection, will HR accept my reimbursement claim?",

    # 13. Combined Internet & Phone Standing Advance (Internet & Phone Memo)
    "How much annual standing advance does the company disburse for employees who claim both internet and telephone connectivity expenses combined?",

    # 14. Remote Work from Public Cafes (FWA Guidelines & FAQs)
    "While telecommuting during the week, can I sit at a public coffee shop and work using their open public Wi-Fi without VPN?",

    # 15. Revocation of Telecommuting Arrangement (FWA Guidelines)
    "Can my manager cancel my flexible work telecommuting agreement even if my performance ratings are satisfactory?"
]

def get_auth_token():
    """Logs in once to obtain a valid employee token."""
    print("🔑 Authenticating as employee@example.com...")
    res = requests.post(
        f"{API_BASE}/login",
        json={"username": "employee@example.com", "password": "employee123"},
        timeout=10
    )
    if res.status_code != 200:
        raise RuntimeError(f"Login failed ({res.status_code}): {res.text}")
    return res.json()["access_token"]

def send_chat_query(user_id, question, token):
    """Simulates a single employee sending a query and tracks exact latency."""
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json"
    }
    payload = {"question": question}
    
    start_time = time.perf_counter()
    try:
        res = requests.post(f"{API_BASE}/chat", json=payload, headers=headers, timeout=60)
        elapsed = time.perf_counter() - start_time
        status_code = res.status_code
        data = res.json() if status_code == 200 else {}
        decision = data.get("status", f"HTTP {status_code}")
        confidence = data.get("confidence_score", 0.0)
        answer = data.get("answer", "")
        sources = data.get("sources", [])
        return {
            "user_id": user_id,
            "question": question,
            "latency": elapsed,
            "status_code": status_code,
            "decision": decision,
            "confidence": confidence,
            "answer_preview": answer[:90].replace("\n", " "),
            "sources_count": len(sources),
            "error": None
        }
    except Exception as e:
        elapsed = time.perf_counter() - start_time
        return {
            "user_id": user_id,
            "question": question,
            "latency": elapsed,
            "status_code": 0,
            "decision": "ERROR",
            "confidence": 0.0,
            "answer_preview": "",
            "sources_count": 0,
            "error": str(e)
        }

def run_benchmark():
    token = get_auth_token()
    print(f"\n🚀 Launching {CONCURRENT_USERS} requests simultaneously at the exact same moment...")
    print("=" * 80)
    
    results = []
    overall_start = time.perf_counter()
    
    # Launch 15 threads in parallel
    with ThreadPoolExecutor(max_workers=CONCURRENT_USERS) as executor:
        futures = [
            executor.submit(send_chat_query, i + 1, QUESTIONS[i % len(QUESTIONS)], token)
            for i in range(CONCURRENT_USERS)
        ]
        for f in as_completed(futures):
            res = f.result()
            results.append(res)
            print(f"👤 User #{res['user_id']:02d} | Time: {res['latency']:.2f}s | Status: {res['decision']:<15} | Q: {res['question'][:45]}...")
            if res.get("answer_preview"):
                print(f"   ↳ Ans: {res['answer_preview']}... (Citations: {res['sources_count']})")
            
    total_batch_time = time.perf_counter() - overall_start
    
    # Summary Statistics
    latencies = [r["latency"] for r in results if r["status_code"] == 200]
    success_count = len(latencies)
    answered_count = sum(1 for r in results if r["decision"] == "answered")
    
    print("\n" + "=" * 80)
    print("📊 CONCURRENCY BENCHMARK RESULTS")
    print("=" * 80)
    print(f"• Total Concurrent Users: {CONCURRENT_USERS}")
    print(f"• Successful Responses:   {success_count}/{CONCURRENT_USERS}")
    print(f"• Grounded Answers:       {answered_count}/{CONCURRENT_USERS}")
    print(f"• Total Elapsed (Wall):   {total_batch_time:.2f}s")
    
    if latencies:
        latencies.sort()
        avg_lat = sum(latencies) / len(latencies)
        median_lat = latencies[len(latencies) // 2]
        p90_lat = latencies[int(len(latencies) * 0.9)]
        
        print(f"• Fastest Query (Min):    {latencies[0]:.2f}s")
        print(f"• Median Query:           {median_lat:.2f}s")
        print(f"• Average Latency:        {avg_lat:.2f}s")
        print(f"• 90th Percentile (P90):  {p90_lat:.2f}s")
        print(f"• Slowest Query (Max):    {latencies[-1]:.2f}s")
    print("=" * 80)

if __name__ == "__main__":
    run_benchmark()
