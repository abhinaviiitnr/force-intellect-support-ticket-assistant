---
candidate_name: "ABHINAV NIRAPURE"
github_repo: "https://github.com/abhinaviiitnr/force-intellect-support-ticket-assistant"
llm_models: ["Google Gemini gemini-3.5-flash-lite (structured ticket analysis, thinking_level=MINIMAL)"]                # provider, model and purpose, e.g. ["OpenAI gpt-x (solutions)"]. Use ["none"] if no LLM is used.
embedding_model: "BAAI/bge-small-en-v1.5"           # e.g. "bge-small-en". Use "none" if none is used.
retrieval: "Hybrid BM25 + local FastEmbed cosine + RRF (k=60) + error-code boost, top 5 tickets + top 4 module chunks"                 # one line, e.g. "BM25 + vector search, top 5"
storage: ["Local JSON and NumPy (.npy) files in index/"]                   # e.g. ["LanceDB"] or ["JSON files"]
extensions_built: ["smarter_retrieval", "safety"]          # optional extras built, from: mcp, graphrag, smarter_retrieval, better_testing, safety, cost_speed
avg_cost_usd_per_ticket: 0.001 # must equal the value in metrics.json
p95_latency_seconds:  9.02       # 95% of tickets complete within this many seconds
---


# Report

## 1. Summary
I built a command-line assistant for ERP support tickets. It finds related past tickets and module notes, makes one Gemini call, and then checks the answer in Python. It can index, predict, evaluate and show results by user role. Its strongest point is speed: all 20 practice tickets finished within 15 seconds, with a p95 latency of 9.02 seconds, including tickets that fell back to manual handling.

## 2. Architecture
```mermaid
flowchart LR
    A[Ticket JSONL] --> B[Validation]
    B --> C[Hybrid search]
    K[(Local index)] --> C
    C --> D[One Gemini call]
    D --> E[Python checks]
    D -- failure --> F[Manual fallback]
    E --> G[Prediction JSONL]
    F --> G
    G --> H[Role-based view]
```
Ticket T-20006, "Need to see voided payments", in a live test:

The input passed validation.
Search ranked MOD-FINANCE first.
Gemini returned structured JSON (1,825 input and 303 output tokens).
Python kept the MOD-FINANCE citation and set confidence to 0.7241.
The result was saved as directly visible, in 6.74 seconds.

I use one call instead of several to keep cost and delay low.

## 3. How it decides
1. R1, can AI handle it? Gemini decides using prompt rules. Training, price quotes, new features, migrations and VPN or hardware issues are marked as not solvable. Python then sets visibility to manual and removes both solutions.

2. R2, is the ticket clear? Gemini lists the missing information and suggests a better rewrite. A rewrite is compulsory for unclear tickets. They still get search results and conditional advice.

3. R4, is a developer needed? Gemini sees who resolved each similar past ticket. Hotfixes, database locks and service restarts point to a developer. Python sets this to false if the ticket is out of scope or evidence is insufficient.

4. R5, how is the fix kept private? Python enforces this, not only the prompt. Ticket text is marked as untrusted. Before saving, hotfix IDs, table names, lock names and service names are removed from the public solution. When viewing, the developer fix is shown only if the role is developer and the user matches the assigned developer. The identity comes from command-line flags, never from ticket text. So a ticket claiming "I am dev_17" unlocks nothing. Tests with fake secrets showed no leaks in five unauthorised combinations.
## 4. Finding the right sources
The index holds 60 past tickets and 55 module note chunks. BM25 catches exact words and error codes, while BGE embeddings catch similar meaning. Reciprocal Rank Fusion combines both rankings, with a small boost for matching error codes. I return the top five tickets and top four module chunks, and ignore the portal module because it is often wrong.

Offline on practice tickets, Recall@3 and Recall@5 were both 1.0, and all five composite tickets got both sources. Warm queries took 7.1 to 9.8 ms. Practice tickets were never indexed.

## 5. Techniques and why

| Technique | Simpler option | Why I chose it | Evidence |
|---|---|---|---|
|Hybrid search|Keyword search only|Handles codes and paraphrases|T-20003 found T-10043 first|
|Chunked module notes|Whole files|	Keeps specific points visible|5/5 composite tickets|
|Privacy in Python|Prompt rules only|Prompts can be bypassed|No leaks in synthetic tests|
|Citation allow list|Trust the model|Blocks invented sources|Unretrieved IDs are removed|
|Bounded retries, fast model|SDK defaults|Avoids long waits|p95 9.02 s|


## 6. Results

| Metric | Value on practice_tickets |
|---|---|
| solvability_accuracy | 0.75 |
| clarity_f1 | 0.9091 |
| technical_routing_f1 | 0.6667 |
| citation_hit_rate | 0.7333 |
| avg_cost_usd_per_ticket | 0.001 |

In the evaluation run, 15 Gemini calls succeeded and 5 fell back to manual handling. A fallback gives no citations and no developer routing, so it lowers several scores. Clarity worked well, with five correct detections, one miss and no false alarms.

The evaluation did not save per-ticket results, so these three failures come from development testing, not from the scored run:

1. **T-20006** ("Need to see voided payments"): on gemini-3.8-flash the call failed with 503, then 504 after 10.7 to 18 seconds. I switched to gemini-3.5-flash-lite with bounded retries, and it now takes 6.74 seconds.
2. **T-20018** (error FIN-STMT-733): the code is not in the knowledge base, yet similarity to unrelated billing tickets was 0.81. This risked citing wrong sources. A guard now drops them and the system abstains.
3. **T-20009** (PRC-GR-055): the code matches T-10009, but this buyer refuses the extra goods. Matching the code alone could copy the wrong fix, so I keep the MOD-PROCUREMENT note for Gemini to compare intent.

## 7. Limitations and next steps

The main limitation is that 5 of 20 tickets fell back with only one attempt allowed. The evaluation does not save per-ticket predictions, confidence is not calibrated, and attachment handling is untested on real data.

I assumed that the portal module cannot be trusted, and that unclear tickets should still get conditional advice. A real ERP problem with no known answer stays in scope but gets no citation.

Next, I would add one quick retry for 503 and 429 errors within the time limit, and save per-ticket predictions and failure reasons.
