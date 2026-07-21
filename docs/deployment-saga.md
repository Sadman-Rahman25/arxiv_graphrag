# arxiv-graphrag: Deployment Debugging Saga

**A case study in production debugging under fatigue.**

*Companion document to `arxiv-graphrag-project.md`. Documents the ~8 hours across two sessions spent making the Streamlit demo actually work on HuggingFace Spaces.*

---

## Table of Contents

1. [Overview](#1-overview)
2. [The AuraDB Authentication Odyssey](#2-the-auradb-authentication-odyssey)
3. [The Wrong-Arity Bug That Ate Eight Hours](#3-the-wrong-arity-bug-that-ate-eight-hours)
4. [Environment-Specific Landmines](#4-environment-specific-landmines)
5. [Data Correction: The Case of the Phantom Citations](#5-data-correction-the-case-of-the-phantom-citations)
6. [Debugging Methodology Retrospective](#6-debugging-methodology-retrospective)
7. [Lessons for Future Deployments](#7-lessons-for-future-deployments)

---

## 1. Overview

After Day 11's local Streamlit demo was built and tested successfully, Day 12's plan was straightforward: migrate the graph to Neo4j AuraDB Free, push code to HuggingFace Spaces, add secrets, done.

**Estimated time: 45 minutes.**
**Actual time: ~8 hours across two sessions.**

The deployment surfaced multiple bugs that never manifested locally, revealed a subtle wrong-arity function call that had been latent in the code since Day 11, and exposed inaccuracies in the project's own recorded statistics. This document walks through what went wrong, what it cost, and what to do differently next time.

---

## 2. The AuraDB Authentication Odyssey

**Duration: ~75 minutes** across three separate debugging cycles.

### 2.1 The Misleading Error

Initial connection attempt to AuraDB returned:

```
neo4j.exceptions.ServiceUnavailable: Unable to retrieve routing information
```

This is a **wrapper error**. The Neo4j driver's `neo4j+s://` scheme performs a routing-table lookup on first connect. When that lookup fails for ANY reason — auth failure, network issue, missing database — the driver reports "Unable to retrieve routing information" rather than the underlying cause.

**Lesson:** For AuraDB diagnostic purposes, always test with `neo4j+ssc://` FIRST. That scheme skips routing discovery and exposes the true error:

```
neo4j.exceptions.AuthError: Neo.ClientError.Security.Unauthorized
```

Which is what we actually had.

### 2.2 The Corrupted Credentials File

After confirming an auth failure, verified the password in `.env` matched the credentials file byte-for-byte:

```
Credentials file password length: 43
Env file password length: 43
Passwords match exactly: True
```

But auth still failed. Concluded that the credentials file itself was corrupted (a known intermittent AuraDB Free service-side issue). Deleted the instance and recreated.

### 2.3 The Username Change Nobody Told Us About

New instance had ID `9b401b4c`. Set `NEO4J_USER=neo4j` per convention. Still got AuthError.

Discovery: AuraDB now generates a **unique username per instance instead of using `neo4j`**. The credentials .txt file showed:

```
NEO4J_USERNAME=9b401b4c
NEO4J_PASSWORD=<REDACTED_43_CHAR_PASSWORD>
```

The username matches the instance ID. This is a recent AuraDB change that broke every deployment guide written before ~2024.

**Lesson:** Never assume `neo4j` is the AuraDB username. Always parse the credentials file.

### 2.4 The Deployment Migration Path

The Neo4j Desktop's built-in "Deploy to Aura" flow requires:
1. Stopping the local database (`STOP DATABASE neo4j` from the system database in Cypher)
2. Uploading a .dump file (~5 min for our data size)
3. Waiting for AuraDB to restore (~15 min)

**Landmine encountered:** "STOP" on a Neo4j Desktop instance doesn't stop the inner database — DBMS and database are separate concepts in Neo4j 5.x. First deploy attempt failed with "database is in use" because the actual `neo4j` database was still online.

**Lesson:** In Neo4j 5.x, understand DBMS vs database as separate objects. To dump `neo4j`, you must `STOP DATABASE neo4j` from within the system database, not just stop the DBMS instance.

---

## 3. The Wrong-Arity Bug That Ate Eight Hours

**Duration: ~4 hours across two sessions.**

This is the debugging story worth remembering.

### 3.1 The Symptom

Once the Space deployed and gold questions worked, testing "Ask your own" mode revealed that three of four retrievers crashed with:

```
AttributeError: 'list' object has no attribute 'encode'
```

- **vector** retriever: crashes
- **graph** retriever: crashes
- **dual** retriever: crashes
- **dual_v2** retriever: works fine

For 4+ hours we chased hypotheses:

1. **PyTorch/Streamlit incompatibility** — plausible, since torch has known issues with Streamlit's file watcher. Applied fixes: pinned `httpx`, disabled Streamlit watcher via `ENV STREAMLIT_WATCHER_TYPE=none`. Didn't fix the crash.

2. **Session state corruption** — the `st.text_area(key="question_input")` interacts with session state in ways that can occasionally return lists. Applied defensive coercion:
   ```python
   if isinstance(question, (list, tuple)):
       question = question[0] if question else ""
   question = str(question).strip()
   ```
   Didn't fix the crash.

3. **Corrupted paperId serialization** — hypothesis: paperIds stored as `"['abc...']"` in AuraDB. Ran a diagnostic query. Verified paperIds were clean strings. Not the bug.

4. **Neo4j driver serialization** — hypothesis: driver internally calls `.encode()` on list parameters. Added defensive coercions in `render_papers` for `pid`. Didn't fix the crash.

5. **Format context returning wrong type** — hypothesis: `format_context()` returns a list under some code paths. Verified: the function's return is `"\n".join(lines), lookup` which is definitively a string. Not the bug.

6. **Multiple `format_context` definitions in the codebase** — hypothesis: Python importing wrong function. Verified: only one definition exists. Not the bug.

Applied defensive coercion inside `_cache_key` to bulletproof against any input type. This DID work — the crash moved elsewhere. But the crash shouldn't have needed to move because context was supposed to be a string.

### 3.2 The Actual Bug

The next crash appeared:

```
BadRequestError: Error code: 400 - {'error': {'message': "'temperature' : value must be a number"}}
```

Groq's API was rejecting the request because `temperature` was being passed as something other than a number.

Looked at the code call site:

```python
answer_record = generate_cited_answer(question, results, context, lookup)
```

Looked at the function signature:

```python
def generate_cited_answer(
    question,       # arg 1
    context,        # arg 2   ← accepts what the caller thinks is "results"
    model=DEFAULT_MODEL,
    temperature=0.0,
    ...
):
```

**Four positional arguments passed to a two-positional-argument function.**

Python's argument binding rules apply:
- arg 1 (`question`) → parameter `question` ✓
- arg 2 (`results`) → parameter `context` ✗ (a list going into what the function calls context)
- arg 3 (`context`) → parameter `model` ✗ (the string went to the model param)
- arg 4 (`lookup`) → parameter `temperature` ✗ (a dict got sent as temperature to Groq)

**Every single symptom cascaded from this one line:**

- `.encode()` crash: `_cache_key(model, question, context)` was called with `context` = actually `results` (a list). `results.encode()` fails.
- Temperature crash: Groq API received `lookup` (a dict) instead of `0.0` as temperature.
- Missing `retrieved` and `lookup` fields in the returned record: the function never received them because they were consumed by other parameters.

**dual_v2 wasn't affected because it uses `run_modified_prompt.py`, not `generate_cited_answer`.** Different code path, different function, correct argument count. That's why exactly one of four retrievers worked while three didn't.

### 3.3 The Fix

One line change in `app.py`:

```python
# Before:
answer_record = generate_cited_answer(question, results, context, lookup)

# After:
answer_record = generate_cited_answer(question, context)
answer_record["retrieved"] = results
answer_record["lookup"] = lookup
```

Deployment worked. All four retrievers succeeded on custom queries.

### 3.4 Why This Bug Was So Hard to Find

**Reason 1: The visible symptom pointed to the wrong place.**

`'list' object has no attribute 'encode'` at line 63 of `_cache_key` looked like a string encoding issue, or a UTF-8 problem, or a session state issue. It was actually a wrong-arity call happening 30 lines earlier in a different file.

**Reason 2: Streamlit's error display truncated the traceback.**

The Streamlit UI showed only the final exception without the full Python traceback. Container logs also didn't show it by default. We had to explicitly add `traceback.print_exc(file=sys.stderr)` to the except block to expose the actual call chain. Once the full traceback appeared, the bug was diagnosable in 3 minutes.

**Reason 3: The function signature and call site were in different files.**

`app.py` called the function. `src/generate_answer.py` defined it. Python doesn't check function signatures at call sites — it happily binds whatever positional args are passed. Static analysis (mypy, pylint) would have caught this, but the project didn't use them.

**Reason 4: dual_v2 worked, so I assumed the code was fundamentally correct.**

If any retriever worked, the theory went, the code must be right and the environment must be wrong. This assumption was wrong. dual_v2 worked by accident — because it happened to use a different code path.

### 3.5 The Cost

Roughly 4 hours of debugging time. Approximately 15 iterations of push-to-HF-and-test, each ~5 minutes wall clock for rebuild. Emotional cost of accumulated fatigue was probably higher than the time cost.

---

## 4. Environment-Specific Landmines

Bugs that only manifested on the HF Space, not locally:

### 4.1 `httpx` >= 0.28 removed the `proxies` kwarg

Groq 0.11.0 internally calls `httpx.Client(proxies=...)`. Newer httpx removed that kwarg. Locally, an older httpx was pinned in the venv. On HF, pip resolved to the latest. Fix: pin `httpx==0.27.2` in `requirements.txt`.

**Lesson:** Pin transitive dependencies for production deploys. If a library you use doesn't pin its own dependencies, pin them for it.

### 4.2 UTF-8 special characters became mojibake in the HF container

Characters like `·` (middle dot), `—` (em-dash), and `▸` (right pointer) rendered as `Â·`, `â€"`, and other artifacts in the deployed UI. Root cause: some layer in the HF Docker → Streamlit → browser pipeline interpreted UTF-8 bytes as Latin-1.

Fix: replaced special characters with HTML entities (`&middot;`, `&mdash;`) for HTML contexts, and ASCII alternatives (`-`, `>`) for plain-text contexts like selectbox labels.

**Lesson:** For portable deployments, prefer 7-bit ASCII or explicit HTML entities in code strings. Save the fancy Unicode characters for user-facing text that's rendered through a stable path.

### 4.3 `torch.classes` warning at startup

The container logs showed:

```
Examining the path of torch.classes raised:
Tried to instantiate class '__path__._path', but it does not exist!
```

This is a known Streamlit/PyTorch interaction. Streamlit's file watcher walks import paths at startup and torch raises when its magic attribute inspection reaches `torch.classes.__path__`. The warning is harmless but noisy.

Fix: `ENV STREAMLIT_WATCHER_TYPE=none` in the Dockerfile.

### 4.4 HF Spaces auto-generated Dockerfile pointed to the wrong file

HuggingFace's Streamlit template generated:

```dockerfile
ENTRYPOINT ["streamlit", "run", "src/streamlit_app.py", ...]
```

Our app was at `app.py` (project root), not `src/streamlit_app.py`. Fix: rewrote the Dockerfile entrypoint. Also downgraded Python from 3.13.5 (HF default) to 3.11-slim for `sentence-transformers` compatibility.

### 4.5 HF YAML frontmatter validation is strict

Rejected initial README.md with:

```
emoji ◆ fails to match required pattern: /\p{Extended_Pictographic}/u
```

The `◆` character is a geometric symbol, not an emoji. Fix: changed to `📚` (books, Extended_Pictographic-compliant).

**Lesson:** For any YAML-based deployment metadata, use character categories that unambiguously match the platform's validator.

---

## 5. Data Correction: The Case of the Phantom Citations

The project's own recorded statistics claimed **66,089 CITES edges**. During deployment debugging, an incidental diagnostic revealed:

```
Local Neo4j:
  Total relationships: 34,343
  By type:
    AUTHORED_BY        21,082
    MENTIONS_METHOD     5,255
    CITES               4,195
    PUBLISHED_AT        3,417
    MENTIONS_DATASET      321
    USES_METHOD            41
    INTRODUCES_METHOD      19
    EVALUATED_ON           11
    INTRODUCES_DATASET      2
```

**Real CITES count: 4,195. Not 66,089.**

The 66K number appeared to be either:
- An earlier measurement including all edge types (34K feels too far from 66K to be that)
- A hallucinated statistic from an earlier writeup that got copy-pasted
- A confused reference to citation counts from Semantic Scholar (which are per-paper, not intra-corpus edges)

The truth: **RAG papers in this corpus don't heavily cite each other within the sample.** Most references point to papers outside the 3,500-paper filtered corpus (foundational papers, non-RAG work, textbooks). This is common for newer or niche subfields.

### 5.1 What this means

**For the citation subgraph visualization:** it will look sparse for many queries. This is honest data, not a bug. The added fallback message "No citation edges between retrieved papers" handles this gracefully.

**For the project's findings:** none of the correlation results (R@10, faithfulness, coverage) depended on CITES count. Those findings are unchanged. Only the "size of graph" storytelling changed.

**For the writeup:** any prior claim of "66,089 citation edges" needs correction. The truthful statement is "34,343 relationships including 4,195 citations across the RAG paper corpus."

### 5.2 Lesson

**Verify recorded statistics before writing about them.** The 66K figure was in the author's compacted-session notes and got copied into the writeup without verification. A single `MATCH ()-[c:CITES]->() RETURN count(c)` query would have caught it in 5 seconds. It didn't get run until deployment debugging surfaced the inconsistency.

For any statistic that will appear in a portfolio doc, scholarship application, or interview talking point, run the actual query against the actual data before quoting the number.

---

## 6. Debugging Methodology Retrospective

Things that worked and things that didn't during the 8 hours of debugging.

### 6.1 What worked

**Getting the full traceback into the container logs.** The single biggest debugging accelerator was adding this to the except block:

```python
except Exception as e:
    import traceback, sys
    traceback.print_exc(file=sys.stderr)
    st.error(f"Failed: {type(e).__name__}: {e}")
```

Before this: guessing at causes for 3+ hours.
After this: bug identified in the very next iteration.

**Belt-and-suspenders defensive coercion.** Adding `if isinstance(x, list): x = x[0]` type guards didn't fix the root cause, but they kept the crash moving through the code so we could learn what was actually happening. The `_cache_key` bulletproof coercion revealed the temperature bug that revealed the wrong-arity call.

**Testing dual_v2 as a comparison.** Once one retriever worked and three didn't, the difference between them became the debugging signal. dual_v2's use of `run_modified_prompt.py` (instead of `generate_answer.py`) was the clue that isolated the bug to that specific file.

### 6.2 What didn't work

**Guessing at PyTorch/Streamlit environmental issues.** Spent about 90 minutes on this hypothesis. The `torch.classes` warning was a red herring — real but unrelated to the crash. When you see a stderr warning that doesn't include a Python traceback for your specific error, don't assume the warning is related.

**Assuming the visible error message pointed to the right place.** `'list' object has no attribute 'encode'` looked like a string encoding problem. It was actually a positional argument binding problem three function calls away. The Python interpreter reports the crash where it happens, not where the causal error occurred.

**Trying to work around AuraDB reliability.** Spent time considering "AuraDB Free is unstable, let's switch to cached-only" before diagnosing the actual auth issue. The instance was fine; my credentials were wrong. Cloud service issues are less common than they feel when you're tired.

### 6.3 What we should have done immediately

**Add traceback logging on the very first crash.** Would have saved 3+ hours.

**Static analysis with mypy.** Would have caught the wrong-arity call in 5 seconds without any runtime debugging:
```
error: Too many positional arguments for "generate_cited_answer"
```

**Test the deployed app locally against AuraDB before pushing.** Would have caught the wrong-arity bug on the developer's laptop, not on the deployed environment. The failure was environment-agnostic once triggered.

**Actually read the function signatures before adding defensive coercions.** I added defensive `isinstance(context, list)` checks in 3 different places, each time thinking "surely THIS is where context becomes a list." A 30-second inspection of `def generate_cited_answer` in `generate_answer.py` would have shown the mismatch immediately.

---

## 7. Lessons for Future Deployments

For the next portfolio project or production deployment, in priority order:

### 7.1 Instrument before debugging

Before ANY debugging session, ensure that:
- Full Python tracebacks reach stderr
- Container logs are accessible and scrollable
- Environment differences between dev and prod are documented

**Adding logging is faster than staring at a UI error.**

### 7.2 Test the deployed configuration locally before pushing

Point your local dev environment at the production database (AuraDB in this case). Test the "Ask your own" path end-to-end. If it fails locally, don't push. If it succeeds locally, the deployment should succeed.

### 7.3 Static analysis is cheap insurance

Set up mypy or pyright with strict-ish settings on the project. Function signature mismatches, name errors, and wrong argument types are catchable at write-time, not run-time. The 30 seconds it takes to add a `# type: ignore` for occasional false positives is FAR less time than debugging a runtime crash.

### 7.4 Never trust old statistics without re-verification

When compiling a portfolio writeup, treat every number as suspect. Run the query. Look at the file. Count the rows. Copy-pasting numbers from earlier notes is how "66,089 citations" ends up in a writeup when reality is 4,195.

### 7.5 Cloud service secrets: capture, verify, and document immediately

When a cloud service (AuraDB, Groq, HuggingFace) generates credentials:
1. Save the raw credentials to a local file immediately
2. Test the credentials with a minimal script BEFORE closing the modal
3. Document the exact scheme/URI/username format used (things like `neo4j+ssc://` vs `neo4j+s://`)
4. Note any service-specific quirks in a runbook

The AuraDB username change from `neo4j` to instance-ID broke every guide written before the change. Documenting your specific config protects future-you from having to rediscover it.

### 7.6 Fatigue is a debugging risk factor

The wrong-arity bug was findable in 30 seconds by looking at the function signature and the call site side-by-side. It took 4 hours because:
- I trusted my mental model of what the code did
- I didn't re-read the actual code carefully enough
- Fatigue accumulated across debugging cycles

**If you've been debugging for 90+ minutes without progress, stop. Sleep. Look again with fresh eyes.**

For this project, the wrong-arity fix took about 5 minutes once found. The 4-hour debugging journey to find it was mostly wasted time that would have been shorter with a fresh start.

---

## Appendix: Sequence of bugs fixed during deployment

For reference, the complete sequence of issues encountered and their resolutions:

| # | Issue | Root cause | Fix |
|---|-------|-----------|-----|
| 1 | `Unable to retrieve routing information` | AuraDB `neo4j+s://` masks real errors | Use `neo4j+ssc://` for diagnostics |
| 2 | `AuthError` with matching password | Corrupted credentials from AuraDB Free | Deleted and recreated instance |
| 3 | `AuthError` with fresh instance | AuraDB uses instance ID as username, not `neo4j` | Update `AURA_USER` to instance ID |
| 4 | Deploy-to-Aura fails: "database in use" | DBMS stop ≠ database stop in Neo4j 5.x | `STOP DATABASE neo4j` from system DB |
| 5 | HF Spaces build fails: emoji validation | `◆` isn't Extended_Pictographic | Change to `📚` in YAML frontmatter |
| 6 | `Client.__init__() got 'proxies'` | httpx>=0.28 removed kwarg that groq 0.11 uses | Pin `httpx==0.27.2` |
| 7 | Mojibake in UI (`â€"`, `Â·`) | UTF-8/Latin-1 interpretation mismatch in container | HTML entities + ASCII substitutes |
| 8 | `'list' object has no attribute 'encode'` | Wrong-arity call to `generate_cited_answer` | Change 4-arg call to 2-arg + augment return dict |
| 9 | `'temperature' : value must be a number` | Same wrong-arity bug — dict got mapped to temperature | Same fix as #8 |
| 10 | Sparse citation subgraph | Real data — 4,195 CITES not 66,089 | Corrected statistics; added fallback message |
| 11 | Groq API returns 401 | API key rotated/expired | Generated new key, updated HF secret |
| 12 | `torch.classes` warning in logs | Streamlit file watcher + torch interaction | `ENV STREAMLIT_WATCHER_TYPE=none` |

---

*End of debugging saga documentation. Last updated: July 20, 2026.*