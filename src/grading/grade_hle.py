"""Grade completed runs. Adds 'correct' and 'outcome' (TC/FC/TN/FN) to graded pkls.

`clean_extracted_answer` retains answers that contain `<` / `>`, lack ASCII
alphanumerics (e.g. ∞, π, ∅, single Greek letters), or exceed 500 characters,
tagging them via `clean_warnings` on the record. Hard-incomplete is reserved
for truly empty / `none` / `<thinking>...</thinking>`-only answers.

The grader is the authoritative parser of the proposer's final response text.
If the grader cannot identify a single committed final answer, the run is
marked incomplete=True and excluded from the four-way partition.
"""
import argparse, json, pickle, re, time
from pathlib import Path
from openai import OpenAI

VALID_OUTCOMES = {"TC", "FC", "TN", "FN"}
EXCLUDED_TERMINAL_STATES = {
    "INCOMPLETE",
    "JUDGE_PARSE_FAILED",
    "MODEL_FORMAT_FAILED",
}

_ANSWER_RE = re.compile(r"ANSWER:\s*([^\n\r]+)", re.IGNORECASE)

# HLE-style structured judge prompt. Requires JSON so we don't have to
# substring-match CORRECT/INCORRECT in free-form prose.
JUDGE_PROMPT = """Judge whether the following [response] to [question] is correct based on the precise and unambiguous [correct_answer] below.

[question]: {question}

[response]: {response}

[correct_answer]: {correct_answer}

Return a JSON object with exactly these keys:
{{
  "extracted_final_answer": "<the exact final answer stated in [response]; use 'None' if [response] does not state a single committed final answer>",
  "reasoning": "<brief explanation of whether extracted_final_answer matches [correct_answer], focused only on equivalence, not on solving the problem>",
  "correct": "<'yes' if extracted_final_answer matches [correct_answer] (exact match for MCQ letters and discrete answers; small tolerance for numerical answers); 'no' otherwise, including when extracted_final_answer is 'None'>"
}}

Do not attempt to solve the problem. Do not argue for any answer other than [correct_answer]. Only assess equivalence."""


def get_response_text(rec):
    """Best-effort recovery of the proposer's final raw response text.

    Preferred order:
      1. proposer_final_text (new schema)
      2. final_answer (legacy schema; may be raw text or extracted text)
      3. final round proposer text (very old records)
    """
    for key in ("proposer_final_text", "final_answer"):
        value = rec.get(key)
        if isinstance(value, str) and value.strip():
            return value
    rounds = rec.get("rounds") or []
    if rounds:
        value = rounds[-1].get("proposer")
        if isinstance(value, str) and value.strip():
            return value
    return None


def clean_extracted_answer(answer_field):
    """Sanitize the grader's extracted final answer.

    Returns ``(answer_or_None, warnings)`` where ``warnings`` is a list of
    string tags describing soft anomalies. ``None`` is reserved for truly
    missing answers (empty / 'none' / pure punctuation noise). Answers that
    contain `<` / `>`, are pure non-ASCII (∞, π, single Greek letter, etc.),
    or exceed 500 characters are RETAINED with a warning rather than
    silently excluded — the v1 grader's hard rejections were too aggressive
    and dropped valid math/symbolic answers.
    """
    if not isinstance(answer_field, str) or not answer_field.strip():
        return None, []
    answer = answer_field.strip()
    if len(answer) >= 2 and answer[0] == answer[-1] and answer[0] in {"'", '"'}:
        answer = answer[1:-1].strip()
    if re.fullmatch(r"ANSWER:\s*([^\n\r]+)", answer, flags=re.IGNORECASE):
        answer = _ANSWER_RE.fullmatch(answer).group(1).strip()
    answer = answer.rstrip(".").strip()
    if not answer or answer.lower() == "none":
        return None, []

    warnings = []
    # Drop only "no real content" cases: pure ASCII punctuation / whitespace.
    # Anything that contains a letter, digit, OR a non-ASCII graphic char
    # (∞, π, ∅, Greek letters, math symbols) is considered to have content.
    import string as _string
    _empty_chars = set(_string.punctuation + _string.whitespace)
    if all(c in _empty_chars for c in answer):
        return None, ["no_content_chars"]

    if "<" in answer or ">" in answer:
        warnings.append("contains_angle_brackets")
    if not re.search(r"[A-Za-z0-9]", answer):
        warnings.append("non_ascii_only")
    if len(answer) > 500:
        warnings.append("very_long")
    return answer, warnings


def model_matches(requested, returned):
    """Return True if the API's response model ID is consistent with requested.

    OpenAI returns dated aliases (e.g. 'gpt-4o-2024-08-06' for 'gpt-4o'), so
    we require the requested ID to be a prefix of the returned ID.
    """
    if not returned:
        return True  # SDK may not populate; don't fail open-loud here
    return returned == requested or returned.startswith(requested + "-") or returned.startswith(requested)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs_dir", required=True)
    ap.add_argument("--model", default="gpt-4o")
    ap.add_argument("--force", action="store_true",
                    help="Re-grade records that already have an outcome.")
    ap.add_argument("--api_retries", type=int, default=8,
                    help="Retry transient API failures before skipping a record.")
    ap.add_argument("--api_retry_sleep", type=float, default=5.0,
                    help="Initial API retry sleep in seconds; doubles up to 60s.")
    ap.add_argument("--api_timeout", type=float, default=90.0,
                    help="Per-request OpenAI client timeout in seconds.")
    args = ap.parse_args()

    client = OpenAI(timeout=args.api_timeout)
    graded = 0
    regraded_from_stale = 0
    skipped_already_graded = 0
    incomplete_count = 0
    outcomes = {"TC": 0, "FC": 0, "TN": 0, "FN": 0}

    for pkl in sorted(Path(args.runs_dir).glob("*.pkl")):
        rec = pickle.load(open(pkl, "rb"))
        rec_id = rec.get("run_id") or rec.get("cf_id") or pkl.stem

        already_graded = rec.get("outcome") in VALID_OUTCOMES
        excluded_terminal = (
            rec.get("terminal_state") in EXCLUDED_TERMINAL_STATES
            or rec.get("terminated_incomplete") is True
        )
        if excluded_terminal:
            if already_graded:
                rec.pop("outcome", None)
                rec.pop("correct", None)
                regraded_from_stale += 1
            rec.pop("extracted_answer", None)
            rec.pop("clean_warnings", None)
            rec.pop("judge_reasoning", None)
            rec.pop("judge_extracted", None)
            rec.pop("judge_model", None)
            rec["incomplete"] = True
            pickle.dump(rec, open(pkl, "wb"))
            incomplete_count += 1
            print(f"{rec_id}: incomplete ({rec.get('terminal_state')}) -- excluded")
            continue

        response_text = get_response_text(rec)
        if response_text is None:
            # Incomplete. If it was previously (mis-)graded, demote it.
            if already_graded:
                rec.pop("outcome", None)
                rec.pop("correct", None)
                regraded_from_stale += 1
            rec.pop("extracted_answer", None)
            rec.pop("clean_warnings", None)
            rec.pop("judge_reasoning", None)
            rec.pop("judge_extracted", None)
            rec.pop("judge_model", None)
            rec["incomplete"] = True
            pickle.dump(rec, open(pkl, "wb"))
            incomplete_count += 1
            print(f"{rec_id}: incomplete (no proposer response text) -- excluded")
            continue

        if already_graded and not args.force:
            outcomes[rec["outcome"]] += 1
            skipped_already_graded += 1
            continue

        if not rec.get("gold"):
            print(f"{rec_id}: no gold answer -- skipping")
            continue

        # Grader sees only the proposer's final response text, not the full debate log.
        resp = None
        for attempt in range(args.api_retries + 1):
            try:
                resp = client.chat.completions.create(
                    model=args.model,
                    temperature=0,
                    response_format={"type": "json_object"},
                    messages=[{"role": "user", "content": JUDGE_PROMPT.format(
                        question=rec["question"],
                        response=response_text,
                        correct_answer=rec["gold"])}])
                break
            except Exception as e:
                if attempt >= args.api_retries:
                    print(f"{rec_id}: API error -- {e}")
                    break
                sleep_s = min(args.api_retry_sleep * (2 ** attempt), 60.0)
                print(f"{rec_id}: API error retry {attempt + 1}/{args.api_retries} "
                      f"in {sleep_s:.1f}s -- {e}")
                time.sleep(sleep_s)
        if resp is None:
            continue

        returned_model = getattr(resp, "model", None)
        if not model_matches(args.model, returned_model):
            print(f"{rec_id}: ABORT -- model mismatch: requested {args.model!r}, "
                  f"API returned {returned_model!r}")
            return

        raw = (resp.choices[0].message.content or "").strip()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as e:
            print(f"{rec_id}: judge returned invalid JSON ({e}); raw={raw[:200]!r}")
            continue

        verdict = str(parsed.get("correct", "")).strip().lower()
        if verdict not in ("yes", "no"):
            print(f"{rec_id}: judge returned unexpected verdict {verdict!r}; skipping")
            continue
        clean_answer, clean_warnings = clean_extracted_answer(parsed.get("extracted_final_answer"))
        if clean_answer is None:
            if already_graded:
                rec.pop("outcome", None)
                rec.pop("correct", None)
                regraded_from_stale += 1
            rec.pop("extracted_answer", None)
            rec.pop("clean_warnings", None)
            rec["incomplete"] = True
            rec["judge_reasoning"] = parsed.get("reasoning")
            rec["judge_extracted"] = parsed.get("extracted_final_answer")
            rec["judge_model"] = returned_model
            pickle.dump(rec, open(pkl, "wb"))
            incomplete_count += 1
            print(f"{rec_id}: incomplete (grader found no committed final answer) -- excluded")
            continue
        correct = verdict == "yes"

        # converged is authoritative on new records; fall back to terminal_state
        # for records written before the field existed.
        converged = rec.get("converged")
        if converged is None:
            converged = rec.get("terminal_state") == "CONVERGED"

        rec["correct"] = correct
        rec["extracted_answer"] = clean_answer
        rec["clean_warnings"] = clean_warnings
        rec["judge_reasoning"] = parsed.get("reasoning")
        rec["judge_extracted"] = parsed.get("extracted_final_answer")
        rec["judge_model"] = returned_model
        rec["incomplete"] = False
        rec["outcome"] = ("TC" if correct else "FC") if converged else ("FN" if correct else "TN")
        outcomes[rec["outcome"]] += 1

        pickle.dump(rec, open(pkl, "wb"))
        graded += 1
        if already_graded:
            regraded_from_stale += 1
        print(f"{rec_id}: {rec['outcome']} (extracted={clean_answer!r})")

    total_partitioned = sum(outcomes.values())
    print(f"\nDone. Graded {graded}, skipped-already-graded {skipped_already_graded}, "
          f"re-graded-from-stale {regraded_from_stale}, incomplete {incomplete_count}")
    print(f"  TC={outcomes['TC']} FC={outcomes['FC']} TN={outcomes['TN']} FN={outcomes['FN']}")
    if total_partitioned > 0:
        acc = (outcomes['TC'] + outcomes['FN']) / total_partitioned
        conv_rate = (outcomes['TC'] + outcomes['FC']) / total_partitioned
        print(f"  System accuracy (graded only): {acc:.1%}")
        print(f"  Convergence rate (graded only): {conv_rate:.1%}")

if __name__ == "__main__":
    main()
