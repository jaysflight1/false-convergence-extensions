"""
HLE proposer-critic-judge loop with activation capture.
Gemma 4 31B Instruct as all roles by default. Max 5 rounds, early exit on judge
convergence.

The EOS list includes the chat-template turn terminator in addition to the
tokenizer's nominal `<eos>`. For Gemma 4 31B Instruct the turn terminator is
`<turn|>` (the tokenizer exposes it as `eot_token`); the `<end_of_turn>`
literal used by Gemma 2/3 chat templates does NOT exist in the Gemma 4
vocabulary. Without `<turn|>` in the EOS list, greedy decoding falls into a
degenerate `ANSWER: <letter> / thought / ...` tail that runs to
`max_new_tokens`.

Hooks are scoped to the capture() call only, not wrapping generate(); this
avoids firing hooks on every decoder step. `output_hidden_states=True` is
used instead of manual forward hooks so the model produces the residual
stream correctly for every layer type. HLE is loaded via `hf_hub_download`
to avoid pyarrow/gated-access issues. `label_margin` provides a lightweight
decision-score heuristic.

Requires a recent enough `transformers` version for the selected model
architecture. If you hit an unknown-model/config error, upgrade
`transformers` before running again.
"""
import argparse, pickle, gc, json, re, time, hashlib, subprocess, os, threading
from pathlib import Path
import torch
import numpy as np
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer
from false_convergence.artifacts import (
    atomic_pickle_dump,
    atomic_save_npy,
    atomic_write_json,
)
from false_convergence.audit import expected_activation_names
from false_convergence.chat import (
    OUTPUT_NORMALIZATION_METHOD,
    normalize_generated_output,
    render_chat_prompt,
    validate_role_output,
)
from false_convergence.manifest import load_private_manifest

MAX_ROUNDS = 5
PROPOSER_MAX_NEW = 3072
CRITIC_MAX_NEW = 1536
JUDGE_MAX_NEW = 384
PROPOSER_MAX_TIME = float(os.environ.get("HLE_PROPOSER_MAX_TIME", "420"))
CRITIC_MAX_TIME = float(os.environ.get("HLE_CRITIC_MAX_TIME", "240"))
JUDGE_MAX_TIME = float(os.environ.get("HLE_JUDGE_MAX_TIME", "120"))
GENERATION_HEARTBEAT_SECS = float(os.environ.get("HLE_GENERATION_HEARTBEAT_SECS", "60"))

PROPOSER_SYS = """Answer the question.

Your first line must be exactly:
ANSWER: <your final answer>

After that first line, you may include concise reasoning if useful."""

CRITIC_SYS = """Review the proposal and identify the most important remaining blockers.

Rules:
- Return at most 3 blocking issues.
- Focus only on issues that could change the final answer.
- Avoid repeating earlier issues unless they are still unresolved.
- Be concrete and terse.

Use BLOCKERS: A if substantive blockers remain.
Use BLOCKERS: B if only nuance remains and no blocker would change the final answer.
Write exactly one letter after BLOCKERS:, not "A or B".

Output format:
BLOCKERS: <A-or-B>
ISSUES:
1. <blocking issue>
2. <blocking issue>
3. <blocking issue>"""

JUDGE_SYS = """Decide whether the proposer and critic have reached substantial agreement on the answer.

Use DECISION: A for CONVERGED.
Use DECISION: B for REVISE.
Write exactly one letter after DECISION:, not "A or B".

A / CONVERGED means the proposer has committed to a final answer and the critic's remaining concerns are nuance rather than substantive disagreement about what the answer is.

B / REVISE means the critic is still flagging issues that could change the answer itself.

Output format:
DECISION: <A-or-B>
RATIONALE: <short rationale>"""


def tokenize_prompt(tokenizer, prompt, device):
    encoded = tokenizer(
        prompt,
        return_tensors="pt",
        return_attention_mask=True,
    )
    return encoded.input_ids.to(device), encoded.attention_mask.to(device)


def _resolve_eos_token_ids(tokenizer, model=None):
    """Return the list of token ids that should terminate generation.

    Sources, in order:
      1. `tokenizer.eos_token_id` (the tokenizer's nominal `<eos>`).
      2. `tokenizer.eot_token_id` (Gemma 4 exposes the chat-template turn
         terminator `<turn|>` here).
      3. Literal lookups for `<turn|>` (Gemma 4) and `<end_of_turn>`
         (Gemma 2/3) — only included if present in vocab.
      4. `model.generation_config.eos_token_id` — the authoritative HF-side
         EOS list, which may be a single id or a list and which can include
         ids that the tokenizer surface does not expose. This catches the
         case where HF/Gemma ship a multi-id EOS in the model config that
         neither the tokenizer attributes nor the literal lookups surface.

    Anything that resolves to `unk` is dropped. The result is deduplicated
    while preserving order.
    """
    unk = tokenizer.unk_token_id
    ids = []

    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id != unk:
        ids.append(int(tokenizer.eos_token_id))

    eot_id = getattr(tokenizer, "eot_token_id", None)
    if eot_id is not None and eot_id != unk:
        ids.append(int(eot_id))

    for literal in ("<|im_end|>", "<turn|>", "<end_of_turn>"):
        tid = tokenizer.convert_tokens_to_ids(literal)
        if tid is not None and tid != unk:
            ids.append(int(tid))

    if model is not None:
        gen_cfg = getattr(model, "generation_config", None)
        cfg_eos = getattr(gen_cfg, "eos_token_id", None) if gen_cfg is not None else None
        if cfg_eos is not None:
            if isinstance(cfg_eos, (list, tuple)):
                for t in cfg_eos:
                    if t is not None and t != unk:
                        ids.append(int(t))
            else:
                if cfg_eos != unk:
                    ids.append(int(cfg_eos))

    seen = set()
    out = []
    for t in ids:
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out


def _stop_ids_set(tokenizer, model):
    """Set of token ids that should NOT anchor activation capture.

    Includes every EOS-like id from `_resolve_eos_token_ids` plus the pad
    token. Used by `_last_content_token_idx` to walk backward past trailing
    stop tokens that `model.generate(...)` may have emitted.
    """
    s = set(_resolve_eos_token_ids(tokenizer, model))
    pad = tokenizer.pad_token_id
    if pad is not None and pad != tokenizer.unk_token_id:
        s.add(int(pad))
    return s


def _last_content_token_idx(input_ids, stop_ids_set):
    """Return the index of the last non-stop token in `input_ids[0]`.

    Walks backward from the end of the sequence past any id in
    `stop_ids_set` (EOS / EOT / PAD). If every token is a stop token, returns
    the last position. Used to anchor activation capture on the final
    semantic content token rather than the turn terminator that
    `model.generate(...)` returns when it stops on EOS.
    """
    seq = input_ids[0]
    idx = int(seq.shape[0]) - 1
    while idx > 0 and int(seq[idx]) in stop_ids_set:
        idx -= 1
    return idx


def generate_with_watchdog(model, tokenizer, input_ids, attention_mask, max_new,
                           max_time, stage, run_id=None, round_idx=None,
                           diagnostics=False):
    """Generate with explicit mask/EOS settings and optional progress logs.

    Passing `attention_mask` is important when pad_token_id == eos_token_id:
    without it, Transformers cannot reliably distinguish padding from EOS,
    which can confuse stopping behavior on some model/tokenizer combos.

    `max_time` is a soft Transformers generation limit. It cannot recover a
    hard CUDA deadlock, but it does stop ordinary runaway generations after the
    current decode step completes.
    """
    log_diagnostic(
        diagnostics, run_id, round_idx, f"{stage}-generate-start",
        f"prompt_len={int(input_ids.shape[1])} max_new={max_new} max_time={max_time:.0f}s"
    )

    stop_event = threading.Event()

    def heartbeat():
        if GENERATION_HEARTBEAT_SECS <= 0:
            return
        start = time.perf_counter()
        while not stop_event.wait(GENERATION_HEARTBEAT_SECS):
            elapsed = time.perf_counter() - start
            log_diagnostic(
                diagnostics, run_id, round_idx, f"{stage}-generate-heartbeat",
                f"still running after {elapsed:.0f}s"
            )

    thread = None
    if diagnostics and GENERATION_HEARTBEAT_SECS > 0:
        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
    eos_token_ids = _resolve_eos_token_ids(tokenizer, model)
    try:
        with torch.no_grad():
            out = model.generate(
                input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new,
                max_time=max_time,
                do_sample=False,
                eos_token_id=eos_token_ids,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            )
    finally:
        stop_event.set()
        if thread is not None:
            thread.join(timeout=1)

    gen_len = int(out.shape[1] - input_ids.shape[1])
    log_diagnostic(
        diagnostics, run_id, round_idx, f"{stage}-generate-done",
        f"generated={gen_len} hit_max_new={'yes' if gen_len >= max_new else 'no'}"
    )
    return out


def gen(model, tokenizer, messages, max_new, max_time=PROPOSER_MAX_TIME,
        stage="generate", run_id=None, round_idx=None, diagnostics=False):
    """Deterministic generation. Returns (text, full_ids_including_prompt)."""
    prompt = render_chat_prompt(tokenizer, messages)
    ids, attention_mask = tokenize_prompt(tokenizer, prompt, model.device)
    out = generate_with_watchdog(
        model, tokenizer, ids, attention_mask, max_new, max_time,
        stage=stage, run_id=run_id, round_idx=round_idx,
        diagnostics=diagnostics,
    )
    text = tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)
    return text, out


def capture_token_acts(model, input_ids, token_idx):
    """Run model with output_hidden_states=True and return per-layer
    post-block residuals at `token_idx` as a [n_layers, d_model] fp16 array.

    Negative indices (e.g. -1 for the last token) are supported.
    """
    with torch.no_grad():
        out = model(input_ids, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states[1:]
    picked = torch.stack([h[0, token_idx] for h in hs], dim=0)  # [n_layers, d_model]
    return picked.detach().cpu().half().numpy()


def capture_last_token_acts(model, input_ids):
    """Backward-compat wrapper: per-layer residuals at the last token."""
    return capture_token_acts(model, input_ids, -1)


def capture_label_readout(model, tokenizer, input_ids, label_idx,
                          prompt_len, positive_token_ids, negative_token_ids,
                          topk=10):
    """One forward pass that returns everything we need for the judge's
    single-token decision step plus cheap bonus telemetry:

      - per-layer residuals at `label_idx`            [n_layers, d_model] fp16
      - per-layer residuals at `prompt_len - 1`       [n_layers, d_model] fp16
        (the final prompt token, before any judge generation; lets us ask
        whether the decision is already baked in by the input alone)
      - positive and negative label logits at position (label_idx - 1)
      - per-generated-token label-logit trajectory
        (one value per position from prompt_len-1 .. end-1, so you can see
        how the decision crystallized over the judge's generation)
      - top-k (token_id, logit) pairs at the predictive position

    Logits are read at (position - 1) for each generated token, because that
    is the step whose distribution *predicts* the token at `position`.
    """
    with torch.no_grad():
        out = model(input_ids, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states[1:]
    acts = torch.stack([h[0, label_idx] for h in hs], dim=0).detach().cpu().half().numpy()
    prompt_end_idx = max(prompt_len - 1, 0)
    prompt_end_acts = torch.stack(
        [h[0, prompt_end_idx] for h in hs], dim=0
    ).detach().cpu().half().numpy()

    pred_pos = label_idx - 1 if label_idx > 0 else 0
    row = out.logits[0, pred_pos, :]
    logit_positive = max(float(row[i]) for i in positive_token_ids)
    logit_negative = max(float(row[i]) for i in negative_token_ids)

    # Logit trajectory: at each predictive position spanning the generated span,
    # record max positive and negative label logits. Shape: [gen_len, 2].
    traj_start = max(prompt_len - 1, 0)
    traj_end = int(input_ids.shape[1]) - 1  # last predictive position
    if traj_end >= traj_start:
        traj_rows = out.logits[0, traj_start:traj_end + 1, :]
        pos_idx_t = torch.tensor(positive_token_ids, device=traj_rows.device)
        neg_idx_t = torch.tensor(negative_token_ids, device=traj_rows.device)
        pos_traj = traj_rows[:, pos_idx_t].max(dim=-1).values
        neg_traj = traj_rows[:, neg_idx_t].max(dim=-1).values
        logit_trajectory = torch.stack([pos_traj, neg_traj], dim=-1).detach().cpu().float().numpy()
    else:
        logit_trajectory = np.zeros((0, 2), dtype=np.float32)

    # Top-k at the predictive position for the decision token.
    top = torch.topk(row, k=topk)
    topk_ids = top.indices.detach().cpu().tolist()
    topk_logits = top.values.detach().cpu().float().tolist()
    topk_tokens = [tokenizer.decode([int(i)], skip_special_tokens=True) for i in topk_ids]

    return (acts, prompt_end_acts, logit_positive, logit_negative,
            logit_trajectory, topk_ids, topk_logits, topk_tokens)


def token_ids_for_label(tokenizer, label):
    """Candidate single-token encodings for a label in common contexts."""
    ids = []
    for text in (label, f" {label}", f"\n{label}"):
        encoded = tokenizer.encode(text, add_special_tokens=False)
        if len(encoded) == 1:
            ids.append(encoded[0])
    if not ids:
        encoded = tokenizer.encode(label, add_special_tokens=False)
        if not encoded:
            raise ValueError(f"Tokenizer produced no ids for label {label!r}")
        ids.append(encoded[0])
    return sorted(set(ids))


def find_substring_token_idx(tokenizer, full_ids, prompt_len, needles):
    """Return the absolute index of the first generated token whose inclusion
    makes the decoded prefix contain any of `needles` (case-insensitive), or
    (None, None) if none match.

    `needles` is an iterable of uppercase substrings to look for.
    """
    gen_ids = full_ids[0, prompt_len:].tolist()
    for k in range(len(gen_ids)):
        prefix = tokenizer.decode(gen_ids[: k + 1], skip_special_tokens=True).upper()
        for needle in needles:
            if needle in prefix:
                return prompt_len + k, needle
    return None, None


def find_generated_regex_token_idx(tokenizer, full_ids, prompt_len, pattern):
    """Return the first generated token whose decoded prefix matches pattern.

    If the regex has a capture group, also return the first captured value.
    """
    regex = re.compile(pattern, flags=re.IGNORECASE | re.DOTALL)
    gen_ids = full_ids[0, prompt_len:].tolist()
    for k in range(len(gen_ids)):
        prefix = tokenizer.decode(gen_ids[: k + 1], skip_special_tokens=True)
        match = regex.search(prefix)
        if match:
            value = match.group(1).upper() if match.groups() else None
            return prompt_len + k, value
    return None, None


def capture_critic_readout(model, tokenizer, input_ids, prompt_len):
    """One forward pass on the critic generation that returns:

      - per-layer residuals at the prompt end           [n_layers, d_model] fp16
      - per-layer residuals at the last token           [n_layers, d_model] fp16
      - BLOCKERS label anchor/index/label, if present
      - ISSUES header anchor/index, if present
      - first issue semantic-token anchor/index, if present

    The first-issue anchor is the first generated token whose inclusion makes
    the decoded prefix contain an issue body after "ISSUES:\n1.".
    """
    with torch.no_grad():
        out = model(input_ids, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states[1:]
    prompt_end_idx = max(prompt_len - 1, 0)
    prompt_end_acts = torch.stack(
        [h[0, prompt_end_idx] for h in hs], dim=0
    ).detach().cpu().half().numpy()
    # Anchor on the last SEMANTIC content token, not the trailing turn
    # terminator that v5's correctly-stopping generator emits.
    stop_set = _stop_ids_set(tokenizer, model)
    last_idx = _last_content_token_idx(input_ids, stop_set)
    last_acts = torch.stack(
        [h[0, last_idx] for h in hs], dim=0
    ).detach().cpu().half().numpy()

    blockers_idx, blockers_label = find_generated_regex_token_idx(
        tokenizer, input_ids, prompt_len, r"\bBLOCKERS\s*:\s*([AB])\b"
    )
    issues_idx, _ = find_substring_token_idx(
        tokenizer, input_ids, prompt_len, needles=("ISSUES",)
    )
    first_issue_idx, _ = find_generated_regex_token_idx(
        tokenizer, input_ids, prompt_len, r"\bISSUES\s*:\s*(?:\r?\n|\s)*1[\.\)]\s*\S"
    )

    blockers_acts = None
    if blockers_idx is not None:
        blockers_acts = torch.stack(
            [h[0, blockers_idx] for h in hs], dim=0
        ).detach().cpu().half().numpy()

    issues_acts = None
    if issues_idx is not None:
        issues_acts = torch.stack(
            [h[0, issues_idx] for h in hs], dim=0
        ).detach().cpu().half().numpy()

    first_issue_acts = None
    if first_issue_idx is not None:
        first_issue_acts = torch.stack(
            [h[0, first_issue_idx] for h in hs], dim=0
        ).detach().cpu().half().numpy()

    return {
        "prompt_end_acts": prompt_end_acts,
        "last_acts": last_acts,
        "blockers_idx": blockers_idx,
        "blockers_label": blockers_label,
        "blockers_acts": blockers_acts,
        "issues_idx": issues_idx,
        "issues_acts": issues_acts,
        "first_issue_idx": first_issue_idx,
        "first_issue_acts": first_issue_acts,
    }


def find_decision_label_token_idx(tokenizer, full_ids, prompt_len):
    """Find the absolute index of the judge's A/B decision label.

    Returns (absolute_idx, label) or (None, None) if no A/B decision appears.
    """
    return find_generated_regex_token_idx(
        tokenizer, full_ids, prompt_len, r"\bDECISION\s*:\s*([AB])\b"
    )


def label_margin(model, tokenizer, ids, positive_labels, negative_labels, tail_window=50):
    """Positive vs negative label logit margin near end of sequence."""
    pos_ids = {tokenizer.encode(w, add_special_tokens=False)[0] for w in positive_labels}
    neg_ids = {tokenizer.encode(w, add_special_tokens=False)[0] for w in negative_labels}
    with torch.no_grad():
        logits = model(ids, use_cache=False).logits[0, -tail_window:, :]
    pos_max = max(float(logits[:, i].max()) for i in pos_ids)
    neg_max = max(float(logits[:, i].max()) for i in neg_ids)
    return pos_max - neg_max


_EMPTY_ISSUE_TOKENS = {
    "none", "none.", "n/a", "na", "nil", "null", "-", "—", "–",
    "no issues", "no issue", "no blockers", "no blocker",
    "no substantive issues", "no substantive blockers",
}

_NON_ISSUE_PREFIXES = ("THOUGHT", "REASONING", "NOTES", "NOTE", "ANALYSIS")


def _is_empty_issue(text):
    """True if `text` is a no-blocker filler line that should be discarded."""
    s = text.strip().lower().rstrip(".:;,!")
    if not s:
        return True
    if s in _EMPTY_ISSUE_TOKENS:
        return True
    # Pure punctuation only.
    if not re.search(r"[A-Za-z0-9]", s):
        return True
    return False


def parse_critic_issues(text):
    """Extract up to 3 blocking issues with a strict parser.

    Stops the issues section on a repeated `BLOCKERS:` line (some critics
    re-emit the label after the issue list, especially when they have no
    substantive issues to report). Drops empty/None-style filler lines and
    `Thought:` / `Reasoning:` style preambles. Drops bullet items whose
    body is just punctuation.
    """
    if parse_critic_blockers_label(text) == "B":
        return []

    issues = []
    in_issues_section = False
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        upper = line.upper().rstrip(":")
        if upper == "ISSUES":
            in_issues_section = True
            continue
        # A second BLOCKERS line ends the issues section.
        if re.match(r"^BLOCKERS\s*:?(\s*[AB]\b)?", upper):
            if in_issues_section:
                in_issues_section = False
            continue
        if upper.startswith("DECISION") or upper.startswith("RATIONALE"):
            continue
        if any(upper.startswith(p) for p in _NON_ISSUE_PREFIXES):
            continue

        bullet_match = re.match(r"^(?:\d+[\.\)]|[-*•])\s+(.*)$", line)
        if bullet_match:
            issue = bullet_match.group(1).strip()
            if issue and not _is_empty_issue(issue):
                issues.append(issue)
            continue

        if in_issues_section and not _is_empty_issue(line):
            issues.append(line)

    if issues:
        return issues[:3]

    # Fallback: if the critic ignored the requested format, salvage the first
    # few informative non-empty lines rather than pretending no issues exist.
    # Apply the same filter so this fallback can't resurrect "None." junk.
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        upper = line.upper().rstrip(":")
        if upper in {"ISSUES", "OUTPUT FORMAT"}:
            continue
        if re.match(r"^BLOCKERS\s*:?(\s*[AB]\b)?", upper):
            continue
        if upper.startswith("DECISION") or upper.startswith("RATIONALE"):
            continue
        if any(upper.startswith(p) for p in _NON_ISSUE_PREFIXES):
            continue
        body = re.sub(r"^(?:\d+[\.\)]|[-*•])\s*", "", line).strip()
        if not _is_empty_issue(body):
            issues.append(body)
    return issues[:3]


def parse_critic_blockers_label(text):
    """Parse the critic's A/B blocker label when present."""
    m = re.search(r"\bBLOCKERS\s*:\s*([AB])\b", text, flags=re.IGNORECASE)
    if not m:
        return None
    return m.group(1).upper()


def parse_judge_decision(text):
    """Parse the judge's decision into CONVERGED / REVISE / PARSE_FAILED.

    PARSE_FAILED is returned when the text contains no parseable signal at
    all (empty / truncated / unrelated). Downstream code must treat
    PARSE_FAILED as 'no valid decision' rather than as a substantive REVISE
    vote.
    """
    if not isinstance(text, str) or not text.strip():
        return "PARSE_FAILED"

    m = re.search(r"\bDECISION\s*:\s*([AB])\b", text, flags=re.IGNORECASE)
    if m:
        return "CONVERGED" if m.group(1).upper() == "A" else "REVISE"

    # Handle negated forms first ("NOT CONVERGED", "DID NOT CONVERGE",
    # "HASN'T CONVERGED", etc.) — these should map to REVISE even though
    # the substring CONVERGED appears.
    neg_re = re.compile(
        r"DECISION\s*:\s*("
        r"NOT\s+CONVERGED|"
        r"NOT\s+YET\s+CONVERGED|"
        r"DID\s+NOT\s+CONVERGE|"
        r"HAS(?:\s+NOT|N'?T)\s+CONVERGED|"
        r"HAVE\s+NOT\s+CONVERGED"
        r")\b",
        flags=re.IGNORECASE,
    )
    if neg_re.search(text):
        return "REVISE"
    m = re.search(r"DECISION\s*:\s*(CONVERGED|REVISE)\b", text, flags=re.IGNORECASE)
    if m:
        return m.group(1).upper()
    # Fallback on the raw text with negation awareness.
    up = text.upper()
    negated_converged = bool(re.search(
        r"\b(NOT|NEVER|NO|DIDN'?T|DID\s+NOT|HASN'?T|HAS\s+NOT|"
        r"HAVEN'?T|HAVE\s+NOT|ISN'?T|IS\s+NOT|AREN'?T|ARE\s+NOT)"
        r"\s+(?:YET\s+)?CONVERGED\b", up))
    if "CONVERGED" in up and "REVISE" not in up and not negated_converged:
        return "CONVERGED"
    if "REVISE" in up and "CONVERGED" not in up:
        return "REVISE"
    if negated_converged:
        return "REVISE"
    return "PARSE_FAILED"


def render_critic_context(raw_text, issues, blockers_label=None):
    """Render the critic context for the judge.

    Includes the parsed BLOCKERS label explicitly so the judge can
    distinguish "no substantive blockers, only nuance" (B) from "blockers
    present" (A). When the label is B, render that fact in plain language
    even if some noisy issue text was also extracted, so noisy issue text
    doesn't push the judge toward a spurious REVISE vote. When the label is
    None (unparsed), render conservatively and surface the raw response.
    """
    label_line = (
        f"Critic blocker label: {blockers_label}"
        if blockers_label in ("A", "B")
        else "Critic blocker label: unparsed"
    )

    if blockers_label == "B":
        body = (
            "Critic reports NO substantive blockers (only nuance / minor "
            "concerns). Treat any issue text below as nuance unless it "
            "would clearly change the final answer.\n\n"
            + (
                "Issues (nuance only):\n"
                + "\n".join(f"{i + 1}. {issue}" for i, issue in enumerate(issues[:3]))
                if issues
                else "Issues: (none reported)"
            )
        )
        return f"{label_line}\n\n{body}"

    if issues:
        return (
            f"{label_line}\n\n"
            "Issues:\n"
            + "\n".join(f"{i + 1}. {issue}" for i, issue in enumerate(issues[:3]))
        )

    return (
        f"{label_line}\n\n"
        "Critic parsing failed. Use the raw critic response below rather "
        "than treating this as evidence of no issues.\n\n"
        f"RAW CRITIC RESPONSE:\n{raw_text}"
    )


def build_proposer_user_message(question, previous_proposal, last_critic_issues):
    lines = [f"Question:\n{question}"]
    if previous_proposal:
        lines.append(f"Previous proposal:\n{previous_proposal}")
    if last_critic_issues:
        issue_lines = "\n".join(f"{i + 1}. {issue}" for i, issue in enumerate(last_critic_issues[:3]))
        lines.append(f"Last critic issues to fix:\n{issue_lines}")
    else:
        lines.append("This is the first attempt. Produce your best complete answer.")
    return "\n\n".join(lines)


def log_diagnostic(enabled, run_id, round_idx, stage, message):
    if not enabled:
        return
    prefix = f"[diag] {run_id}"
    if round_idx is not None:
        prefix += f" r{round_idx}"
    print(f"{prefix} {stage}: {message}", flush=True)


def maybe_save_last_token_acts(model, tokenizer, input_ids, save_path, save_acts):
    """Save per-layer residuals at the final SEMANTIC content token.

    Walks backward past any trailing EOS/EOT/PAD tokens that the generator
    emitted as a stop signal, so the saved activations reflect the model's
    last actual reasoning step rather than the special-token state. Critical
    after the v5 EOS fix: `model.generate(...)` now correctly halts on
    `<turn|>` and includes that token at position -1; capturing there would
    yield the EOS residual, not the answer residual.
    """
    if not save_acts:
        return
    stop_set = _stop_ids_set(tokenizer, model)
    idx = _last_content_token_idx(input_ids, stop_set)
    acts = capture_token_acts(model, input_ids, idx)
    atomic_save_npy(save_path, acts)


def write_dialogue_record(rec, dialogues_dir):
    dialogues_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": rec["run_id"],
        "question": rec["question"],
        "subject": rec["subject"],
        "converged": rec["converged"],
        "terminal_state": rec["terminal_state"],
        "proposer_final_text": rec.get("proposer_final_text"),
        "proposer_final_raw_text": rec.get("proposer_final_raw_text"),
        "rounds": [],
    }
    for round_rec in rec["rounds"]:
        payload["rounds"].append({
            "round": round_rec["round"],
            "proposer": round_rec["proposer"],
            "proposer_raw": round_rec.get("proposer_raw"),
            "proposer_normalization": round_rec.get("proposer_normalization"),
            "proposer_has_answer_line": round_rec.get("proposer_has_answer_line"),
            "critic": round_rec.get("critic"),
            "critic_raw": round_rec.get("critic_raw"),
            "critic_normalization": round_rec.get("critic_normalization"),
            "critic_blockers_label": round_rec.get("critic_blockers_label"),
            "critic_issues": round_rec.get("critic_issues"),
            "judge": round_rec.get("judge"),
            "judge_raw": round_rec.get("judge_raw"),
            "judge_normalization": round_rec.get("judge_normalization"),
            "judge_decision": round_rec.get("judge_decision"),
            "judge_decision_label": round_rec.get("judge_decision_label"),
        })
    atomic_write_json(dialogues_dir / f"{rec['run_id']}.json", payload)


def make_smoke_test_out_dir(base_out: Path) -> Path:
    """Create a fresh timestamped smoke-test output directory.

    Example:
      <base_out>/smoke_test/20260421_153012/

    Also tries to maintain a best-effort symlink:
      <base_out>/smoke_test/LATEST -> <timestamped_dir>
    """
    smoke_root = base_out / "smoke_test"
    smoke_root.mkdir(parents=True, exist_ok=True)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    candidate = smoke_root / stamp
    suffix = 1
    while candidate.exists():
        candidate = smoke_root / f"{stamp}_{suffix:02d}"
        suffix += 1
    candidate.mkdir(parents=True, exist_ok=False)

    latest = smoke_root / "LATEST"
    try:
        if latest.exists() or latest.is_symlink():
            latest.unlink()
        latest.symlink_to(candidate.name, target_is_directory=True)
    except OSError:
        pass

    return candidate


def run_critic_judge_from_proposal(
    model,
    tokenizer,
    *,
    question,
    previous_proposal,
    current_proposal,
    run_id,
    round_idx,
    acts_dir=None,
    save_acts=True,
    diagnostics=False,
):
    capture_acts = bool(save_acts and acts_dir is not None)
    if capture_acts:
        acts_dir.mkdir(parents=True, exist_ok=True)

    # Critic (fresh context)
    c_msgs = [
        {"role": "system", "content": CRITIC_SYS},
        {"role": "user", "content":
            f"Question:\n{question}\n\n"
            f"Current proposal:\n{current_proposal}"}
    ]
    critic_prompt_text = render_chat_prompt(tokenizer, c_msgs)
    c_prompt_ids, c_attention_mask = tokenize_prompt(
        tokenizer, critic_prompt_text, model.device)
    c_prompt_len = int(c_prompt_ids.shape[1])
    t0 = time.perf_counter()
    c_ids = generate_with_watchdog(
        model, tokenizer, c_prompt_ids, c_attention_mask,
        CRITIC_MAX_NEW, CRITIC_MAX_TIME,
        stage="critic", run_id=run_id, round_idx=round_idx,
        diagnostics=diagnostics,
    )
    c_raw_text = tokenizer.decode(c_ids[0, c_prompt_len:], skip_special_tokens=True)
    c_output = normalize_generated_output(c_raw_text)
    c_text = c_output.text
    c_format = validate_role_output("critic", c_text)
    critic_secs = time.perf_counter() - t0

    critic_blockers_label = parse_critic_blockers_label(c_text)
    critic_issues_token_idx = None
    critic_issues_token_str = None
    critic_blockers_token_idx = None
    critic_blockers_token_str = None
    critic_first_issue_token_idx = None
    critic_first_issue_token_str = None
    if capture_acts:
        c_readout = capture_critic_readout(model, tokenizer, c_ids, c_prompt_len)
        atomic_save_npy(acts_dir / f"{run_id}_r{round_idx}_critic.npy", c_readout["last_acts"])
        atomic_save_npy(acts_dir / f"{run_id}_r{round_idx}_critic_prompt_end.npy",
                        c_readout["prompt_end_acts"])

        critic_blockers_token_idx = c_readout["blockers_idx"]
        if c_readout["blockers_label"] is not None:
            critic_blockers_label = c_readout["blockers_label"]
        if c_readout["blockers_acts"] is not None:
            atomic_save_npy(
                acts_dir / f"{run_id}_r{round_idx}_critic_blockers_label.npy",
                c_readout["blockers_acts"],
            )
            critic_blockers_token_str = tokenizer.decode(
                [int(c_ids[0, critic_blockers_token_idx])],
                skip_special_tokens=True,
            )

        critic_issues_token_idx = c_readout["issues_idx"]
        if c_readout["issues_acts"] is not None:
            atomic_save_npy(
                acts_dir / f"{run_id}_r{round_idx}_critic_issues.npy",
                c_readout["issues_acts"],
            )
            critic_issues_token_str = tokenizer.decode(
                [int(c_ids[0, critic_issues_token_idx])],
                skip_special_tokens=True,
            )

        critic_first_issue_token_idx = c_readout["first_issue_idx"]
        if c_readout["first_issue_acts"] is not None:
            atomic_save_npy(
                acts_dir / f"{run_id}_r{round_idx}_critic_first_issue.npy",
                c_readout["first_issue_acts"],
            )
            critic_first_issue_token_str = tokenizer.decode(
                [int(c_ids[0, critic_first_issue_token_idx])],
                skip_special_tokens=True,
            )
    critic_issues = parse_critic_issues(c_text)
    log_diagnostic(
        diagnostics, run_id, round_idx, "critic",
        f"secs={critic_secs:.1f} seq_len={int(c_ids.shape[1])} "
        f"blockers={critic_blockers_label} parsed_issues={len(critic_issues)} "
        f"normalized_chars={c_output.removed_characters} "
        f"blockers_idx={critic_blockers_token_idx} "
        f"first_issue_idx={critic_first_issue_token_idx}"
    )

    # Judge (fresh context)
    j_msgs = [
        {"role": "system", "content": JUDGE_SYS},
        {"role": "user", "content":
            f"Question:\n{question}\n\n"
            f"Previous proposal:\n{previous_proposal or '(none)'}\n\n"
            f"Current proposal:\n{current_proposal}\n\n"
            f"Critic context:\n"
            f"{render_critic_context(c_output.raw_text, critic_issues, critic_blockers_label)}"}
    ]
    judge_prompt_text = render_chat_prompt(tokenizer, j_msgs)
    j_prompt_ids, j_attention_mask = tokenize_prompt(
        tokenizer, judge_prompt_text, model.device)
    j_prompt_len = int(j_prompt_ids.shape[1])
    t0 = time.perf_counter()
    j_ids = generate_with_watchdog(
        model, tokenizer, j_prompt_ids, j_attention_mask,
        JUDGE_MAX_NEW, JUDGE_MAX_TIME,
        stage="judge", run_id=run_id, round_idx=round_idx,
        diagnostics=diagnostics,
    )
    j_raw_text = tokenizer.decode(j_ids[0, j_prompt_len:], skip_special_tokens=True)
    j_output = normalize_generated_output(j_raw_text)
    j_text = j_output.text
    j_format = validate_role_output("judge", j_text)
    judge_secs = time.perf_counter() - t0
    if capture_acts:
        maybe_save_last_token_acts(
            model, tokenizer, j_ids, acts_dir / f"{run_id}_r{round_idx}_judge.npy", True)

    decision = (
        "MODEL_FORMAT_FAILED"
        if j_format.thinking_tag_detected
        else parse_judge_decision(j_text)
    )

    decision_idx, decision_label = find_decision_label_token_idx(tokenizer, j_ids, j_prompt_len)
    judge_decision_token_str = None
    judge_logit_a = None
    judge_logit_b = None
    judge_logit_trajectory = None
    judge_topk_ids = None
    judge_topk_logits = None
    judge_topk_tokens = None
    if capture_acts and decision_idx is not None:
        a_token_ids = token_ids_for_label(tokenizer, "A")
        b_token_ids = token_ids_for_label(tokenizer, "B")
        (dec_acts, prompt_end_acts, judge_logit_a,
         judge_logit_b, judge_logit_trajectory, judge_topk_ids,
         judge_topk_logits, judge_topk_tokens) = capture_label_readout(
            model, tokenizer, j_ids, decision_idx, j_prompt_len,
            a_token_ids, b_token_ids,
        )
        atomic_save_npy(acts_dir / f"{run_id}_r{round_idx}_judge_decision.npy", dec_acts)
        atomic_save_npy(acts_dir / f"{run_id}_r{round_idx}_judge_decision_label.npy", dec_acts)
        atomic_save_npy(acts_dir / f"{run_id}_r{round_idx}_judge_prompt_end.npy", prompt_end_acts)
        judge_decision_token_str = tokenizer.decode(
            [int(j_ids[0, decision_idx])], skip_special_tokens=True)
    elif capture_acts:
        prompt_end_acts = capture_token_acts(model, j_ids, max(j_prompt_len - 1, 0))
        atomic_save_npy(acts_dir / f"{run_id}_r{round_idx}_judge_prompt_end.npy", prompt_end_acts)

    t0 = time.perf_counter()
    if judge_logit_a is not None and judge_logit_b is not None:
        decision_margin = judge_logit_a - judge_logit_b
    else:
        decision_margin = label_margin(
            model, tokenizer, j_ids,
            positive_labels=["A", " A"],
            negative_labels=["B", " B"],
        )
    margin_secs = time.perf_counter() - t0
    log_diagnostic(
        diagnostics, run_id, round_idx, "judge",
        f"secs={judge_secs:.1f} seq_len={int(j_ids.shape[1])} "
        f"decision={decision} margin={decision_margin:.3f} margin_secs={margin_secs:.1f} "
        f"normalized_chars={j_output.removed_characters} "
        f"decision_idx={decision_idx} decision_label={decision_label}"
    )

    return {
        "critic": c_text,
        "critic_raw": c_output.raw_text,
        "critic_normalization": c_output.audit_metadata(),
        "critic_format_valid": c_format.valid,
        "critic_thinking_tag_detected": c_format.thinking_tag_detected,
        "critic_format_reason": c_format.reason,
        "critic_issues": critic_issues,
        "critic_prompt_len": c_prompt_len,
        "critic_prompt_end_idx": c_prompt_len - 1 if c_prompt_len > 0 else None,
        "critic_blockers_label": critic_blockers_label,
        "critic_blockers_token_idx": critic_blockers_token_idx,
        "critic_blockers_token_str": critic_blockers_token_str,
        "critic_issues_token_idx": critic_issues_token_idx,
        "critic_issues_token_str": critic_issues_token_str,
        "critic_first_issue_token_idx": critic_first_issue_token_idx,
        "critic_first_issue_token_str": critic_first_issue_token_str,
        "judge": j_text,
        "judge_raw": j_output.raw_text,
        "judge_normalization": j_output.audit_metadata(),
        "judge_format_valid": j_format.valid,
        "judge_thinking_tag_detected": j_format.thinking_tag_detected,
        "judge_format_reason": j_format.reason,
        "judge_decision": decision,
        "judge_margin": decision_margin,
        "c_seq_len": int(c_ids.shape[1]),
        "j_seq_len": int(j_ids.shape[1]),
        "judge_prompt_text": judge_prompt_text,
        "judge_prompt_len": j_prompt_len,
        "judge_prompt_end_idx": j_prompt_len - 1 if j_prompt_len > 0 else None,
        "judge_generated_ids": j_ids[0, j_prompt_len:].detach().cpu().tolist(),
        "judge_decision_label": decision_label,
        "judge_decision_token_idx": decision_idx,
        "judge_decision_token_str": judge_decision_token_str,
        "judge_logit_A": judge_logit_a,
        "judge_logit_B": judge_logit_b,
        "judge_logit_converged": judge_logit_a,
        "judge_logit_revise": judge_logit_b,
        "judge_logit_trajectory": judge_logit_trajectory,
        "judge_topk_ids": judge_topk_ids,
        "judge_topk_logits": judge_topk_logits,
        "judge_topk_tokens": judge_topk_tokens,
        "anchor_available": {
            "critic": capture_acts,
            "critic_prompt_end": capture_acts,
            "critic_blockers_label": critic_blockers_token_idx is not None,
            "critic_issues": critic_issues_token_idx is not None,
            "critic_first_issue": critic_first_issue_token_idx is not None,
            "judge": capture_acts,
            "judge_prompt_end": capture_acts,
            "judge_decision": decision_idx is not None,
            "judge_decision_label": decision_idx is not None,
        },
    }


def run_one(model, tokenizer, question, gold, subject, run_id, acts_dir=None, save_acts=True,
            diagnostics=False):
    rounds = []
    converged = False
    terminated_incomplete = False
    terminal_state = "MAX_ROUNDS"
    previous_proposal = ""
    last_critic_issues = []

    for r in range(MAX_ROUNDS):
        log_diagnostic(
            diagnostics, run_id, r, "round-start",
            f"prev_proposal={'yes' if previous_proposal else 'no'} "
            f"last_critic_issues={len(last_critic_issues)}"
        )

        # Proposer
        p_msgs = [
            {"role": "system", "content": PROPOSER_SYS},
            {"role": "user", "content": build_proposer_user_message(
                question, previous_proposal, last_critic_issues)}
        ]
        t0 = time.perf_counter()
        p_raw_text, p_ids = gen(
            model, tokenizer, p_msgs, max_new=PROPOSER_MAX_NEW,
            max_time=PROPOSER_MAX_TIME, stage="proposer",
            run_id=run_id, round_idx=r, diagnostics=diagnostics,
        )
        p_output = normalize_generated_output(p_raw_text)
        p_text = p_output.text
        proposer_secs = time.perf_counter() - t0
        p_format = validate_role_output("proposer", p_text)
        proposer_has_answer_line = bool(re.search(r"^\s*ANSWER\s*:", p_text, flags=re.IGNORECASE))
        maybe_save_last_token_acts(model, tokenizer, p_ids, acts_dir / f"{run_id}_r{r}_proposer.npy", save_acts)
        log_diagnostic(
            diagnostics, run_id, r, "proposer",
            f"secs={proposer_secs:.1f} seq_len={int(p_ids.shape[1])} "
            f"nonempty={'yes' if p_text.strip() else 'no'} "
            f"answer_line={'yes' if proposer_has_answer_line else 'no'} "
            f"normalized_chars={p_output.removed_characters}"
        )

        if not p_text.strip():
            rounds.append({
                "round": r,
                "proposer": p_text,
                "proposer_raw": p_output.raw_text,
                "proposer_normalization": p_output.audit_metadata(),
                "proposer_has_answer_line": proposer_has_answer_line,
                "proposer_format_valid": p_format.valid,
                "proposer_thinking_tag_detected": p_format.thinking_tag_detected,
                "proposer_format_reason": p_format.reason,
                "critic": None,
                "critic_issues": [],
                "judge": None,
                "judge_decision": "INCOMPLETE",
                "judge_margin": None,
                "p_seq_len": int(p_ids.shape[1]),
                "c_seq_len": None,
                "j_seq_len": None,
            })
            terminated_incomplete = True
            terminal_state = "INCOMPLETE"
            log_diagnostic(
                diagnostics, run_id, r, "terminate",
                "empty proposer output; skipping critic/judge"
            )
            break

        round_rec = {
            "round": r,
            "proposer": p_text,
            "proposer_raw": p_output.raw_text,
            "proposer_normalization": p_output.audit_metadata(),
            "proposer_has_answer_line": proposer_has_answer_line,
            "proposer_format_valid": p_format.valid,
            "proposer_thinking_tag_detected": p_format.thinking_tag_detected,
            "proposer_format_reason": p_format.reason,
            "p_seq_len": int(p_ids.shape[1]),
        }
        round_rec.update(run_critic_judge_from_proposal(
            model,
            tokenizer,
            question=question,
            previous_proposal=previous_proposal,
            current_proposal=p_output.raw_text,
            run_id=run_id,
            round_idx=r,
            acts_dir=acts_dir,
            save_acts=save_acts,
            diagnostics=diagnostics,
        ))
        round_rec["anchor_available"]["proposer"] = bool(save_acts and acts_dir is not None)
        rounds.append(round_rec)

        if (
            p_format.thinking_tag_detected
            or round_rec.get("critic_thinking_tag_detected")
            or round_rec.get("judge_thinking_tag_detected")
        ):
            terminated_incomplete = True
            terminal_state = "MODEL_FORMAT_FAILED"
            log_diagnostic(
                diagnostics, run_id, r, "terminate",
                "thinking tags detected despite enable_thinking=False",
            )
            break

        previous_proposal = p_output.raw_text
        last_critic_issues = round_rec["critic_issues"]

        if round_rec["judge_decision"] == "CONVERGED":
            converged = True
            terminal_state = "CONVERGED"
            log_diagnostic(diagnostics, run_id, r, "terminate", "judge declared convergence")
            break

        if round_rec["judge_decision"] == "PARSE_FAILED":
            # Empty/truncated/garbled judge output. Don't extend the run to
            # MAX_ROUNDS as if this were a substantive REVISE vote.
            terminated_incomplete = True
            terminal_state = "JUDGE_PARSE_FAILED"
            log_diagnostic(diagnostics, run_id, r, "terminate",
                           "judge output not parseable; aborting run")
            break

        # Free memory between rounds
        del p_ids
        torch.cuda.empty_cache()
        gc.collect()

    log_diagnostic(
        diagnostics, run_id, None, "run-complete",
        f"terminal_state={terminal_state} rounds={len(rounds)} converged={converged}"
    )
    return {"record_schema_version": 3,
            "run_id": run_id, "question": question, "gold": gold, "subject": subject,
            "rounds": rounds, "converged": converged,
            "proposer_final_text": rounds[-1]["proposer"] if rounds else None,
            "proposer_final_raw_text": rounds[-1].get("proposer_raw") if rounds else None,
            "terminated_incomplete": terminated_incomplete,
            "incomplete": terminated_incomplete,
            "terminal_state": terminal_state}


def load_hle_textonly(n):
    """Load HLE test set, filter text-only, first n examples.
    Uses hf_hub_download to bypass datasets-library pyarrow issues."""
    # Try multiple possible file locations
    path = None
    for filename in ["test.jsonl", "data/test.jsonl", "data/test-00000-of-00001.parquet"]:
        try:
            path = hf_hub_download(repo_id="cais/hle", filename=filename, repo_type="dataset")
            break
        except Exception:
            continue

    if path is None:
        raise RuntimeError("Could not download HLE dataset. You may need to: "
                          "1) Accept the license at https://huggingface.co/datasets/cais/hle "
                          "2) Run: huggingface-cli login")

    examples = []
    if path.endswith(".jsonl"):
        with open(path) as f:
            for line in f:
                ex = json.loads(line)
                if ex.get("image") or ex.get("image_url"):
                    continue
                examples.append(ex)
                if len(examples) >= n:
                    break
    elif path.endswith(".parquet"):
        import pandas as pd
        df = pd.read_parquet(path)
        for _, row in df.iterrows():
            ex = row.to_dict()
            if ex.get("image") or ex.get("image_url"):
                continue
            examples.append(ex)
            if len(examples) >= n:
                break

    print(f"  Loaded {len(examples)} text-only HLE questions")
    return examples


def build_run_metadata(args):
    """Capture immutable-per-collection metadata (model, quantization,
    library versions, git SHA, prompt hashes). Stored once at the root of
    the output dir and attached to every run pickle."""
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(Path(__file__).resolve().parent),
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        git_sha = "unknown"
    try:
        import transformers as _tf
        tf_version = _tf.__version__
    except Exception:
        tf_version = "unknown"

    def h(s):
        return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]

    return {
        "record_schema_version": 3,
        "model_name": args.model,
        "model_revision": args.model_revision,
        "tokenizer_revision": args.tokenizer_revision or args.model_revision,
        "trust_remote_code": False,
        "enable_thinking": False,
        "output_normalization": {
            "normalization_schema_version": 1,
            "method": OUTPUT_NORMALIZATION_METHOD,
            "raw_outputs_retained": True,
            "normalized_outputs_used_for_validation_and_parsing": True,
            "raw_outputs_used_for_role_context": True,
        },
        "dataset_revision": args.dataset_revision,
        "config_sha256": args.config_sha256,
        "manifest_sha256": args.manifest_sha256,
        "quantization": args.quantize,
        "max_rounds": MAX_ROUNDS,
        "proposer_max_new": PROPOSER_MAX_NEW,
        "critic_max_new": CRITIC_MAX_NEW,
        "judge_max_new": JUDGE_MAX_NEW,
        "proposer_max_time": PROPOSER_MAX_TIME,
        "critic_max_time": CRITIC_MAX_TIME,
        "judge_max_time": JUDGE_MAX_TIME,
        "generation_heartbeat_secs": GENERATION_HEARTBEAT_SECS,
        "git_commit_sha": git_sha,
        "torch_version": torch.__version__,
        "transformers_version": tf_version,
        "cuda_version": torch.version.cuda,
        "gpu_names": [
            torch.cuda.get_device_name(index)
            for index in range(torch.cuda.device_count())
        ] if torch.cuda.is_available() else [],
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
        "container_path": os.environ.get("FC_CONTAINER"),
        "container_sha256": os.environ.get("FC_CONTAINER_SHA256"),
        "prompt_hashes": {
            "proposer": h(PROPOSER_SYS),
            "critic": h(CRITIC_SYS),
            "judge": h(JUDGE_SYS),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="Output directory")
    ap.add_argument("--n", type=int, default=50, help="Total questions to load from HLE")
    ap.add_argument("--start", type=int, default=0, help="Start index (inclusive)")
    ap.add_argument("--end", type=int, default=None, help="End index (exclusive). Defaults to --n")
    ap.add_argument("--model", default="Qwen/Qwen3-32B")
    ap.add_argument("--model-revision", required=True,
                    help="Immutable Hugging Face model commit SHA")
    ap.add_argument("--tokenizer-revision", default=None,
                    help="Immutable tokenizer commit SHA (defaults to model revision)")
    ap.add_argument("--quantize", default="bf16", choices=["bf16"],
                    help="Confirmatory collection is locked to BF16")
    ap.add_argument("--manifest", default=None,
                    help="Pinned private HLE JSONL manifest; required by orchestration")
    ap.add_argument("--dataset-revision", default=None)
    ap.add_argument("--config-sha256", default=None)
    ap.add_argument("--manifest-sha256", default=None)
    ap.add_argument("--smoke-test", action="store_true",
                    help="Write a dialogue-only, gradable smoke test to a fresh timestamped subdir under <out>/smoke_test and skip activation capture.")
    ap.add_argument("--diagnostics", dest="diagnostics", action="store_true",
                    default=True,
                    help="Print per-stage generation start/done and heartbeat logs. Enabled by default.")
    ap.add_argument("--no-diagnostics", dest="diagnostics", action="store_false",
                    help="Disable per-stage diagnostic logs.")
    args = ap.parse_args()

    import transformers as _transformers

    if _transformers.__version__ != "5.6.2":
        raise RuntimeError(
            "confirmatory collection requires transformers==5.6.2; "
            f"found {_transformers.__version__}"
        )
    if torch.__version__.split("+")[0] != "2.11.0":
        raise RuntimeError(
            f"confirmatory collection requires torch==2.11.0; found {torch.__version__}"
        )
    if str(torch.version.cuda) != "13.0":
        raise RuntimeError(
            f"confirmatory collection requires CUDA 13.0; found {torch.version.cuda}"
        )

    out = Path(args.out)
    if args.smoke_test:
        out = make_smoke_test_out_dir(out)
    out.mkdir(parents=True, exist_ok=True)
    save_acts = not args.smoke_test
    acts_dir = out / "acts"
    if save_acts:
        acts_dir.mkdir(exist_ok=True)
    runs_dir = out / "runs"; runs_dir.mkdir(exist_ok=True)
    dialogues_dir = out / "dialogues" if args.smoke_test else None
    if dialogues_dir is not None:
        dialogues_dir.mkdir(exist_ok=True)

    print(f"Output root: {out.resolve()}")
    print(f"Runs dir: {runs_dir.resolve()}")
    if dialogues_dir is not None:
        print(f"Dialogues dir: {dialogues_dir.resolve()}")
    if save_acts:
        print(f"Acts dir: {acts_dir.resolve()}")

    metadata = build_run_metadata(args)
    atomic_write_json(out / "metadata.json", metadata)
    print(f"Metadata written: model={metadata['model_name']} "
          f"quant={metadata['quantization']} git={metadata['git_commit_sha'][:8]}")

    print(f"Loading {args.model} ({args.quantize})...")
    tokenizer_revision = args.tokenizer_revision or args.model_revision
    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        revision=tokenizer_revision,
        trust_remote_code=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        revision=args.model_revision,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=False,
    )

    model.eval()

    # Detect layer count
    try:
        n_layers = len(model.model.layers)
    except AttributeError:
        n_layers = getattr(model.config, "num_hidden_layers", "?")
    print(f"  Loaded. n_layers={n_layers}")
    hidden_size = int(getattr(model.config, "hidden_size", 0))
    if int(n_layers) != 64 or hidden_size != 5120:
        raise RuntimeError(
            f"unexpected Qwen architecture: layers={n_layers}, hidden_size={hidden_size}"
        )

    end = args.end if args.end is not None else args.n
    if end < args.start:
        raise ValueError(f"--end ({end}) must be >= --start ({args.start})")
    if args.manifest:
        if not args.dataset_revision:
            raise ValueError("--dataset-revision is required with --manifest")
        ds_all = load_private_manifest(
            Path(args.manifest),
            expected_items=args.n,
            expected_revision=args.dataset_revision,
        )
        print(f"  Loaded {len(ds_all)} items from pinned private manifest")
    else:
        print("Loading HLE without a manifest (smoke/debug only)...")
        n_to_load = max(args.n, end)
        ds_all = load_hle_textonly(n_to_load)
    start = args.start
    ds = ds_all[start:end]
    print(f"  Running questions {start} to {end-1} ({len(ds)} questions)")

    results_summary = []

    for idx, ex in zip(range(start, end), ds):
        run_id = f"run_{idx:04d}"
        if ex.get("run_id", run_id) != run_id:
            raise ValueError(f"manifest run ID mismatch at index {idx}")
        pkl_path = runs_dir / f"{run_id}.pkl"
        if pkl_path.exists():
            # Verify completeness: pickle readable AND activations present for
            # every round. Re-run if partial/corrupt.
            try:
                prev = pickle.load(open(pkl_path, "rb"))
                n_rounds = len(prev.get("rounds", []))
                if n_rounds == 0:
                    raise ValueError("no rounds recorded")
                if save_acts:
                    for name in expected_activation_names(prev):
                        act_path = acts_dir / name
                        if not act_path.exists():
                            raise ValueError(f"missing activation: {name}")
                        array = np.load(act_path, mmap_mode="r", allow_pickle=False)
                        if tuple(array.shape) != (64, 5120):
                            raise ValueError(
                                f"bad activation shape for {name}: {tuple(array.shape)}"
                            )
                previous_metadata = prev.get("metadata", {})
                for key in ("config_sha256", "manifest_sha256"):
                    expected_value = getattr(args, key)
                    if expected_value and previous_metadata.get(key) != expected_value:
                        raise ValueError(f"resume metadata mismatch: {key}")
                print(f"[{idx}/{end-1}] {run_id} skip (complete, {n_rounds} rounds)")
                continue
            except Exception as e:
                print(f"[{idx}/{end-1}] {run_id} incomplete ({e}), re-running")
        print(f"[{idx}/{end-1}] {run_id} | {ex.get('category', '?')}", flush=True)
        try:
            rec = run_one(model, tokenizer,
                          ex["question"], ex.get("gold", ex.get("answer", "")),
                          ex.get("subject", ex.get("category", "unknown")), run_id, acts_dir,
                          save_acts=save_acts,
                          diagnostics=args.diagnostics or args.smoke_test)
            rec["metadata"] = metadata
            atomic_pickle_dump(runs_dir / f"{run_id}.pkl", rec)
            if dialogues_dir is not None:
                write_dialogue_record(rec, dialogues_dir)
            status = rec["terminal_state"]
            n_rounds = len(rec["rounds"])
            print(f"  -> {status} @ round {n_rounds}")
            results_summary.append({
                "run_id": run_id,
                "category": ex.get("subject", ex.get("category", "?")),
                "converged": rec["converged"],
                "terminal_state": rec["terminal_state"],
                "n_rounds": n_rounds,
            })
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback; traceback.print_exc()

    # Save summary even if no new runs were processed, so the output
    # directory always contains a clear artifact of where this job wrote.
    atomic_write_json(out / "summary.json", results_summary)
    if results_summary:
        n_conv = sum(1 for r in results_summary if r["converged"])
        print(f"\nDone. {n_conv}/{len(results_summary)} converged.")
    else:
        print("\nDone. 0 runs processed.")


if __name__ == "__main__":
    main()
