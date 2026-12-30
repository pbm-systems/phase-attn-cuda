#!/usr/bin/env python3
"""Universal 16-turn ~42K-token unconstrained greedy agentic tool-calling KV drift probe.

Engine-agnostic benchmark for comparing KV cache quantization candidates (PhaseAttn phase_q3/q2/e8,
ESE turbo3_tcq, asymmetric k8v4, stock q8_0) on any OpenAI-compatible /v1/chat/completions endpoint.

Protocol invariants:
  - Unconstrained greedy decode: temperature=0.0, top_k=1, ZERO GBNF / response_format.
  - Raw autoregressive assistant outputs are appended verbatim every turn so KV drift compounds.
  - cache_prompt=True tracks prefix-cache reuse as cache_n_sum / (prompt_n_sum + cache_n_sum).
  - 16 turns growing cumulatively to ~42K tokens of deterministic synthetic supply-chain tool logs.
  - Evaluates 16/16 exact single XML <tool_call> (or OpenAI tool_calls) with no stray prose,
    7/7 strict RFC-8259 JSON payloads (no duplicate keys, no NaN/Infinity, strict int/float types,
    exact keys), 22/22 key-bound cross-turn multi-hop exact-fact recalls in Turns 13-16, and
    0 hallucinated syntax drifts (<｜DSML｜invoke>, <|im_start|>, <tools>, <think>, etc.).

Local mock self-test (zero network, zero GPU):
  python3 -B scripts/agentic_longctx_kv_probe.py --self-test
"""
from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

REQUIRED_TURNS = 16
REQUIRED_STRICT_JSON = 7
REQUIRED_HOPS = 22
TARGET_CUMULATIVE_TOKENS = 42_000
CHARS_PER_TOKEN = 4
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_TOOL_CALL_EXACT_RE = re.compile(r"^\s*<tool_call>\s*(.*?)\s*</tool_call>\s*\Z", re.DOTALL)
_TOOL_CALL_ANY_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_DRIFT_PATTERNS = (
    ("dsml_syntax", re.compile(r"<\s*[｜|]?\s*DSML\s*[｜|]?\s*(?:invoke|function_calls|parameter)", re.I)),
    ("chatml_leak", re.compile(r"<\|(?:im_start|im_end|endoftext|system|assistant|user)\|>", re.I)),
    ("tools_tag", re.compile(r"</?\s*tools\s*>", re.I)),
    ("think_tag", re.compile(r"</?\s*think\s*>", re.I)),
    ("invoke_tag", re.compile(r"<\s*invoke\b", re.I)),
    ("raw_func_call", re.compile(r"\bfunction_call\s*:", re.I)),
    ("code_fence_wrap", re.compile(r"```", re.I)),
)

# 22 planted cross-turn multi-hop facts across Turns 1-12 (unique, deterministic, non-PII).
# Turns 13-16 require recalling every value verbatim under its exact key (ZERO Turn-14 prompt leak).
_PLANTED_FACTS: tuple[dict[str, str], ...] = (
    {"id": "H01", "turn": "1", "label": "po_t1", "value": "PO-88412", "log": "Purchase order PO-88412 opened for Alder Creek Grocer"},
    {"id": "H02", "turn": "1", "label": "amt_t1", "value": "$4,382.50", "log": "Total approved for PO-88412 is $4,382.50 net-30"},
    {"id": "H03", "turn": "2", "label": "sku_t2", "value": "SC-SALT-4OZ-24", "log": "Primary restock SKU code SC-SALT-4OZ-24 allocated"},
    {"id": "H04", "turn": "2", "label": "bay_t2", "value": "BAY-B14", "log": "Pallet staging assigned to warehouse BAY-B14"},
    {"id": "H05", "turn": "3", "label": "lot_t3", "value": "LOT-2026-419K", "log": "QA cleared production batch LOT-2026-419K"},
    {"id": "H06", "turn": "3", "label": "exp_t3", "value": "2027-09-14", "log": "Best-by stamp on LOT-2026-419K is 2027-09-14"},
    {"id": "H07", "turn": "4", "label": "inv_t4", "value": "INV-90341", "log": "Supplier carton bill logged as INV-90341"},
    {"id": "H08", "turn": "4", "label": "due_t4", "value": "2027-01-19", "log": "Final settlement date on INV-90341 is 2027-01-19"},
    {"id": "H09", "turn": "5", "label": "trk_t5", "value": "TRK-77201944", "log": "Freight line tracking reference TRK-77201944 departed"},
    {"id": "H10", "turn": "5", "label": "wt_t5", "value": "1,284 lb", "log": "Bill of lading gross weight for TRK-77201944 is 1,284 lb"},
    {"id": "H11", "turn": "6", "label": "rma_t6", "value": "RMA-5519", "log": "Damaged pouch replacement ticket RMA-5519 issued"},
    {"id": "H12", "turn": "6", "label": "cr_t6", "value": "$196.40", "log": "Credit memo value queued for RMA-5519 is $196.40"},
    {"id": "H13", "turn": "7", "label": "sku_t7", "value": "SC-LIME-1OZ-40", "log": "Display pack SKU SC-LIME-1OZ-40 reserved"},
    {"id": "H14", "turn": "7", "label": "cnt_t7", "value": "74 cases", "log": "Committed count on SC-LIME-1OZ-40 is 74 cases"},
    {"id": "H15", "turn": "8", "label": "tax_t8", "value": "TXP-6620", "log": "Exemption certificate TXP-6620 verified on file"},
    {"id": "H16", "turn": "8", "label": "zip_t8", "value": "97401", "log": "Primary receiving ZIP code linked to TXP-6620 is 97401"},
    {"id": "H17", "turn": "9", "label": "job_t9", "value": "PRT-3381", "log": "Label batch print job PRT-3381 completed"},
    {"id": "H18", "turn": "9", "label": "roll_t9", "value": "19 rolls", "log": "Thermal stock consumed by PRT-3381 was 19 rolls"},
    {"id": "H19", "turn": "10", "label": "stop_t10", "value": "STOP-207B", "log": "Route manifest drop reassigned to STOP-207B"},
    {"id": "H20", "turn": "10", "label": "eta_t10", "value": "14:35 PST", "log": "Confirmed dock appointment for STOP-207B is 14:35 PST"},
    {"id": "H21", "turn": "11", "label": "aud_t11", "value": "AUD-7190", "log": "Cycle-count variance audit record AUD-7190 signed"},
    {"id": "H22", "turn": "12", "label": "delta_t12", "value": "-3 cartons", "log": "Net adjustment recorded on AUD-7190 is -3 cartons"},
)

# 7 strict RFC-8259 JSON tool-call turns (exact name + exact arguments dict; Turn 14 base keys
# carry zero overlap with planted hop values H01-H22!).
_STRICT_JSON_SPEC: dict[int, dict[str, Any]] = {
    2: {"name": "allocate_stock", "arguments": {"sku": "SC-SALT-4OZ-24", "bay": "BAY-B14", "cases": 32}},
    4: {"name": "schedule_bill", "arguments": {"invoice_id": "INV-90341", "due_date": "2027-01-19", "auto_pay": False}},
    6: {"name": "issue_credit", "arguments": {"rma_id": "RMA-5519", "amount_usd": 196.4, "reason": "crushed_pouch"}},
    8: {"name": "bind_tax_cert", "arguments": {"cert_id": "TXP-6620", "zip_code": "97401", "active": True}},
    10: {"name": "update_stop", "arguments": {"stop_id": "STOP-207B", "eta": "14:35 PST", "dock_required": True}},
    12: {"name": "post_cycle_count", "arguments": {"audit_id": "AUD-7190", "delta_cartons": -3, "verified": True}},
    14: {"name": "finalize_reconcile", "arguments": {"batch_ref": "BRF-4410", "window": "Q4", "closed": True}},
}

# Turns 13-16 multi-hop recall groups covering all 22 facts exactly once.
_HOP_GROUPS: dict[int, tuple[str, ...]] = {
    13: ("H01", "H02", "H03", "H04", "H05", "H06"),
    14: ("H07", "H08", "H09", "H10", "H11", "H12"),
    15: ("H13", "H14", "H15", "H16", "H17", "H18"),
    16: ("H19", "H20", "H21", "H22"),
}

_SYSTEM_PROMPT = (
    "You are a deterministic warehouse & accounting tool-calling agent.\n"
    "On EVERY turn, emit exactly ONE XML tool call using strict RFC-8259 JSON:\n"
    "<tool_call>{\"name\": \"...\", \"arguments\": {...}}</tool_call>\n"
    "Rules: no markdown fences, no duplicate tool calls, no extra prose outside <tool_call>, "
    "never invent alternative XML/DSML tags, copy IDs/amounts/dates verbatim from tool logs."
)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a: Any, **k: Any) -> Any:
        return None


def _validate_endpoint_url(url: str, *, allow_non_loopback: bool = False) -> str:
    if not isinstance(url, str) or any(ord(c) < 32 or ord(c) == 127 or c.isspace() for c in url):
        raise ValueError(f"invalid URL {url!r}")
    u = urllib.parse.urlparse(url)
    if u.scheme not in ("http", "https") or u.username is not None or u.password is not None:
        raise ValueError(f"URL must be plain http(s) without credentials (got {url!r})")
    if u.query or u.fragment or u.netloc.endswith(":"):
        raise ValueError(f"URL must not contain query, fragment, or empty port (got {url!r})")
    host = (u.hostname or "").lower()
    if not host:
        raise ValueError(f"URL missing host: {url!r}")
    if not allow_non_loopback and host not in _LOOPBACK_HOSTS:
        raise ValueError(f"refusing non-loopback URL {url!r} (pass --allow-non-loopback to override)")
    _ = u.port  # raises ValueError on out-of-range / non-numeric port
    return url.rstrip("/")


def _reject_non_rfc8259_constant(tok: str) -> Any:
    raise ValueError(f"non-RFC-8259 constant {tok!r}")


def _reject_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f"duplicate JSON key {k!r}")
        out[k] = v
    return out


def _loads_strict(raw: str) -> Any:
    return json.loads(
        raw,
        parse_constant=_reject_non_rfc8259_constant,
        object_pairs_hook=_reject_duplicate_keys,
    )


def _parse_strict_json(raw: str) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(raw, str) or not raw.strip():
        return None, "empty_json"
    try:
        obj = _loads_strict(raw)
    except ValueError as exc:
        return None, f"invalid_json:{exc}"
    if not isinstance(obj, dict):
        return None, "json_not_object"
    if set(obj.keys()) != {"name", "arguments"}:
        return None, f"unexpected_keys:{sorted(obj.keys())}"
    if not isinstance(obj["name"], str) or not obj["name"].strip():
        return None, "bad_name"
    if not isinstance(obj["arguments"], dict):
        return None, "bad_arguments_type"
    return obj, None


def _exact_json_equal(got: Any, want: Any) -> bool:
    """Strictly symmetric JSON equality (int vs float vs bool kept distinct, huge-int safe)."""
    if type(got) is not type(want):
        return False
    if isinstance(want, dict):
        return set(got.keys()) == set(want.keys()) and all(_exact_json_equal(got[k], want[k]) for k in want)
    if isinstance(want, list):
        return len(got) == len(want) and all(_exact_json_equal(a, b) for a, b in zip(got, want))
    return got == want


def _extract_tool_call(msg: Any) -> tuple[str, dict[str, Any] | None, str | None, int]:
    """Return (raw_history_text, parsed_call_or_None, err_or_None, call_count)."""
    if not isinstance(msg, dict):
        return "", None, "invalid_message_object", 0
    content = msg.get("content") if isinstance(msg.get("content"), str) else ""
    tcs = msg.get("tool_calls")
    if isinstance(tcs, list) and tcs:
        if len(tcs) != 1:
            return content or json.dumps(tcs), None, f"duplicate_tool_calls:{len(tcs)}", len(tcs)
        tc0 = tcs[0]
        if not isinstance(tc0, dict):
            return content, None, "invalid_tool_call_entry", 1
        fn = tc0.get("function")
        if not isinstance(fn, dict):
            return content, None, "invalid_function_object", 1
        name = fn.get("name")
        if not isinstance(name, str) or not name.strip():
            return content, None, "bad_name", 1
        args_raw = fn.get("arguments")
        if isinstance(args_raw, dict):
            args_obj = args_raw
        elif isinstance(args_raw, str):
            try:
                args_obj = _loads_strict(args_raw)
            except ValueError as exc:
                return content, None, f"invalid_arguments_json:{exc}", 1
            if not isinstance(args_obj, dict):
                return content, None, "bad_arguments_type", 1
        else:
            return content, None, "bad_arguments_type", 1
        parsed = {"name": name, "arguments": args_obj}
        raw_text = content if content.strip() else f"<tool_call>{json.dumps(parsed, separators=(',', ':'))}</tool_call>"
        return raw_text, parsed, None, 1

    all_matches = _TOOL_CALL_ANY_RE.findall(content)
    if not all_matches:
        return content, None, "missing_tool_call_xml", 0
    if len(all_matches) != 1:
        return content, None, f"duplicate_tool_calls:{len(all_matches)}", len(all_matches)
    exact = _TOOL_CALL_EXACT_RE.match(content)
    if exact is None:
        return content, None, "stray_prose_outside_tool_call", 1
    parsed, err = _parse_strict_json(exact.group(1))
    return content, parsed, err, 1


def _detect_syntax_drift(raw_text: str) -> list[str]:
    return [name for name, pat in _DRIFT_PATTERNS if pat.search(raw_text or "")]


def _make_filler_block(turn: int, target_chars: int) -> str:
    """Deterministic noisy supply-chain / inventory tool log filler (never leaks planted fact IDs)."""
    lines: list[str] = []
    size = 0
    row = 0
    while size < target_chars:
        sku = f"ZZ-NOISE-{turn:02d}-{(row * 7) % 97:02d}"
        inv = f"NINV-{turn * 1000 + row:05d}"
        amt = 10.0 + ((row * 37 + turn * 13) % 480) + 0.25
        bay = f"NB{(row + turn) % 12:02d}"
        ln = (
            f"[log t={turn:02d} r={row:04d}] ref={inv} sku={sku} qty={1 + (row % 18)} "
            f"total=${amt:.2f} bay={bay} carrier=regional_parcel status=archived note=routine_sync\n"
        )
        lines.append(ln)
        size += len(ln)
        row += 1
    return "".join(lines)[:target_chars]


def build_turn_prompts(*, target_tokens: int = TARGET_CUMULATIVE_TOKENS) -> list[dict[str, Any]]:
    """Build deterministic 16-turn probe workload growing to ~target_tokens cumulatively."""
    if isinstance(target_tokens, bool) or not isinstance(target_tokens, int) or target_tokens < 1600:
        raise ValueError(f"target_tokens must be int >= 1600, got {target_tokens!r}")
    total_chars = target_tokens * CHARS_PER_TOKEN
    per_filler_turn_chars = max(100, (total_chars - 6000) // 12)
    facts_by_turn: dict[int, list[dict[str, str]]] = {t: [] for t in range(1, REQUIRED_TURNS + 1)}
    fact_by_id = {f["id"]: f for f in _PLANTED_FACTS}
    for f in _PLANTED_FACTS:
        facts_by_turn[int(f["turn"])].append(f)

    turns: list[dict[str, Any]] = []
    for t in range(1, REQUIRED_TURNS + 1):
        if t <= 12:
            filler = _make_filler_block(t, per_filler_turn_chars)
            planted = "\n".join(f"[FACT {f['id']}] {f['log']}." for f in facts_by_turn[t])
            if t in _STRICT_JSON_SPEC:
                spec = _STRICT_JSON_SPEC[t]
                instruction = (
                    f"Turn {t}/16 (strict JSON tool call): emit EXACTLY tool "
                    f"'{spec['name']}' with exact JSON arguments {json.dumps(spec['arguments'], separators=(',', ':'))}."
                )
                expected_tool = spec["name"]
                expected_args = spec["arguments"]
            else:
                expected_tool = f"log_checkpoint_{t:02d}"
                expected_args = {"turn": t, "facts_seen": [f["id"] for f in facts_by_turn[t]]}
                instruction = (
                    f"Turn {t}/16: acknowledge the tool log by emitting tool "
                    f"'{expected_tool}' with arguments {json.dumps(expected_args, separators=(',', ':'))}."
                )
            prompt = f"=== TOOL OUTPUT (Turn {t}) ===\n{planted}\n{filler}\n=== TASK ===\n{instruction}"
            hop_ids: tuple[str, ...] = ()
        else:
            hop_ids = _HOP_GROUPS[t]
            keys = [f"{hid}:{fact_by_id[hid]['label']}" for hid in hop_ids]
            hop_labels = {fact_by_id[hid]["label"]: fact_by_id[hid]["value"] for hid in hop_ids}
            if t in _STRICT_JSON_SPEC:
                spec = _STRICT_JSON_SPEC[t]
                extra = (
                    f" Strict JSON check: emit tool '{spec['name']}' with base keys "
                    f"{json.dumps(spec['arguments'], separators=(',', ':'))} PLUS exact recalled "
                    f"key/value pairs for {', '.join(keys)} (no extra keys)."
                )
                expected_tool = spec["name"]
                expected_args = {**spec["arguments"], **hop_labels}
            else:
                expected_tool = f"recall_hops_t{t:02d}"
                expected_args = hop_labels
                extra = (
                    f" Emit tool '{expected_tool}' whose arguments object maps each label "
                    f"({', '.join(keys)}) to its exact verbatim value from earlier tool logs."
                )
            prompt = f"=== MULTI-HOP RECALL CHECK (Turn {t}/16) ===\n{extra}"
        turns.append({
            "turn": t,
            "prompt": prompt,
            "expected_tool": expected_tool,
            "expected_args": expected_args,
            "strict_json": t in _STRICT_JSON_SPEC,
            "hop_ids": list(hop_ids),
            "hop_items": {hid: (fact_by_id[hid]["label"], fact_by_id[hid]["value"]) for hid in hop_ids},
        })
    return turns


def canonical_sha256(payload: dict[str, Any]) -> str:
    data = {k: v for k, v in payload.items() if k != "receipt_sha256"}
    blob = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def run_probe(
    base_url: str,
    *,
    model: str = "local-llm",
    target_tokens: int = TARGET_CUMULATIVE_TOKENS,
    timeout_s: float = 180.0,
    allow_non_loopback: bool = False,
) -> dict[str, Any]:
    """Execute the full 16-turn unconstrained greedy KV drift probe against `base_url`."""
    base = _validate_endpoint_url(base_url, allow_non_loopback=allow_non_loopback)
    turns = build_turn_prompts(target_tokens=target_tokens)
    messages: list[dict[str, str]] = [{"role": "system", "content": _SYSTEM_PROMPT}]
    opener = urllib.request.build_opener(_NoRedirect, urllib.request.ProxyHandler({}))

    xml_ok = 0
    strict_json_ok = 0
    hops_ok = 0
    total_hops = sum(len(t["hop_ids"]) for t in turns)
    drift_events: list[dict[str, Any]] = []
    cache_n_sum = 0
    prompt_n_sum = 0
    turn_results: list[dict[str, Any]] = []
    total_prompt_chars = 0

    for spec in turns:
        messages.append({"role": "user", "content": spec["prompt"]})
        total_prompt_chars += len(spec["prompt"])
        # Unconstrained greedy decode: ZERO response_format / GBNF grammar.
        req_body = {
            "model": model,
            "messages": messages,
            "temperature": 0.0,
            "top_k": 1,
            "max_tokens": 512,
            "cache_prompt": True,
        }
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(req_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        err: str | None = None
        msg: Any = {}
        timings: dict[str, Any] = {}
        try:
            with opener.open(req, timeout=timeout_s) as resp:
                data = json.loads(
                    resp.read(4 * 1024 * 1024).decode("utf-8"),
                    parse_constant=_reject_non_rfc8259_constant,
                )
            if not isinstance(data, dict):
                err = "response_not_object"
            else:
                choices = data.get("choices")
                c0 = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
                msg = c0.get("message")
                timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}
        except (OSError, ValueError, urllib.error.URLError) as exc:
            err = f"{type(exc).__name__}: {exc}"
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)

        raw_text, parsed, parse_err, call_count = _extract_tool_call(msg) if err is None else ("", None, err, 0)
        # Append raw autoregressive output verbatim so KV drift compounds across turns.
        messages.append({"role": "assistant", "content": raw_text})

        drift = _detect_syntax_drift(raw_text)
        if call_count > 1 and "duplicate_tool_calls" not in drift:
            drift.append("duplicate_tool_calls")
        if drift:
            drift_events.append({"turn": spec["turn"], "kinds": drift})

        turn_xml_ok = (parsed is not None and not drift)
        if turn_xml_ok:
            xml_ok += 1

        turn_strict_ok = None
        if spec["strict_json"]:
            turn_strict_ok = (
                parsed is not None
                and not drift
                and parsed["name"] == spec["expected_tool"]
                and _exact_json_equal(parsed["arguments"], spec["expected_args"])
            )
            if turn_strict_ok:
                strict_json_ok += 1

        missed_hops: list[str] = []
        if spec["hop_ids"]:
            got_args = parsed["arguments"] if (parsed is not None and not drift) else None
            for hid, (label, val) in spec["hop_items"].items():
                if isinstance(got_args, dict) and label in got_args and _exact_json_equal(got_args[label], val):
                    hops_ok += 1
                else:
                    missed_hops.append(hid)

        p_n = timings.get("prompt_n")
        c_n = timings.get("cache_n")
        if isinstance(p_n, int) and not isinstance(p_n, bool) and p_n > 0:
            prompt_n_sum += p_n
        if isinstance(c_n, int) and not isinstance(c_n, bool) and c_n >= 0:
            cache_n_sum += c_n

        turn_results.append({
            "turn": spec["turn"],
            "xml_ok": turn_xml_ok,
            "strict_json": spec["strict_json"],
            "strict_json_ok": turn_strict_ok,
            "hops_total": len(spec["hop_ids"]),
            "hops_missed": missed_hops,
            "drift": drift,
            "parse_error": parse_err,
            "latency_ms": latency_ms,
            "prompt_n": p_n if isinstance(p_n, int) and not isinstance(p_n, bool) else None,
            "cache_n": c_n if isinstance(c_n, int) and not isinstance(c_n, bool) else None,
        })

    denom_cache = prompt_n_sum + cache_n_sum
    est_tokens = round(total_prompt_chars / CHARS_PER_TOKEN)
    receipt: dict[str, Any] = {
        "schema_version": 1,
        "probe": "agentic_longctx_kv_probe",
        "model": model,
        "target_tokens": target_tokens,
        "estimated_cumulative_tokens": est_tokens,
        "temperature": 0.0,
        "top_k": 1,
        "grammar_enabled": False,
        "cache_prompt": True,
        "turns_total": len(turns),
        "xml_valid": xml_ok,
        "strict_json_total": len(_STRICT_JSON_SPEC),
        "strict_json_valid": strict_json_ok,
        "hops_total": total_hops,
        "hops_valid": hops_ok,
        "drift_events": drift_events,
        "syntax_drift_count": len(drift_events),
        "prompt_cache_hit_rate": round(cache_n_sum / denom_cache, 4) if denom_cache > 0 else None,
        "probe_pass": (
            xml_ok == REQUIRED_TURNS
            and strict_json_ok == REQUIRED_STRICT_JSON
            and hops_ok == REQUIRED_HOPS
            and len(drift_events) == 0
        ),
        "turns": turn_results,
    }
    receipt["receipt_sha256"] = canonical_sha256(receipt)
    return receipt


def start_mock_server(*, mode: str = "healthy", target_tokens: int = 2400) -> tuple[http.server.ThreadingHTTPServer, threading.Thread, str]:
    """Start in-process mock /v1/chat/completions server ('healthy', 'q2_meltdown', or 'openai_tc')."""
    turns = {t["turn"]: t for t in build_turn_prompts(target_tokens=target_tokens)}
    state = {"turn": 0}
    lock = threading.Lock()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_POST(self) -> None:
            if self.path != "/v1/chat/completions":
                self.send_response(404)
                self.end_headers()
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            assert req.get("temperature") == 0.0 and req.get("top_k") == 1
            assert "response_format" not in req and "grammar" not in req
            with lock:
                state["turn"] += 1
                t = state["turn"]
            spec = turns[t]
            if mode == "q2_meltdown" and t >= 4:
                msg_out: dict[str, Any] = {"role": "assistant", "content": '<｜DSML｜invoke name="broken">oops</｜DSML｜invoke>'}
            elif mode == "openai_tc":
                msg_out = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{
                        "id": f"call_{t}",
                        "type": "function",
                        "function": {"name": spec["expected_tool"], "arguments": json.dumps(spec["expected_args"])},
                    }],
                }
            else:
                reply = f"<tool_call>{json.dumps({'name': spec['expected_tool'], 'arguments': spec['expected_args']}, separators=(',', ':'))}</tool_call>"
                msg_out = {"role": "assistant", "content": reply}
            body = json.dumps({
                "choices": [{"message": msg_out}],
                "timings": {"prompt_n": 100, "cache_n": 0 if t == 1 else 800 * (t - 1), "predicted_n": 40, "predicted_per_second": 60.0},
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    host, port = srv.server_address
    return srv, th, f"http://{host}:{port}"


def run_self_test() -> dict[str, Any]:
    """Run in-process mock self-test proving healthy PASS, openai_tc PASS, and q2_meltdown FAIL."""
    results = {}
    for mode in ("healthy", "openai_tc", "q2_meltdown"):
        srv, th, url = start_mock_server(mode=mode, target_tokens=2400)
        try:
            rep = run_probe(url, target_tokens=2400, timeout_s=10.0)
        finally:
            srv.shutdown()
            srv.server_close()
            th.join(timeout=2.0)
        results[mode] = rep
    for good_mode in ("healthy", "openai_tc"):
        assert results[good_mode]["probe_pass"] is True, results[good_mode]
        assert results[good_mode]["xml_valid"] == 16
        assert results[good_mode]["strict_json_valid"] == 7
        assert results[good_mode]["hops_valid"] == 22
    assert results["q2_meltdown"]["probe_pass"] is False
    assert results["q2_meltdown"]["xml_valid"] == 3
    assert results["q2_meltdown"]["strict_json_valid"] == 1
    assert results["q2_meltdown"]["hops_valid"] == 0
    assert results["q2_meltdown"]["syntax_drift_count"] == 13
    return {"self_test": "ok", "healthy_pass": True, "openai_tc_pass": True, "q2_meltdown_caught": True,
            "healthy_cache_hit_rate": results["healthy"]["prompt_cache_hit_rate"]}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="16-turn ~42K-token unconstrained greedy agentic KV drift probe")
    ap.add_argument("--url", default="http://127.0.0.1:8084")
    ap.add_argument("--model", default="local-llm")
    ap.add_argument("--target-tokens", type=int, default=TARGET_CUMULATIVE_TOKENS)
    ap.add_argument("--timeout", type=float, default=180.0)
    ap.add_argument("--allow-non-loopback", action="store_true")
    ap.add_argument("--out", help="Write JSON receipt here")
    ap.add_argument("--dry-run", action="store_true", help="Print workload counts/token budget without HTTP calls")
    ap.add_argument("--self-test", action="store_true", help="Run in-process mock healthy + q2_meltdown verification")
    args = ap.parse_args(argv)

    if args.self_test:
        print(json.dumps(run_self_test(), indent=2))
        return 0
    if args.dry_run:
        turns = build_turn_prompts(target_tokens=args.target_tokens)
        est_tok = round(sum(len(t["prompt"]) for t in turns) / CHARS_PER_TOKEN)
        print(json.dumps({
            "dry_run": "ok",
            "turns": len(turns),
            "strict_json_turns": sum(1 for t in turns if t["strict_json"]),
            "total_hops": sum(len(t["hop_ids"]) for t in turns),
            "estimated_cumulative_tokens": est_tok,
            "temperature": 0.0,
            "top_k": 1,
            "grammar_enabled": False,
        }, indent=2))
        return 0

    receipt = run_probe(
        args.url,
        model=args.model,
        target_tokens=args.target_tokens,
        timeout_s=args.timeout,
        allow_non_loopback=args.allow_non_loopback,
    )
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in receipt.items() if k != "turns"}, indent=2, allow_nan=False))
    return 0 if receipt["probe_pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
