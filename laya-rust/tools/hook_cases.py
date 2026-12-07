"""Hook parity cases, shared by every SDK's tools/dump_golden.py (--stub) and its hook tests.

Each case describes one call through the genuine `ONNXAgent` over the parity stub (no weights) together with
the hooks that watch it. A hook is DATA, so every SDK can replay the same case with its own hook type:

    hook = {"id": "A", "class": "Tracer",               # id names it in the trace; class is Python's
            "events": {"on_predict_start": [op, ...],   # type(hook).__name__ (default: the id)
                       "on_predict_end": [...], "on_error": [...]}}

A hook has a method for exactly the events it lists. Whenever one runs it first records a trace entry (below),
then applies its ops in order. The ops:

    {"op": "skip", "results": [canned, ...]}        ctx.skip(results), the count checked as Python checks it
    {"op": "fail", "message": "boom"}                the hook fails (Python: RuntimeError("boom"))
    {"op": "set_states", "states": [...]}            ctx.states = states
    {"op": "set_max_len", "value": n}                ctx.max_len = n   (set_head_max_len likewise)
    {"op": "remove_question", "id": "dept"}          ctx.questions without that id
    {"op": "sleep", "seconds": 1.5}                  blocks the hook (for the timeout cases: a timeout that must
                                                     not fire is at least 0.5 s, one that must fire has the hook
                                                     sleep at least 1 s longer than it)
    {"op": "replace_results", "results": [canned]}   ctx.results = results, whatever the count
    {"op": "reverse_results"} / {"op": "drop_last_result"}
    {"op": "copy_results"}                           ctx.results = copy.deepcopy(ctx.results): same values, new objects

A canned result is `{"model": "cached", "input_tokens": 7, "output_tokens": 0, "answers": {"urgent": 0.9}}`: one
noul answer per entry, the value being P(true) (confidence and answer_confidence are max(p, 1 - p), act 0.5).

A case:

    {"name": ..., "path": "predict" | "predict_batch" | "predict_long",
     "state": ... | "states": [...], "questions": {...},
     "options": {...},                       # batch_size, window, stride, max_len, head_max_len, min_confidence
     "engine": {"hooks_raise": true, "hooks_concurrent": true, "hooks_timeout": null},
     "defaults": [hook], "installed": [hook],
     "call": {"hooks": [hook], "on_predict_start": [hook], "on_predict_end": [hook],
              "hooks_raise": null, "hooks_timeout": null}}

`hooks_timeout` may be a number or one of the strings "nan", "inf", "-inf". `on_predict_start` / `on_predict_end`
hooks name one event and are the plain-callable arguments of Python (its class is `_StartAdapter` /
`_EndAdapter`). Composition order is defaults, installed, call `hooks`, call start, call end.

`record_hooks_case` runs one case and returns what the SDKs must reproduce:

    trace             one entry per hook method that ran, in order: hook, event, n_states, results (count or null),
                      error (text or null), usage, elapsed (bool), run (the call's index among run ids),
                      max_len, head_max_len, abstention (one per answer of ctx.results, or null)
    results | result  a digest of what the call returned (model, tokens, windows, answer ids, noul values,
                      the window an answer names, the abstention flag), or
    error_type, error_message, context_message (str of the error's __context__, or null)
    warnings          the text of every RuntimeWarning raised
"""

QUICKSTART = (
    "Subject: Double charged on invoice 88213\n\n"
    "Hi, I was billed twice this month for the Pro plan and the second charge has not been "
    "refunded. If it is not fixed today I am cancelling the account."
)

URGENT = {"type": "noul", "instructions": "The customer needs an answer today."}
DEPT = {
    "type": "choice",
    "instructions": "Which department should handle this?",
    "criteria": {
        "billing": "invoices, payments, double charges, refunds",
        "technical": "bugs, outages, integration errors",
        "account": "logins, seats, plan changes",
    },
}
ONE_QUESTION = {"urgent": URGENT}
TWO_QUESTIONS = {"urgent": URGENT, "dept": DEPT}

STATES = [QUICKSTART, "The app crashes whenever I open the settings page.", "Please reset my password."]
LONG_STATE = "Normal account activity. " * 150 + QUICKSTART


def canned(model="cached", input_tokens=7, output_tokens=0, **answers):
    return {"model": model, "input_tokens": input_tokens, "output_tokens": output_tokens,
            "answers": answers or {"urgent": 0.9}}


def hook(id, start=None, end=None, error=None, **extra):
    """A hook with a method for each event given (a list of ops, possibly empty)."""
    events = {}
    for name, ops in (("on_predict_start", start), ("on_predict_end", end), ("on_error", error)):
        if ops is not None:
            events[name] = ops
    out = {"id": id, "events": events}
    out.update(extra)
    return out


def call(**kwargs):
    base = {"hooks": [], "on_predict_start": [], "on_predict_end": [], "hooks_raise": None, "hooks_timeout": None}
    base.update(kwargs)
    return base


def case(name, path, questions=None, defaults=(), installed=(), engine=None, call_hooks=None, options=None, **inputs):
    out = {"name": name, "path": path, "questions": questions if questions is not None else ONE_QUESTION}
    out.update(inputs)
    out["options"] = options or {}
    out["engine"] = dict({"hooks_raise": True, "hooks_concurrent": True, "hooks_timeout": None}, **(engine or {}))
    out["defaults"] = list(defaults)
    out["installed"] = list(installed)
    out["call"] = call_hooks or call()
    return out


WATCH = hook("W", start=[], end=[], error=[])
FAIL_START = [{"op": "fail", "message": "start boom"}]
FAIL_END = [{"op": "fail", "message": "end boom"}]
FAIL_ERROR = [{"op": "fail", "message": "error boom"}]
SLOW = [{"op": "sleep", "seconds": 1.5}]

HOOK_CASES = [
    # Event order and composition: defaults, installed, per-call hooks, then the start and end callables.
    case("hooks_order_composition", "predict", state=QUICKSTART,
         defaults=[hook("D", start=[], end=[])],
         installed=[hook("I", start=[], end=[], error=[])],
         call_hooks=call(hooks=[hook("C", start=[], end=[])],
                         on_predict_start=[hook("S", start=[])], on_predict_end=[hook("E", end=[])])),
    case("hooks_watch_predict", "predict", state=QUICKSTART, installed=[WATCH]),
    case("hooks_watch_batch", "predict_batch", states=STATES, questions=TWO_QUESTIONS, installed=[WATCH]),
    case("hooks_watch_batch_chunked", "predict_batch", states=STATES, installed=[WATCH], options={"batch_size": 2}),
    case("hooks_watch_empty_states", "predict_batch", states=[], installed=[WATCH]),
    case("hooks_watch_empty_questions", "predict_batch", states=STATES, questions={}, installed=[WATCH]),
    case("hooks_only_the_events_a_hook_has", "predict", state=QUICKSTART,
         installed=[hook("OnlyEnd", end=[]), hook("OnlyError", error=[]), hook("OnlyStart", start=[])]),

    # The start hook fires before the input checks: it may repair a null state, and a refused one still
    # fires on_error and on_predict_end.
    case("hooks_start_repairs_null_state", "predict_batch", states=[None, QUICKSTART],
         installed=[hook("Fix", start=[{"op": "set_states", "states": [QUICKSTART, QUICKSTART]}]), WATCH]),
    case("hooks_null_state_error_events", "predict_batch", states=[QUICKSTART, None], installed=[WATCH]),
    case("hooks_predict_null_state_error_events", "predict", state=None, installed=[WATCH]),

    # Rewriting the call.
    case("hooks_start_rewrites_states", "predict_batch", states=STATES,
         installed=[hook("Cut", start=[{"op": "set_states", "states": STATES[:2]}]), WATCH]),
    case("hooks_start_removes_question", "predict_batch", states=STATES, questions=TWO_QUESTIONS,
         installed=[hook("Drop", start=[{"op": "remove_question", "id": "dept"}]), WATCH]),
    case("hooks_start_sets_max_len", "predict", state=QUICKSTART,
         installed=[hook("Budget", start=[{"op": "set_max_len", "value": 60}, {"op": "set_head_max_len", "value": 40}]),
                    WATCH]),
    case("hooks_end_drops_a_result", "predict_batch", states=STATES,
         installed=[hook("Trim", end=[{"op": "drop_last_result"}]), WATCH]),
    case("hooks_end_replaces_results", "predict_batch", states=STATES,
         installed=[hook("Swap", end=[{"op": "replace_results", "results": [canned(model="swapped")]}]), WATCH]),

    # skip(): inference is skipped, the end hooks still run, the count is checked inside the hook.
    case("hooks_skip_predict", "predict", state=QUICKSTART,
         installed=[hook("Cache", start=[{"op": "skip", "results": [canned()]}]), WATCH]),
    case("hooks_skip_batch_one_per_state", "predict_batch", states=STATES,
         installed=[hook("Cache", start=[{"op": "skip", "results": [canned(urgent=0.1), canned(urgent=0.5),
                                                                   canned(urgent=0.9)]}]), WATCH]),
    case("hooks_skip_batch_one_for_the_call", "predict_batch", states=STATES,
         installed=[hook("Cache", start=[{"op": "skip", "results": [canned()]}]), WATCH]),
    case("hooks_skip_batch_wrong_count", "predict_batch", states=STATES,
         installed=[hook("Cache", start=[{"op": "skip", "results": [canned(), canned()]}]), WATCH]),
    case("hooks_skip_batch_wrong_count_warns", "predict_batch", states=STATES,
         call_hooks=call(hooks=[hook("Cache", start=[{"op": "skip", "results": [canned(), canned()]}]), WATCH],
                         hooks_raise=False)),
    case("hooks_skip_empty_states", "predict_batch", states=[],
         installed=[hook("Cache", start=[{"op": "skip", "results": []}]), WATCH]),

    # Failures: raise or warn, the error chain, and what runs after.
    case("hooks_start_failure_raises", "predict", state=QUICKSTART,
         installed=[hook("Bad", start=FAIL_START, end=[], error=[]), hook("After", start=[], end=[], error=[])]),
    case("hooks_start_failure_warns", "predict", state=QUICKSTART,
         installed=[hook("Bad", start=FAIL_START, end=[]), WATCH], call_hooks=call(hooks_raise=False)),
    case("hooks_end_failure_raises", "predict", state=QUICKSTART,
         installed=[hook("Bad", end=FAIL_END), hook("After", end=[])]),
    case("hooks_end_failure_warns", "predict", state=QUICKSTART,
         installed=[hook("Bad", end=FAIL_END), hook("After", end=[])], call_hooks=call(hooks_raise=False)),
    case("hooks_end_failure_after_error_chains", "predict_batch", states=[None],
         installed=[hook("Bad", end=FAIL_END), WATCH]),
    case("hooks_error_hook_failure_chains", "predict_batch", states=[None],
         installed=[hook("Bad", error=FAIL_ERROR, end=[]), WATCH]),
    case("hooks_error_and_end_failures_chain", "predict_batch", states=[None],
         installed=[hook("Bad", error=FAIL_ERROR, end=FAIL_END), WATCH]),
    case("hooks_error_hook_failure_warns", "predict_batch", states=[None],
         installed=[hook("Bad", error=FAIL_ERROR), WATCH], call_hooks=call(hooks_raise=False)),
    case("hooks_call_hook_failure_raises", "predict", state=QUICKSTART,
         call_hooks=call(hooks=[hook("Bad", start=FAIL_START, end=FAIL_END), hook("After", start=[], end=[])])),
    case("hooks_call_hook_failure_warns", "predict", state=QUICKSTART,
         call_hooks=call(hooks=[hook("Bad", start=FAIL_START, end=FAIL_END), hook("After", start=[], end=[])],
                         hooks_raise=False)),
    case("hooks_failure_text_names_the_adapter", "predict", state=QUICKSTART,
         call_hooks=call(on_predict_start=[hook("S", start=FAIL_START)], hooks_raise=False)),
    case("hooks_raise_call_true_over_engine_false", "predict", state=QUICKSTART, engine={"hooks_raise": False},
         installed=[hook("Bad", start=FAIL_START), WATCH], call_hooks=call(hooks_raise=True)),
    case("hooks_raise_call_false_over_engine_true", "predict", state=QUICKSTART,
         installed=[hook("Bad", start=FAIL_START), WATCH], call_hooks=call(hooks_raise=False)),
    case("hooks_raise_inherits_the_engine", "predict", state=QUICKSTART, engine={"hooks_raise": False},
         installed=[hook("Bad", start=FAIL_START), WATCH]),

    # The confidence gate has run when on_predict_end fires.
    case("hooks_gate_before_end", "predict_batch", states=STATES, questions=TWO_QUESTIONS,
         options={"min_confidence": 0.99}, installed=[WATCH]),

    # Timeouts: per call over the engine's, None inherits, the text, an abandoned thread, validation.
    case("hooks_timeout_raises", "predict", state=QUICKSTART,
         installed=[hook("Slow", start=SLOW, end=[], error=[]), hook("After", start=[], end=[])],
         call_hooks=call(hooks_timeout=0.5)),
    case("hooks_timeout_warns", "predict", state=QUICKSTART,
         installed=[hook("Slow", start=SLOW, end=[]), WATCH], call_hooks=call(hooks_timeout=0.5, hooks_raise=False)),
    case("hooks_timeout_inherits_the_engine", "predict", state=QUICKSTART, engine={"hooks_timeout": 0.5},
         installed=[hook("Slow", start=SLOW, end=[], error=[])]),
    case("hooks_timeout_call_over_engine", "predict", state=QUICKSTART, engine={"hooks_timeout": 0.5},
         installed=[hook("Nap", start=[{"op": "sleep", "seconds": 1.5}], end=[]), WATCH],
         call_hooks=call(hooks_timeout=5.0)),
    case("hooks_timeout_fast_hook", "predict", state=QUICKSTART, installed=[WATCH],
         call_hooks=call(hooks_timeout=5.0)),
    case("hooks_timeout_text_uses_percent_g", "predict", state=QUICKSTART,
         installed=[hook("Slow", start=[{"op": "sleep", "seconds": 1.8}], end=[], error=[])],
         call_hooks=call(hooks_timeout=0.75)),
    case("hooks_timeout_zero_refused", "predict", state=QUICKSTART, installed=[WATCH],
         call_hooks=call(hooks_timeout=0.0)),
    case("hooks_timeout_negative_refused", "predict_batch", states=STATES, installed=[WATCH],
         call_hooks=call(hooks_timeout=-1.5)),
    case("hooks_timeout_nan_refused", "predict", state=QUICKSTART, installed=[WATCH],
         call_hooks=call(hooks_timeout="nan")),
    case("hooks_timeout_infinite_refused", "predict", state=QUICKSTART, installed=[WATCH],
         call_hooks=call(hooks_timeout="inf")),
    case("hooks_timeout_refused_after_min_confidence", "predict", state=QUICKSTART, options={"min_confidence": 2.0},
         installed=[WATCH], call_hooks=call(hooks_timeout=0.0)),
    case("hooks_not_concurrent_runs_in_order", "predict_batch", states=STATES, engine={"hooks_concurrent": False},
         installed=[WATCH], call_hooks=call(hooks_timeout=5.0)),

    # predict_long: a state that fits is one call; a longer one scans, and the windows are the states.
    case("hooks_long_fits_one_window", "predict_long", state=QUICKSTART, installed=[WATCH]),
    case("hooks_long_windows_are_states", "predict_long", state=LONG_STATE, questions=TWO_QUESTIONS,
         installed=[WATCH]),
    case("hooks_long_windows_chunked", "predict_long", state=LONG_STATE, options={"batch_size": 2},
         installed=[WATCH]),
    case("hooks_long_skip_fits_one_window", "predict_long", state=QUICKSTART,
         installed=[hook("Cache", start=[{"op": "skip", "results": [canned()]}]), WATCH]),
    case("hooks_long_skip_answers_the_document", "predict_long", state=LONG_STATE,
         installed=[hook("Cache", start=[{"op": "skip", "results": [canned(urgent=0.8)]}]), WATCH]),
    case("hooks_long_skip_one_per_window", "predict_long", state=LONG_STATE,
         installed=[hook("Cache", start=[{"op": "skip", "results": "per_window"}]), WATCH]),
    case("hooks_long_skip_wrong_count", "predict_long", state=LONG_STATE,
         installed=[hook("Cache", start=[{"op": "skip", "results": [canned(), canned()]}]), WATCH]),
    case("hooks_long_end_reverses_results", "predict_long", state=LONG_STATE, questions=TWO_QUESTIONS,
         installed=[hook("Flip", end=[{"op": "reverse_results"}]), WATCH]),
    case("hooks_long_end_copies_results", "predict_long", state=LONG_STATE, questions=TWO_QUESTIONS,
         installed=[hook("Copy", end=[{"op": "copy_results"}]), WATCH]),
    case("hooks_long_end_replaces_results", "predict_long", state=LONG_STATE,
         installed=[hook("Swap", end=[{"op": "replace_results", "results": "per_window"}]), WATCH]),
    case("hooks_long_end_drops_a_result", "predict_long", state=LONG_STATE,
         installed=[hook("Trim", end=[{"op": "drop_last_result"}]), WATCH]),
    case("hooks_long_start_rewrites_the_windows", "predict_long", state=LONG_STATE,
         installed=[hook("Cut", start=[{"op": "set_states", "states": [QUICKSTART, "A second window."]}]), WATCH]),
    case("hooks_long_start_leaves_no_states", "predict_long", state=LONG_STATE,
         installed=[hook("Empty", start=[{"op": "set_states", "states": []}]), WATCH]),
    case("hooks_long_start_removes_a_question", "predict_long", state=LONG_STATE, questions=TWO_QUESTIONS,
         installed=[hook("Drop", start=[{"op": "remove_question", "id": "dept"}]), WATCH]),
    case("hooks_long_start_narrows_the_budget", "predict_long", state=LONG_STATE,
         installed=[hook("Budget", start=[{"op": "set_max_len", "value": 160}]), WATCH]),
    case("hooks_long_fits_start_narrows_the_budget", "predict_long", state=QUICKSTART * 4,
         installed=[hook("Budget", start=[{"op": "set_max_len", "value": 100}]), WATCH]),
    case("hooks_long_start_failure_raises", "predict_long", state=LONG_STATE,
         installed=[hook("Bad", start=FAIL_START), WATCH]),
    # The call's own argument error is raised before any hook runs, so no event is recorded.
    case("hooks_long_unsupported_aggregate", "predict_long", state=LONG_STATE, options={"aggregate": "max"},
         installed=[WATCH]),
    case("hooks_long_end_failure_warns", "predict_long", state=LONG_STATE,
         installed=[hook("Bad", end=FAIL_END), hook("After", end=[])], call_hooks=call(hooks_raise=False)),
    case("hooks_long_end_failure_raises", "predict_long", state=LONG_STATE,
         installed=[hook("Bad", end=FAIL_END), hook("After", end=[])]),
    case("hooks_long_per_call_hooks_see_the_windows", "predict_long", state=LONG_STATE,
         call_hooks=call(on_predict_start=[hook("S", start=[])], on_predict_end=[hook("E", end=[])])),
    case("hooks_long_defaults_installed_call_order", "predict_long", state=LONG_STATE,
         defaults=[hook("D", start=[], end=[])], installed=[hook("I", start=[], end=[])],
         call_hooks=call(hooks=[hook("C", start=[], end=[])])),
]


# ---- the recorder: Python's own hooks, driven by the data above -----------------------------------------


def _number(value):
    return float(value) if isinstance(value, str) else value


def _canned_result(spec):
    answers = {}
    for qid, p in spec["answers"].items():
        confidence = max(p, 1.0 - p)
        answers[qid] = {"type": "noul", "noul": p, "confidence": confidence, "answer_confidence": confidence,
                        "action": {"act_probability": 0.5}}
    return {"model": spec["model"], "answers": answers,
            "usage": {"input_tokens": spec["input_tokens"], "output_tokens": spec["output_tokens"]}}


def per_window(count):
    """One canned result per window, each a different P(true): what `"results": "per_window"` stands for."""
    return [canned(urgent=round(0.1 + 0.8 * index / count, 4)) for index in range(count)]


def _results(spec, count):
    return per_window(count) if spec == "per_window" else spec


def _apply(ops, ctx):
    import time
    import copy

    for op in ops:
        kind = op["op"]
        if kind == "skip":
            ctx.skip([_canned_result(r) for r in _results(op["results"], len(ctx.states))])
        elif kind == "fail":
            raise RuntimeError(op["message"])
        elif kind == "set_states":
            ctx.states = list(op["states"])
        elif kind == "set_max_len":
            ctx.max_len = op["value"]
        elif kind == "set_head_max_len":
            ctx.head_max_len = op["value"]
        elif kind == "remove_question":
            ctx.questions = {k: v for k, v in ctx.questions.items() if k != op["id"]}
        elif kind == "sleep":
            time.sleep(op["seconds"])
        elif kind == "replace_results":
            count = len(ctx.results) if ctx.results is not None else len(ctx.states)
            ctx.results = [_canned_result(r) for r in _results(op["results"], count)]
        elif kind == "reverse_results":
            ctx.results = list(reversed(ctx.results))
        elif kind == "copy_results":
            ctx.results = copy.deepcopy(ctx.results)
        elif kind == "drop_last_result":
            ctx.results = list(ctx.results[:-1])
        else:
            raise SystemExit("unknown hook op %r" % kind)


def _entry(spec_id, event, ctx, runs):
    abstention = None
    if ctx.results is not None:
        abstention = [a.get("abstention") for r in ctx.results for a in r["answers"].values()]
    return {
        "hook": spec_id, "event": event, "n_states": len(ctx.states),
        "results": None if ctx.results is None else len(ctx.results),
        "error": None if ctx.error is None else str(ctx.error),
        "usage": ctx.usage, "elapsed": ctx.elapsed_ms is not None,
        "run": runs.setdefault(ctx.run_id, len(runs)),
        "max_len": ctx.max_len, "head_max_len": ctx.head_max_len, "abstention": abstention,
    }


def _digest(result):
    usage = result["usage"]
    answers = result["answers"]
    return {
        "model": result["model"], "input_tokens": usage.get("input_tokens"),
        "output_tokens": usage.get("output_tokens"), "windows": usage.get("windows"),
        "ids": list(answers), "noul": {q: a["noul"] for q, a in answers.items() if a.get("type") == "noul"},
        "window": {q: a.get("window") for q, a in answers.items()},
        "abstention": {q: a.get("abstention") for q, a in answers.items()},
    }


def record_hooks_case(onnx, case, log=None):
    """Run `case` on `onnx` (an ONNXAgent over the parity stub) with Python's own hooks and record the outcome."""
    import threading
    import warnings

    from laya import hooks as laya_hooks

    trace, runs = [], {}

    def make(spec):
        attrs = {}
        for event, ops in spec["events"].items():
            def method(self, ctx, _id=spec["id"], _event=event, _ops=ops):
                trace.append(_entry(_id, _event, ctx, runs))
                _apply(_ops, ctx)
            method.__name__ = event
            method.__qualname__ = "%s.%s" % (spec.get("class") or spec["id"], event)
            attrs[event] = method
        return type(spec.get("class") or spec["id"], (), attrs)()

    def adapter(spec, event):
        return getattr(make(spec), event)

    saved = (onnx.hooks, onnx.hooks_raise, onnx.hooks_concurrent, onnx.hooks_timeout, onnx._hooks_lock)
    engine = case["engine"]
    onnx.hooks = [make(h) for h in case["installed"]]
    onnx.hooks_raise = bool(engine["hooks_raise"])
    onnx.hooks_concurrent = bool(engine["hooks_concurrent"])
    onnx.hooks_timeout = None if engine["hooks_timeout"] is None else laya_hooks.validate_timeout(
        _number(engine["hooks_timeout"]))
    onnx._hooks_lock = threading.RLock() if not onnx.hooks_concurrent else None
    laya_hooks.set_default_hooks([make(h) for h in case["defaults"]])

    per_call = case["call"]
    kwargs = dict(case["options"])
    if per_call["hooks"]:
        kwargs["hooks"] = [make(h) for h in per_call["hooks"]]
    if per_call["on_predict_start"]:
        kwargs["on_predict_start"] = [adapter(h, "on_predict_start") for h in per_call["on_predict_start"]]
    if per_call["on_predict_end"]:
        kwargs["on_predict_end"] = [adapter(h, "on_predict_end") for h in per_call["on_predict_end"]]
    if per_call["hooks_raise"] is not None:
        kwargs["hooks_raise"] = per_call["hooks_raise"]
    if per_call["hooks_timeout"] is not None:
        kwargs["hooks_timeout"] = _number(per_call["hooks_timeout"])

    rec = dict(case)
    rec["kind"] = "hooks"
    if log is not None:
        del log[:]
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                questions = case["questions"]
                if case["path"] == "predict":
                    out = onnx.system_one(case["state"], questions, **kwargs)
                elif case["path"] == "predict_batch":
                    out = onnx.predict_batch(case["states"], questions, **kwargs)
                else:
                    out = onnx.predict_long(case["state"], questions, **kwargs)
                rec["results" if case["path"] == "predict_batch" else "result"] = (
                    [_digest(r) for r in out] if case["path"] == "predict_batch" else _digest(out))
            except Exception as exc:  # noqa: BLE001 -- the recorded outcome
                rec.update(error_type=type(exc).__name__, error_message=str(exc),
                           context_message=None if exc.__context__ is None else str(exc.__context__))
        rec["warnings"] = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
    finally:
        (onnx.hooks, onnx.hooks_raise, onnx.hooks_concurrent, onnx.hooks_timeout, onnx._hooks_lock) = saved
        laya_hooks.clear_default_hooks()
    rec["trace"] = list(trace)
    if log is not None:
        rec["stub_calls"] = list(log)
    return rec
