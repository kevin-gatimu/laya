"""Hook parity cases, shared by every SDK's tools/dump_golden.py (--stub) and its hook tests.

Each case describes one call through the genuine `ONNXAgent` over the parity stub (no weights) together with
the hooks that watch it. A hook is DATA, so every SDK can replay the same case with its own hook type:

    hook = {"id": "A", "class": "Tracer",               # id names it in the trace; class is Python's
            "events": {"on_predict_start": [op, ...],   # type(hook).__name__ (default: the id)
                       "on_predict_end": [...], "on_error": [...],
                       "on_route": [...], "on_load": [...], "on_evict": [...]}}   # the router's three

A hook has a method for exactly the events it lists. Whenever one runs it first records a trace entry (below),
then applies its ops in order. An op may carry `"on_call": n`: it then applies only the nth time that method of
that hook runs in the case (1-based, counted per hook id and event), so one hook can fail on the second request
of a batch only. The ops:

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
    {"op": "set_decision", "model": "english", "reason": "pinned"}
                                                     ctx.decision = a RouteDecision for that checkpoint (a canonical
                                                     name: english, multilingual or typed-decisions), with that reason
                                                     and no detection or workflow: what an on_route hook replaces

A canned result is `{"model": "cached", "input_tokens": 7, "output_tokens": 0, "answers": {"urgent": 0.9}}`: one
noul answer per entry, the value being P(true) (confidence and answer_confidence are max(p, 1 - p), act 0.5).

A case on the engine:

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

A case on the router (`path` starts with "router."; the cases below the engine's) drives a `LayaRouter` over the
same stub. Every checkpoint the router builds is served by that one stub agent (`name`, a checkpoint name, is what
`router.load`/`router.unload` take), so every forward pass lands in one `stub_calls` log:

    {"name": ..., "path": "router.route" | "router.route_batch" | "router.predict" | "router.predict_batch"
                          | "router.predict_long" | "router.load" | "router.unload",
     "questions": {...},                     # the default questions of a request that names none
     "state": ..., "model": ..., "task": ..., "lang": ...,             # route, predict, predict_long (all optional
                                                                       # but state); the arguments of the call
     "requests": [{"state": ..., "questions": {...}, "model": ..., "task": ..., "lang": ...,
                   "max_len": n, "head_max_len": n}],                  # route_batch, predict_batch; all but state
                                                                       # optional, questions defaults to the case's
     "checkpoint": "english" | null,                                   # load, unload: null frees all
     "options": {...},                       # predict: min_confidence, max_len, head_max_len;
                                             # predict_batch: batch_size, min_confidence;
                                             # predict_long: window, stride, batch_size
     "router": {"max_loaded": 2, "default": "multilingual",
                "resident": ["english"],     # attached, least recently used first, before the call
                "build_errors": {"english": "build boom"}},   # a checkpoint whose build fails, RuntimeError(text)
     "agent_installed": [hook],              # hooks installed on the stub agent (they see the nested call)
     "engine": {...}, "defaults": [hook], "installed": [hook], "call": {...}}

For a router case `engine` is the ROUTER's hook policy and `installed` the hooks installed on the router; the
stub agent keeps the default policy. `call` is per call as above, except that `route`, `route_batch` take only
`hooks`, `hooks_raise` and `hooks_timeout` (no start/end callables), and `load` and `unload` take none. The
hooks of the router see `on_route` (its own context: one state, the decision), the lifecycle events `on_load`
and `on_evict` (no states, `model` the checkpoint), and the prediction events (`decision` set). The stub agent's
own hooks see the nested call, with the process-wide defaults suppressed.

`record_hooks_case` runs one case and returns what the SDKs must reproduce:

    trace             one entry per hook method that ran, in order: hook, event, n_states, results (count or null),
                      error (text or null), usage, elapsed (bool), run (the call's index among run ids),
                      max_len, head_max_len, abstention (one per answer of ctx.results, or null)
    results | result  a digest of what the call returned (model, tokens, windows, answer ids, noul values,
                      the window an answer names, the abstention flag), or
    error_type, error_message, context_message (str of the error's __context__, or null)
    warnings          the text of every RuntimeWarning raised

A router case adds to each trace entry `decision` ({"model", "reason"} of ctx.decision, or null) and `model`
(ctx.model when it names a checkpoint, else null: the stub agent's own contexts carry a path), and to the
record `loaded` (the checkpoints resident afterwards, least recently used first, even when the call failed).
The digest of a router result adds `routing` ({"model", "reason"} of its routing key); `router.route` records
`decision`, `router.route_batch` `decisions` (a list of the same), `router.load` and `router.unload` nothing but
`loaded`.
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


def hook(id, start=None, end=None, error=None, route=None, load=None, evict=None, **extra):
    """A hook with a method for each event given (a list of ops, possibly empty)."""
    events = {}
    for name, ops in (("on_predict_start", start), ("on_predict_end", end), ("on_error", error),
                      ("on_route", route), ("on_load", load), ("on_evict", evict)):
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


def rcase(name, path, router=None, agent=(), **kwargs):
    """A case on the router (see the module docstring): `router` overrides its setup, `agent` hooks the stub agent."""
    out = case(name, "router." + path, **kwargs)
    out["router"] = dict({"max_loaded": 2, "default": "multilingual", "resident": [], "build_errors": {}},
                         **(router or {}))
    out["agent_installed"] = list(agent)
    return out


def request(state, **fields):
    return dict(state=state, **fields)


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


# ---- the router: the same hooks over a LayaRouter whose checkpoints are all the one stub agent -----------

ALL = hook("RW", start=[], end=[], error=[], route=[], load=[], evict=[])   # every event, recording only
AGENT = hook("A", start=[], end=[], error=[])                                # on the stub agent: the nested call
AGENT_FAILS = hook("AgentBad", start=FAIL_START)
CACHE = {"op": "skip", "results": [canned()]}
Q = QUICKSTART
REQS = [request(STATES[0], model="english"), request(STATES[1], model="multilingual"),
        request(STATES[2], model="english")]
BOTH = {"resident": ["english", "multilingual"]}
ENGLISH = {"resident": ["english"]}


def pinned(model="english"):
    return {"op": "set_decision", "model": model, "reason": "pinned by hook"}


ROUTER_CASES = [
    # on_route: only when a hook has it; a replaced decision is what comes back.
    rcase("router_route_without_on_route_fires_nothing", "route", state=Q, model="english", installed=[WATCH]),
    rcase("router_route_observes", "route", state=Q, model="english", installed=[hook("R", route=[])]),
    rcase("router_route_detects_without_a_model", "route", state=Q, installed=[hook("R", route=[])]),
    rcase("router_route_replaces_the_decision", "route", state=Q, model="english",
          installed=[hook("R", route=[pinned("typed-decisions")])]),
    rcase("router_route_per_call_hook", "route", state=Q, model="english",
          call_hooks=call(hooks=[hook("R", route=[pinned("multilingual")])])),
    rcase("router_route_order_composition", "route", state=Q, model="english",
          defaults=[hook("D", route=[])], installed=[hook("I", route=[])],
          call_hooks=call(hooks=[hook("C", route=[])])),
    rcase("router_route_failure_raises", "route", state=Q, model="english",
          installed=[hook("Bad", route=[{"op": "fail", "message": "route boom"}]), hook("After", route=[])]),
    rcase("router_route_failure_warns", "route", state=Q, model="english",
          installed=[hook("Bad", route=[{"op": "fail", "message": "route boom"}]), hook("After", route=[])],
          call_hooks=call(hooks_raise=False)),
    rcase("router_route_failure_inherits_the_router", "route", state=Q, model="english", engine={"hooks_raise": False},
          installed=[hook("Bad", route=[{"op": "fail", "message": "route boom"}]), hook("After", route=[])]),
    rcase("router_route_timeout_raises", "route", state=Q, model="english",
          installed=[hook("Slow", route=SLOW), hook("After", route=[])], call_hooks=call(hooks_timeout=0.5)),
    rcase("router_route_timeout_warns", "route", state=Q, model="english",
          installed=[hook("Slow", route=SLOW), hook("After", route=[])],
          call_hooks=call(hooks_timeout=0.5, hooks_raise=False)),
    # The timeout is checked after the decision, and whether or not a hook has on_route.
    rcase("router_route_timeout_refused_without_on_route", "route", state=Q, model="english", installed=[WATCH],
          call_hooks=call(hooks_timeout=0.0)),
    rcase("router_route_unknown_model_fires_nothing", "route", state=Q, model="bogus",
          installed=[hook("R", route=[])], call_hooks=call(hooks_timeout=0.0)),

    # route_batch: one context per request, in order; nothing at all for no requests.
    rcase("router_route_batch_per_request", "route_batch", requests=REQS, installed=[hook("R", route=[])]),
    rcase("router_route_batch_replaces_decisions", "route_batch", requests=REQS,
          installed=[hook("R", route=[pinned()])]),
    rcase("router_route_batch_without_on_route_fires_nothing", "route_batch", requests=REQS, installed=[WATCH]),
    rcase("router_route_batch_empty_skips_the_timeout_check", "route_batch", requests=[],
          installed=[hook("R", route=[])], call_hooks=call(hooks_timeout=0.0)),
    rcase("router_route_batch_timeout_refused", "route_batch", requests=REQS, installed=[hook("R", route=[])],
          call_hooks=call(hooks_timeout=-1.5)),
    rcase("router_route_batch_null_state_after_the_first", "route_batch",
          requests=[request(STATES[0], model="english"), request(None, model="english")],
          installed=[hook("R", route=[])]),
    rcase("router_route_batch_failure_stops", "route_batch", requests=REQS,
          installed=[hook("Bad", route=[{"op": "fail", "message": "route boom", "on_call": 2}]),
                     hook("After", route=[])]),
    rcase("router_route_batch_failure_warns", "route_batch", requests=REQS,
          installed=[hook("Bad", route=[{"op": "fail", "message": "route boom", "on_call": 2}]),
                     hook("After", route=[])], call_hooks=call(hooks_raise=False)),

    # predict: route, then load, then start; the stub agent's own hooks see the nested call.
    rcase("router_predict_event_order", "predict", state=Q, model="english", installed=[ALL], agent=[AGENT]),
    rcase("router_predict_resident_fires_no_load", "predict", state=Q, model="english", router=ENGLISH,
          installed=[ALL], agent=[AGENT]),
    rcase("router_predict_detects_the_route", "predict", state=Q, router=BOTH, installed=[ALL]),
    rcase("router_predict_order_composition", "predict", state=Q, model="english", router=ENGLISH,
          defaults=[hook("D", start=[], end=[], route=[])], installed=[hook("I", start=[], end=[], route=[])],
          call_hooks=call(hooks=[hook("C", start=[], end=[], route=[])],
                          on_predict_start=[hook("S", start=[])], on_predict_end=[hook("E", end=[])])),
    rcase("router_predict_defaults_do_not_reach_the_agent", "predict", state=Q, model="english", router=ENGLISH,
          defaults=[hook("D", start=[], end=[])], installed=[hook("I", start=[], end=[])],
          agent=[AGENT, hook("AgentI", start=[])]),
    rcase("router_predict_per_call_hooks_stay_on_the_router", "predict", state=Q, model="english", router=ENGLISH,
          call_hooks=call(hooks=[hook("C", start=[], end=[], route=[])]), agent=[AGENT]),
    rcase("router_predict_replaced_decision_is_used", "predict", state=Q, model="multilingual", router=ENGLISH,
          installed=[hook("R", route=[pinned()]), WATCH], agent=[AGENT]),
    rcase("router_predict_start_skips_inference", "predict", state=Q, model="english", router=ENGLISH,
          installed=[hook("Cache", start=[CACHE]), WATCH], agent=[AGENT]),
    rcase("router_predict_start_sets_the_budget", "predict", state=Q, model="english", router=ENGLISH,
          installed=[hook("Budget", start=[{"op": "set_max_len", "value": 60},
                                           {"op": "set_head_max_len", "value": 40}]), WATCH],
          agent=[AGENT]),
    rcase("router_predict_start_rewrites_the_state", "predict", state=Q, model="english", router=ENGLISH,
          installed=[hook("Cut", start=[{"op": "set_states", "states": [STATES[1]]}]), WATCH], agent=[AGENT]),
    rcase("router_predict_start_removes_a_question", "predict", state=Q, model="english", router=ENGLISH,
          questions=TWO_QUESTIONS, installed=[hook("Drop", start=[{"op": "remove_question", "id": "dept"}]), WATCH],
          agent=[AGENT]),
    rcase("router_predict_call_budget_reaches_the_agent", "predict", state=Q, model="english", router=ENGLISH,
          options={"max_len": 70, "head_max_len": 30}, installed=[WATCH], agent=[AGENT]),
    rcase("router_predict_end_replaces_the_result", "predict", state=Q, model="english", router=ENGLISH,
          installed=[hook("Swap", end=[{"op": "replace_results", "results": [canned(model="swapped")]}]), WATCH]),
    rcase("router_predict_end_leaves_no_result", "predict", state=Q, model="english", router=ENGLISH,
          installed=[hook("Swap", end=[{"op": "replace_results", "results": []}]), WATCH]),
    rcase("router_predict_gate_before_end", "predict", state=Q, model="english", router=ENGLISH,
          questions=TWO_QUESTIONS, options={"min_confidence": 0.99}, installed=[WATCH]),
    rcase("router_predict_gate_covers_a_cached_result", "predict", state=Q, model="english", router=ENGLISH,
          options={"min_confidence": 0.99}, installed=[hook("Cache", start=[CACHE]), WATCH]),
    rcase("router_predict_min_confidence_refused_before_hooks", "predict", state=Q, model="english",
          router=ENGLISH, options={"min_confidence": 2.0}, installed=[ALL]),

    # predict failures: every one that follows the start of the call, route and load included, fires
    # on_error and on_predict_end.
    rcase("router_predict_start_failure_raises", "predict", state=Q, model="english", router=ENGLISH,
          installed=[hook("Bad", start=FAIL_START, end=[], error=[]), hook("After", start=[], end=[], error=[])]),
    rcase("router_predict_start_failure_warns", "predict", state=Q, model="english", router=ENGLISH,
          installed=[hook("Bad", start=FAIL_START, end=[]), WATCH], call_hooks=call(hooks_raise=False)),
    rcase("router_predict_start_failure_inherits_the_router", "predict", state=Q, model="english", router=ENGLISH,
          engine={"hooks_raise": False}, installed=[hook("Bad", start=FAIL_START), WATCH]),
    rcase("router_predict_end_failure_raises", "predict", state=Q, model="english", router=ENGLISH,
          installed=[hook("Bad", end=FAIL_END), hook("After", end=[])]),
    rcase("router_predict_end_failure_warns", "predict", state=Q, model="english", router=ENGLISH,
          installed=[hook("Bad", end=FAIL_END), hook("After", end=[])], call_hooks=call(hooks_raise=False)),
    rcase("router_predict_agent_failure_fires_error_events", "predict", state=Q, model="english", router=ENGLISH,
          installed=[WATCH], agent=[AGENT_FAILS]),
    rcase("router_predict_agent_failure_end_failure_chains", "predict", state=Q, model="english", router=ENGLISH,
          installed=[hook("Bad", end=FAIL_END), WATCH], agent=[AGENT_FAILS]),
    rcase("router_predict_agent_failure_error_failure_chains", "predict", state=Q, model="english", router=ENGLISH,
          installed=[hook("Bad", error=FAIL_ERROR, end=[]), WATCH], agent=[AGENT_FAILS]),
    rcase("router_predict_error_and_end_failures_chain", "predict", state=Q, model="english", router=ENGLISH,
          installed=[hook("Bad", error=FAIL_ERROR, end=FAIL_END), WATCH], agent=[AGENT_FAILS]),
    rcase("router_predict_error_hook_failure_warns", "predict", state=Q, model="english", router=ENGLISH,
          installed=[hook("Bad", error=FAIL_ERROR), WATCH], agent=[AGENT_FAILS],
          call_hooks=call(hooks_raise=False)),
    rcase("router_predict_route_failure_fires_error_events", "predict", state=Q, model="english", router=ENGLISH,
          installed=[hook("Bad", route=[{"op": "fail", "message": "route boom"}]), WATCH]),
    rcase("router_predict_unknown_model_fires_error_events", "predict", state=Q, model="bogus", router=ENGLISH,
          installed=[ALL]),
    rcase("router_predict_load_failure_fires_error_events", "predict", state=Q, model="english",
          router={"build_errors": {"english": "build boom"}}, installed=[ALL]),
    rcase("router_predict_load_hook_failure_fires_error_events", "predict", state=Q, model="english",
          installed=[hook("Bad", load=[{"op": "fail", "message": "load boom"}]), WATCH]),
    rcase("router_predict_load_hook_failure_warns", "predict", state=Q, model="english",
          installed=[hook("Bad", load=[{"op": "fail", "message": "load boom"}]), WATCH],
          call_hooks=call(hooks_raise=False)),
    # #1558: a start hook that answers and then fails still closes the call with its answer's usage.
    rcase("router_predict_answer_then_start_failure_closes_the_call", "predict", state=Q, model="english",
          router=ENGLISH, installed=[hook("Cache", start=[CACHE, {"op": "fail", "message": "start boom"}]), ALL]),

    # predict: the router's own lifecycle events while it loads.
    rcase("router_predict_evicts_the_least_recently_used", "predict", state=Q, model="typed-decisions", router=BOTH,
          installed=[ALL]),
    rcase("router_predict_loads_once", "predict", state=Q, model="english", router={"max_loaded": 1},
          installed=[ALL]),

    # Timeouts and the lock, on the router's policy.
    rcase("router_predict_timeout_raises", "predict", state=Q, model="english", router=ENGLISH,
          installed=[hook("Slow", start=SLOW, end=[], error=[]), hook("After", start=[], end=[])],
          call_hooks=call(hooks_timeout=0.5)),
    rcase("router_predict_timeout_warns", "predict", state=Q, model="english", router=ENGLISH,
          installed=[hook("Slow", start=SLOW, end=[]), WATCH],
          call_hooks=call(hooks_timeout=0.5, hooks_raise=False)),
    rcase("router_predict_timeout_inherits_the_router", "predict", state=Q, model="english", router=ENGLISH,
          engine={"hooks_timeout": 0.5}, installed=[hook("Slow", start=SLOW, end=[], error=[])]),
    rcase("router_predict_timeout_call_over_router", "predict", state=Q, model="english", router=ENGLISH,
          engine={"hooks_timeout": 0.5}, installed=[hook("Nap", start=[{"op": "sleep", "seconds": 1.5}], end=[]),
                                                      WATCH], call_hooks=call(hooks_timeout=5.0)),
    rcase("router_predict_timeout_zero_refused", "predict", state=Q, model="english", router=ENGLISH,
          installed=[WATCH], call_hooks=call(hooks_timeout=0.0)),
    rcase("router_predict_not_concurrent", "predict", state=Q, model="english", router=ENGLISH,
          engine={"hooks_concurrent": False}, installed=[ALL], call_hooks=call(hooks_timeout=5.0)),

    # predict_batch: one context per request, started before any ends; ends run in reverse.
    rcase("router_batch_event_order", "predict_batch", requests=REQS, router=BOTH, installed=[ALL], agent=[AGENT]),
    rcase("router_batch_loads_between_groups", "predict_batch", requests=REQS, installed=[ALL]),
    rcase("router_batch_evicts_between_groups", "predict_batch", requests=REQS, router={"max_loaded": 1},
          installed=[ALL]),
    rcase("router_batch_load_failure_is_outside_the_try", "predict_batch", requests=REQS, router={
              "resident": ["english"], "build_errors": {"multilingual": "build boom"}}, installed=[ALL]),
    rcase("router_batch_defaults_do_not_reach_the_agent", "predict_batch", requests=REQS, router=BOTH,
          defaults=[hook("D", start=[], end=[])], agent=[AGENT]),
    rcase("router_batch_per_call_hooks", "predict_batch", requests=REQS, router=BOTH,
          call_hooks=call(hooks=[hook("C", start=[], end=[], route=[])],
                          on_predict_start=[hook("S", start=[])], on_predict_end=[hook("E", end=[])])),
    rcase("router_batch_replaced_decisions_regroup", "predict_batch", requests=REQS, router=BOTH,
          installed=[hook("R", route=[pinned()]), WATCH], agent=[AGENT]),
    rcase("router_batch_chunked", "predict_batch", requests=REQS, router=BOTH, options={"batch_size": 1},
          installed=[WATCH], agent=[AGENT]),
    rcase("router_batch_start_all_cached", "predict_batch", requests=REQS, router=BOTH,
          installed=[hook("Cache", start=[CACHE]), WATCH], agent=[AGENT]),
    rcase("router_batch_start_caches_one_request", "predict_batch", requests=REQS, router=BOTH,
          installed=[hook("Cache", start=[dict(CACHE, on_call=1)]), WATCH], agent=[AGENT]),
    rcase("router_batch_start_rewrites_questions_and_splits", "predict_batch", requests=REQS, router=BOTH,
          questions=TWO_QUESTIONS,
          installed=[hook("Drop", start=[{"op": "remove_question", "id": "dept", "on_call": 1}]), WATCH],
          agent=[AGENT]),
    rcase("router_batch_start_sets_a_budget_and_splits", "predict_batch", requests=REQS, router=BOTH,
          installed=[hook("Budget", start=[{"op": "set_max_len", "value": 60, "on_call": 1}]), WATCH],
          agent=[AGENT]),
    rcase("router_batch_request_budget_seeds_the_context", "predict_batch", router=BOTH, installed=[WATCH],
          agent=[AGENT], requests=[request(STATES[0], model="english", max_len=70, head_max_len=30),
                                   request(STATES[1], model="english")]),
    rcase("router_batch_gate_before_end", "predict_batch", requests=REQS, router=BOTH, questions=TWO_QUESTIONS,
          options={"min_confidence": 0.99}, installed=[WATCH]),
    rcase("router_batch_end_drops_a_result", "predict_batch", requests=REQS, router=BOTH,
          installed=[hook("Trim", end=[{"op": "drop_last_result"}]), WATCH]),
    rcase("router_batch_empty", "predict_batch", requests=[], installed=[ALL], call_hooks=call(hooks_timeout=0.0)),
    rcase("router_batch_null_state_after_the_first", "predict_batch", router=BOTH, installed=[ALL],
          requests=[request(STATES[0], model="english"), request(None, model="english")]),
    rcase("router_batch_timeout_refused", "predict_batch", requests=REQS, router=BOTH, installed=[WATCH],
          call_hooks=call(hooks_timeout=-1.5)),
    rcase("router_batch_timeout_raises", "predict_batch", requests=REQS, router=BOTH,
          installed=[hook("Slow", start=[{"op": "sleep", "seconds": 1.5, "on_call": 2}], end=[], error=[])],
          call_hooks=call(hooks_timeout=0.5)),
    rcase("router_batch_not_concurrent", "predict_batch", requests=REQS, router=BOTH,
          engine={"hooks_concurrent": False}, installed=[ALL], call_hooks=call(hooks_timeout=5.0)),
    # A failure of the group: every request of it, a cached one included, fails with it.
    rcase("router_batch_start_failure_fails_the_started_requests", "predict_batch", requests=REQS, router=BOTH,
          installed=[hook("Bad", start=[{"op": "fail", "message": "start boom", "on_call": 2}]), ALL]),
    rcase("router_batch_start_failure_warns", "predict_batch", requests=REQS, router=BOTH,
          installed=[hook("Bad", start=[{"op": "fail", "message": "start boom", "on_call": 2}]), ALL],
          call_hooks=call(hooks_raise=False)),
    rcase("router_batch_agent_failure_fires_error_events", "predict_batch", requests=REQS, router=BOTH,
          installed=[ALL], agent=[AGENT_FAILS]),
    rcase("router_batch_agent_failure_fails_a_cached_request", "predict_batch", requests=REQS, router=BOTH,
          installed=[hook("Cache", start=[dict(CACHE, on_call=1)]), ALL], agent=[AGENT_FAILS]),
    rcase("router_batch_agent_failure_keeps_the_last_hook_failure", "predict_batch", requests=REQS, router=BOTH,
          installed=[hook("Bad", error=[{"op": "fail", "message": "error boom 1", "on_call": 1},
                                        {"op": "fail", "message": "error boom 2", "on_call": 2}], end=[]), ALL],
          agent=[AGENT_FAILS]),
    rcase("router_batch_agent_failure_end_failures_chain", "predict_batch", requests=REQS, router=BOTH,
          installed=[hook("Bad", end=FAIL_END), ALL], agent=[AGENT_FAILS]),
    # No failure of the group: every end runs, then the first hook failure is raised.
    rcase("router_batch_end_failure_is_raised_after_every_end_ran", "predict_batch", requests=REQS, router=BOTH,
          installed=[hook("Bad", end=[{"op": "fail", "message": "end boom 1", "on_call": 1}]), ALL]),
    rcase("router_batch_first_end_failure_wins", "predict_batch", requests=REQS, router=BOTH,
          installed=[hook("Bad", end=[{"op": "fail", "message": "end boom 1", "on_call": 1},
                                      {"op": "fail", "message": "end boom 2", "on_call": 2}]), ALL]),
    rcase("router_batch_end_failure_warns", "predict_batch", requests=REQS, router=BOTH,
          installed=[hook("Bad", end=[{"op": "fail", "message": "end boom %d" % n, "on_call": n}
                                      for n in (1, 2, 3)]), ALL], call_hooks=call(hooks_raise=False)),

    # predict_long: the router's hooks see the one state; the scan is the agent's own call.
    rcase("router_long_fits_one_window", "predict_long", state=Q, model="english", router=ENGLISH,
          installed=[ALL], agent=[AGENT]),
    rcase("router_long_windows_reach_only_the_agent", "predict_long", state=LONG_STATE, model="english",
          router=ENGLISH, questions=TWO_QUESTIONS, installed=[ALL], agent=[AGENT]),
    rcase("router_long_window_options", "predict_long", state=LONG_STATE, model="english", router=ENGLISH,
          options={"batch_size": 2}, installed=[WATCH], agent=[AGENT]),
    rcase("router_long_defaults_do_not_reach_the_agent", "predict_long", state=LONG_STATE, model="english",
          router=ENGLISH, defaults=[hook("D", start=[], end=[])], agent=[AGENT]),
    rcase("router_long_start_answers_the_document", "predict_long", state=LONG_STATE, model="english", router=ENGLISH,
          installed=[hook("Cache", start=[CACHE]), WATCH], agent=[AGENT]),
    rcase("router_long_start_rewrites_the_state", "predict_long", state=LONG_STATE, model="english", router=ENGLISH,
          installed=[hook("Cut", start=[{"op": "set_states", "states": [Q]}]), WATCH], agent=[AGENT]),
    rcase("router_long_start_failure_raises", "predict_long", state=LONG_STATE, model="english", router=ENGLISH,
          installed=[hook("Bad", start=FAIL_START), WATCH], agent=[AGENT]),
    rcase("router_long_end_replaces_the_result", "predict_long", state=LONG_STATE, model="english", router=ENGLISH,
          installed=[hook("Swap", end=[{"op": "replace_results", "results": [canned(model="swapped")]}]), WATCH]),
    rcase("router_long_per_call_hooks", "predict_long", state=LONG_STATE, model="english", router=ENGLISH,
          call_hooks=call(on_predict_start=[hook("S", start=[])], on_predict_end=[hook("E", end=[])]),
          agent=[AGENT]),
    rcase("router_long_unknown_model_fires_error_events", "predict_long", state=LONG_STATE, model="bogus",
          router=ENGLISH, installed=[ALL]),
    rcase("router_long_agent_failure_fires_error_events", "predict_long", state=Q, model="english", router=ENGLISH,
          installed=[WATCH], agent=[AGENT_FAILS]),

    # load and unload: on_evict for each checkpoint pushed out, then on_load; defaults and installed hooks only.
    rcase("router_load_fires_on_load", "load", checkpoint="english", installed=[ALL]),
    rcase("router_load_resident_fires_nothing", "load", checkpoint="english", router=ENGLISH, installed=[ALL]),
    rcase("router_load_evicts_then_loads", "load", checkpoint="typed-decisions", router=BOTH, installed=[ALL]),
    rcase("router_load_defaults_and_installed_only", "load", checkpoint="english",
          defaults=[hook("D", load=[], evict=[])], installed=[hook("I", load=[], evict=[])],
          router={"max_loaded": 1, "resident": ["multilingual"]}),
    rcase("router_load_build_failure_fires_nothing", "load", checkpoint="english",
          router={"build_errors": {"english": "build boom"}}, installed=[ALL]),
    rcase("router_load_unknown_name", "load", checkpoint="bogus", installed=[ALL]),
    rcase("router_load_hook_failure_raises", "load", checkpoint="english",
          installed=[hook("Bad", load=[{"op": "fail", "message": "load boom"}]), ALL]),
    rcase("router_load_hook_failure_warns", "load", checkpoint="english", engine={"hooks_raise": False},
          installed=[hook("Bad", load=[{"op": "fail", "message": "load boom"}]), ALL]),
    rcase("router_load_timeout_raises", "load", checkpoint="english", engine={"hooks_timeout": 0.5},
          installed=[hook("Slow", load=SLOW), hook("After", load=[])]),
    rcase("router_load_evict_failure_raises_before_on_load", "load", checkpoint="typed-decisions", router=BOTH,
          installed=[hook("Bad", evict=[{"op": "fail", "message": "evict boom"}]), ALL]),
    rcase("router_unload_one", "unload", checkpoint="english", router=BOTH, installed=[ALL]),
    rcase("router_unload_all_least_recently_used_first", "unload", checkpoint=None, router=BOTH, installed=[ALL]),
    rcase("router_unload_not_resident_fires_nothing", "unload", checkpoint="english", installed=[ALL]),
    rcase("router_unload_unknown_name", "unload", checkpoint="bogus", router=ENGLISH, installed=[ALL]),
    rcase("router_unload_hook_failure_raises", "unload", checkpoint=None, router=BOTH,
          installed=[hook("Bad", evict=[{"op": "fail", "message": "evict boom", "on_call": 1}]), ALL]),
    rcase("router_unload_hook_failure_warns", "unload", checkpoint=None, router=BOTH, engine={"hooks_raise": False},
          installed=[hook("Bad", evict=[{"op": "fail", "message": "evict boom", "on_call": 1}]), ALL]),
    rcase("router_unload_defaults_and_installed_only", "unload", checkpoint="english", router=ENGLISH,
          defaults=[hook("D", evict=[])], installed=[hook("I", evict=[])]),
]

HOOK_CASES += ROUTER_CASES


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


def _apply(ops, ctx, nth=None):
    import time
    import copy

    for op in ops:
        kind = op["op"]
        if "on_call" in op and op["on_call"] != nth:
            continue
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
        elif kind == "set_decision":
            from laya.router import RouteDecision

            model = op["model"]
            ctx.decision = RouteDecision(model=model, repo=ctx.router._repo_for(model), reason=op["reason"],
                                         detection=None, workflow=None)
        else:
            raise SystemExit("unknown hook op %r" % kind)


CHECKPOINTS = ("english", "multilingual", "typed-decisions")


def _decision(decision):
    return None if decision is None else {"model": decision["model"], "reason": decision["reason"]}


def _entry(spec_id, event, ctx, runs, router=False):
    abstention = None
    if ctx.results is not None:
        abstention = [a.get("abstention") for r in ctx.results for a in r["answers"].values()]
    entry = {
        "hook": spec_id, "event": event, "n_states": len(ctx.states),
        "results": None if ctx.results is None else len(ctx.results),
        "error": None if ctx.error is None else str(ctx.error),
        "usage": ctx.usage, "elapsed": ctx.elapsed_ms is not None,
        "run": runs.setdefault(ctx.run_id, len(runs)),
        "max_len": ctx.max_len, "head_max_len": ctx.head_max_len, "abstention": abstention,
    }
    if router:
        entry["decision"] = _decision(ctx.decision)
        entry["model"] = ctx.model if ctx.model in CHECKPOINTS else None
    return entry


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


def _hook_factory(trace, runs, router=False):
    """`make(spec)`: a Python hook for `spec`, recording into `trace`; `adapter(spec, event)`: its one bound method."""
    counts = {}

    def make(spec):
        attrs = {}
        for event, ops in spec["events"].items():
            def method(self, ctx, _id=spec["id"], _event=event, _ops=ops):
                trace.append(_entry(_id, _event, ctx, runs, router))
                counts[(_id, _event)] = nth = counts.get((_id, _event), 0) + 1
                _apply(_ops, ctx, nth)
            method.__name__ = event
            method.__qualname__ = "%s.%s" % (spec.get("class") or spec["id"], event)
            attrs[event] = method
        return type(spec.get("class") or spec["id"], (), attrs)()

    def adapter(spec, event):
        return getattr(make(spec), event)

    return make, adapter


def _call_arguments(per_call, make, adapter):
    """The per-call keyword arguments a case's `call` stands for."""
    kwargs = {}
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
    return kwargs


def _failure(rec, exc):
    rec.update(error_type=type(exc).__name__, error_message=str(exc),
               context_message=None if exc.__context__ is None else str(exc.__context__))


def record_hooks_case(onnx, case, log=None):
    """Run `case` on `onnx` (an ONNXAgent over the parity stub) with Python's own hooks and record the outcome."""
    import threading
    import warnings

    from laya import hooks as laya_hooks

    if case["path"].startswith("router."):
        return _record_router_case(onnx, case, log)
    trace, runs = [], {}
    make, adapter = _hook_factory(trace, runs)

    saved = (onnx.hooks, onnx.hooks_raise, onnx.hooks_concurrent, onnx.hooks_timeout, onnx._hooks_lock)
    engine = case["engine"]
    onnx.hooks = [make(h) for h in case["installed"]]
    onnx.hooks_raise = bool(engine["hooks_raise"])
    onnx.hooks_concurrent = bool(engine["hooks_concurrent"])
    onnx.hooks_timeout = None if engine["hooks_timeout"] is None else laya_hooks.validate_timeout(
        _number(engine["hooks_timeout"]))
    onnx._hooks_lock = threading.RLock() if not onnx.hooks_concurrent else None
    laya_hooks.set_default_hooks([make(h) for h in case["defaults"]])

    kwargs = dict(case["options"])
    kwargs.update(_call_arguments(case["call"], make, adapter))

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
                _failure(rec, exc)
        rec["warnings"] = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
    finally:
        (onnx.hooks, onnx.hooks_raise, onnx.hooks_concurrent, onnx.hooks_timeout, onnx._hooks_lock) = saved
        laya_hooks.clear_default_hooks()
    rec["trace"] = list(trace)
    if log is not None:
        rec["stub_calls"] = list(log)
    return rec


def _router_digest(result):
    return dict(_digest(result), routing=_decision(result.get("routing")))


def _record_router_case(onnx, case, log=None):
    """The router half of `record_hooks_case`: a `Router` whose every checkpoint is `onnx`, built without weights."""
    import warnings

    from laya import hooks as laya_hooks
    from laya.router import Router

    trace, runs = [], {}
    make, adapter = _hook_factory(trace, runs, router=True)
    policy, setup = case["engine"], case["router"]
    router = Router(hooks=[make(h) for h in case["installed"]], hooks_raise=bool(policy["hooks_raise"]),
                    hooks_concurrent=bool(policy["hooks_concurrent"]),
                    hooks_timeout=None if policy["hooks_timeout"] is None else _number(policy["hooks_timeout"]),
                    max_loaded=setup["max_loaded"], default=setup["default"], vega=False)
    build_errors = setup["build_errors"]

    def build(key):
        if key in build_errors:
            raise RuntimeError(build_errors[key])
        return onnx

    router._build = build
    saved_hooks = onnx.hooks
    onnx.hooks = [make(h) for h in case["agent_installed"]]
    for name in setup["resident"]:
        router.attach(name, onnx)
    laya_hooks.set_default_hooks([make(h) for h in case["defaults"]])

    path = case["path"][len("router."):]
    arguments = _call_arguments(case["call"], make, adapter)
    for_route = {k: v for k, v in arguments.items() if k in ("hooks", "hooks_raise", "hooks_timeout")}
    routing = {k: case[k] for k in ("model", "task", "lang") if k in case}
    requests = [dict({"questions": case["questions"]}, **r) for r in case.get("requests", [])]

    rec = dict(case)
    rec["kind"] = "hooks"
    if log is not None:
        del log[:]
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                if path == "route":
                    rec["decision"] = _decision(router.route(case["state"], case["questions"], **routing,
                                                             **for_route))
                elif path == "route_batch":
                    rec["decisions"] = [_decision(d) for d in router.route_batch(requests, **for_route)]
                elif path == "predict":
                    rec["result"] = _router_digest(router.predict(case["state"], case["questions"], **routing,
                                                                  **case["options"], **arguments))
                elif path == "predict_batch":
                    rec["results"] = [_router_digest(r) for r in router.predict_batch(
                        requests, **case["options"], **arguments)]
                elif path == "predict_long":
                    rec["result"] = _router_digest(router.predict_long(case["state"], case["questions"],
                                                                       **routing, **case["options"], **arguments))
                elif path == "load":
                    router.load(case["checkpoint"])
                elif path == "unload":
                    router.unload(case["checkpoint"])
                else:
                    raise SystemExit("unknown router path %r" % path)
            except Exception as exc:  # noqa: BLE001 -- the recorded outcome
                _failure(rec, exc)
        rec["warnings"] = [str(w.message) for w in caught if issubclass(w.category, RuntimeWarning)]
    finally:
        onnx.hooks = saved_hooks
        laya_hooks.clear_default_hooks()
    rec["loaded"] = list(router.loaded)
    rec["trace"] = list(trace)
    if log is not None:
        rec["stub_calls"] = list(log)
    return rec
