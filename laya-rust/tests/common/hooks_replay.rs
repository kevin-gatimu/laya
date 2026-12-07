//! Replays one recorded `"kind": "hooks"` golden case on the stub engine: the hooks the case describes (see
//! `tools/hook_cases.py`, whose ops this interprets), the trace of events they saw, what the call returned
//! or failed with, the warnings it raised and the forward passes the stub made.
//!
//! The warning capture is process-wide: a test binary that replays hook cases owns the `log` logger.

use super::golden_data::{self, CheckpointGoldenData};
use super::{batch_replay, engines, long_replay};
use laya::answers::{ActionInfo, Answer, NoulAnswer, Usage};
use laya::hooks::{
    CallHooks, Hook, HookError, HookEvent, HookRef, HookSettings, PredictContext,
    clear_default_hooks, set_default_hooks,
};
use laya::laya_engine::LayaEngine;
use laya::laya_options::LayaCheckpoint;
use laya::laya_router::{
    BatchRequest, LayaPredictor, LayaRouter, LayaRouterOptions, RouteDecision,
};
use laya::questions::QuestionSet;
use laya::{LayaError, LayaResult};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::{Arc, Mutex, Once};
use std::thread::ThreadId;

/// P(true), confidence and the digest of an answer are compared at the real-weights tolerance.
const TOLERANCE: f64 = 2e-4;

/// What every hook of one case records into.
#[derive(Clone, Default)]
pub struct Recording {
    trace: Arc<Mutex<Vec<Value>>>,
    runs: Arc<Mutex<HashMap<String, usize>>>,
    /// How many times each (hook id, event) has run: what an op's `on_call` is compared with.
    calls: Arc<Mutex<HashMap<(String, &'static str), usize>>>,
    /// A router case: each entry also names the decision and the checkpoint of its context.
    router: bool,
}

/// The checkpoint names a router sets as `ctx.model`; the stub agent's own contexts carry a path.
const CHECKPOINTS: [&str; 3] = ["english", "multilingual", "typed-decisions"];

fn decision_json(decision: &RouteDecision) -> Value {
    json!({"model": decision.model.subdir(), "reason": decision.reason})
}

impl Recording {
    /// A recording of a router case, whose trace entries carry `decision` and `model`.
    pub fn for_router() -> Self {
        Self {
            router: true,
            ..Self::default()
        }
    }

    fn next_call(&self, id: &str, event: HookEvent) -> usize {
        let mut calls = self.calls.lock().unwrap();
        let count = calls.entry((id.to_string(), event.as_str())).or_insert(0);
        *count += 1;
        *count
    }

    fn entry(&self, id: &str, event: HookEvent, ctx: &PredictContext) -> Value {
        let run = {
            let mut runs = self.runs.lock().unwrap();
            let next = runs.len();
            *runs.entry(ctx.run_id.clone()).or_insert(next)
        };
        let abstention = ctx.results.as_ref().map(|results| {
            results
                .iter()
                .flat_map(|result| result.iter().map(|(_, answer)| answer.abstention()))
                .map(|state| state.map_or(Value::Null, |s| json!(s)))
                .collect::<Vec<_>>()
        });
        let mut entry = json!({
            "hook": id,
            "event": event.as_str(),
            "n_states": ctx.states.len(),
            "results": ctx.results.as_ref().map(Vec::len),
            "error": ctx.error,
            "usage": ctx.usage.map(|u| json!({"input_tokens": u.input_tokens, "output_tokens": u.output_tokens})),
            "elapsed": ctx.elapsed_ms.is_some(),
            "run": run,
            "max_len": ctx.max_len,
            "head_max_len": ctx.head_max_len,
            "abstention": abstention,
        });
        if self.router {
            entry["decision"] = ctx.decision.as_ref().map_or(Value::Null, decision_json);
            entry["model"] = ctx
                .model
                .as_deref()
                .filter(|model| CHECKPOINTS.contains(model))
                .map_or(Value::Null, |model| json!(model));
        }
        entry
    }

    pub fn trace(&self) -> Vec<Value> {
        self.trace.lock().unwrap().clone()
    }
}

/// A hook described as data: a method for each event it lists, each a list of ops.
pub struct SpecHook {
    id: String,
    class: String,
    events: HashMap<&'static str, Vec<Value>>,
    recording: Recording,
}

impl SpecHook {
    pub fn new(spec: &Value, recording: &Recording) -> Arc<SpecHook> {
        let id = spec["id"].as_str().expect("hook id").to_string();
        let events = spec["events"]
            .as_object()
            .expect("hook events")
            .iter()
            .map(|(event, ops)| {
                let name = [
                    "on_predict_start",
                    "on_predict_end",
                    "on_error",
                    "on_route",
                    "on_load",
                    "on_evict",
                ]
                .into_iter()
                .find(|known| known == event)
                .unwrap_or_else(|| panic!("hook case event {event}"));
                (name, ops.as_array().expect("ops").clone())
            })
            .collect();
        Arc::new(SpecHook {
            class: spec["class"].as_str().unwrap_or(&id).to_string(),
            id,
            events,
            recording: recording.clone(),
        })
    }

    fn run(&self, event: HookEvent, ctx: &mut PredictContext) -> Result<(), HookError> {
        let Some(ops) = self.events.get(event.as_str()) else {
            return Ok(());
        };
        let entry = self.recording.entry(&self.id, event, ctx);
        self.recording.trace.lock().unwrap().push(entry);
        let nth = self.recording.next_call(&self.id, event);
        for op in ops {
            apply(op, ctx, nth)?;
        }
        Ok(())
    }
}

impl Hook for SpecHook {
    fn name(&self) -> String {
        self.class.clone()
    }

    fn handles(&self, event: HookEvent) -> bool {
        self.events.contains_key(event.as_str())
    }

    fn on_predict_start(&self, ctx: &mut PredictContext) -> Result<(), HookError> {
        self.run(HookEvent::PredictStart, ctx)
    }

    fn on_predict_end(&self, ctx: &mut PredictContext) -> Result<(), HookError> {
        self.run(HookEvent::PredictEnd, ctx)
    }

    fn on_error(&self, ctx: &mut PredictContext) -> Result<(), HookError> {
        self.run(HookEvent::Error, ctx)
    }

    fn on_route(&self, ctx: &mut PredictContext) -> Result<(), HookError> {
        self.run(HookEvent::Route, ctx)
    }

    fn on_load(&self, ctx: &mut PredictContext) -> Result<(), HookError> {
        self.run(HookEvent::Load, ctx)
    }

    fn on_evict(&self, ctx: &mut PredictContext) -> Result<(), HookError> {
        self.run(HookEvent::Evict, ctx)
    }
}

/// A canned result: one noul answer per entry, P(true) as given, confidence `max(p, 1 - p)`.
pub fn canned(spec: &Value) -> LayaResult {
    let mut ids = Vec::new();
    let mut answers = HashMap::new();
    for (id, p) in spec["answers"].as_object().expect("canned answers") {
        let p = p.as_f64().expect("P(true)");
        let confidence = p.max(1.0 - p);
        ids.push(id.clone());
        answers.insert(
            id.clone(),
            Answer::Noul(NoulAnswer::new(
                p,
                confidence,
                confidence,
                ActionInfo {
                    act_probability: 0.5,
                },
            )),
        );
    }
    LayaResult::new(
        spec["model"].as_str().expect("model"),
        ids,
        answers,
        Usage {
            input_tokens: spec["input_tokens"].as_u64().expect("input_tokens") as u32,
            output_tokens: spec["output_tokens"].as_u64().expect("output_tokens") as u32,
        },
    )
}

/// `"per_window"`: one canned result per window, each a different P(true); else the listed results.
fn results_of(spec: &Value, count: usize) -> Vec<LayaResult> {
    if spec == "per_window" {
        return (0..count)
            .map(|index| {
                let p = ((0.1 + 0.8 * index as f64 / count as f64) * 1e4).round() / 1e4;
                canned(
                    &json!({"model": "cached", "input_tokens": 7, "output_tokens": 0,
                               "answers": {"urgent": p}}),
                )
            })
            .collect();
    }
    spec.as_array()
        .expect("results")
        .iter()
        .map(canned)
        .collect()
}

fn apply(op: &Value, ctx: &mut PredictContext, nth: usize) -> Result<(), HookError> {
    // An op with `on_call` applies only the nth time its method of its hook runs.
    if op["on_call"]
        .as_u64()
        .is_some_and(|only| only as usize != nth)
    {
        return Ok(());
    }
    match op["op"].as_str().expect("op") {
        "skip" => {
            let results = results_of(&op["results"], ctx.states.len());
            ctx.skip(results)?;
        }
        "fail" => return Err(HookError::new(op["message"].as_str().expect("message"))),
        "set_states" => ctx.states = op["states"].as_array().expect("states").clone(),
        "set_max_len" => ctx.max_len = op["value"].as_i64(),
        "set_head_max_len" => ctx.head_max_len = op["value"].as_i64(),
        "remove_question" => {
            let removed = op["id"].as_str().expect("id");
            let mut kept = QuestionSet::new();
            for (id, question) in ctx.questions.iter() {
                if id != removed {
                    kept.insert(id, question.clone()).expect("a unique id");
                }
            }
            ctx.questions = kept;
        }
        "sleep" => std::thread::sleep(std::time::Duration::from_secs_f64(
            op["seconds"].as_f64().expect("seconds"),
        )),
        "replace_results" => {
            let count = ctx.results.as_ref().map_or(ctx.states.len(), Vec::len);
            ctx.results = Some(results_of(&op["results"], count));
        }
        "copy_results" => ctx.results = ctx.results.clone(),
        "reverse_results" => {
            if let Some(results) = ctx.results.as_mut() {
                results.reverse();
            }
        }
        "drop_last_result" => {
            if let Some(results) = ctx.results.as_mut() {
                results.pop();
            }
        }
        "set_decision" => {
            ctx.decision = Some(RouteDecision {
                model: LayaRouter::normalise_name(op["model"].as_str().expect("model"))
                    .expect("a checkpoint name"),
                reason: op["reason"].as_str().expect("reason").to_string(),
                detection: None,
                workflow: None,
            });
        }
        other => panic!("unknown hook op {other}"),
    }
    Ok(())
}

/// A recorded timeout: a number, or the strings `"nan"`, `"inf"` and `"-inf"`.
fn timeout_of(value: &Value) -> Option<f64> {
    match value {
        Value::Null => None,
        Value::String(text) => Some(match text.as_str() {
            "nan" => f64::NAN,
            "inf" => f64::INFINITY,
            "-inf" => f64::NEG_INFINITY,
            other => panic!("unexpected recorded timeout {other:?}"),
        }),
        number => Some(number.as_f64().expect("a timeout")),
    }
}

/// The hook policy of the engine a case recorded (its installed hooks are [`installed_of`]).
pub fn settings_of(root: &Value) -> HookSettings {
    let engine = &root["engine"];
    HookSettings {
        hooks: Vec::new(),
        hooks_raise: engine["hooks_raise"].as_bool().expect("hooks_raise"),
        hooks_concurrent: engine["hooks_concurrent"]
            .as_bool()
            .expect("hooks_concurrent"),
        hooks_timeout: timeout_of(&engine["hooks_timeout"]),
    }
}

/// The hooks a case installed on its engine.
pub fn installed_of(root: &Value, recording: &Recording) -> Vec<HookRef> {
    root["installed"]
        .as_array()
        .expect("installed")
        .iter()
        .map(|spec| SpecHook::new(spec, recording) as HookRef)
        .collect()
}

/// The per-call hooks and overrides a case recorded.
pub fn call_hooks_of(root: &Value, recording: &Recording) -> CallHooks {
    let call = &root["call"];
    let mut built = CallHooks::new();
    for spec in call["hooks"].as_array().expect("call hooks") {
        built = built.hook(SpecHook::new(spec, recording));
    }
    for spec in call["on_predict_start"].as_array().expect("start hooks") {
        let hook = SpecHook::new(spec, recording);
        built = built.on_predict_start(move |ctx| hook.run(HookEvent::PredictStart, ctx));
    }
    for spec in call["on_predict_end"].as_array().expect("end hooks") {
        let hook = SpecHook::new(spec, recording);
        built = built.on_predict_end(move |ctx| hook.run(HookEvent::PredictEnd, ctx));
    }
    if let Some(raise) = call["hooks_raise"].as_bool() {
        built = built.hooks_raise(raise);
    }
    if let Some(seconds) = timeout_of(&call["hooks_timeout"]) {
        built = built.hooks_timeout(seconds);
    }
    built
}

struct Capture;
static SEEN: Mutex<Vec<(ThreadId, String, log::Level, String)>> = Mutex::new(Vec::new());
static INSTALL: Once = Once::new();

impl log::Log for Capture {
    fn enabled(&self, _: &log::Metadata) -> bool {
        true
    }
    fn log(&self, record: &log::Record) {
        SEEN.lock().unwrap().push((
            std::thread::current().id(),
            record.target().to_string(),
            record.level(),
            record.args().to_string(),
        ));
    }
    fn flush(&self) {}
}
static LOGGER: Capture = Capture;

/// Routes the `log` records of this process into the capture [`take_warnings`] reads.
pub fn install_logger() {
    INSTALL.call_once(|| {
        log::set_logger(&LOGGER).expect("no other logger in a hook replay binary");
        log::set_max_level(log::LevelFilter::Warn);
    });
}

/// The warnings this thread's `laya` target raised since the last call.
pub fn take_warnings() -> Vec<String> {
    let me = std::thread::current().id();
    let mut seen = SEEN.lock().unwrap();
    let mine = seen
        .iter()
        .filter(|(thread, target, level, _)| {
            *thread == me && target == "laya" && *level == log::Level::Warn
        })
        .map(|(_, _, _, message)| message.clone())
        .collect();
    seen.retain(|(thread, ..)| *thread != me);
    mine
}

/// A digest of one result, in the shape `tools/hook_cases.py` records.
fn digest(result: &LayaResult) -> Value {
    let mut noul = serde_json::Map::new();
    let mut window = serde_json::Map::new();
    let mut abstention = serde_json::Map::new();
    for (id, answer) in result.iter() {
        if let Some(n) = answer.as_noul() {
            noul.insert(id.to_string(), json!(n.probability));
        }
        window.insert(
            id.to_string(),
            answer.window().map_or(Value::Null, |w| {
                json!({"index": w.index, "token_start": w.token_start, "token_end": w.token_end, "count": w.count})
            }),
        );
        abstention.insert(
            id.to_string(),
            answer.abstention().map_or(Value::Null, |s| json!(s)),
        );
    }
    json!({
        "model": result.model(),
        "input_tokens": result.usage().input_tokens,
        "output_tokens": result.usage().output_tokens,
        "windows": result.scan_usage().map(|s| s.windows),
        "ids": result.ids(),
        "noul": noul,
        "window": window,
        "abstention": abstention,
    })
}

/// Python's ONNX agent names itself `laya-rl-agent-onnx`; this crate, like Python's `Agent`, `laya-rl-agent`.
fn same_model(want: &str, got: &str) -> bool {
    want == got || (want == "laya-rl-agent-onnx" && got == "laya-rl-agent")
}

fn assert_digest(where_case: &str, want: &Value, got: &Value) {
    let model = |v: &Value| v["model"].as_str().unwrap().to_string();
    assert!(
        same_model(&model(want), &model(got)),
        "{where_case}: model {} vs {}",
        model(want),
        model(got)
    );
    for key in [
        "input_tokens",
        "output_tokens",
        "windows",
        "ids",
        "window",
        "abstention",
    ] {
        assert_eq!(want[key], got[key], "{where_case}: {key}");
    }
    let (want_noul, got_noul) = (
        want["noul"].as_object().unwrap(),
        got["noul"].as_object().unwrap(),
    );
    assert_eq!(
        want_noul.keys().collect::<Vec<_>>(),
        got_noul.keys().collect::<Vec<_>>(),
        "{where_case}: noul answers"
    );
    for (id, p) in want_noul {
        let diff = (p.as_f64().unwrap() - got_noul[id].as_f64().unwrap()).abs();
        assert!(
            diff <= TOLERANCE,
            "{where_case}/{id}: P(true) differs by {diff}"
        );
    }
}

/// Replays `root` on `engine`, which must have been built with [`settings_of`] and have no hooks
/// installed; the case's own are installed for the call. A case with `defaults` installs them
/// process-wide for the call, so the caller must hold the lock of its test binary around this.
pub fn replay_hooks_case(
    engine: &LayaEngine,
    recording: &Recording,
    where_case: &str,
    root: &Value,
) {
    install_logger();
    laya::long_prediction::reset_warnings_shown();
    take_warnings();
    engine.clear_parity_stub_calls();
    let _installed = engine.hooks_installed(installed_of(root, recording));

    let defaults: Vec<HookRef> = root["defaults"]
        .as_array()
        .expect("defaults")
        .iter()
        .map(|spec| SpecHook::new(spec, recording) as HookRef)
        .collect();
    set_default_hooks(defaults);
    let hooks = call_hooks_of(root, recording);
    let questions = golden_data::build_questions(&root["questions"])
        .unwrap_or_else(|e| panic!("{where_case}: {e}"));
    let options = &root["options"];
    let outcome: Result<Value, LayaError> = match root["path"].as_str().expect("path") {
        "predict" => {
            let mut built = golden_data::recorded_predict_options(root);
            built.hooks = hooks;
            engine
                .predict_with_options(root["state"].clone(), &questions, &built)
                .map(|result| digest(&result))
        }
        "predict_batch" => {
            let mut built = batch_replay::batch_options(options);
            built.hooks = hooks;
            let states = root["states"].as_array().expect("states");
            engine
                .predict_batch(states, &questions, &built)
                .map(|results| Value::Array(results.iter().map(digest).collect()))
        }
        "predict_long" => {
            let mut built = long_replay::long_options(options);
            built.hooks = hooks;
            engine
                .predict_long(root["state"].clone(), &questions, &built)
                .map(|result| digest(&result))
        }
        other => panic!("{where_case}: unknown path {other}"),
    };
    clear_default_hooks();
    let calls = engine.parity_stub_calls();
    let warnings = take_warnings();

    assert_eq!(
        Value::Array(root["trace"].as_array().unwrap().clone()),
        Value::Array(recording.trace()),
        "{where_case}: the trace of hook events"
    );
    let want_warnings: Vec<&str> = root["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| w.as_str().unwrap())
        .collect();
    assert_eq!(want_warnings, warnings, "{where_case}: warnings");
    assert_eq!(
        super::stub_calls::recorded_calls(root),
        calls,
        "{where_case}: the stub's call log"
    );

    match (root.get("error_type"), outcome) {
        (None, Ok(got)) => {
            let key = if root["path"] == "predict_batch" {
                "results"
            } else {
                "result"
            };
            match (&root[key], &got) {
                (Value::Array(want), Value::Array(got)) => {
                    assert_eq!(want.len(), got.len(), "{where_case}: result count");
                    for (index, (want, got)) in want.iter().zip(got).enumerate() {
                        assert_digest(&format!("{where_case}[{index}]"), want, got);
                    }
                }
                (want, got) => assert_digest(where_case, want, got),
            }
        }
        (Some(error_type), Err(error)) => {
            assert_eq!(
                root["error_message"].as_str().unwrap(),
                error.original().to_string(),
                "{where_case}: Python's {error_type}"
            );
            assert_eq!(
                root["context_message"].as_str().map(str::to_string),
                error.hook_error().map(ToString::to_string),
                "{where_case}: the error's context"
            );
        }
        (Some(error_type), Ok(_)) => {
            panic!("{where_case}: Python raised {error_type}, Rust returned")
        }
        (None, Err(error)) => panic!("{where_case}: Python returned, Rust failed: {error}"),
    }
}

/// The result digest of a router call: [`digest`] and the decision the result's routing key holds.
fn router_digest(result: &LayaResult) -> Value {
    let mut digest = digest(result);
    digest["routing"] = result.routing().map_or(Value::Null, decision_json);
    digest
}

fn requests_of(root: &Value) -> Vec<BatchRequest> {
    let default = &root["questions"];
    root["requests"]
        .as_array()
        .expect("requests")
        .iter()
        .map(|spec| {
            let questions = golden_data::build_questions(spec.get("questions").unwrap_or(default))
                .expect("questions");
            let mut request = BatchRequest::new(spec["state"].clone(), questions);
            if let Some(model) = spec["model"].as_str() {
                request = request.model(model);
            }
            if let Some(task) = spec["task"].as_str() {
                request = request.task(task);
            }
            if let Some(lang) = spec["lang"].as_str() {
                request = request.lang(lang);
            }
            if let Some(max_len) = spec["max_len"].as_i64() {
                request = request.max_len(max_len);
            }
            if let Some(head_max_len) = spec["head_max_len"].as_i64() {
                request = request.head_max_len(head_max_len);
            }
            request
        })
        .collect()
}

/// Replays a recorded router case (`"path": "router.*"`): a `LayaRouter` whose every checkpoint is the
/// one stub `engine` (the agent), with the hooks and policy the case recorded for the router and for the
/// agent, then the same comparisons as [`replay_hooks_case`] plus the checkpoints left resident.
pub fn replay_router_case(
    engine: &Arc<LayaEngine>,
    recording: &Recording,
    where_case: &str,
    root: &Value,
) {
    install_logger();
    laya::long_prediction::reset_warnings_shown();
    take_warnings();
    engine.clear_parity_stub_calls();
    let _agent_hooks = engine.hooks_installed(
        root["agent_installed"]
            .as_array()
            .expect("agent_installed")
            .iter()
            .map(|spec| SpecHook::new(spec, recording) as HookRef),
    );

    let setup = &root["router"];
    let mut settings = settings_of(root);
    settings.hooks = installed_of(root, recording);
    let checkpoint =
        |name: &Value| LayaRouter::normalise_name(name.as_str().expect("a checkpoint"));
    let build_errors: HashMap<String, String> = setup["build_errors"]
        .as_object()
        .expect("build_errors")
        .iter()
        .map(|(name, message)| (name.clone(), message.as_str().expect("message").to_string()))
        .collect();
    let agent: Arc<dyn LayaPredictor> = Arc::clone(engine) as Arc<dyn LayaPredictor>;
    let served = Arc::clone(&agent);
    let router = LayaRouter::with_factory(
        LayaRouterOptions {
            max_loaded: setup["max_loaded"].as_u64().expect("max_loaded") as usize,
            default: checkpoint(&setup["default"]).expect("default"),
            hooks: settings,
            ..Default::default()
        },
        move |key: LayaCheckpoint, _| match build_errors.get(key.subdir()) {
            // A failure of the build, whose message is the whole of what the caller sees.
            Some(message) => Err(LayaError::HookFailed(HookError::new(message.clone()))),
            None => Ok(Arc::clone(&served)),
        },
    )
    .unwrap_or_else(|e| panic!("{where_case}: {e}"));
    for name in setup["resident"].as_array().expect("resident") {
        router
            .attach(name.as_str().expect("name"), Arc::clone(&agent))
            .expect("attach");
    }

    let defaults: Vec<HookRef> = root["defaults"]
        .as_array()
        .expect("defaults")
        .iter()
        .map(|spec| SpecHook::new(spec, recording) as HookRef)
        .collect();
    set_default_hooks(defaults);
    let hooks = call_hooks_of(root, recording);
    let questions = golden_data::build_questions(&root["questions"])
        .unwrap_or_else(|e| panic!("{where_case}: {e}"));
    let (model, task, lang) = (
        root["model"].as_str(),
        root["task"].as_str(),
        root["lang"].as_str(),
    );
    let options = &root["options"];
    let path = root["path"].as_str().expect("path");
    let outcome: Result<Value, LayaError> = match path {
        "router.route" => router
            .route_with_hooks(
                &root["state"],
                Some(&questions),
                model,
                task,
                lang,
                None,
                &hooks,
            )
            .map(|decision| decision_json(&decision)),
        "router.route_batch" => router
            .route_batch_with_hooks(&requests_of(root), &hooks)
            .map(|decisions| Value::Array(decisions.iter().map(decision_json).collect())),
        "router.predict" => {
            let mut built = golden_data::recorded_predict_options(root);
            built.hooks = hooks;
            router
                .predict_with_options(
                    root["state"].clone(),
                    &questions,
                    model,
                    task,
                    lang,
                    None,
                    &built,
                )
                .map(|result| router_digest(&result))
        }
        "router.predict_batch" => {
            let mut built = batch_replay::batch_options(options);
            built.hooks = hooks;
            router
                .predict_batch(&requests_of(root), &built)
                .map(|results| Value::Array(results.iter().map(router_digest).collect()))
        }
        "router.predict_long" => {
            let mut built = long_replay::long_options(options);
            built.hooks = hooks;
            router
                .predict_long(root["state"].clone(), &questions, &built, model, task, lang)
                .map(|result| router_digest(&result))
        }
        "router.load" => router
            .load(root["checkpoint"].as_str().expect("checkpoint"))
            .map(|_| Value::Null),
        "router.unload" => router
            .unload(root["checkpoint"].as_str())
            .map(|()| Value::Null),
        other => panic!("{where_case}: unknown path {other}"),
    };
    clear_default_hooks();
    let calls = engine.parity_stub_calls();
    let warnings = take_warnings();

    assert_eq!(
        Value::Array(root["trace"].as_array().unwrap().clone()),
        Value::Array(recording.trace()),
        "{where_case}: the trace of hook events"
    );
    let want_warnings: Vec<&str> = root["warnings"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| w.as_str().unwrap())
        .collect();
    assert_eq!(want_warnings, warnings, "{where_case}: warnings");
    assert_eq!(
        super::stub_calls::recorded_calls(root),
        calls,
        "{where_case}: the stub's call log"
    );
    let loaded: Vec<&str> = router
        .loaded()
        .into_iter()
        .map(LayaCheckpoint::subdir)
        .collect();
    let want_loaded: Vec<&str> = root["loaded"]
        .as_array()
        .unwrap()
        .iter()
        .map(|name| name.as_str().unwrap())
        .collect();
    assert_eq!(
        want_loaded, loaded,
        "{where_case}: the resident checkpoints"
    );

    match (root.get("error_type"), outcome) {
        (None, Ok(got)) => match path {
            "router.route" => assert_eq!(root["decision"], got, "{where_case}: the decision"),
            "router.route_batch" => {
                assert_eq!(root["decisions"], got, "{where_case}: the decisions")
            }
            "router.predict" | "router.predict_long" => {
                assert_digest(where_case, &root["result"], &got);
                assert_eq!(
                    root["result"]["routing"], got["routing"],
                    "{where_case}: the routing key"
                );
            }
            "router.predict_batch" => {
                let (want, got) = (root["results"].as_array().unwrap(), got.as_array().unwrap());
                assert_eq!(want.len(), got.len(), "{where_case}: result count");
                for (index, (want, got)) in want.iter().zip(got).enumerate() {
                    assert_digest(&format!("{where_case}[{index}]"), want, got);
                    assert_eq!(
                        want["routing"], got["routing"],
                        "{where_case}[{index}]: the routing key"
                    );
                }
            }
            _ => {}
        },
        (Some(error_type), Err(error)) => {
            assert_eq!(
                root["error_message"].as_str().unwrap(),
                error.original().to_string(),
                "{where_case}: Python's {error_type}"
            );
            assert_eq!(
                root["context_message"].as_str().map(str::to_string),
                error.hook_error().map(ToString::to_string),
                "{where_case}: the error's context"
            );
        }
        (Some(error_type), Ok(_)) => {
            panic!("{where_case}: Python raised {error_type}, Rust returned")
        }
        (None, Err(error)) => panic!("{where_case}: Python returned, Rust failed: {error}"),
    }
}

/// Replays every recorded hooks case of every selected checkpoint, each on an engine built with the
/// hooks and policy the case recorded. The cases that install process-wide default hooks are
/// replayed (`with_defaults`) or left out of it: a caller replaying them must be the only test of
/// its binary running a prediction. Returns how many it replayed.
pub fn replay_all(with_defaults: bool) -> usize {
    let mut replayed = 0;
    for checkpoint in engines::checkpoints() {
        let golden = CheckpointGoldenData::for_stub_checkpoint(checkpoint.subdir());
        if !golden.available() {
            eprintln!("skip: no stub golden data for '{}'", checkpoint.subdir());
            continue;
        }
        // One engine per hook policy: loading a tokenizer is the slow part of a case.
        let mut by_policy: HashMap<(bool, bool, Option<u64>), Arc<LayaEngine>> = HashMap::new();
        for case in golden
            .index()
            .into_iter()
            .filter(|case| case.kind.as_deref() == Some("hooks"))
        {
            let root = golden.load_case(&case);
            let has_defaults = !root["defaults"].as_array().expect("defaults").is_empty();
            if has_defaults != with_defaults {
                continue;
            }
            let is_router = root["path"]
                .as_str()
                .is_some_and(|p| p.starts_with("router."));
            let recording = if is_router {
                Recording::for_router()
            } else {
                Recording::default()
            };
            // A router case's policy is the router's; its stub agent keeps the default one.
            let settings = if is_router {
                HookSettings::default()
            } else {
                settings_of(&root)
            };
            let key = (
                settings.hooks_raise,
                settings.hooks_concurrent,
                settings.hooks_timeout.map(f64::to_bits),
            );
            let engine = match by_policy.entry(key) {
                Entry::Occupied(engine) => engine.into_mut(),
                Entry::Vacant(slot) => match engines::load_stub_with_hooks(checkpoint, settings) {
                    Some(engine) => slot.insert(Arc::new(engine)),
                    None => break,
                },
            };
            let where_case = format!("{}/{case}", checkpoint.subdir());
            if is_router {
                replay_router_case(engine, &recording, &where_case, &root);
            } else {
                replay_hooks_case(engine, &recording, &where_case, &root);
            }
            replayed += 1;
        }
    }
    if replayed == 0 {
        eprintln!("skip: no stub hooks goldens + checkpoint tokenizers found for any checkpoint");
    }
    replayed
}
