using System.Collections.Concurrent;
using System.Diagnostics;
using System.Reflection;
using System.Reflection.Emit;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Laya.Tests;

/// <summary>
/// A hook described as data (<c>tools/hook_cases.py</c>): a method for exactly the events it lists, each a list of ops. Its
/// concrete type is emitted under the spec's <c>class</c> (default: its <c>id</c>), because the timeout and warning texts print
/// the hook's type name.
/// </summary>
public abstract class SpecHook : ILayaHook
{
    private HookTraceRun _run = null!;
    private string _id = null!;
    private JsonElement _events;

    internal void Init(HookTraceRun run, string id, JsonElement events)
    {
        _run = run;
        _id = id;
        _events = events;
    }

    internal void Fire(string ev, PredictContext ctx)
    {
        if (!_events.TryGetProperty(ev, out var ops)) return;
        _run.Record(_id, ev, ctx);
        var nth = _run.Count(_id, ev);
        foreach (var op in ops.EnumerateArray())
            if (!op.TryGetProperty("on_call", out var only) || only.GetInt32() == nth) _run.Apply(op, ctx);
    }

    void ILayaHook.OnPredictStart(PredictContext ctx) => Fire("on_predict_start", ctx);

    void ILayaHook.OnPredictEnd(PredictContext ctx) => Fire("on_predict_end", ctx);

    void ILayaHook.OnError(PredictContext ctx) => Fire("on_error", ctx);

    void ILayaHook.OnRoute(PredictContext ctx) => Fire("on_route", ctx);

    void ILayaHook.OnLoad(PredictContext ctx) => Fire("on_load", ctx);

    void ILayaHook.OnEvict(PredictContext ctx) => Fire("on_evict", ctx);
}

internal sealed class HookTraceRun
{
    private static readonly ModuleBuilder Module = AssemblyBuilder
        .DefineDynamicAssembly(new AssemblyName("LayaHookSpecClasses"), AssemblyBuilderAccess.Run).DefineDynamicModule("classes");
    private static readonly ConcurrentDictionary<string, Type> Classes = [];

    internal readonly JsonArray Trace = [];
    private readonly Dictionary<string, int> _runs = [];
    private readonly Dictionary<(string, string), int> _counts = [];

    /// <summary>A router case's trace entries carry the context's decision and model.</summary>
    internal bool Router { get; init; }

    /// <summary>How many times this hook id has run this event so far, this one included (Python's per-factory counter).</summary>
    internal int Count(string id, string ev)
    {
        lock (_gate) return _counts[(id, ev)] = _counts.GetValueOrDefault((id, ev)) + 1;
    }
    private readonly Lock _gate = new();

    private static Type ClassNamed(string name) => Classes.GetOrAdd(name, n =>
    {
        lock (Module)
        {
            var type = Module.DefineType(n, TypeAttributes.Public | TypeAttributes.Class | TypeAttributes.Sealed, typeof(SpecHook));
            type.DefineDefaultConstructor(MethodAttributes.Public);
            return type.CreateType();
        }
    });

    internal ILayaHook Hook(JsonElement spec)
    {
        var id = spec.GetProperty("id").GetString()!;
        var name = spec.TryGetProperty("class", out var cls) && cls.ValueKind == JsonValueKind.String ? cls.GetString()! : id;
        foreach (var property in spec.GetProperty("events").EnumerateObject())
            if (property.Name is not ("on_predict_start" or "on_predict_end" or "on_error" or "on_route" or "on_load" or "on_evict"))
                throw new InvalidOperationException($"hook case event {property.Name}");
        var hook = (SpecHook)Activator.CreateInstance(ClassNamed(name))!;
        hook.Init(this, id, spec.GetProperty("events"));
        return hook;
    }

    // The plain callables of Python (`_StartAdapter` / `_EndAdapter`): the one event of the spec, as the call's own start/end hook.
    internal Action<PredictContext> Callback(JsonElement spec, string ev)
    {
        var hook = (SpecHook)Hook(spec);
        return ctx => hook.Fire(ev, ctx);
    }

    internal void Record(string id, string ev, PredictContext ctx)
    {
        lock (_gate)
        {
            if (!_runs.TryGetValue(ctx.RunId, out var run)) _runs[ctx.RunId] = run = _runs.Count;
            JsonNode? abstention = ctx.Results is null ? null : new JsonArray([.. ctx.Results
                .SelectMany(r => r.Answers.Select(a => (JsonNode?)(a.Value.Abstention is { } state ? JsonValue.Create(state) : null)))]);
            var entry = new JsonObject
            {
                ["hook"] = id, ["event"] = ev, ["n_states"] = ctx.States.Count, ["results"] = ctx.Results?.Count,
                ["error"] = ctx.Error is { } failure ? HookTraceReplay.PythonText(failure) : null,
                ["usage"] = ctx.Usage is { } usage
                    ? new JsonObject { ["input_tokens"] = usage.InputTokens, ["output_tokens"] = usage.OutputTokens } : null,
                ["elapsed"] = ctx.ElapsedMs is not null, ["run"] = run, ["max_len"] = ctx.MaxLen, ["head_max_len"] = ctx.HeadMaxLen,
                ["abstention"] = abstention,
            };
            if (Router)
            {
                entry["decision"] = HookTraceReplay.DecisionOf(ctx.Decision);
                entry["model"] = ctx.Model is "english" or "multilingual" or "typed-decisions" ? ctx.Model : null;
            }
            Trace.Add(entry);
        }
    }

    internal static LayaResult Canned(JsonElement spec)
    {
        var ids = new List<string>();
        var answers = new Dictionary<string, Answer>(StringComparer.Ordinal);
        foreach (var answer in spec.GetProperty("answers").EnumerateObject())
        {
            var p = answer.Value.GetDouble();
            var confidence = Math.Max(p, 1.0 - p);
            ids.Add(answer.Name);
            answers[answer.Name] = new NoulAnswer(p, confidence, confidence, new ActionInfo(0.5));
        }
        return new LayaResult(spec.GetProperty("model").GetString()!, ids, answers,
            new Usage(spec.GetProperty("input_tokens").GetInt32(), spec.GetProperty("output_tokens").GetInt32()));
    }

    // "per_window": one canned result per window, each a different P(true); else the listed results.
    private static List<LayaResult> ResultsOf(JsonElement spec, int count)
    {
        if (spec.ValueKind != JsonValueKind.String) return [.. spec.EnumerateArray().Select(Canned)];
        return [.. Enumerable.Range(0, count).Select(index =>
        {
            var p = Math.Round(0.1 + 0.8 * index / count, 4);
            using var doc = JsonDocument.Parse(new JsonObject
            {
                ["model"] = "cached", ["input_tokens"] = 7, ["output_tokens"] = 0,
                ["answers"] = new JsonObject { ["urgent"] = p },
            }.ToJsonString());
            return Canned(doc.RootElement);
        })];
    }

    internal void Apply(JsonElement op, PredictContext ctx)
    {
        switch (op.GetProperty("op").GetString())
        {
            case "skip": ctx.Skip(ResultsOf(op.GetProperty("results"), ctx.States.Count)); break;
            case "fail": throw new InvalidOperationException(op.GetProperty("message").GetString());
            case "set_states": ctx.States = [.. op.GetProperty("states").EnumerateArray().Select(GoldenData.ToClr)]; break;
            case "set_max_len": ctx.MaxLen = op.GetProperty("value").GetInt32(); break;
            case "set_head_max_len": ctx.HeadMaxLen = op.GetProperty("value").GetInt32(); break;
            case "remove_question":
                var removed = op.GetProperty("id").GetString();
                ctx.Questions = new QuestionSet(ctx.Questions.Where(q => q.Key != removed));
                break;
            case "sleep": Thread.Sleep(TimeSpan.FromSeconds(op.GetProperty("seconds").GetDouble())); break;
            case "replace_results":
                ctx.Results = ResultsOf(op.GetProperty("results"), ctx.Results?.Count ?? ctx.States.Count);
                break;
            case "reverse_results": ctx.Results = [.. ctx.Results!.Reverse()]; break;
            // copy.deepcopy(ctx.results): the same values in new objects, so no answer is the one inference produced.
            case "copy_results":
                ctx.Results = [.. ctx.Results!.Select(r => new LayaResult(r.Model, [.. r.Ids],
                    r.Answers.ToDictionary(a => a.Key, a => a.Value.WithoutWindow(), StringComparer.Ordinal), r.Usage))];
                break;
            case "drop_last_result": ctx.Results = [.. ctx.Results!.SkipLast(1)]; break;
            case "set_decision":
                ctx.Decision = new RouteDecision(LayaRouter.NormaliseName(op.GetProperty("model").GetString()!),
                                                 op.GetProperty("reason").GetString()!, null, null);
                break;
            default: throw new InvalidOperationException($"unknown hook op {op.GetProperty("op")}");
        }
    }
}

/// <summary>
/// Replays one recorded <c>hooks</c> case (<c>tools/hook_cases.py</c>) on an engine: builds the hooks the spec names, runs the
/// call, and returns the trace, the digest of what came back (or the error and the hook failure that rode along) and the
/// warnings, in the shape <c>record_hooks_case</c> wrote.
/// </summary>
internal static class HookTraceReplay
{
    internal sealed record Replay(JsonArray Trace, JsonNode? Result, Exception? Error, JsonArray Warnings, JsonArray? Loaded = null);

    /// <summary>
    /// What every checkpoint of a replayed router is: the one stub engine, which the router must neither own nor dispose when it
    /// evicts or unloads a checkpoint (Python's recorder builds every checkpoint as the same agent).
    /// </summary>
    private sealed class SharedStub(LayaEngine engine) : ILayaCallPredictor, ILayaBatchPredictor, ILayaLongLangPredictor, ILayaLangTemperatures
    {
        public bool HasLangTemperatures => engine.HasLangTemperatures;

        public LayaResult Predict(object? state, QuestionSet questions) => engine.Predict(state, questions);

        public LayaResult Predict(object? state, QuestionSet questions, LayaPredictOptions? options) => engine.Predict(state, questions, options);

        public IReadOnlyList<LayaResult> PredictBatch(IReadOnlyList<object?> states, QuestionSet questions, LayaBatchOptions? options = null) =>
            engine.PredictBatch(states, questions, options);

        public LayaResult PredictLong(object state, QuestionSet questions, int? window = null, int? stride = null,
                                      string aggregate = "auto", int? batchSize = null) =>
            engine.PredictLong(state, questions, window, stride, aggregate, batchSize);

        public LayaResult PredictLong(object state, QuestionSet questions, LayaLongOptions? options) => engine.PredictLong(state, questions, options);
    }

    /// <summary>A recorded timeout: a number, or the strings "nan", "inf" and "-inf".</summary>
    internal static double? TimeoutOf(JsonElement value) => value.ValueKind switch
    {
        JsonValueKind.Null => null,
        JsonValueKind.String => value.GetString() switch
        {
            "nan" => double.NaN, "inf" => double.PositiveInfinity, "-inf" => double.NegativeInfinity,
            var other => throw new InvalidOperationException($"unexpected recorded timeout '{other}'"),
        },
        _ => value.GetDouble(),
    };

    /// <summary>A decision as the recorder writes it: its checkpoint and reason.</summary>
    internal static JsonNode? DecisionOf(RouteDecision? decision) => decision is null ? null
        : new JsonObject { ["model"] = LayaOptions.CheckpointSubfolder(decision.Model), ["reason"] = decision.Reason };

    internal static JsonObject Digest(LayaResult result, bool router)
    {
        var digest = Digest(result);
        if (router) digest["routing"] = DecisionOf(result.Routing);
        return digest;
    }

    internal static JsonObject Digest(LayaResult result)
    {
        var noul = new JsonObject();
        var window = new JsonObject();
        var abstention = new JsonObject();
        foreach (var (id, answer) in result.Answers)
        {
            if (answer is NoulAnswer n) noul[id] = n.Probability;
            window[id] = answer.Window is { } w
                ? new JsonObject { ["index"] = w.Index, ["token_start"] = w.TokenStart, ["token_end"] = w.TokenEnd, ["count"] = w.Count }
                : null;
            abstention[id] = answer.Abstention;
        }
        return new JsonObject
        {
            ["model"] = result.Model, ["input_tokens"] = result.Usage.InputTokens, ["output_tokens"] = result.Usage.OutputTokens,
            ["windows"] = result.Usage.Windows, ["ids"] = new JsonArray([.. result.Ids.Select(id => (JsonNode?)id)]),
            ["noul"] = noul, ["window"] = window, ["abstention"] = abstention,
        };
    }

    /// <summary>Python's exception class for the one this port raised, by the names the recorder writes.</summary>
    internal static string PythonType(Exception exc) => exc switch
    {
        TimeoutException => "TimeoutError",
        ArgumentNullException => "TypeError",
        ArgumentOutOfRangeException or IndexOutOfRangeException => "IndexError",
        ArgumentException => "ValueError",
        InvalidOperationException => "RuntimeError",
        _ => exc.GetType().Name,
    };

    /// <summary>The message of <c>str(exc)</c> in Python: .NET appends " (Parameter 'x')" to an <see cref="ArgumentException"/>'s.</summary>
    internal static string PythonText(Exception exc) =>
        exc is ArgumentException { ParamName: { Length: > 0 } name } ? exc.Message.Replace($" (Parameter '{name}')", "", StringComparison.Ordinal) : exc.Message;

    private sealed class Capture : TraceListener
    {
        internal readonly List<string> Messages = [];
        public override void Write(string? message) { }
        public override void WriteLine(string? message) { }
        public override void TraceEvent(TraceEventCache? eventCache, string source, TraceEventType eventType, int id, string? format, params object?[]? args) =>
            Messages.Add(args is null ? format ?? "" : string.Format(format ?? "", args));
    }

    /// <summary>Run the recorded case on <paramref name="engine"/>, built with the case's engine policy; the caller owns and has locked it.</summary>
    internal static Replay Run(LayaEngine engine, JsonElement root)
    {
        var run = new HookTraceRun();
        var call = root.GetProperty("call");
        using var installed = engine.HooksInstalled(root.GetProperty("installed").EnumerateArray().Select(run.Hook).ToList());
        LayaHooks.SetDefaultHooks(root.GetProperty("defaults").EnumerateArray().Select(run.Hook).ToList());

        var callHooks = call.GetProperty("hooks").EnumerateArray().Select(run.Hook).ToList();
        var starts = call.GetProperty("on_predict_start").EnumerateArray().Select(h => run.Callback(h, "on_predict_start")).ToList();
        var ends = call.GetProperty("on_predict_end").EnumerateArray().Select(h => run.Callback(h, "on_predict_end")).ToList();
        bool? callRaise = call.GetProperty("hooks_raise").ValueKind is JsonValueKind.True or JsonValueKind.False
            ? call.GetProperty("hooks_raise").GetBoolean() : null;
        var callTimeout = TimeoutOf(call.GetProperty("hooks_timeout"));
        var options = root.GetProperty("options");
        var questions = GoldenData.BuildQuestions(root.GetProperty("questions"));
        var state = root.TryGetProperty("state", out var single) ? GoldenData.ToClr(single) : null;

        // Python takes lists of start/end callables; the options take one of each, which is all a case uses.
        Assert.True(starts.Count <= 1 && ends.Count <= 1, "a hook case names at most one on_predict_start and one on_predict_end");
        var onStart = starts.FirstOrDefault();
        var onEnd = ends.FirstOrDefault();

        var capture = new Capture();
        WarnOnce.Reset();
        Trace.Listeners.Add(capture);
        JsonNode? result = null;
        Exception? error = null;
        try
        {
            switch (root.GetProperty("path").GetString())
            {
                case "predict":
                    result = Digest(engine.Predict(state, questions, new LayaPredictOptions
                    {
                        Hooks = callHooks, OnPredictStart = onStart, OnPredictEnd = onEnd, HooksRaise = callRaise, HooksTimeout = callTimeout,
                        MinConfidence = ConfidenceGateTests.MinConfidenceIn(options),
                        MaxLen = PredictParityTests.LongInt(options, "max_len"), HeadMaxLen = PredictParityTests.LongInt(options, "head_max_len"),
                    }));
                    break;
                case "predict_long":
                    result = Digest(engine.PredictLong(state!, questions, new LayaLongOptions
                    {
                        Window = PredictParityTests.LongInt(options, "window"), Stride = PredictParityTests.LongInt(options, "stride"),
                        BatchSize = PredictParityTests.LongInt(options, "batch_size"),
                        Aggregate = options.TryGetProperty("aggregate", out var aggregate) ? aggregate.GetString()! : "auto",
                        Hooks = callHooks, OnPredictStart = onStart, OnPredictEnd = onEnd, HooksRaise = callRaise, HooksTimeout = callTimeout,
                    }));
                    break;
                default:
                    result = new JsonArray([.. engine.PredictBatch(PredictParityTests.BatchStates(root), questions, new LayaBatchOptions
                    {
                        BatchSize = PredictParityTests.LongInt(options, "batch_size"), MinConfidence = ConfidenceGateTests.MinConfidenceIn(options),
                        MaxLen = PredictParityTests.LongInt(options, "max_len"), HeadMaxLen = PredictParityTests.LongInt(options, "head_max_len"),
                        Hooks = callHooks, OnPredictStart = onStart, OnPredictEnd = onEnd, HooksRaise = callRaise, HooksTimeout = callTimeout,
                    }).Select(r => (JsonNode?)Digest(r))]);
                    break;
            }
        }
        catch (Exception exc)
        {
            error = exc;
        }
        finally
        {
            Trace.Listeners.Remove(capture);
            LayaHooks.ClearDefaultHooks();
        }
        return new Replay(run.Trace, result, error,
            new JsonArray([.. capture.Messages.Where(m => m.StartsWith("laya:", StringComparison.Ordinal)).Select(m => (JsonNode?)m)]));
    }

    private static string? Text(JsonElement root, string name) =>
        root.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.String ? value.GetString() : null;

    private static List<LayaBatchRequest> RequestsOf(JsonElement root)
    {
        var requests = new List<LayaBatchRequest>();
        if (!root.TryGetProperty("requests", out var listed)) return requests;
        foreach (var r in listed.EnumerateArray())
            requests.Add(new LayaBatchRequest
            {
                State = GoldenData.ToClr(r.GetProperty("state")),
                Questions = GoldenData.BuildQuestions(r.TryGetProperty("questions", out var own) ? own : root.GetProperty("questions")),
                Model = Text(r, "model"), Task = Text(r, "task"), Lang = Text(r, "lang"),
                MaxLen = PredictParityTests.LongInt(r, "max_len"), HeadMaxLen = PredictParityTests.LongInt(r, "head_max_len"),
            });
        return requests;
    }

    /// <summary>
    /// Run a recorded router case (<c>path</c> "router.*"): a <see cref="LayaRouter"/> whose every checkpoint is the stub
    /// <paramref name="engine"/> (built under the default hook policy; the caller owns and has locked it), with a build that fails for the
    /// checkpoints the case names, and the checkpoints it lists attached first.
    /// </summary>
    internal static Replay RunRouter(LayaEngine engine, JsonElement root)
    {
        var run = new HookTraceRun { Router = true };
        var call = root.GetProperty("call");
        var policy = root.GetProperty("engine");
        var setup = root.GetProperty("router");
        var buildErrors = setup.GetProperty("build_errors");
        var shared = new SharedStub(engine);
        var router = new LayaRouter(new LayaRouterOptions
        {
            Hooks = root.GetProperty("installed").EnumerateArray().Select(run.Hook).ToList(),
            HooksRaise = policy.GetProperty("hooks_raise").GetBoolean(),
            HooksConcurrent = policy.GetProperty("hooks_concurrent").GetBoolean(),
            HooksTimeout = TimeoutOf(policy.GetProperty("hooks_timeout")),
            MaxLoaded = setup.GetProperty("max_loaded").GetInt32(),
            Default = LayaRouter.NormaliseName(setup.GetProperty("default").GetString()!),
        }, checkpoint => buildErrors.TryGetProperty(LayaOptions.CheckpointSubfolder(checkpoint), out var text)
            ? throw new InvalidOperationException(text.GetString())
            : shared);
        using var agentHooks = engine.HooksInstalled(root.GetProperty("agent_installed").EnumerateArray().Select(run.Hook).ToList());
        foreach (var name in setup.GetProperty("resident").EnumerateArray()) router.Attach(name.GetString()!, shared);
        LayaHooks.SetDefaultHooks(root.GetProperty("defaults").EnumerateArray().Select(run.Hook).ToList());

        var callHooks = call.GetProperty("hooks").EnumerateArray().Select(run.Hook).ToList();
        var starts = call.GetProperty("on_predict_start").EnumerateArray().Select(h => run.Callback(h, "on_predict_start")).ToList();
        var ends = call.GetProperty("on_predict_end").EnumerateArray().Select(h => run.Callback(h, "on_predict_end")).ToList();
        Assert.True(starts.Count <= 1 && ends.Count <= 1, "a hook case names at most one on_predict_start and one on_predict_end");
        var onStart = starts.FirstOrDefault();
        var onEnd = ends.FirstOrDefault();
        bool? callRaise = call.GetProperty("hooks_raise").ValueKind is JsonValueKind.True or JsonValueKind.False
            ? call.GetProperty("hooks_raise").GetBoolean() : null;
        var callTimeout = TimeoutOf(call.GetProperty("hooks_timeout"));
        var options = root.GetProperty("options");
        var questions = GoldenData.BuildQuestions(root.GetProperty("questions"));
        var state = root.TryGetProperty("state", out var single) ? GoldenData.ToClr(single) : null;
        var model = Text(root, "model");
        var task = Text(root, "task");
        var lang = Text(root, "lang");
        var route = new LayaRouteOptions { Hooks = callHooks, HooksRaise = callRaise, HooksTimeout = callTimeout };
        var path = root.GetProperty("path").GetString()!["router.".Length..];

        var capture = new Capture();
        WarnOnce.Reset();
        Trace.Listeners.Add(capture);
        JsonNode? result = null;
        Exception? error = null;
        try
        {
            switch (path)
            {
                case "route":
                    result = DecisionOf(router.Route(state, questions, model, task, lang, null, route));
                    break;
                case "route_batch":
                    result = new JsonArray([.. router.RouteBatch(RequestsOf(root), route).Select(DecisionOf)]);
                    break;
                case "predict":
                    result = Digest(router.Predict(state, questions, model, task, lang, null, new LayaPredictOptions
                    {
                        Hooks = callHooks, OnPredictStart = onStart, OnPredictEnd = onEnd, HooksRaise = callRaise, HooksTimeout = callTimeout,
                        MinConfidence = ConfidenceGateTests.MinConfidenceIn(options),
                        MaxLen = PredictParityTests.LongInt(options, "max_len"), HeadMaxLen = PredictParityTests.LongInt(options, "head_max_len"),
                    }), router: true);
                    break;
                case "predict_long":
                    result = Digest(router.PredictLong(state!, questions, model, task, lang, null, new LayaLongOptions
                    {
                        Window = PredictParityTests.LongInt(options, "window"), Stride = PredictParityTests.LongInt(options, "stride"),
                        BatchSize = PredictParityTests.LongInt(options, "batch_size"),
                        Hooks = callHooks, OnPredictStart = onStart, OnPredictEnd = onEnd, HooksRaise = callRaise, HooksTimeout = callTimeout,
                    }), router: true);
                    break;
                case "predict_batch":
                    result = new JsonArray([.. router.PredictBatch(RequestsOf(root), new LayaBatchOptions
                    {
                        BatchSize = PredictParityTests.LongInt(options, "batch_size"), MinConfidence = ConfidenceGateTests.MinConfidenceIn(options),
                        Hooks = callHooks, OnPredictStart = onStart, OnPredictEnd = onEnd, HooksRaise = callRaise, HooksTimeout = callTimeout,
                    }).Select(r => (JsonNode?)Digest(r, router: true))]);
                    break;
                case "load":
                    router.Load(Text(root, "checkpoint")!);
                    break;
                case "unload":
                    router.Unload(Text(root, "checkpoint"));
                    break;
                default:
                    throw new InvalidOperationException($"unknown router path {path}");
            }
        }
        catch (Exception exc)
        {
            error = exc;
        }
        finally
        {
            Trace.Listeners.Remove(capture);
            LayaHooks.ClearDefaultHooks();
        }
        // The router is left to the collector: disposing it would fire on_evict for what the recorder leaves resident.
        return new Replay(run.Trace, result, error,
            new JsonArray([.. capture.Messages.Where(m => m.StartsWith("laya:", StringComparison.Ordinal)).Select(m => (JsonNode?)m)]),
            new JsonArray([.. router.Loaded.Select(c => (JsonNode?)LayaOptions.CheckpointSubfolder(c))]));
    }
}
