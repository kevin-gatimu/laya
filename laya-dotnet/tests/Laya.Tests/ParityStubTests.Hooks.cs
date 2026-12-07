using System.Text.Json;
using System.Text.Json.Nodes;

namespace Laya.Tests;

// The hook event traces (`tools/hook_cases.py`), replayed on the parity stub: the order of every hook event and what the context
// held at each, the outcome (or the error and the hook failure that rode along), the warnings and the stub's call log.
public sealed partial class ParityStubTests
{
    /// <summary>P(true) of an answer is compared at the real-weights tolerance.</summary>
    private const double HookTolerance = 2e-4;

    public static IEnumerable<object[]> HookCases() => Cases(i => i.Kind == "hooks");

    [Theory]
    [MemberData(nameof(HookCases))]
    public void ReplaysHookTrace(LayaCheckpoint checkpoint, GoldenCaseInfo info)
    {
        using var doc = GoldenData.StubFor(checkpoint).Load(info);
        var root = doc.RootElement;
        var label = $"{checkpoint}/{info.Name}";
        TestArtifacts.For(checkpoint).RequireTokenizer();     // a missing tokenizer skips, as for every other replay
        var policy = root.GetProperty("engine");
        var isRouter = root.GetProperty("path").GetString()!.StartsWith("router.", StringComparison.Ordinal);
        // A router case's policy is the router's; the stub agent behind it keeps the default one.
        var engine = isRouter
            ? engines.Hooked(checkpoint, true, true, null)
            : engines.Hooked(checkpoint, policy.GetProperty("hooks_raise").GetBoolean(),
                policy.GetProperty("hooks_concurrent").GetBoolean(), HookTraceReplay.TimeoutOf(policy.GetProperty("hooks_timeout")));

        HookTraceReplay.Replay replay;
        IReadOnlyList<ParityStubRun> calls;
        lock (engine)
        {
            engine.ClearParityStubLog();
            replay = isRouter ? HookTraceReplay.RunRouter(engine, root) : HookTraceReplay.Run(engine, root);
            calls = engine.ParityStubLog;
        }

        AssertSame(root.GetProperty("trace"), replay.Trace, $"{label}: trace");
        AssertSame(root.GetProperty("warnings"), replay.Warnings, $"{label}: warnings");
        AssertCalls(root, calls, label);
        if (isRouter) AssertSame(root.GetProperty("loaded"), replay.Loaded, $"{label}: loaded");

        if (root.TryGetProperty("error_type", out var type))
        {
            var error = replay.Error ?? throw new Xunit.Sdk.XunitException($"{label}: Python raised {type.GetString()}, this port returned");
            var text = HookTraceReplay.PythonText(error);
            Assert.True(type.GetString() == HookTraceReplay.PythonType(error)
                        && root.GetProperty("error_message").GetString() == text,
                $"{label}: error\n  recorded: {type.GetString()}: {root.GetProperty("error_message").GetString()}\n  replayed: {HookTraceReplay.PythonType(error)}: {text}");
            var context = root.GetProperty("context_message").GetString();
            var chained = error.Data[LayaEngine.HookErrorKey] is Exception hookError ? HookTraceReplay.PythonText(hookError) : null;
            Assert.True(context == chained, $"{label}: the error's context\n  recorded: {context}\n  replayed: {chained}");
            return;
        }

        Assert.True(replay.Error is null, $"{label}: Python returned, this port failed: {replay.Error}");
        if (root.TryGetProperty("decision", out var decision))
            AssertSame(decision, replay.Result, $"{label}: decision");
        else if (root.TryGetProperty("decisions", out var decisions))
            AssertSame(decisions, replay.Result, $"{label}: decisions");
        else if (root.TryGetProperty("results", out var results))
        {
            var got = replay.Result!.AsArray();
            var want = results.EnumerateArray().ToArray();
            Assert.True(want.Length == got.Count, $"{label}: {got.Count} results, Python returned {want.Length}");
            for (var i = 0; i < want.Length; i++) AssertDigest(want[i], got[i]!, $"{label}[{i}]");
        }
        else if (root.TryGetProperty("result", out var single))
            AssertDigest(single, replay.Result!, label);
    }

    private static void AssertDigest(JsonElement want, JsonNode got, string label)
    {
        var model = want.GetProperty("model").GetString();
        var gotModel = got["model"]!.GetValue<string>();
        // Python's ONNX agent names itself laya-rl-agent-onnx; this port, like Python's Agent, laya-rl-agent.
        Assert.True(model == gotModel || (model == "laya-rl-agent-onnx" && gotModel == "laya-rl-agent"), $"{label}: model {model} vs {gotModel}");
        foreach (var key in new[] { "input_tokens", "output_tokens", "windows", "ids", "window", "abstention" })
            AssertSame(want.GetProperty(key), got[key], $"{label}: {key}");
        if (want.TryGetProperty("routing", out var routing)) AssertSame(routing, got["routing"], $"{label}: routing");
        var wantNoul = want.GetProperty("noul").EnumerateObject().ToArray();
        var gotNoul = got["noul"]!.AsObject();
        Assert.Equal(wantNoul.Select(p => p.Name), gotNoul.Select(p => p.Key));
        foreach (var p in wantNoul)
        {
            var diff = Math.Abs(p.Value.GetDouble() - gotNoul[p.Name]!.GetValue<double>());
            Assert.True(diff <= HookTolerance, $"{label}/{p.Name}: P(true) differs by {diff}");
        }
    }

    private static void AssertSame(JsonElement want, JsonNode? got, string label)
    {
        var expected = want.ValueKind == JsonValueKind.Undefined ? null : JsonNode.Parse(want.GetRawText());
        Assert.True(JsonNode.DeepEquals(expected, got),
            $"{label}\n  recorded: {expected?.ToJsonString() ?? "null"}\n  replayed: {got?.ToJsonString() ?? "null"}");
    }
}
