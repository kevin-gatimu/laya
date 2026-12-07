using System.Text.Json;
using System.Text.Json.Nodes;

namespace Laya.Tests;

// `decide` and `decide_batch`, replayed on the parity stub: the values and details Python's own functions returned
// over the stub, the refusals with their texts, and the stub's call log.
public sealed partial class ParityStubTests
{
    private static bool IsDecideKind(GoldenCaseInfo info) => info.Kind is "decide" or "decide_batch";

    public static IEnumerable<object[]> DecideSuccessCases() => Cases(i => IsDecideKind(i) && !i.ExpectsError);

    public static IEnumerable<object[]> DecideErrorCases() => Cases(i => IsDecideKind(i) && i.ExpectsError);

    private static (JsonNode? Schema, QuestionSet? Questions) DecideInputs(JsonElement root) =>
        (root.TryGetProperty("schema", out var schema) ? StructuredJson.Node(schema) : null,
         root.TryGetProperty("questions", out var questions) ? GoldenData.BuildQuestions(questions) : null);

    [Theory]
    [MemberData(nameof(DecideSuccessCases))]
    public void ReplaysDecideCase(LayaCheckpoint checkpoint, GoldenCaseInfo info)
    {
        using var doc = GoldenData.StubFor(checkpoint).Load(info);
        var root = doc.RootElement;
        var engine = EngineFor(checkpoint, root);
        var (schema, questions) = DecideInputs(root);
        var details = root.GetProperty("details").GetBoolean();
        var want = root.GetProperty("result");
        var label = $"{checkpoint}/{info.Name}";
        IReadOnlyList<ParityStubRun> calls;

        lock (engine)
        {
            engine.ClearParityStubLog();
            if (info.Kind == "decide")
            {
                var state = GoldenData.ToClr(root.GetProperty("state"));
                var options = CallOptions.Predict(root);
                if (details) PredictParityTests.AssertDecision(want, engine.DecideDetailed(state, schema, questions, options), schema is not null, label);
                else if (schema is not null) StructuredJson.AssertSame(want, engine.Decide(state, schema, options), label);
                else PredictParityTests.AssertRawAnswers(want, engine.Decide(state, questions!, options), label);
            }
            else
            {
                var states = PredictParityTests.BatchStates(root);
                var options = PredictParityTests.BatchOptions(root.GetProperty("options"));
                var expected = want.EnumerateArray().ToArray();
                if (details)
                {
                    var got = engine.DecideBatchDetailed(states, schema, questions, options);
                    Assert.Equal(expected.Length, got.Count);
                    for (var s = 0; s < expected.Length; s++)
                        PredictParityTests.AssertDecision(expected[s], got[s], schema is not null, $"{label}[{s}]");
                }
                else if (schema is not null)
                {
                    var got = engine.DecideBatch(states, schema, options);
                    Assert.Equal(expected.Length, got.Count);
                    for (var s = 0; s < expected.Length; s++) StructuredJson.AssertSame(expected[s], got[s], $"{label}[{s}]");
                }
                else
                {
                    var got = engine.DecideBatch(states, questions!, options);
                    Assert.Equal(expected.Length, got.Count);
                    for (var s = 0; s < expected.Length; s++) PredictParityTests.AssertRawAnswers(expected[s], got[s], $"{label}[{s}]");
                }
            }
            calls = engine.ParityStubLog;
        }
        AssertCalls(root, calls, label);
    }

    [Theory]
    [MemberData(nameof(DecideErrorCases))]
    public void RefusesWhatPythonsDecideRefuses(LayaCheckpoint checkpoint, GoldenCaseInfo info)
    {
        using var doc = GoldenData.StubFor(checkpoint).Load(info);
        var root = doc.RootElement;
        var engine = EngineFor(checkpoint, root);
        var (schema, questions) = DecideInputs(root);
        IReadOnlyList<ParityStubRun> calls;
        ArgumentException error;

        lock (engine)
        {
            engine.ClearParityStubLog();
            error = Assert.ThrowsAny<ArgumentException>(() =>
            {
                if (info.Kind == "decide")
                    engine.DecideDetailed(GoldenData.ToClr(root.GetProperty("state")), schema, questions, CallOptions.Predict(root));
                else
                    engine.DecideBatchDetailed(PredictParityTests.BatchStates(root), schema, questions, PredictParityTests.BatchOptions(root.GetProperty("options")));
            });
            calls = engine.ParityStubLog;
        }

        // ArgumentException appends the parameter name, so the recorded text is a prefix of the message.
        AssertRecordedError(root, error);
        Assert.Equal(root.GetProperty("error_type").GetString() == "SchemaError", error is LayaSchemaException);
        Assert.Equal(root.GetProperty("error_type").GetString() == "TypeError", error is ArgumentNullException);
        AssertCalls(root, calls, $"{checkpoint}/{info.Name}");
    }
}
