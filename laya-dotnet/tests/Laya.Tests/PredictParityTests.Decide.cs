using System.Text.Json;
using System.Text.Json.Nodes;

namespace Laya.Tests;

public sealed partial class PredictParityTests
{
    internal static void AssertRawAnswers(JsonElement want, IReadOnlyDictionary<string, Answer> got, string where)
    {
        Assert.Equal([.. want.EnumerateObject().Select(p => p.Name)], got.Keys);
        foreach (var entry in want.EnumerateObject())
        {
            var at = $"{where}/{entry.Name}";
            var answer = got[entry.Name];
            Assert.Equal(entry.Value.GetProperty("type").GetString(), SequenceBuilder.TypeName(answer.Type));
            AssertClose(entry.Value.GetProperty("confidence").GetDouble(), answer.Confidence, ProbTolerance, $"{at}.confidence");
            AssertClose(entry.Value.GetProperty("answer_confidence").GetDouble(), answer.AnswerConfidence, ProbTolerance, $"{at}.answer_confidence");
            ConfidenceGateTests.AssertGateFields(entry.Value, answer, at);
            switch (answer.Type)
            {
                case QuestionType.Choice: AssertChoice(entry.Value, answer.AsChoice(), at); break;
                case QuestionType.Score: AssertScore(entry.Value, answer.AsScore(), at); break;
                default: AssertClose(entry.Value.GetProperty("noul").GetDouble(), answer.AsNoul().Probability, ProbTolerance, at); break;
            }
        }
    }

    internal static void AssertDecision(JsonElement want, DecisionResult got, bool schemaMode, string where)
    {
        // With questions Python's values are the raw answers (`values = dict(answers)`): the keys here, the content in Answers.
        if (schemaMode) StructuredJson.AssertSame(want.GetProperty("values"), got.Values, where + ".values");
        else Assert.Equal([.. want.GetProperty("values").EnumerateObject().Select(p => p.Name)], got.Values.Select(p => p.Key));
        AssertRawAnswers(want.GetProperty("answers"), got.Answers, where);
        Assert.Equal(want.GetProperty("usage").GetProperty("input_tokens").GetInt32(), got.Usage.InputTokens);
        Assert.Null(got.Routing);

        foreach (var p in want.GetProperty("confidence").EnumerateObject())
            AssertClose(p.Value.GetDouble(), got.Confidence[p.Name], ProbTolerance, $"{where}.confidence[{p.Name}]");
        foreach (var p in want.GetProperty("answer_confidence").EnumerateObject())
        {
            if (p.Value.ValueKind == JsonValueKind.Null) Assert.Null(got.AnswerConfidence[p.Name]);
            else AssertClose(p.Value.GetDouble(), got.AnswerConfidence[p.Name]!.Value, ProbTolerance, $"{where}.answer_confidence[{p.Name}]");
        }
        var probabilities = want.GetProperty("probabilities");
        Assert.Equal([.. probabilities.EnumerateObject().Select(p => p.Name)], got.Probabilities.Keys);
        foreach (var p in probabilities.EnumerateObject())
        {
            Assert.Equal([.. p.Value.EnumerateObject().Select(q => q.Name)], got.Probabilities[p.Name].Keys);
            foreach (var q in p.Value.EnumerateObject())
                AssertClose(q.Value.GetDouble(), got.Probabilities[p.Name][q.Name], ProbTolerance, $"{where}.probabilities[{p.Name}][{q.Name}]");
        }
    }
}
