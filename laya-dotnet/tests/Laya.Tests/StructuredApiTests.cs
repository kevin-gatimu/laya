using System.Text.Json.Nodes;

namespace Laya.Tests;

/// <summary>
/// The shape of the structured-decision API where Python's call has no counterpart: the JSON node types a schema may
/// arrive as, the answers a caller supplies, and the arguments a typed signature adds a check for.
/// </summary>
public sealed class StructuredApiTests
{
    private static JsonNode Parse(string json) => JsonNode.Parse(json)!;

    private sealed class Silent : ILayaCallPredictor, ILayaBatchPredictor
    {
        public LayaResult Predict(object? state, QuestionSet questions) => throw new InvalidOperationException("not reached");
        public LayaResult Predict(object? state, QuestionSet questions, LayaPredictOptions? options) => throw new InvalidOperationException("not reached");
        public IReadOnlyList<LayaResult> PredictBatch(IReadOnlyList<object?> states, QuestionSet questions, LayaBatchOptions? options = null) =>
            throw new InvalidOperationException("not reached");
    }

    private static LayaRouter Router() => new(null, _ => new Silent());

    [Fact]
    public void ASchemaErrorIsAnArgumentExceptionCarryingPythonsText()
    {
        var error = Assert.Throws<LayaSchemaException>(() => LayaStructured.QuestionsFromJsonSchema(Parse("""{"properties": {}}""")));
        Assert.IsAssignableFrom<ArgumentException>(error);
        Assert.Equal("'properties' must be a non-empty object", error.Message);
    }

    [Fact]
    public void ANullSchemaIsNotAJsonSchemaObject()
    {
        var error = Assert.Throws<LayaSchemaException>(() => LayaStructured.QuestionsFromJsonSchema(null));
        Assert.Equal("expected a JSON schema object, got NoneType", error.Message);
        Assert.Throws<LayaSchemaException>(() => LayaStructured.AnswersToJson(new Dictionary<string, Answer>(), null));
    }

    [Fact]
    public void ANumberKeepsTheKindItsTextGaveIt()
    {
        // Integers and floats are told apart by the text (json.loads), so a bound written 3.0 is a float and is refused.
        var scale = LayaStructured.QuestionsFromJsonSchema(Parse("""{"properties": {"x": {"type": "integer", "minimum": 1, "maximum": 3}}}"""));
        Assert.Equal(["1", "2", "3"], Assert.IsType<ScoreQuestion>(scale["x"]).Levels);
        var error = Assert.Throws<LayaSchemaException>(() =>
            LayaStructured.QuestionsFromJsonSchema(Parse("""{"properties": {"x": {"type": "integer", "minimum": 1, "maximum": 3.0}}}""")));
        Assert.Equal("properties.x: a numeric field needs integer 'minimum' and 'maximum' to become a score", error.Message);
    }

    [Fact]
    public void ANodeBuiltInCodeIsReadByItsClrType()
    {
        var ints = new JsonObject
        {
            ["properties"] = new JsonObject { ["x"] = new JsonObject { ["type"] = "integer", ["minimum"] = 1, ["maximum"] = 2 } },
        };
        var question = Assert.IsType<ScoreQuestion>(LayaStructured.QuestionsFromJsonSchema(ints)["x"]);
        Assert.Equal(["1", "2"], question.Levels);

        var floats = new JsonObject
        {
            ["properties"] = new JsonObject { ["x"] = new JsonObject { ["enum"] = new JsonArray(1, 2.0, 2.5, 3L, 4.25f, 5.5m) } },
        };
        var choice = Assert.IsType<ChoiceQuestion>(LayaStructured.QuestionsFromJsonSchema(floats)["x"]);
        Assert.Equal(["1", "2.0", "2.5", "3", "4.25", "5.5"], choice.Labels);
    }

    [Fact]
    public void ChoiceValuesComeBackAsFreshCopies()
    {
        var schema = Parse("""{"properties": {"x": {"enum": [{"a": [1, 2.0]}, "y"]}}}""");
        var answers = new Dictionary<string, Answer>
        {
            ["x"] = new ChoiceAnswer("{'a': [1, 2.0]}", [new("{'a': [1, 2.0]}", 0.9), new("y", 0.1)], 0.5, 0.9, new ActionInfo(0.5)),
        };

        var first = LayaStructured.AnswersToJson(answers, schema);
        first["x"]!["a"]![0] = 99;
        var second = LayaStructured.AnswersToJson(answers, schema);

        Assert.Equal("""{"x":{"a":[1,2.0]}}""", second.ToJsonString());
    }

    [Fact]
    public void AnAnswersResultOverloadReadsTheResultsAnswers()
    {
        var schema = Parse("""{"properties": {"ok": {"type": "boolean"}}}""");
        var answers = new Dictionary<string, Answer> { ["ok"] = new NoulAnswer(0.75, 0.75, 0.75, new ActionInfo(0.5)) };
        var result = new LayaResult("m", ["ok"], answers, new Usage(1, 0));

        Assert.Equal("""{"ok":true}""", LayaStructured.AnswersToJson(result, schema).ToJsonString());
        Assert.Throws<ArgumentNullException>(() => LayaStructured.AnswersToJson((LayaResult)null!, schema));
        Assert.Throws<ArgumentNullException>(() => LayaStructured.AnswersToJson((IReadOnlyDictionary<string, Answer>)null!, schema));
    }

    [Fact]
    public void AnEmptyPropertyNameCannotBecomeAQuestionId()
    {
        // Python allows an empty question id; a QuestionSet does not (its ids are never empty), so the schema is refused here.
        Assert.Throws<ArgumentException>(() => LayaStructured.QuestionsFromJsonSchema(Parse("""{"properties": {"": {"type": "boolean"}}}""")));
    }

    [Fact]
    public void DecideNeedsExactlyOneOfSchemaAndQuestions()
    {
        using var router = Router();
        var state = "x";
        foreach (var call in new Action[]
        {
            () => router.Decide(state, (JsonNode)null!),
            () => router.Decide(state, (QuestionSet)null!),
            () => router.DecideDetailed(state, null, null),
            () => router.DecideDetailed(state, Parse("""{"properties": {"a": {"type": "boolean"}}}"""), new QuestionSet()),
            () => router.DecideBatch(["x"], (JsonNode)null!),
            () => router.DecideBatchDetailed(["x"], null, null),
        })
            Assert.Equal("pass exactly one of schema= or questions=", Assert.Throws<ArgumentException>(call).Message);
    }

    [Fact]
    public void ABatchNeedsItsStates()
    {
        using var router = Router();
        var schema = Parse("""{"properties": {"a": {"type": "boolean"}}}""");
        var error = Assert.Throws<ArgumentNullException>(() => router.DecideBatch(null!, schema));
        Assert.Equal("states must be a sequence of states, not NoneType", error.Message);
    }

    [Fact]
    public void ABatchOfNoStatesAnswersNothingAndLoadsNothing()
    {
        using var router = Router();
        var schema = Parse("""{"properties": {"a": {"type": "boolean"}}}""");
        Assert.Empty(router.DecideBatch([], schema));
        Assert.Empty(router.DecideBatchDetailed([], schema, null, options: new LayaBatchOptions { MinConfidence = MinConfidence.Of(0.5) }));
        Assert.Empty(router.Loaded);
    }
}
