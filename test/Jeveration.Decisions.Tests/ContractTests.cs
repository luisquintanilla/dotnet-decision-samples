using System.Drawing;
using System.Text.Json;
using Jeveration.Decisions;
using Microsoft.Extensions.AI;
using Xunit;

namespace Jeveration.Decisions.Tests;

public sealed class ContractTests
{
    private const string Prompt = "A red fox in a snowy forest.";

    [Fact]
    public async Task ReorderedCompleteSchemaReturnsActualCodesInRequestOrder()
    {
        int calls = 0;
        using var client = new JeverationDecisionClient((prompt, seed, ct) =>
        {
            calls++;
            Assert.Equal(Prompt, prompt);
            Assert.Equal(42u, seed);
            return Task.FromResult(Enumerable.Range(0, 128).Select(i => (long)i * 37).ToArray());
        });
        var original = JeverationSchema.CreateRequest(Prompt);
        var request = new DecisionRequest(original.Questions.Reverse().ToArray()) { State = original.State };
        var result = await client.GetDecisionAsync(request, JeverationSchema.Options(42));
        Assert.Equal(1, calls);
        Assert.Equal(request.Questions.Select(q => q.Id), result.Answers.Select(a => a.QuestionId));
        Assert.Equal("4699", Assert.IsType<ChoiceDecisionAnswer>(result.Answers[0]).SelectedCandidateId);
        Assert.All(result.Answers, a => Assert.Empty(Assert.IsType<ChoiceDecisionAnswer>(a).Probabilities));
        Assert.Null(result.Usage);
    }

    [Fact]
    public async Task AlteredSchemaOrOptionsFailBeforeInference()
    {
        int calls = 0;
        using var client = new JeverationDecisionClient((_, _, _) =>
        {
            calls++;
            throw new Exception("Must not execute");
        });
        var canonical = JeverationSchema.CreateRequest(Prompt);
        DecisionRequest With(DecisionQuestion[] questions) => new(questions) { State = canonical.State };
        var first = Assert.IsType<ChoiceDecisionQuestion>(canonical.Questions[0]);
        var bad = new List<DecisionRequest>
        {
            With(canonical.Questions.Skip(1).ToArray()),
            With([new ChoiceDecisionQuestion(first.Id, first.Candidates, "Different instruction"), ..canonical.Questions.Skip(1)]),
            With([new ChoiceDecisionQuestion(first.Id, first.Candidates.Reverse().ToArray(), first.Instructions), ..canonical.Questions.Skip(1)]),
            With([new ChoiceDecisionQuestion(first.Id, first.Candidates.Take(8191).ToArray(), first.Instructions), ..canonical.Questions.Skip(1)]),
        };
        foreach (var request in bad)
            await Assert.ThrowsAsync<NotSupportedException>(() => client.GetDecisionAsync(request, JeverationSchema.Options(1)));
        canonical.State = JsonSerializer.SerializeToElement(new { prompt = Prompt });
        await Assert.ThrowsAsync<NotSupportedException>(() => client.GetDecisionAsync(canonical, JeverationSchema.Options(1)));
        canonical.State = JsonSerializer.SerializeToElement(Prompt);
        canonical.Contents = [new TextContent("extra")];
        await Assert.ThrowsAsync<NotSupportedException>(() => client.GetDecisionAsync(canonical, JeverationSchema.Options(1)));
        canonical.Contents = [];
        await Assert.ThrowsAsync<NotSupportedException>(() => client.GetDecisionAsync(canonical));
        var options = JeverationSchema.Options(1);
        options.AdditionalProperties!["temperature"] = 1;
        await Assert.ThrowsAsync<NotSupportedException>(() => client.GetDecisionAsync(canonical, options));
        options = JeverationSchema.Options(1); options.ModelId = "other";
        await Assert.ThrowsAsync<NotSupportedException>(() => client.GetDecisionAsync(canonical, options));
        Assert.Equal(0, calls);
    }

    [Fact]
    public async Task GeneratorConsumesInjectedAnswersAndExactPromptOnce()
    {
        long[] codes = Enumerable.Range(0, 128).Select(i => 8191L - i).ToArray();
        int samples = 0, decodes = 0;
        using var client = new JeverationDecisionClient((_, _, _) => { samples++; return Task.FromResult(codes); });
        using IImageGenerator generator = new JeverationImageGenerator(client, (actual, prompt, _) =>
        {
            decodes++;
            Assert.Equal(codes, actual);
            Assert.Equal("  Original Prompt!  ", prompt);
            return Task.FromResult(new byte[] { 137, 80, 78, 71 });
        });
        var response = await generator.GenerateAsync(new("  Original Prompt!  "), Options());
        var content = Assert.IsType<DataContent>(Assert.Single(response.Contents));
        Assert.Equal("image/png", content.MediaType);
        Assert.Equal(1, samples);
        Assert.Equal(1, decodes);
        Assert.Null(response.Usage);
        // Adapters borrow their dependencies.
        generator.Dispose();
        await client.GetDecisionAsync(JeverationSchema.CreateRequest(Prompt), JeverationSchema.Options(1));
    }

    [Theory]
    [InlineData("missing")]
    [InlineData("duplicate")]
    [InlineData("range")]
    [InlineData("noncanonical")]
    public async Task InvalidAnswersNeverReachDecoder(string failure)
    {
        var answers = Enumerable.Range(0, 128).Select(i => (DecisionAnswer)
            new ChoiceDecisionAnswer($"code-{i:D3}", "12", [])).ToList();
        if (failure == "missing") answers.RemoveAt(0);
        if (failure == "duplicate") answers[0] = answers[1];
        if (failure == "range") answers[0] = new ChoiceDecisionAnswer("code-000", "8192", []);
        if (failure == "noncanonical") answers[0] = new ChoiceDecisionAnswer("code-000", "0012", []);
        using var client = new ResponseClient(new DecisionResponse(answers));
        using var generator = new JeverationImageGenerator(client, (_, _, _) => throw new Exception("Must not decode"));
        await Assert.ThrowsAsync<InvalidDataException>(() => generator.GenerateAsync(new(Prompt), Options()));
    }

    [Fact]
    public async Task UnsupportedImageOptionsFailBeforeDecision()
    {
        using var client = new ResponseClient(new());
        using var generator = new JeverationImageGenerator(client, (_, _, _) => throw new Exception("Must not decode"));
        foreach (var options in new[] {
            new ImageGenerationOptions {Count=2, AdditionalProperties = new(){[JeverationSchema.SeedKey]=42u}},
            new ImageGenerationOptions {ImageSize=new Size(256,256), AdditionalProperties = new(){[JeverationSchema.SeedKey]=42u}},
            new ImageGenerationOptions {ResponseFormat=ImageGenerationResponseFormat.Uri, AdditionalProperties = new(){[JeverationSchema.SeedKey]=42u}},
            new ImageGenerationOptions {MediaType="image/jpeg", AdditionalProperties = new(){[JeverationSchema.SeedKey]=42u}},
            new ImageGenerationOptions {StreamingCount=1, AdditionalProperties = new(){[JeverationSchema.SeedKey]=42u}},
        })
            await Assert.ThrowsAsync<NotSupportedException>(() => generator.GenerateAsync(new(Prompt), options));
        await Assert.ThrowsAsync<NotSupportedException>(() => generator.GenerateAsync(
            new(Prompt, [new DataContent(new byte[] {1}, "image/png")]), Options()));
        Assert.Equal(0, client.Calls);
    }

    [Fact]
    public async Task CancellationAndInferenceErrorsPropagate()
    {
        using var client = new JeverationDecisionClient((_, _, _) => throw new InvalidDataException("real error"));
        await Assert.ThrowsAsync<InvalidDataException>(() =>
            client.GetDecisionAsync(JeverationSchema.CreateRequest(Prompt), JeverationSchema.Options(1)));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() =>
            client.GetDecisionAsync(JeverationSchema.CreateRequest(Prompt), JeverationSchema.Options(1), new(true)));
    }

    [Fact]
    public void MismatchedAssetRevisionFailsBeforeSessionCreation()
    {
        string directory = Path.Combine(Path.GetTempPath(), Guid.NewGuid().ToString("N"));
        Directory.CreateDirectory(directory);
        try
        {
            File.WriteAllText(Path.Combine(directory, "revision.txt"), "not-the-pinned-revision");
            Assert.Throws<InvalidDataException>(() => new JeverationRuntime(directory));
        }
        finally
        {
            File.Delete(Path.Combine(directory, "revision.txt"));
            Directory.Delete(directory);
        }
    }

    private static ImageGenerationOptions Options() => new()
    { AdditionalProperties = new() { [JeverationSchema.SeedKey] = 42u } };

    private sealed class ResponseClient(DecisionResponse response) : IDecisionClient
    {
        public int Calls { get; private set; }
        public Task<DecisionResponse> GetDecisionAsync(DecisionRequest request, DecisionOptions? options = null, CancellationToken cancellationToken = default)
        { Calls++; return Task.FromResult(response); }
        public object? GetService(Type serviceType, object? serviceKey = null) => null;
        public void Dispose() { }
    }
}
