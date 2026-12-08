using System.Globalization;
using System.Text.Json;
using Microsoft.Extensions.AI;

namespace Jeveration.Decisions;

public static class JeverationSchema
{
    public const string ModelId = "jeveration-int8-onnx";
    public const string SeedKey = "jeveration.seed";
    private const string Instruction = "Select the learned Jeveration image code at this position.";
    private const string Description = "Opaque learned Jeveration image code.";
    private static readonly string[] CandidateIds = Enumerable.Range(0, 8192)
        .Select(i => i.ToString(CultureInfo.InvariantCulture)).ToArray();
    private static string Position(int index) => "code-" + index.ToString("D3", CultureInfo.InvariantCulture);

    public static DecisionRequest CreateRequest(string prompt)
    {
        ValidatePrompt(prompt);
        // Constructors snapshot references, not candidate content. Share within this request,
        // but never expose mutable TextContent from a process-wide canonical cache.
        var candidates = CandidateIds.Select(id => new DecisionCandidate(id, Description)).ToArray();
        return new DecisionRequest(Enumerable.Range(0, 128)
            .Select(i => (DecisionQuestion)new ChoiceDecisionQuestion(Position(i), candidates, Instruction)).ToArray())
        {
            State = JsonSerializer.SerializeToElement(prompt)
        };
    }

    public static DecisionOptions Options(uint seed) => new()
    {
        AdditionalProperties = new() { [SeedKey] = seed }
    };

    public static (string Prompt, int[] Positions, uint Seed) Validate(DecisionRequest request, DecisionOptions? options)
    {
        ArgumentNullException.ThrowIfNull(request);
        if (request.State is not { ValueKind: JsonValueKind.String } state || request.Contents.Count != 0)
            throw new NotSupportedException("Jeveration requires a JSON string prompt and no additional content.");
        string prompt = state.GetString()!;
        ValidatePrompt(prompt);
        uint seed = ValidateOptions(options?.ModelId, options?.AdditionalProperties, options?.RawRepresentationFactory);
        if (request.Questions.Count != 128)
            throw new NotSupportedException("Jeveration requires the complete 128-position schema.");
        var positions = new int[128];
        var seen = new HashSet<int>();
        for (int i = 0; i < 128; i++)
        {
            if (request.Questions[i] is not ChoiceDecisionQuestion q ||
                !TryPosition(q.Id, out int position) || !seen.Add(position) ||
                !TextMatches(q.Instructions, Instruction) || q.Candidates.Count != 8192)
                throw new NotSupportedException("Unsupported or duplicate Jeveration question.");
            positions[i] = position;
            for (int k = 0; k < 8192; k++)
            {
                var candidate = q.Candidates[k];
                if (candidate.Id != CandidateIds[k] ||
                    !TextMatches(candidate.Description, Description))
                    throw new NotSupportedException("Jeveration requires the unmodified ordered codebook candidates.");
            }
        }
        return (prompt, positions, seed);
    }

    public static long[] ExtractCodes(DecisionResponse response)
    {
        ArgumentNullException.ThrowIfNull(response);
        if (response.Answers.Count != 128)
            throw new InvalidDataException("Decision response must answer all 128 code positions.");
        var codes = new long[128];
        var seen = new HashSet<int>();
        foreach (var answer in response.Answers)
        {
            if (answer is not ChoiceDecisionAnswer choice ||
                !TryPosition(choice.QuestionId, out int position) || !seen.Add(position) ||
                !int.TryParse(choice.SelectedCandidateId, NumberStyles.None, CultureInfo.InvariantCulture, out int code) ||
                code is < 0 or >= 8192 || choice.SelectedCandidateId != code.ToString(CultureInfo.InvariantCulture))
                throw new InvalidDataException("Missing, duplicate, or invalid code answer.");
            codes[position] = code;
        }
        return codes;
    }

    internal static uint ValidateOptions(string? model, AdditionalPropertiesDictionary? properties, Delegate? factory)
    {
        if ((model is not null && model != ModelId) || factory is not null ||
            properties is null || properties.Count != 1 ||
            !properties.TryGetValue(SeedKey, out object? seed) || seed is not uint value)
            throw new NotSupportedException("Specify only jeveration.seed as an explicit uint and the matching model ID.");
        return value;
    }

    internal static void ValidatePrompt(string prompt)
    {
        if (string.IsNullOrWhiteSpace(prompt))
            throw new ArgumentException("A nonempty text prompt is required.", nameof(prompt));
    }

    private static bool TryPosition(string id, out int position)
    {
        position = -1;
        return id.StartsWith("code-", StringComparison.Ordinal) &&
            int.TryParse(id.AsSpan(5), NumberStyles.None, CultureInfo.InvariantCulture, out position) &&
            position is >= 0 and < 128 && id == Position(position);
    }

    private static bool TextMatches(IList<AIContent> contents, string expected) =>
        contents.Count == 1 && contents[0] is TextContent text && text.Text == expected &&
        text.AdditionalProperties is null && text.RawRepresentation is null;
}
