// A copy of LlamaDecisionClient from https://github.com/luisquintanilla/llama-windows-dotnet, with one addition,
// SendMediaAsBase64, so it also works with Ollama.
// Licensed under the MIT License.
using System;
using System.Collections.Generic;
using System.Globalization;
using System.Linq;
using System.Net.Http;
using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using System.Threading;
using System.Threading.Tasks;

namespace Microsoft.Extensions.AI;

/// <summary>An <see cref="IDecisionClient"/> for decision models served by llama.cpp, the Llama app, or Ollama (<c>POST /v1/systemone</c>).</summary>
/// <remarks>
/// <para>Mapping to the llama.cpp request:</para>
/// <list type="bullet">
/// <item><see cref="BinaryDecisionQuestion"/> becomes <c>noul</c>, <see cref="ChoiceDecisionQuestion"/> becomes <c>choice</c> with
/// candidate ID → description <c>criteria</c>, and <see cref="ScoreDecisionQuestion"/> becomes <c>score</c> with the level
/// descriptions, in order, as <c>criteria</c>.</item>
/// <item>llama.cpp requires <c>instructions</c> for every question. Binary questions without instructions use their true and false
/// descriptions, as the OpenAI adapter does. Other questions without instructions throw <see cref="NotSupportedException"/>.</item>
/// <item>llama.cpp requires <c>state</c>. <see cref="DecisionRequest.State"/> is sent as-is. Without state, text contents are joined
/// and sent as a string state, and a request with only media sends a JSON <see langword="null"/> state. Text contents combined
/// with <see cref="DecisionRequest.State"/> throw <see cref="NotSupportedException"/>, because llama.cpp has no other text input.</item>
/// <item>Image <see cref="DataContent"/> is sent in <c>images</c>; other <see cref="DataContent"/> (such as audio) in <c>files</c>.
/// llama.cpp expects data URLs and Ollama expects plain base64, so set <see cref="SendMediaAsBase64"/> for Ollama.</item>
/// <item>Choice and score confidence is reported in <see cref="DecisionAnswer.AdditionalProperties"/> under <c>"confidence"</c>.</item>
/// <item>Errors propagate unchanged. An error status from llama.cpp throws <see cref="HttpRequestException"/> with its
/// <see cref="HttpRequestException.StatusCode"/> and llama.cpp's error message.</item>
/// </list>
/// </remarks>
public sealed class LlamaDecisionClient : IDecisionClient
{
    private const string ConfidenceKey = "confidence";
    private const int MinScoreLevels = 2;
    private const int MaxScoreLevels = 10;

    private readonly HttpClient _httpClient;
    private readonly bool _disposeHttpClient;
    private readonly Uri _requestUri;
    private readonly string? _defaultModelId;
    private readonly DecisionClientMetadata _metadata;

    /// <summary>Initializes a new instance of the <see cref="LlamaDecisionClient"/> class.</summary>
    /// <param name="endpoint">The OpenAI-compatible base address, such as <c>http://localhost:9931/v1</c>.</param>
    /// <param name="defaultModelId">The model to use when <see cref="DecisionOptions.ModelId"/> isn't set. If both are <see langword="null"/>, no model is sent and the server picks one.</param>
    /// <param name="httpClient">An optional <see cref="HttpClient"/>. It isn't disposed with this client.</param>
    public LlamaDecisionClient(Uri endpoint, string? defaultModelId = null, HttpClient? httpClient = null)
    {
        ArgumentNullException.ThrowIfNull(endpoint);

        _requestUri = new Uri(endpoint.ToString().TrimEnd('/') + "/systemone");
        _defaultModelId = defaultModelId;
        _httpClient = httpClient ?? new HttpClient { Timeout = TimeSpan.FromMinutes(5) };
        _disposeHttpClient = httpClient is null;
        _metadata = new("llama.cpp", endpoint, defaultModelId, [DecisionKind.Binary, DecisionKind.Choice, DecisionKind.Score]);
    }

    /// <summary>Gets a value indicating whether media is sent as plain base64, as Ollama expects, instead of data URLs, as llama.cpp expects.</summary>
    public bool SendMediaAsBase64 { get; init; }

    /// <inheritdoc />
    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);

        return
            serviceKey is not null ? null :
            serviceType == typeof(DecisionClientMetadata) ? _metadata :
            serviceType == typeof(HttpClient) ? _httpClient :
            serviceType.IsInstanceOfType(this) ? this :
            null;
    }

    /// <inheritdoc />
    public async Task<DecisionResponse> GetDecisionAsync(
        DecisionRequest request, DecisionOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);

        string body = ToLlamaRequest(request, options).ToJsonString();

        // Transport failures, timeouts and cancellation propagate unchanged from HttpClient.
        using HttpRequestMessage httpRequest = new(HttpMethod.Post, _requestUri)
        {
            Content = new StringContent(body, Encoding.UTF8, "application/json"),
        };
        using HttpResponseMessage httpResponse = await _httpClient.SendAsync(httpRequest, cancellationToken).ConfigureAwait(false);
        string responseText = await httpResponse.Content.ReadAsStringAsync(cancellationToken).ConfigureAwait(false);

        if (!httpResponse.IsSuccessStatusCode)
        {
            // Like EnsureSuccessStatusCode, but keep llama.cpp's error message.
            throw new HttpRequestException(
                $"llama.cpp returned {(int)httpResponse.StatusCode} ({httpResponse.StatusCode}): {GetErrorMessage(responseText)}",
                inner: null,
                httpResponse.StatusCode);
        }

        JsonElement root;
        using (JsonDocument document = JsonDocument.Parse(responseText))
        {
            root = document.RootElement.Clone();
        }

        return FromLlamaResponse(request, root);
    }

    /// <inheritdoc />
    public void Dispose()
    {
        if (_disposeHttpClient)
        {
            _httpClient.Dispose();
        }
    }

    private static string GetErrorMessage(string responseText)
    {
        try
        {
            using JsonDocument document = JsonDocument.Parse(responseText);
            if (document.RootElement.TryGetProperty("error", out JsonElement error))
            {
                return error.ValueKind == JsonValueKind.Object && error.TryGetProperty("message", out JsonElement message)
                    ? message.ToString()
                    : error.ToString();
            }
        }
        catch (JsonException)
        {
        }

        return string.IsNullOrWhiteSpace(responseText) ? "(no response body)" : responseText;
    }

    private JsonObject ToLlamaRequest(DecisionRequest request, DecisionOptions? options)
    {
        JsonObject result = options?.RawRepresentationFactory?.Invoke(this) as JsonObject ?? [];

        if (!result.ContainsKey("model") && (options?.ModelId ?? _defaultModelId) is string model)
        {
            result["model"] = model;
        }

        List<string> texts = [];
        JsonArray images = [];
        JsonArray files = [];
        foreach (AIContent content in request.Contents)
        {
            switch (content)
            {
                case TextContent text:
                    texts.Add(text.Text);
                    break;

                case DataContent data when data.HasTopLevelMediaType("image"):
                    images.Add(ToMedia(data));
                    break;

                case DataContent data:
                    files.Add(ToMedia(data));
                    break;

                default:
                    throw new NotSupportedException(
                        $"Content of type '{content.GetType().Name}' isn't supported as a decision input by llama.cpp. Use DataContent for images and audio.");
            }
        }

        if (request.State is JsonElement state)
        {
            if (texts.Count > 0)
            {
                throw new NotSupportedException(
                    "llama.cpp has no input for text contents when State is set. Put the text in State, or send the text contents without State.");
            }

            result["state"] = JsonNode.Parse(state.GetRawText());
        }
        else if (texts.Count > 0)
        {
            result["state"] = string.Join("\n\n", texts);
        }
        else if (images.Count > 0 || files.Count > 0)
        {
            result["state"] = null;
        }
        else
        {
            throw new ArgumentException("The decision request must provide state, contents, or both.", nameof(request));
        }

        if (images.Count > 0)
        {
            result["images"] = images;
        }

        if (files.Count > 0)
        {
            result["files"] = files;
        }

        JsonObject questions = [];
        foreach (DecisionQuestion question in request.Questions)
        {
            questions[question.Id] = ToLlamaQuestion(question);
        }

        result["questions"] = questions;
        return result;
    }

    private JsonNode ToMedia(DataContent data) => SendMediaAsBase64 ? data.Base64Data.ToString() : data.Uri;

    private static JsonObject ToLlamaQuestion(DecisionQuestion question)
    {
        string instructions = ToText(question.Instructions, question.Id, "instructions");

        switch (question)
        {
            case BinaryDecisionQuestion binary:
                instructions = AppendOutcome(instructions, "If true: ", binary.TrueDescription, binary.Id);
                instructions = AppendOutcome(instructions, "If false: ", binary.FalseDescription, binary.Id);
                return new JsonObject
                {
                    ["type"] = "noul",
                    ["instructions"] = RequireInstructions(instructions, question),
                };

            case ChoiceDecisionQuestion choice:
                JsonObject criteria = [];
                foreach (DecisionCandidate candidate in choice.Candidates)
                {
                    criteria[candidate.Id] = ToText(candidate.Description, question.Id, "candidate descriptions");
                }

                return new JsonObject
                {
                    ["type"] = "choice",
                    ["instructions"] = RequireInstructions(instructions, question),
                    ["criteria"] = criteria,
                };

            case ScoreDecisionQuestion score:
                if (score.Levels.Count is < MinScoreLevels or > MaxScoreLevels)
                {
                    throw new NotSupportedException(
                        $"Score question '{score.Id}' has {score.Levels.Count} levels, but llama.cpp supports {MinScoreLevels} to {MaxScoreLevels}.");
                }

                JsonArray levels = [];
                foreach (DecisionScoreLevel level in score.Levels)
                {
                    levels.Add((JsonNode)ToText(level.Description, question.Id, "level descriptions"));
                }

                return new JsonObject
                {
                    ["type"] = "score",
                    ["instructions"] = RequireInstructions(instructions, question),
                    ["criteria"] = levels,
                };

            default:
                throw new NotSupportedException($"Decision questions of type '{question.GetType().Name}' aren't supported by llama.cpp.");
        }
    }

    private static string RequireInstructions(string instructions, DecisionQuestion question) =>
        !string.IsNullOrWhiteSpace(instructions) ? instructions :
        throw new NotSupportedException(
            $"Question '{question.Id}' has no instructions, but llama.cpp requires instructions for every {question.Kind.ToString().ToLowerInvariant()} question.");

    private static string AppendOutcome(string instructions, string label, IList<AIContent>? description, string questionId)
    {
        if (description is not { Count: > 0 })
        {
            return instructions;
        }

        string text = label + ToText(description, questionId, "outcome descriptions");
        return instructions.Length == 0 ? text : instructions + "\n" + text;
    }

    private static string ToText(IList<AIContent> contents, string questionId, string part)
    {
        StringBuilder builder = new();
        foreach (AIContent content in contents)
        {
            if (content is not TextContent text)
            {
                throw new NotSupportedException(
                    $"Question '{questionId}' uses content of type '{content.GetType().Name}' in its {part}, but llama.cpp supports only text there.");
            }

            _ = builder.Append(text.Text);
        }

        return builder.ToString();
    }

    private static DecisionResponse FromLlamaResponse(DecisionRequest request, JsonElement root)
    {
        root.TryGetProperty("answers", out JsonElement nativeAnswers);

        List<DecisionAnswer> answers = new(request.Questions.Count);
        foreach (DecisionQuestion question in request.Questions)
        {
            if (nativeAnswers.ValueKind != JsonValueKind.Object ||
                !nativeAnswers.TryGetProperty(question.Id, out JsonElement native) ||
                native.ValueKind == JsonValueKind.Null)
            {
                answers.Add(new UnansweredDecisionAnswer(question.Id, question.Kind));
                continue;
            }

            DecisionAnswer answer;
            try
            {
                answer = question switch
                {
                    BinaryDecisionQuestion => new BinaryDecisionAnswer(question.Id, ClampProbability(GetNoul(native))),
                    ChoiceDecisionQuestion => FromChoiceAnswer(question.Id, native),
                    ScoreDecisionQuestion score => FromScoreAnswer(score, native),
                    _ => throw new InvalidOperationException($"Unexpected question type '{question.GetType().Name}'."),
                };
            }
            catch (Exception ex) when (ex is ArgumentException or KeyNotFoundException or FormatException)
            {
                throw new InvalidOperationException($"The llama.cpp answer for question '{question.Id}' is invalid: {ex.Message}", ex);
            }

            answer.RawRepresentation = native;
            answers.Add(answer);
        }

        return new DecisionResponse(answers)
        {
            ModelId = root.TryGetProperty("model", out JsonElement model) ? model.GetString() : null,
            Usage = root.TryGetProperty("usage", out JsonElement usage) ? ToUsageDetails(usage) : null,
            RawRepresentation = root,
        };
    }

    private static double GetNoul(JsonElement native)
    {
        // llama.cpp reports a noul answer either as a bare probability or as { "type": "noul", "noul": p }.
        if (native.ValueKind == JsonValueKind.Number)
        {
            return native.GetDouble();
        }

        ExpectType(native, "noul");
        return native.GetProperty("noul").GetDouble();
    }

    private static ChoiceDecisionAnswer FromChoiceAnswer(string questionId, JsonElement native)
    {
        ExpectType(native, "choice");

        List<DecisionProbability> probabilities = [];
        if (native.TryGetProperty("probabilities", out JsonElement nativeProbabilities))
        {
            foreach (JsonProperty probability in nativeProbabilities.EnumerateObject())
            {
                probabilities.Add(new DecisionProbability(probability.Name, ClampProbability(probability.Value.GetDouble())));
            }
        }

        return new ChoiceDecisionAnswer(questionId, native.GetProperty("choice").GetString()!, probabilities)
        {
            AdditionalProperties = GetConfidence(native),
        };
    }

    private static ScoreDecisionAnswer FromScoreAnswer(ScoreDecisionQuestion question, JsonElement native)
    {
        ExpectType(native, "score");

        // llama.cpp keys score probabilities by level position ("0", "1", ...); map them back to level IDs.
        List<DecisionProbability> probabilities = [];
        if (native.TryGetProperty("probabilities", out JsonElement nativeProbabilities))
        {
            foreach (JsonProperty probability in nativeProbabilities.EnumerateObject())
            {
                int position = int.Parse(probability.Name, NumberStyles.None, CultureInfo.InvariantCulture);
                if (position < 0 || position >= question.Levels.Count)
                {
                    throw new FormatException($"Level position {position} is outside the question's {question.Levels.Count} levels.");
                }

                probabilities.Add(new DecisionProbability(question.Levels[position].Id, ClampProbability(probability.Value.GetDouble())));
            }
        }

        double? score = null;
        if (native.TryGetProperty("score", out JsonElement nativeScore) && nativeScore.ValueKind == JsonValueKind.Number)
        {
            // Clamp to absorb rounding at the ends of the scale.
            score = Math.Clamp(nativeScore.GetDouble(), 0d, question.Levels.Count - 1);
        }

        return new ScoreDecisionAnswer(question.Id, score, probabilities)
        {
            AdditionalProperties = GetConfidence(native),
        };
    }

    private static void ExpectType(JsonElement native, string expected)
    {
        if (native.TryGetProperty("type", out JsonElement type) && type.GetString() != expected)
        {
            throw new FormatException($"Expected a '{expected}' answer but got '{type.GetString()}'.");
        }
    }

    private static AdditionalPropertiesDictionary? GetConfidence(JsonElement native) =>
        native.TryGetProperty("confidence", out JsonElement confidence) && confidence.ValueKind == JsonValueKind.Number
            ? new() { [ConfidenceKey] = confidence.GetDouble() }
            : null;

    // Absorb floating-point drift such as 1.0000000000000002 so the abstraction's [0, 1] validation doesn't reject valid answers.
    private static double ClampProbability(double value) =>
        double.IsFinite(value) && value is > -1e-9 and < 1 + 1e-9 ? Math.Clamp(value, 0d, 1d) : value;

    private static UsageDetails ToUsageDetails(JsonElement usage)
    {
        long? input = usage.TryGetProperty("input_tokens", out JsonElement i) && i.ValueKind == JsonValueKind.Number ? i.GetInt64() : null;
        long? output = usage.TryGetProperty("output_tokens", out JsonElement o) && o.ValueKind == JsonValueKind.Number ? o.GetInt64() : null;
        return new UsageDetails
        {
            InputTokenCount = input,
            OutputTokenCount = output,
            TotalTokenCount = input + output,
        };
    }
}
