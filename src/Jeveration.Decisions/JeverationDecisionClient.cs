using System.Globalization;
using Microsoft.Extensions.AI;

namespace Jeveration.Decisions;

public sealed class JeverationDecisionClient(
    Func<string, uint, CancellationToken, Task<long[]>> sample) : IDecisionClient
{
    private bool disposed;
    private static readonly DecisionClientMetadata Metadata = new(
        "Jeveration ONNX", new Uri("https://huggingface.co/" + ModelAssets.Repository),
        JeverationSchema.ModelId, [DecisionKind.Choice]);

    public async Task<DecisionResponse> GetDecisionAsync(DecisionRequest request,
        DecisionOptions? options = null, CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(disposed, this);
        var (prompt, positions, seed) = JeverationSchema.Validate(request, options);
        cancellationToken.ThrowIfCancellationRequested();
        long[] codes = await sample(prompt, seed, cancellationToken);
        if (codes.Length != 128 || codes.Any(c => c is < 0 or >= 8192))
            throw new InvalidDataException("Inference returned invalid image codes.");
        return new DecisionResponse(positions.Select((position, i) => (DecisionAnswer)
            new ChoiceDecisionAnswer(request.Questions[i].Id,
                codes[position].ToString(CultureInfo.InvariantCulture), [])).ToList())
        { ModelId = JeverationSchema.ModelId };
    }

    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        return serviceKey is not null ? null :
            serviceType == typeof(DecisionClientMetadata) ? Metadata :
            serviceType.IsInstanceOfType(this) ? this : null;
    }

    // The creator owns the shared runtime; disposing an adapter never destroys it.
    public void Dispose() => disposed = true;
}
