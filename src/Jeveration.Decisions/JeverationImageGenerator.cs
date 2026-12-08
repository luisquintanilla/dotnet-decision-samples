using System.Drawing;
using Microsoft.Extensions.AI;

namespace Jeveration.Decisions;

public sealed class JeverationImageGenerator(
    IDecisionClient decisions,
    Func<long[], string, CancellationToken, Task<byte[]>> decode) : IImageGenerator
{
    private bool disposed;
    private readonly SemaphoreSlim gate = new(1, 1);
    private static readonly ImageGeneratorMetadata Metadata = new(
        "Jeveration ONNX", new Uri("https://huggingface.co/" + ModelAssets.Repository), JeverationSchema.ModelId);

    public async Task<ImageGenerationResponse> GenerateAsync(ImageGenerationRequest request,
        ImageGenerationOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ObjectDisposedException.ThrowIf(disposed, this);
        if (request.OriginalImages?.Any() == true)
            throw new NotSupportedException("Image editing is not supported.");
        string prompt = request.Prompt!;
        JeverationSchema.ValidatePrompt(prompt);
        if (options is null)
            throw new NotSupportedException("An explicit uint seed is required.");
        uint seed = JeverationSchema.ValidateOptions(options.ModelId, options.AdditionalProperties, options.RawRepresentationFactory);
        if (options.Count is not (null or 1) ||
            (options.ImageSize is { } size && size != new Size(512, 512)) ||
            options.MediaType is not (null or "image/png") ||
            options.ResponseFormat is not (null or ImageGenerationResponseFormat.Data) ||
            options.StreamingCount is not null)
            throw new NotSupportedException("Only one 512 x 512 in-memory PNG is supported.");
        await gate.WaitAsync(cancellationToken);
        try
        {
            ObjectDisposedException.ThrowIf(disposed, this);
            var response = await decisions.GetDecisionAsync(JeverationSchema.CreateRequest(prompt),
                JeverationSchema.Options(seed), cancellationToken);
            long[] codes = JeverationSchema.ExtractCodes(response);
            cancellationToken.ThrowIfCancellationRequested();
            byte[] png = await decode(codes, prompt, cancellationToken);
            return new ImageGenerationResponse([new DataContent(png, "image/png")]);
        }
        finally { gate.Release(); }
    }

    public object? GetService(Type serviceType, object? serviceKey = null)
    {
        ArgumentNullException.ThrowIfNull(serviceType);
        return serviceKey is not null ? null :
            serviceType == typeof(ImageGeneratorMetadata) ? Metadata :
            serviceType.IsInstanceOfType(this) ? this : null;
    }

    public void Dispose() => disposed = true;
}
