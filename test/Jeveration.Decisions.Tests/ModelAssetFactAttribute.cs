using Xunit;

namespace Jeveration.Decisions.Tests;

internal sealed class ModelAssetFactAttribute : FactAttribute
{
    public ModelAssetFactAttribute()
    {
        if (!File.Exists(Path.Combine(ModelAssets.DefaultDirectory, "revision.txt")))
            Skip = "Requires the pinned model cache; run the sample or probe to acquire it.";
    }
}
