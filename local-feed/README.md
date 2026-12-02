# Local package feed

The decision APIs aren't on nuget.org yet. Until the preview packages ship, put these
packages in this folder:

- `Microsoft.Extensions.AI.<version>.nupkg`
- `Microsoft.Extensions.AI.Abstractions.<version>.nupkg`
- `Microsoft.Extensions.AI.OpenAI.<version>.nupkg`

[`NuGet.config`](../NuGet.config) restores those three packages from this folder and everything
else from nuget.org. Set `DecisionsVersion` in
[`Directory.Packages.props`](../Directory.Packages.props) to the version you put here.

`.nupkg` files in this folder are ignored by git.

If you repack with the same version, clear the old copy from the NuGet cache first:

```bash
dotnet nuget locals global-packages --clear
```
