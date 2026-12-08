// Adapted from linoyts/Jeveration-WebGPU/jeveration.js (Apache-2.0).
// See THIRD-PARTY-NOTICES.txt and licenses/Apache-2.0.txt.
namespace Jeveration.Decisions;

// xoshiro128** and initialization match the community ONNX reference's uint32 JS stream.
public sealed class ReferenceRandom
{
    private uint a, b, c, d;

    public ReferenceRandom(uint seed)
    {
        uint s = seed == 0 ? 1 : seed;
        uint NextSeed()
        {
            unchecked
            {
                s += 0x9e3779b9;
                uint z = s;
                z = (z ^ (z >> 16)) * 0x85ebca6b;
                z = (z ^ (z >> 13)) * 0xc2b2ae35;
                return z ^ (z >> 16);
            }
        }
        a = NextSeed(); b = NextSeed(); c = NextSeed(); d = NextSeed();
    }

    public uint NextUInt32()
    {
        unchecked
        {
            uint v = b * 5;
            uint result = ((v << 7) | (v >> 25)) * 9;
            uint t = b << 9;
            c ^= a; d ^= b; b ^= c; a ^= d; c ^= t;
            d = (d << 11) | (d >> 21);
            return result;
        }
    }

    public double Uniform() => (NextUInt32() + 0.5) / 4294967296.0;
    public double Normal() => Math.Sqrt(-2 * Math.Log(Uniform())) * Math.Cos(2 * Math.PI * Uniform());

    public (float[] State, float[] Time, float[] Gumbel) Draw(float[] codebook, float[] mask)
    {
        if (codebook.Length != 8192 * 64 || mask.Length != 64)
            throw new InvalidDataException("Invalid sampling asset shape.");
        var flags = Enumerable.Range(0, 128).Select(_ => Uniform() < 0.6).ToArray();
        var codes = Enumerable.Range(0, 128).Select(_ => NextUInt32() % 8192).ToArray();
        var state = new float[128 * 64];
        double scale = Math.Sqrt(1 - 0.1 * 0.1);
        for (int i = 0; i < 128; i++)
            for (int j = 0; j < 64; j++)
                state[i * 64 + j] = (float)(scale * (flags[i] ? mask[j] : codebook[codes[i] * 64 + j]) + 0.1 * Normal());
        var noise = new float[128 * 8192];
        for (int i = 0; i < noise.Length; i++)
            noise[i] = (float)-Math.Log(-Math.Log(Uniform()));
        return (state, [(float)flags.Count(v => v) / 128], noise);
    }

    public static long[] Sample(float[] logits, float[] noise)
    {
        if (logits.Length != 128 * 8192 || noise.Length != logits.Length)
            throw new InvalidDataException("Expected 128 x 8192 logits and Gumbel draws.");
        var codes = new long[128];
        for (int i = 0; i < 128; i++)
        {
            double best = double.NegativeInfinity;
            for (int k = 0; k < 8192; k++)
            {
                int offset = i * 8192 + k;
                if (!float.IsFinite(logits[offset]) || !float.IsFinite(noise[offset]))
                    throw new InvalidDataException("Non-finite sampling input.");
                // JS sums float32 elements in double precision.
                double value = (double)logits[offset] + noise[offset];
                if (value > best) { best = value; codes[i] = k; }
            }
        }
        return codes;
    }
}
