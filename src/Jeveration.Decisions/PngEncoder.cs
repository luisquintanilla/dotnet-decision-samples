using System.Buffers.Binary;
using System.IO.Compression;
using System.Text;

namespace Jeveration.Decisions;

public static class PngEncoder
{
    public static byte[] Encode(float[] image)
    {
        const int size = 512, pixels = size * size;
        if (image.Length != 3 * pixels)
            throw new InvalidDataException("Expected a channel-first 512 x 512 RGB image.");
        using var output = new MemoryStream();
        output.Write(new byte[] { 137, 80, 78, 71, 13, 10, 26, 10 });
        byte[] header = new byte[13];
        BinaryPrimitives.WriteInt32BigEndian(header, size);
        BinaryPrimitives.WriteInt32BigEndian(header.AsSpan(4), size);
        header[8] = 8; header[9] = 2;
        Chunk(output, "IHDR", header);
        using var compressed = new MemoryStream();
        using (var zlib = new ZLibStream(compressed, CompressionLevel.Fastest, leaveOpen: true))
        {
            byte[] row = new byte[1 + size * 3];
            for (int y = 0; y < size; y++)
            {
                for (int x = 0; x < size; x++)
                    for (int c = 0; c < 3; c++)
                    {
                        float value = image[c * pixels + y * size + x];
                        if (!float.IsFinite(value))
                            throw new InvalidDataException("Decoder produced a non-finite pixel.");
                        row[1 + x * 3 + c] = (byte)Math.Floor(Math.Clamp((double)value, 0, 1) * 255 + 0.5);
                    }
                zlib.Write(row);
            }
        }
        Chunk(output, "IDAT", compressed.ToArray());
        Chunk(output, "IEND", []);
        return output.ToArray();
    }

    private static void Chunk(Stream output, string name, byte[] data)
    {
        byte[] length = new byte[4];
        BinaryPrimitives.WriteInt32BigEndian(length, data.Length);
        output.Write(length);
        byte[] type = Encoding.ASCII.GetBytes(name);
        output.Write(type); output.Write(data);
        uint crc = uint.MaxValue;
        foreach (byte value in type.Concat(data))
        {
            crc ^= value;
            for (int i = 0; i < 8; i++)
                crc = (crc >> 1) ^ ((crc & 1) == 1 ? 0xedb88320u : 0u);
        }
        BinaryPrimitives.WriteUInt32BigEndian(length, ~crc);
        output.Write(length);
    }
}
