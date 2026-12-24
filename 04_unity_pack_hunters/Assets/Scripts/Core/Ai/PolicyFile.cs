using System;
using System.IO;

namespace PackHunters.Core
{
    /// <summary>Stores a trained network together with the training round it comes from.</summary>
    public static class PolicyFile
    {
        private const int Signature = 0x4B434150;

        public static void Save(string path, Mlp policy, int iteration)
        {
            Directory.CreateDirectory(Path.GetDirectoryName(Path.GetFullPath(path)));
            using var writer = new BinaryWriter(File.Create(path));
            writer.Write(Signature);
            writer.Write(iteration);
            policy.Write(writer);
        }

        /// <summary>Reads a policy from the contents of a file or a Unity text asset.</summary>
        public static Mlp Load(byte[] contents, out int iteration)
        {
            using var reader = new BinaryReader(new MemoryStream(contents));
            if (reader.ReadInt32() != Signature)
            {
                throw new InvalidDataException("This is not a policy file.");
            }

            iteration = reader.ReadInt32();
            return Mlp.Read(reader);
        }
    }
}
