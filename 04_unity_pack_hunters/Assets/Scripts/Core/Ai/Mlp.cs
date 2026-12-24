using System;
using System.IO;
using System.Numerics;

namespace PackHunters.Core
{
    /// <summary>Small fully connected network with tanh layers and a linear output.</summary>
    public sealed class Mlp
    {
        private readonly int[] _offsets;

        /// <param name="sizes">Number of inputs, hidden units per layer and outputs.</param>
        public Mlp(params int[] sizes)
        {
            Sizes = sizes;
            _offsets = new int[sizes.Length];
            for (int layer = 1; layer < sizes.Length; layer++)
            {
                _offsets[layer] = _offsets[layer - 1] + (sizes[layer - 1] + 1) * sizes[layer];
            }

            Weights = new float[_offsets[^1]];
        }

        public int[] Sizes { get; }

        /// <summary>All weights. Each layer stores one row per input and a last row of biases.</summary>
        public float[] Weights { get; }

        public int Layers => Sizes.Length - 1;

        /// <summary>Index of the first weight of a layer.</summary>
        public int Offset(int layer) => _offsets[layer];

        /// <summary>Creates one buffer per layer, starting with the input.</summary>
        public float[][] CreateActivations()
        {
            var activations = new float[Sizes.Length][];
            for (int i = 0; i < Sizes.Length; i++)
            {
                activations[i] = new float[Sizes[i]];
            }

            return activations;
        }

        /// <summary>Fills the weights with small random numbers.</summary>
        /// <param name="random">Source of randomness.</param>
        /// <param name="outputGain">Scale of the last layer.</param>
        public void Randomize(SeededRandom random, float outputGain)
        {
            for (int layer = 0; layer < Layers; layer++)
            {
                float gain = layer == Layers - 1 ? outputGain : 1.4f;
                float scale = gain / MathF.Sqrt(Sizes[layer]);
                int count = Sizes[layer] * Sizes[layer + 1];
                for (int i = 0; i < count; i++)
                {
                    Weights[_offsets[layer] + i] = random.NextGaussian() * scale;
                }
            }
        }

        /// <summary>Evaluates the network. The input must already be in the first buffer.</summary>
        /// <returns>The buffer holding the outputs.</returns>
        public float[] Forward(float[][] activations)
        {
            for (int layer = 0; layer < Layers; layer++)
            {
                float[] input = activations[layer];
                float[] output = activations[layer + 1];
                int row = _offsets[layer] + input.Length * output.Length;
                Array.Copy(Weights, row, output, 0, output.Length);
                for (int i = 0; i < input.Length; i++)
                {
                    AddScaled(output, 0, Weights, _offsets[layer] + i * output.Length, input[i], output.Length);
                }

                if (layer < Layers - 1)
                {
                    for (int i = 0; i < output.Length; i++)
                    {
                        output[i] = MathF.Tanh(output[i]);
                    }
                }
            }

            return activations[^1];
        }

        /// <summary>Adds a scaled range of one array to another, several numbers at a time.</summary>
        public static void AddScaled(
            float[] target, int targetStart, float[] source, int sourceStart, float scale, int count)
        {
            int width = Vector<float>.Count;
            int i = 0;
            for (; i <= count - width; i += width)
            {
                var sum = new Vector<float>(target, targetStart + i)
                    + new Vector<float>(source, sourceStart + i) * scale;
                sum.CopyTo(target, targetStart + i);
            }

            for (; i < count; i++)
            {
                target[targetStart + i] += scale * source[sourceStart + i];
            }
        }

        public void Write(BinaryWriter writer)
        {
            writer.Write(Sizes.Length);
            Array.ForEach(Sizes, writer.Write);
            Array.ForEach(Weights, writer.Write);
        }

        public static Mlp Read(BinaryReader reader)
        {
            var sizes = new int[reader.ReadInt32()];
            for (int i = 0; i < sizes.Length; i++)
            {
                sizes[i] = reader.ReadInt32();
            }

            var network = new Mlp(sizes);
            for (int i = 0; i < network.Weights.Length; i++)
            {
                network.Weights[i] = reader.ReadSingle();
            }

            return network;
        }
    }
}
