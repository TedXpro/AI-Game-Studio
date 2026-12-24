using System.Numerics;
using PackHunters.Core;

namespace PackHunters.Trainer;

/// <summary>Computes how every weight of a network should change.</summary>
public static class Backprop
{
    /// <summary>Adds the gradient of one sample to a gradient array.</summary>
    /// <param name="network">Network that was just evaluated.</param>
    /// <param name="activations">Buffers filled by the forward pass.</param>
    /// <param name="deltas">Work buffers; the last one holds the loss gradient per output.</param>
    /// <param name="gradient">Array the weight gradients are added to.</param>
    public static void Accumulate(
        Mlp network, float[][] activations, float[][] deltas, float[] gradient)
    {
        for (int layer = network.Layers - 1; layer >= 0; layer--)
        {
            float[] input = activations[layer];
            float[] delta = deltas[layer + 1];
            if (layer < network.Layers - 1)
            {
                float[] output = activations[layer + 1];
                for (int i = 0; i < delta.Length; i++)
                {
                    delta[i] *= 1f - output[i] * output[i];
                }
            }

            int offset = network.Offset(layer);
            for (int i = 0; i < input.Length; i++)
            {
                int row = offset + i * delta.Length;
                Mlp.AddScaled(gradient, row, delta, 0, input[i], delta.Length);
                if (layer > 0)
                {
                    deltas[layer][i] = Dot(network.Weights, row, delta);
                }
            }

            Mlp.AddScaled(gradient, offset + input.Length * delta.Length, delta, 0, 1f, delta.Length);
        }
    }

    private static float Dot(float[] weights, int start, float[] values)
    {
        int width = Vector<float>.Count;
        var sums = Vector<float>.Zero;
        int i = 0;
        for (; i <= values.Length - width; i += width)
        {
            sums += new Vector<float>(weights, start + i) * new Vector<float>(values, i);
        }

        float total = Vector.Sum(sums);
        for (; i < values.Length; i++)
        {
            total += weights[start + i] * values[i];
        }

        return total;
    }
}
