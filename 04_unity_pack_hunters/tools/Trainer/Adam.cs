namespace PackHunters.Trainer;

/// <summary>Adam optimizer with gradient clipping.</summary>
public sealed class Adam(int size)
{
    private const float FirstDecay = 0.9f;
    private const float SecondDecay = 0.999f;
    private const float MaxNorm = 0.5f;

    private readonly float[] _first = new float[size];
    private readonly float[] _second = new float[size];
    private int _steps;

    /// <summary>Moves the weights one step against the gradient.</summary>
    public void Step(float[] weights, float[] gradient, float learningRate)
    {
        _steps++;
        float squared = 0f;
        foreach (float value in gradient)
        {
            squared += value * value;
        }

        float clip = MathF.Min(1f, MaxNorm / (MathF.Sqrt(squared) + 1e-6f));
        float firstScale = 1f / (1f - MathF.Pow(FirstDecay, _steps));
        float secondScale = 1f / (1f - MathF.Pow(SecondDecay, _steps));
        for (int i = 0; i < weights.Length; i++)
        {
            float g = gradient[i] * clip;
            _first[i] += (1f - FirstDecay) * (g - _first[i]);
            _second[i] += (1f - SecondDecay) * (g * g - _second[i]);
            float root = MathF.Sqrt(_second[i] * secondScale) + 1e-5f;
            weights[i] -= learningRate * _first[i] * firstScale / root;
        }
    }
}
