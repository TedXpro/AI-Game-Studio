using PackHunters.Core;

namespace PackHunters.Trainer;

/// <summary>Turns network scores into probabilities and samples actions from them.</summary>
public static class Probabilities
{
    /// <summary>Writes the logarithm of each action's probability.</summary>
    public static void LogSoftmax(float[] scores, float[] logs)
    {
        float top = scores.Max();
        float total = 0f;
        foreach (float score in scores)
        {
            total += MathF.Exp(score - top);
        }

        float shift = top + MathF.Log(total);
        for (int i = 0; i < logs.Length; i++)
        {
            logs[i] = scores[i] - shift;
        }
    }

    /// <summary>Draws an action according to its probability.</summary>
    public static int Sample(float[] logs, SeededRandom random)
    {
        float remaining = random.NextFloat();
        for (int i = 0; i < logs.Length - 1; i++)
        {
            remaining -= MathF.Exp(logs[i]);
            if (remaining < 0f)
            {
                return i;
            }
        }

        return logs.Length - 1;
    }
}
