namespace PackHunters.Trainer;

/// <summary>What one kind of character experienced during a rollout.</summary>
public sealed class Experience
{
    /// <param name="lanes">Characters recorded side by side.</param>
    /// <param name="steps">Decisions recorded per character.</param>
    /// <param name="inputs">Length of one observation.</param>
    public Experience(int lanes, int steps, int inputs)
    {
        Lanes = lanes;
        Steps = steps;
        Inputs = inputs;
        int count = lanes * steps;
        Observations = new float[count * inputs];
        Actions = new int[count];
        LogProbabilities = new float[count];
        Values = new float[count];
        Rewards = new float[count];
        Ended = new bool[count];
        Learnable = new bool[count];
        Advantages = new float[count];
        Returns = new float[count];
        LastValues = new float[lanes];
    }

    public int Lanes { get; }
    public int Steps { get; }
    public int Inputs { get; }
    public float[] Observations { get; }
    public int[] Actions { get; }
    public float[] LogProbabilities { get; }
    public float[] Values { get; }
    public float[] Rewards { get; }
    public bool[] Ended { get; }
    public bool[] Learnable { get; }
    public float[] Advantages { get; }
    public float[] Returns { get; }
    public float[] LastValues { get; }

    public int Index(int lane, int step) => lane * Steps + step;

    /// <summary>Estimates how much better each action was than expected (GAE).</summary>
    public void ComputeAdvantages(float discount, float smoothing)
    {
        for (int lane = 0; lane < Lanes; lane++)
        {
            float advantage = 0f;
            float nextValue = LastValues[lane];
            for (int step = Steps - 1; step >= 0; step--)
            {
                int i = Index(lane, step);
                float keep = Ended[i] ? 0f : 1f;
                float surprise = Rewards[i] + discount * nextValue * keep - Values[i];
                advantage = surprise + discount * smoothing * keep * advantage;
                Advantages[i] = advantage;
                Returns[i] = advantage + Values[i];
                nextValue = Values[i];
            }
        }
    }

    /// <summary>Lists the samples that were created by the policy being trained.</summary>
    public int[] LearnableIndices() =>
        Enumerable.Range(0, Learnable.Length).Where(i => Learnable[i]).ToArray();
}
