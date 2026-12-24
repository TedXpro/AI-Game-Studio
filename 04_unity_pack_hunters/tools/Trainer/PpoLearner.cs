using PackHunters.Core;

namespace PackHunters.Trainer;

/// <summary>Learning settings of PPO.</summary>
public sealed record PpoSettings(
    float LearningRate = 5e-4f,
    float ClipRange = 0.2f,
    float EntropyBonus = 0.01f,
    int Epochs = 4,
    int BatchSize = 4096);

/// <summary>Average losses of one update.</summary>
public readonly record struct LearningReport(float Entropy, float ValueLoss, float ClippedShare);

/// <summary>Proximal policy optimization for one policy and its value estimate.</summary>
public sealed class PpoLearner
{
    private const int Chunks = 8;

    private readonly PpoSettings _settings;
    private readonly Adam _policyOptimizer;
    private readonly Adam _valueOptimizer;
    private readonly Worker[] _workers;
    private readonly SeededRandom _random;

    public PpoLearner(int inputs, int hidden, PpoSettings settings, ulong seed)
    {
        _settings = settings;
        _random = new SeededRandom(seed);
        Policy = new Mlp(inputs, hidden, hidden, Moves.Count);
        Value = new Mlp(inputs, hidden, hidden, 1);
        Policy.Randomize(_random, 0.01f);
        Value.Randomize(_random, 1f);
        _policyOptimizer = new Adam(Policy.Weights.Length);
        _valueOptimizer = new Adam(Value.Weights.Length);
        _workers = Enumerable.Range(0, Chunks).Select(_ => new Worker(Policy, Value)).ToArray();
    }

    public Mlp Policy { get; }
    public Mlp Value { get; }

    /// <summary>Improves both networks with the experience of one rollout.</summary>
    /// <param name="experience">Rollout with computed advantages.</param>
    /// <param name="progress">Share of the training that is done, which lowers the step size.</param>
    /// <param name="options">Number of threads to use.</param>
    public LearningReport Update(Experience experience, float progress, ParallelOptions options)
    {
        int[] samples = experience.LearnableIndices();
        (float mean, float deviation) = Spread(experience, samples);
        float rate = _settings.LearningRate * (1f - 0.9f * progress);
        Array.ForEach(_workers, worker => worker.ClearTotals());
        for (int epoch = 0; epoch < _settings.Epochs; epoch++)
        {
            Shuffle(samples);
            for (int start = 0; start + _settings.BatchSize <= samples.Length; start += _settings.BatchSize)
            {
                var batch = new ArraySegment<int>(samples, start, _settings.BatchSize);
                Parallel.For(0, Chunks, options, chunk =>
                    _workers[chunk].Run(experience, batch, chunk, mean, deviation, _settings));
                Apply(rate);
            }
        }

        float count = MathF.Max(1f, _workers.Sum(worker => worker.Count));
        return new LearningReport(
            _workers.Sum(worker => worker.Entropy) / count,
            _workers.Sum(worker => worker.ValueLoss) / count,
            _workers.Sum(worker => worker.Clipped) / count);
    }

    private void Apply(float rate)
    {
        Worker total = _workers[0];
        foreach (Worker worker in _workers.Skip(1))
        {
            Mlp.AddScaled(total.PolicyGradient, 0, worker.PolicyGradient, 0, 1f, total.PolicyGradient.Length);
            Mlp.AddScaled(total.ValueGradient, 0, worker.ValueGradient, 0, 1f, total.ValueGradient.Length);
        }

        _policyOptimizer.Step(Policy.Weights, total.PolicyGradient, rate);
        _valueOptimizer.Step(Value.Weights, total.ValueGradient, rate);
    }

    private static (float Mean, float Deviation) Spread(Experience experience, int[] samples)
    {
        float mean = samples.Average(i => experience.Advantages[i]);
        float variance = samples.Average(i => MathF.Pow(experience.Advantages[i] - mean, 2f));
        return (mean, MathF.Sqrt(variance) + 1e-6f);
    }

    private void Shuffle(int[] values)
    {
        for (int i = values.Length - 1; i > 0; i--)
        {
            int j = _random.NextInt(i + 1);
            (values[i], values[j]) = (values[j], values[i]);
        }
    }

    /// <summary>Computes the gradients of one part of a batch.</summary>
    private sealed class Worker(Mlp policy, Mlp value)
    {
        private readonly float[][] _policyActivations = policy.CreateActivations();
        private readonly float[][] _policyDeltas = policy.CreateActivations();
        private readonly float[][] _valueActivations = value.CreateActivations();
        private readonly float[][] _valueDeltas = value.CreateActivations();
        private readonly float[] _logs = new float[Moves.Count];

        public float[] PolicyGradient { get; } = new float[policy.Weights.Length];
        public float[] ValueGradient { get; } = new float[value.Weights.Length];
        public float Entropy { get; private set; }
        public float ValueLoss { get; private set; }
        public float Clipped { get; private set; }
        public float Count { get; private set; }

        public void ClearTotals() => Entropy = ValueLoss = Clipped = Count = 0f;

        public void Run(
            Experience data, ArraySegment<int> batch, int chunk, float mean, float deviation,
            PpoSettings settings)
        {
            Array.Clear(PolicyGradient);
            Array.Clear(ValueGradient);
            float share = 1f / batch.Count;
            for (int i = chunk; i < batch.Count; i += Chunks)
            {
                int sample = batch[i];
                var observation = data.Observations.AsSpan(sample * data.Inputs, data.Inputs);
                observation.CopyTo(_policyActivations[0]);
                observation.CopyTo(_valueActivations[0]);
                LearnPolicy(data, sample, (data.Advantages[sample] - mean) / deviation, share, settings);
                LearnValue(data.Returns[sample], share);
                Count++;
            }
        }

        private void LearnPolicy(
            Experience data, int sample, float advantage, float share, PpoSettings settings)
        {
            Probabilities.LogSoftmax(policy.Forward(_policyActivations), _logs);
            int action = data.Actions[sample];
            float ratio = MathF.Exp(_logs[action] - data.LogProbabilities[sample]);
            bool clipped = advantage > 0f
                ? ratio > 1f + settings.ClipRange
                : ratio < 1f - settings.ClipRange;
            float push = clipped ? 0f : -ratio * advantage;
            float entropy = -_logs.Sum(log => MathF.Exp(log) * log);
            float[] delta = _policyDeltas[^1];
            for (int j = 0; j < delta.Length; j++)
            {
                float probability = MathF.Exp(_logs[j]);
                float chosen = j == action ? 1f : 0f;
                delta[j] = share * (push * (chosen - probability)
                    + settings.EntropyBonus * probability * (_logs[j] + entropy));
            }

            Backprop.Accumulate(policy, _policyActivations, _policyDeltas, PolicyGradient);
            Entropy += entropy;
            Clipped += clipped ? 1f : 0f;
        }

        private void LearnValue(float target, float share)
        {
            float error = value.Forward(_valueActivations)[0] - target;
            _valueDeltas[^1][0] = share * error;
            Backprop.Accumulate(value, _valueActivations, _valueDeltas, ValueGradient);
            ValueLoss += error * error;
        }
    }
}
