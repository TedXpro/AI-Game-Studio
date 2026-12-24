using PackHunters.Core;
using PackHunters.Trainer;

namespace PackHunters.Tests;

/// <summary>Tests of the neural network and of the training code.</summary>
public static class LearningChecks
{
    /// <summary>Compares backpropagation with small changes of single weights.</summary>
    public static void GradientsAreCorrect()
    {
        var random = new SeededRandom(2);
        var network = new Mlp(5, 16, 11, 3);
        network.Randomize(random, 1f);
        float[][] activations = network.CreateActivations();
        float[] input = Enumerable.Range(0, 5).Select(_ => random.NextGaussian()).ToArray();
        float[] factors = [0.7f, -1.2f, 0.4f];
        float Loss()
        {
            input.CopyTo(activations[0], 0);
            return network.Forward(activations).Zip(factors, (output, factor) => output * factor).Sum();
        }

        Loss();
        float[][] deltas = network.CreateActivations();
        factors.CopyTo(deltas[^1], 0);
        var gradient = new float[network.Weights.Length];
        Backprop.Accumulate(network, activations, deltas, gradient);
        for (int i = 0; i < gradient.Length; i += 7)
        {
            const float change = 0.01f;
            float original = network.Weights[i];
            network.Weights[i] = original + change;
            float above = Loss();
            network.Weights[i] = original - change;
            float below = Loss();
            network.Weights[i] = original;
            Check.Close(gradient[i], (above - below) / (2f * change), 0.003f, $"weight {i}");
        }
    }

    /// <summary>Recomputes a short example with discount 0.5 and smoothing 0.5 by hand.</summary>
    public static void AdvantagesAreCorrect()
    {
        var data = new Experience(1, 3, 1);
        new[] { 1f, 0f, 2f }.CopyTo(data.Rewards, 0);
        new[] { 0.5f, 1f, 1f }.CopyTo(data.Values, 0);
        data.Ended[1] = true;
        data.LastValues[0] = 4f;
        data.ComputeAdvantages(0.5f, 0.5f);
        Check.Close(data.Advantages[2], 3f, 1e-5f, "last step");
        Check.Close(data.Advantages[1], -1f, 1e-5f, "step that ends a round");
        Check.Close(data.Advantages[0], 0.75f, 1e-5f, "first step");
        Check.Close(data.Returns[0], 1.25f, 1e-5f, "return");
    }

    /// <summary>Compares intervals with published values for 0 of 10 and 5 of 10.</summary>
    public static void IntervalsAreCorrect()
    {
        (float low, float high) = Benchmark.WilsonInterval(0f, 10);
        Check.Close(low, 0f, 0.001f, "lower end for 0 of 10");
        Check.Close(high, 0.2775f, 0.001f, "upper end for 0 of 10");
        (low, high) = Benchmark.WilsonInterval(0.5f, 10);
        Check.Close(low, 0.2366f, 0.001f, "lower end for 5 of 10");
        Check.Close(high, 0.7634f, 0.001f, "upper end for 5 of 10");
    }

    /// <summary>Writes a policy to disk and compares its decisions afterwards.</summary>
    public static void PoliciesCanBeStored()
    {
        var policy = new Mlp(Senses.HunterSize(ArenaConfig.Default), 16, Moves.Count);
        policy.Randomize(new SeededRandom(4), 1f);
        string path = Path.Combine(Path.GetTempPath(), $"pack-{Guid.NewGuid():N}.bytes");
        PolicyFile.Save(path, policy, 12);
        Mlp loaded = PolicyFile.Load(File.ReadAllBytes(path), out int iteration);
        File.Delete(path);
        Check.That(iteration == 12, "wrong iteration");
        Check.That(loaded.Weights.SequenceEqual(policy.Weights), "weights changed");
    }

    /// <summary>Trains for a few seconds and expects hunters that get closer to the runner.</summary>
    public static void TrainingImprovesThePack()
    {
        string folder = Path.Combine(Path.GetTempPath(), $"pack-{Guid.NewGuid():N}");
        var settings = new TrainSettings(Iterations: 25, Arenas: 96, CheckEvery: 25, CheckRounds: 20);
        new SelfPlayTrainer(settings, folder).Run();
        float before = AverageDistance(Path.Combine(folder, "pack_0000.bytes"));
        float after = AverageDistance(Path.Combine(folder, "pack_0025.bytes"));
        Directory.Delete(folder, true);
        Check.That(after < before - 1f, $"distance went from {before:0.0} to {after:0.0} m");
    }

    private static float AverageDistance(string path)
    {
        Mlp policy = PolicyFile.Load(File.ReadAllBytes(path), out _);
        float total = 0f;
        for (ulong seed = 0; seed < 40; seed++)
        {
            ArenaSim sim = Match.PlayRound(new TrainedPack(policy), new CarefulRunner(), seed);
            total += sim.Hunters.Average(h => Vec2.Distance(h.Position, sim.Runner.Position));
        }

        return total / 40f;
    }
}
