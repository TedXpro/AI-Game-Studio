using PackHunters.Core;

namespace PackHunters.Trainer;

/// <summary>Average result of a pack against a runner over many arenas.</summary>
public readonly record struct MatchReport(
    int Rounds, float CatchRate, float CatchSeconds, float Relics, float EscapeRate,
    float Surround);

/// <summary>Plays complete rounds without learning.</summary>
public static class Match
{
    /// <summary>Plays one round per arena seed and averages the results.</summary>
    /// <param name="pack">Creates a pack; called once per thread-safe round.</param>
    /// <param name="runner">Creates a runner; called once per round.</param>
    /// <param name="firstSeed">Seed of the first arena.</param>
    /// <param name="rounds">Number of arenas.</param>
    /// <param name="options">Number of threads to use.</param>
    /// <param name="config">Arena rules; uses the defaults when null.</param>
    public static MatchReport Play(
        Func<IPackBrain> pack, Func<IRunnerBrain> runner, ulong firstSeed, int rounds,
        ParallelOptions options, ArenaConfig config = null)
    {
        var sims = new ArenaSim[rounds];
        Parallel.For(0, rounds, options, i =>
            sims[i] = PlayRound(pack(), runner(), firstSeed + (ulong)i, config));
        ArenaSim[] caught = sims.Where(sim => sim.Outcome == Outcome.Caught).ToArray();
        return new MatchReport(
            rounds,
            (float)caught.Length / rounds,
            caught.Length == 0 ? 0f : caught.Average(sim => sim.Ticks * sim.Config.TickSeconds),
            (float)sims.Average(sim => sim.RelicsCollected),
            (float)sims.Count(sim => sim.Outcome == Outcome.Escaped) / rounds,
            caught.Length == 0 ? 0f : caught.Average(SurroundDegrees));
    }

    /// <summary>
    /// Measures how far the pack is spread around the runner: 0 degrees if all hunters come from
    /// the same side, 240 degrees if three hunters come from evenly spread directions.
    /// </summary>
    public static float SurroundDegrees(ArenaSim sim)
    {
        float[] angles = sim.Hunters
            .Select(hunter => hunter.Position - sim.Runner.Position)
            .Select(offset => MathF.Atan2(offset.Y, offset.X) * 180f / MathF.PI)
            .Order()
            .ToArray();
        float widestGap = angles[0] + 360f - angles[^1];
        for (int i = 1; i < angles.Length; i++)
        {
            widestGap = MathF.Max(widestGap, angles[i] - angles[i - 1]);
        }

        return 360f - widestGap;
    }

    /// <summary>Plays one round to its end.</summary>
    public static ArenaSim PlayRound(IPackBrain pack, IRunnerBrain runner, ulong seed, ArenaConfig config = null)
    {
        var sim = new ArenaSim(config ?? ArenaConfig.Default, seed);
        Span<int> actions = stackalloc int[sim.Hunters.Length];
        while (sim.Outcome == Outcome.Running)
        {
            pack.Decide(sim, actions);
            sim.Step(runner.Decide(sim), actions);
        }

        return sim;
    }
}
