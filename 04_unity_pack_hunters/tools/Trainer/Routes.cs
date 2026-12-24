using PackHunters.Core;

namespace PackHunters.Trainer;

/// <summary>Where everybody went during one round, for drawings.</summary>
public sealed record Route(
    string Pack, ulong Seed, string Outcome, float Seconds, int Relics, float[][] Pillars, float[][][] Paths,
    float[][][] RelicPlaces);

/// <summary>Records complete rounds as lists of positions.</summary>
public static class Routes
{
    /// <summary>Plays one round against the hand-written runner and notes all positions.</summary>
    /// <param name="name">Name of the pack.</param>
    /// <param name="pack">Pack that hunts.</param>
    /// <param name="seed">Seed of the arena.</param>
    public static Route Record(string name, IPackBrain pack, ulong seed)
    {
        var sim = new ArenaSim(ArenaConfig.Default, seed);
        var runner = new PlanningRunner();
        var actions = new int[sim.Hunters.Length];
        var paths = new List<float[][]> { Positions(sim) };
        var relics = new List<float[][]> { RelicPositions(sim) };
        while (sim.Outcome == Outcome.Running)
        {
            pack.Decide(sim, actions);
            sim.Step(runner.Decide(sim), actions);
            paths.Add(Positions(sim));
            relics.Add(RelicPositions(sim));
        }

        return new Route(
            name, seed, sim.Outcome.ToString(), sim.Ticks * sim.Config.TickSeconds, sim.RelicsCollected,
            sim.Pillars.Select(p => new[] { p.Center.X, p.Center.Y, p.Radius }).ToArray(),
            paths.ToArray(), relics.ToArray());
    }

    private static float[][] Positions(ArenaSim sim) =>
        sim.Hunters.Prepend(sim.Runner).Select(body => Rounded(body.Position)).ToArray();

    private static float[][] RelicPositions(ArenaSim sim) => sim.Relics.Select(Rounded).ToArray();

    private static float[] Rounded(Vec2 point) => [MathF.Round(point.X, 2), MathF.Round(point.Y, 2)];
}
