using PackHunters.Core;

namespace PackHunters.Trainer;

/// <summary>One recorded decision, used to verify the browser version of the game.</summary>
public sealed record ReferenceStep(
    float[][] Pillars, float[][] Relics, float[][] BodiesBefore, int[] Actions,
    float[][] BodiesAfter, string Outcome, int Collected, float[] Senses, float[] Scores);

/// <summary>Records single decisions with everything needed to repeat them elsewhere.</summary>
public static class ReferenceSteps
{
    /// <summary>Plays rounds with a trained pack and records every tenth decision.</summary>
    /// <param name="policy">Policy of the pack.</param>
    /// <param name="count">Number of decisions to record.</param>
    public static List<ReferenceStep> Record(Mlp policy, int count)
    {
        var steps = new List<ReferenceStep>();
        var pack = new TrainedPack(policy);
        var runner = new CarefulRunner();
        float[][] activations = policy.CreateActivations();
        for (ulong seed = 0; steps.Count < count; seed++)
        {
            var sim = new ArenaSim(ArenaConfig.Default, seed);
            while (sim.Outcome == Outcome.Running)
            {
                var actions = new int[sim.Hunters.Length + 1];
                actions[0] = runner.Decide(sim);
                pack.Decide(sim, actions.AsSpan(1));
                float[][] relics = sim.Relics.Select(Pair).ToArray();
                float[][] before = Bodies(sim);
                int collected = sim.RelicsCollected;
                Senses.ObserveAsHunter(sim, 1, activations[0]);
                float[] scores = (float[])policy.Forward(activations).Clone();
                float[] senses = (float[])activations[0].Clone();
                sim.Step(actions[0], actions.AsSpan(1));
                if (sim.Decisions % 10 == 0 || sim.Outcome != Outcome.Running)
                {
                    steps.Add(new ReferenceStep(
                        sim.Pillars.Select(p => new[] { p.Center.X, p.Center.Y, p.Radius }).ToArray(),
                        relics, before, actions, Bodies(sim), sim.Outcome.ToString(),
                        sim.RelicsCollected - collected, senses, scores));
                }
            }
        }

        return steps;
    }

    private static float[] Pair(Vec2 point) => [point.X, point.Y];

    private static float[][] Bodies(ArenaSim sim) =>
        sim.Hunters.Prepend(sim.Runner)
            .Select(body => new[] { body.Position.X, body.Position.Y, body.Velocity.X, body.Velocity.Y })
            .ToArray();
}
