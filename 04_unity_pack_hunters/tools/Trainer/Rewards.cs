using PackHunters.Core;

namespace PackHunters.Trainer;

/// <summary>Points that tell both sides what to aim for.</summary>
public static class Rewards
{
    public const float Discount = 0.99f;

    /// <summary>
    /// Rewards a hunter for the catch, which the whole pack shares, and guides it with the
    /// change in distance. Such difference rewards do not change what the best strategy is.
    /// </summary>
    public static float ForHunter(ArenaSim sim, float before, float after, int newRelics)
    {
        float reward = -0.02f - 0.5f * newRelics + Discount * after - before;
        return sim.Outcome switch
        {
            Outcome.Caught => reward + 10f,
            Outcome.Escaped => reward - 5f,
            _ => reward,
        };
    }

    /// <summary>
    /// Rewards the runner for relics and punishes being caught. Time costs a little, so that
    /// hiding forever is worse than playing the game.
    /// </summary>
    public static float ForRunner(ArenaSim sim, float before, float after, int newRelics)
    {
        float reward = -0.02f + 4f * newRelics + Discount * after - before;
        return sim.Outcome switch
        {
            Outcome.Caught => reward - 6f,
            Outcome.Escaped => reward + 5f,
            _ => reward,
        };
    }

    /// <summary>Rates a hunter's position: closer to the runner is better, also for the pack.</summary>
    public static float HunterStanding(ArenaSim sim, int hunter)
    {
        if (sim.Outcome == Outcome.Caught)
        {
            return 0f;
        }

        float total = 0f;
        foreach (Body body in sim.Hunters)
        {
            total += Vec2.Distance(body.Position, sim.Runner.Position);
        }

        float own = Vec2.Distance(sim.Hunters[hunter].Position, sim.Runner.Position);
        return -0.03f * own - 0.03f * total / sim.Hunters.Length;
    }

    /// <summary>Rates the runner's position: closer to a relic is better.</summary>
    public static float RunnerStanding(ArenaSim sim)
    {
        if (sim.Outcome == Outcome.Caught || sim.Outcome == Outcome.Escaped)
        {
            return 0f;
        }

        return -0.05f * sim.Relics.Min(relic => Vec2.Distance(relic, sim.Runner.Position));
    }
}
