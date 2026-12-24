using PackHunters.Core;
using PackHunters.Trainer;

namespace PackHunters.Tests;

/// <summary>Tests of the game rules.</summary>
public static class ArenaChecks
{
    private static readonly ArenaConfig Config = ArenaConfig.Default;

    /// <summary>Plays the same round twice.</summary>
    public static void SameSeedSameRound()
    {
        ArenaSim first = Match.PlayRound(new FlankingPack(), new CarefulRunner(), 5);
        ArenaSim second = Match.PlayRound(new FlankingPack(), new CarefulRunner(), 5);
        ArenaSim other = Match.PlayRound(new FlankingPack(), new CarefulRunner(), 6);
        Check.That(first.Ticks == second.Ticks, "different length");
        Check.That(first.Runner.Position.Equals(second.Runner.Position), "different end position");
        Check.That(!first.Runner.Position.Equals(other.Runner.Position), "seeds make no difference");
    }

    /// <summary>Moves everybody at random in many arenas.</summary>
    public static void EveryoneStaysInside()
    {
        var random = new SeededRandom(1);
        for (ulong seed = 0; seed < 60; seed++)
        {
            var sim = new ArenaSim(Config, seed);
            foreach (Body hunter in sim.Hunters)
            {
                float gap = Vec2.Distance(hunter.Position, sim.Runner.Position);
                Check.That(gap >= Config.SpawnDistance, $"hunter starts {gap} m away");
            }

            for (int step = 0; step < 150 && sim.Outcome == Outcome.Running; step++)
            {
                int[] actions = sim.Hunters.Select(_ => random.NextInt(Moves.Count)).ToArray();
                sim.Step(random.NextInt(Moves.Count), actions);
                CheckPlace(sim, sim.Runner.Position);
                Array.ForEach(sim.Hunters, hunter => CheckPlace(sim, hunter.Position));
            }
        }
    }

    /// <summary>Lets rounds end in all possible ways.</summary>
    public static void RoundsEndCorrectly()
    {
        ArenaSim[] rounds = Enumerable.Range(0, 60)
            .Select(i => Match.PlayRound(new DirectChasePack(), new CarefulRunner(), (ulong)i))
            .ToArray();
        ArenaSim caught = rounds.First(sim => sim.Outcome == Outcome.Caught);
        float nearest = caught.Hunters.Min(h => Vec2.Distance(h.Position, caught.Runner.Position));
        Check.That(nearest <= 2f * Config.BodyRadius, "caught from a distance");
        Check.That(
            rounds.First(sim => sim.Outcome == Outcome.Escaped).RelicsCollected == Config.RelicsToWin,
            "escaped without all relics");
        Check.That(
            rounds.First(sim => sim.Outcome == Outcome.TimeUp).Decisions == Config.MaxDecisions,
            "wrong time limit");
    }

    /// <summary>Dashes twice in a row and once more after the pause.</summary>
    public static void DashRecharges()
    {
        var sim = new ArenaSim(new ArenaConfig { PillarCount = 0, SpawnDistance = 15f }, 3);
        sim.Runner = new Body { Position = new Vec2(5f, 12f) };
        var still = new Vec2[sim.Hunters.Length];
        var right = new Vec2(1f, 0f);
        sim.Tick(right, still, true);
        Check.That(sim.IsDashing, "no dash");
        Check.Close(sim.Runner.Velocity.X, Config.DashSpeed, 0.01f, "dash speed");
        for (int i = 0; i < 40; i++)
        {
            sim.Tick(right, still, true);
        }

        Check.That(!sim.IsDashing && sim.DashCharge < 1f, "second dash without a pause");
        for (int i = 0; i < 125; i++)
        {
            sim.Tick(Vec2.Zero, still);
        }

        Check.Close(sim.DashCharge, 1f, 0.001f, "dash charge");
    }

    /// <summary>Fills observations with marker values and looks for gaps.</summary>
    public static void ObservationsAreScaled()
    {
        var sim = new ArenaSim(Config, 9);
        var hunter = new float[Senses.HunterSize(Config)];
        var runner = new float[Senses.RunnerSize(Config)];
        Array.Fill(hunter, 99f);
        Array.Fill(runner, 99f);
        Senses.ObserveAsHunter(sim, 1, hunter);
        Senses.ObserveAsRunner(sim, runner);
        Check.That(hunter.Concat(runner).All(value => MathF.Abs(value) < 4f), "gap or huge value");
    }

    /// <summary>Measures packs that come from one side and from all sides.</summary>
    public static void SurroundingIsMeasured()
    {
        var sim = new ArenaSim(Config, 1) { Runner = new Body { Position = new Vec2(10f, 10f) } };
        void Place(params float[] degrees)
        {
            for (int i = 0; i < degrees.Length; i++)
            {
                Vec2 offset = Vec2.FromAngle(degrees[i] * MathF.PI / 180f) * 3f;
                sim.Hunters[i].Position = sim.Runner.Position + offset;
            }
        }

        Place(170f, -170f, 180f);
        Check.Close(Match.SurroundDegrees(sim), 20f, 0.1f, "pack on one side");
        Place(0f, 120f, -120f);
        Check.Close(Match.SurroundDegrees(sim), 240f, 0.1f, "pack on all sides");
    }

    private static void CheckPlace(ArenaSim sim, Vec2 position)
    {
        float r = Config.BodyRadius - 0.001f;
        bool inside = position.X >= r && position.X <= Config.Width - r
            && position.Y >= r && position.Y <= Config.Height - r;
        Check.That(inside, $"left the arena at {position}");
        Check.That(
            sim.Pillars.All(p => Vec2.Distance(p.Center, position) >= p.Radius + r - 0.05f),
            $"inside a pillar at {position}");
    }
}
