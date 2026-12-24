using System;

namespace PackHunters.Core
{
    /// <summary>Shared steering that walks around pillars instead of into them.</summary>
    public static class Steering
    {
        /// <summary>Returns the free action that leads best towards a point.</summary>
        public static int Towards(ArenaSim sim, Vec2 from, Vec2 target)
        {
            Vec2 wish = target - from;
            float distance = wish.Length;
            if (distance < 0.2f)
            {
                return 0;
            }

            int best = 0;
            float bestScore = float.MinValue;
            for (int action = 1; action < Moves.Count; action++)
            {
                Vec2 direction = Moves.Direction(action);
                float needed = MathF.Min(1.6f, distance);
                float free = Senses.FreeDistance(sim, from, direction, needed + 0.6f) - 0.6f;
                float blocked = MathF.Max(0f, needed - free) / needed;
                float score = Vec2.Dot(direction, wish) / distance - 1.5f * blocked;
                if (score > bestScore)
                {
                    bestScore = score;
                    best = action;
                }
            }

            return best;
        }
    }

    /// <summary>The usual game enemy: every hunter runs straight at the player.</summary>
    public sealed class DirectChasePack : IPackBrain
    {
        public void Decide(ArenaSim sim, Span<int> actions)
        {
            for (int i = 0; i < actions.Length; i++)
            {
                actions[i] = Steering.Towards(sim, sim.Hunters[i].Position, sim.Runner.Position);
            }
        }
    }

    /// <summary>
    /// Hand-written teamwork: the nearest hunter chases while the others head for points in
    /// front of the runner on both sides.
    /// </summary>
    public sealed class FlankingPack : IPackBrain
    {
        private const float LeadSeconds = 0.9f;
        private const float SideDistance = 3f;

        public void Decide(ArenaSim sim, Span<int> actions)
        {
            Body runner = sim.Runner;
            int chaser = Nearest(sim);
            Vec2 ahead = runner.Position + runner.Velocity * LeadSeconds;
            Vec2 forward = runner.Velocity.Normalized();
            var side = new Vec2(-forward.Y, forward.X);
            float sign = 1f;
            for (int i = 0; i < actions.Length; i++)
            {
                Vec2 own = sim.Hunters[i].Position;
                Vec2 target = runner.Position;
                float distance = Vec2.Distance(own, runner.Position);
                if (i != chaser && distance > 2.5f)
                {
                    float share = MathF.Min(1f, distance / 6f);
                    target = ahead + side * (sign * SideDistance * share);
                    sign = -sign;
                }

                actions[i] = Steering.Towards(sim, own, target);
            }
        }

        private static int Nearest(ArenaSim sim)
        {
            int nearest = 0;
            for (int i = 1; i < sim.Hunters.Length; i++)
            {
                if (Vec2.Distance(sim.Hunters[i].Position, sim.Runner.Position)
                    < Vec2.Distance(sim.Hunters[nearest].Position, sim.Runner.Position))
                {
                    nearest = i;
                }
            }

            return nearest;
        }
    }

    /// <summary>Hand-written runner: tests all directions and weighs danger against relics.</summary>
    public sealed class CarefulRunner : IRunnerBrain
    {
        internal const float RelicPull = 0.12f;
        internal const float WallFear = 0.25f;
        private const float LookAheadSeconds = 0.6f;

        public int Decide(ArenaSim sim)
        {
            int best = 0;
            float bestScore = float.MinValue;
            for (int action = 0; action < Moves.Count; action++)
            {
                float score = Score(sim, Moves.Direction(action));
                if (score > bestScore)
                {
                    bestScore = score;
                    best = action;
                }
            }

            return best;
        }

        private static float Score(ArenaSim sim, Vec2 direction)
        {
            Vec2 spot = Reach(sim, direction);
            float relic = float.MaxValue;
            foreach (Vec2 position in sim.Relics)
            {
                relic = MathF.Min(relic, Vec2.Distance(position, spot));
            }

            return Safety(sim, spot, WallFear) - RelicPull * relic;
        }

        /// <summary>Returns where the runner will be after running in a direction for a moment.</summary>
        internal static Vec2 Reach(ArenaSim sim, Vec2 direction)
        {
            float reach = sim.Config.RunnerSpeed * LookAheadSeconds;
            Vec2 own = sim.Runner.Position;
            float free = MathF.Max(0f, Senses.FreeDistance(sim, own, direction, reach + 0.5f) - 0.5f);
            return own + direction * MathF.Min(reach, free);
        }

        /// <summary>Rates a place: far from hunters and not trapped at a wall is best.</summary>
        /// <param name="sim">Current round.</param>
        /// <param name="spot">Place to rate.</param>
        /// <param name="wallFear">Penalty per metre for places close to a wall.</param>
        internal static float Safety(ArenaSim sim, Vec2 spot, float wallFear)
        {
            float danger = 0f;
            foreach (Body hunter in sim.Hunters)
            {
                Vec2 expected = hunter.Position + hunter.Velocity * (0.5f * LookAheadSeconds);
                float gap = MathF.Max(0.3f, Vec2.Distance(spot, expected) - 0.9f);
                danger += 1f / (gap * gap);
            }

            float edge = MathF.Min(
                MathF.Min(spot.X, sim.Config.Width - spot.X),
                MathF.Min(spot.Y, sim.Config.Height - spot.Y));
            return -6f * danger - wallFear * MathF.Max(0f, 2.5f - edge);
        }
    }
}
