using System;

namespace PackHunters.Core
{
    /// <summary>
    /// A second hand-written runner for the final comparison; the pack never trains against it.
    /// It leaves guarded relics alone, does not waver between two relics, and dares to walk along
    /// walls while the hunters are far away.
    /// </summary>
    public sealed class PlanningRunner : IRunnerBrain
    {
        private const float GuardRadius = 6f;
        private const float GuardWeight = 4f;
        private const float SwitchCost = 3f;
        private const float CalmDistance = 10f;

        private int _target = -1;
        private Vec2 _targetPlace;

        /// <summary>Picks the move that is safe and leads towards the chosen relic.</summary>
        public int Decide(ArenaSim sim)
        {
            ChooseTarget(sim);
            float wallFear = CarefulRunner.WallFear * Alarm(sim);
            int best = 0;
            float bestScore = float.MinValue;
            for (int action = 0; action < Moves.Count; action++)
            {
                Vec2 spot = CarefulRunner.Reach(sim, Moves.Direction(action));
                float score = CarefulRunner.Safety(sim, spot, wallFear)
                    - CarefulRunner.RelicPull * DistanceToPath(sim.Runner.Position, spot, _targetPlace);
                if (score > bestScore)
                {
                    bestScore = score;
                    best = action;
                }
            }

            return best;
        }

        /// <summary>Returns 1 with a hunter close by and 0 when all of them are far away.</summary>
        private static float Alarm(ArenaSim sim)
        {
            float nearest = float.MaxValue;
            foreach (Body hunter in sim.Hunters)
            {
                nearest = MathF.Min(nearest, Vec2.Distance(hunter.Position, sim.Runner.Position));
            }

            return Math.Clamp(2f - 2f * nearest / CalmDistance, 0f, 1f);
        }

        /// <summary>Measures how close a straight run passes by a point.</summary>
        private static float DistanceToPath(Vec2 start, Vec2 end, Vec2 point)
        {
            Vec2 way = end - start;
            float squared = Vec2.Dot(way, way);
            float share = squared < 1e-6f ? 0f : Math.Clamp(Vec2.Dot(point - start, way) / squared, 0f, 1f);
            return Vec2.Distance(start + way * share, point);
        }

        private void ChooseTarget(ArenaSim sim)
        {
            float bestCost = float.MaxValue;
            int best = 0;
            for (int i = 0; i < sim.Relics.Length; i++)
            {
                bool isCurrent = i == _target && sim.Relics[i].Equals(_targetPlace);
                float cost = Cost(sim, sim.Relics[i]) + (isCurrent ? 0f : SwitchCost);
                if (cost < bestCost)
                {
                    bestCost = cost;
                    best = i;
                }
            }

            _target = best;
            _targetPlace = sim.Relics[best];
        }

        private static float Cost(ArenaSim sim, Vec2 relic)
        {
            float cost = Vec2.Distance(sim.Runner.Position, relic);
            foreach (Body hunter in sim.Hunters)
            {
                cost += GuardWeight * MathF.Max(0f, GuardRadius - Vec2.Distance(hunter.Position, relic));
            }

            return cost;
        }
    }
}
