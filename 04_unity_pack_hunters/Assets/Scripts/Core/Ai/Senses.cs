using System;

namespace PackHunters.Core
{
    /// <summary>Turns the arena into the numbers each network sees. All directions are relative.</summary>
    public static class Senses
    {
        private const int RayCount = 8;
        private const float RayRange = 8f;
        private const float DistanceScale = 1f / 12f;
        private const float SpeedScale = 1f / 6f;

        /// <summary>Number of inputs for a hunter with the given number of teammates.</summary>
        public static int HunterSize(ArenaConfig config) =>
            4 + 4 + 4 * (config.HunterCount - 1) + RayCount + 2 * config.RelicCount;

        /// <summary>Number of inputs for the runner.</summary>
        public static int RunnerSize(ArenaConfig config) =>
            4 + 4 * config.HunterCount + RayCount + 2 * config.RelicCount;

        /// <summary>Describes the arena as seen by one hunter.</summary>
        public static void ObserveAsHunter(ArenaSim sim, int self, Span<float> output)
        {
            var writer = new Writer(output);
            Body own = sim.Hunters[self];
            writer.Place(sim.Config, own);
            writer.Relative(own, sim.Runner);
            Span<int> mates = stackalloc int[sim.Hunters.Length];
            SortByDistance(sim, own.Position, mates);
            foreach (int mate in mates)
            {
                if (mate != self)
                {
                    writer.Relative(own, sim.Hunters[mate]);
                }
            }

            writer.Rays(sim, own.Position);
            writer.Relics(sim, own.Position);
        }

        /// <summary>Describes the arena as seen by the runner, nearest hunter first.</summary>
        public static void ObserveAsRunner(ArenaSim sim, Span<float> output)
        {
            var writer = new Writer(output);
            Body own = sim.Runner;
            writer.Place(sim.Config, own);
            Span<int> order = stackalloc int[sim.Hunters.Length];
            SortByDistance(sim, own.Position, order);
            foreach (int hunter in order)
            {
                writer.Relative(own, sim.Hunters[hunter]);
            }

            writer.Rays(sim, own.Position);
            writer.Relics(sim, own.Position);
        }

        private static void SortByDistance(ArenaSim sim, Vec2 from, Span<int> order)
        {
            for (int i = 0; i < order.Length; i++)
            {
                int slot = i;
                float distance = Vec2.Distance(sim.Hunters[i].Position, from);
                while (slot > 0
                    && Vec2.Distance(sim.Hunters[order[slot - 1]].Position, from) > distance)
                {
                    order[slot] = order[slot - 1];
                    slot--;
                }

                order[slot] = i;
            }
        }

        /// <summary>Measures the free distance in a direction, up to a maximum range.</summary>
        public static float FreeDistance(ArenaSim sim, Vec2 origin, Vec2 direction, float range)
        {
            float nearest = range;
            nearest = MathF.Min(nearest, WallDistance(origin.X, direction.X, sim.Config.Width));
            nearest = MathF.Min(nearest, WallDistance(origin.Y, direction.Y, sim.Config.Height));
            foreach (Pillar pillar in sim.Pillars)
            {
                Vec2 offset = pillar.Center - origin;
                float along = Vec2.Dot(offset, direction);
                float aside = Vec2.Dot(offset, offset) - along * along;
                float squared = pillar.Radius * pillar.Radius;
                if (along > 0f && aside < squared)
                {
                    nearest = MathF.Min(nearest, along - MathF.Sqrt(squared - aside));
                }
            }

            return MathF.Max(0f, nearest);
        }

        private static float WallDistance(float position, float direction, float size)
        {
            if (MathF.Abs(direction) < 1e-5f)
            {
                return float.MaxValue;
            }

            return ((direction > 0f ? size : 0f) - position) / direction;
        }

        /// <summary>Appends scaled values to an observation.</summary>
        private ref struct Writer
        {
            private readonly Span<float> _output;
            private int _next;

            public Writer(Span<float> output)
            {
                _output = output;
                _next = 0;
            }

            public void Place(ArenaConfig config, Body body)
            {
                Add(2f * body.Position.X / config.Width - 1f);
                Add(2f * body.Position.Y / config.Height - 1f);
                Add(body.Velocity.X * SpeedScale);
                Add(body.Velocity.Y * SpeedScale);
            }

            public void Relative(Body own, Body other)
            {
                Offset(other.Position - own.Position);
                Add(other.Velocity.X * SpeedScale);
                Add(other.Velocity.Y * SpeedScale);
            }

            public void Rays(ArenaSim sim, Vec2 origin)
            {
                for (int i = 1; i <= RayCount; i++)
                {
                    Add(FreeDistance(sim, origin, Moves.Direction(i), RayRange) / RayRange);
                }
            }

            public void Relics(ArenaSim sim, Vec2 origin)
            {
                bool swap = Vec2.Distance(sim.Relics[^1], origin) < Vec2.Distance(sim.Relics[0], origin);
                for (int i = 0; i < sim.Relics.Length; i++)
                {
                    int index = swap ? sim.Relics.Length - 1 - i : i;
                    Offset(sim.Relics[index] - origin);
                }
            }

            private void Offset(Vec2 offset)
            {
                Add(offset.X * DistanceScale);
                Add(offset.Y * DistanceScale);
            }

            private void Add(float value) => _output[_next++] = value;
        }
    }
}
