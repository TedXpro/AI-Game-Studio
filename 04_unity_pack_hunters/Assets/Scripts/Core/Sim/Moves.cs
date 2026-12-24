using System;

namespace PackHunters.Core
{
    /// <summary>The nine movement actions: stand still or walk in one of eight directions.</summary>
    public static class Moves
    {
        public const int Count = 9;

        private static readonly Vec2[] Directions = BuildDirections();

        /// <summary>Returns the direction of an action.</summary>
        public static Vec2 Direction(int action) => Directions[action];

        /// <summary>Returns the action closest to a wanted direction.</summary>
        public static int Closest(Vec2 wish)
        {
            if (wish.Length < 1e-4f)
            {
                return 0;
            }

            int best = 1;
            for (int action = 2; action < Count; action++)
            {
                if (Vec2.Dot(Directions[action], wish) > Vec2.Dot(Directions[best], wish))
                {
                    best = action;
                }
            }

            return best;
        }

        private static Vec2[] BuildDirections()
        {
            var directions = new Vec2[Count];
            for (int i = 1; i < Count; i++)
            {
                directions[i] = Vec2.FromAngle((i - 1) * MathF.PI / 4f);
            }

            return directions;
        }
    }
}
