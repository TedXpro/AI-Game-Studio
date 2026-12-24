using System.Collections.Generic;

namespace PackHunters.Core
{
    /// <summary>Places pillars and finds free points.</summary>
    public static class ArenaBuilder
    {
        private const float PassageWidth = 2.2f;

        /// <summary>Scatters pillars with room to pass between them and along the walls.</summary>
        public static Pillar[] PlacePillars(ArenaConfig config, SeededRandom random)
        {
            var pillars = new List<Pillar>();
            for (int attempt = 0; attempt < 400 && pillars.Count < config.PillarCount; attempt++)
            {
                float radius = random.Range(1f, 1.9f);
                float margin = radius + PassageWidth;
                var center = new Vec2(
                    random.Range(margin, config.Width - margin),
                    random.Range(margin, config.Height - margin));
                if (HasRoom(pillars, center, margin))
                {
                    pillars.Add(new Pillar(center, radius));
                }
            }

            return pillars.ToArray();
        }

        /// <summary>Returns a random point where a character or relic fits.</summary>
        public static Vec2 FreePoint(ArenaConfig config, Pillar[] pillars, SeededRandom random)
        {
            const float margin = 1.2f;
            Vec2 point = Vec2.Zero;
            for (int attempt = 0; attempt < 100; attempt++)
            {
                point = new Vec2(
                    random.Range(margin, config.Width - margin),
                    random.Range(margin, config.Height - margin));
                if (HasRoom(pillars, point, margin))
                {
                    break;
                }
            }

            return point;
        }

        private static bool HasRoom(IEnumerable<Pillar> pillars, Vec2 point, float clearance)
        {
            foreach (Pillar pillar in pillars)
            {
                if (Vec2.Distance(pillar.Center, point) < pillar.Radius + clearance)
                {
                    return false;
                }
            }

            return true;
        }
    }
}
