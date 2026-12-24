using System;

namespace PackHunters.Core
{
    /// <summary>How a round stands.</summary>
    public enum Outcome
    {
        Running,
        Caught,
        Escaped,
        TimeUp
    }

    /// <summary>A moving character.</summary>
    public struct Body
    {
        public Vec2 Position;
        public Vec2 Velocity;
    }

    /// <summary>A round obstacle nobody can pass.</summary>
    public readonly struct Pillar
    {
        public readonly Vec2 Center;
        public readonly float Radius;

        public Pillar(Vec2 center, float radius)
        {
            Center = center;
            Radius = radius;
        }
    }

    /// <summary>
    /// The complete game without any graphics: one runner collects relics while a pack hunts it.
    /// The same class runs inside Unity and inside the trainer.
    /// </summary>
    public sealed class ArenaSim
    {
        private SeededRandom _random;
        private int _dashEnd;
        private int _dashReady;

        public ArenaSim(ArenaConfig config, ulong seed)
        {
            Config = config;
            Hunters = new Body[config.HunterCount];
            Relics = new Vec2[config.RelicCount];
            Reset(seed);
        }

        public ArenaConfig Config { get; }
        public Body Runner;
        public Body[] Hunters { get; }
        public Pillar[] Pillars { get; private set; }
        public Vec2[] Relics { get; }
        public int RelicsCollected { get; private set; }
        public int Ticks { get; private set; }
        public Outcome Outcome { get; private set; }

        public int Decisions => Ticks / Config.TicksPerDecision;

        public bool IsDashing => Ticks < _dashEnd;

        /// <summary>How far the dash has recharged, from 0 to 1.</summary>
        public float DashCharge =>
            Math.Clamp(1f - (_dashReady - Ticks) * Config.TickSeconds / Config.DashPauseSeconds, 0f, 1f);

        /// <summary>Builds a new random arena and starts a round.</summary>
        public void Reset(ulong seed)
        {
            _random = new SeededRandom(seed);
            Pillars = ArenaBuilder.PlacePillars(Config, _random);
            Runner = new Body { Position = ArenaBuilder.FreePoint(Config, Pillars, _random) };
            for (int i = 0; i < Hunters.Length; i++)
            {
                Hunters[i] = new Body { Position = PointAwayFromRunner(Config.SpawnDistance) };
            }

            for (int i = 0; i < Relics.Length; i++)
            {
                Relics[i] = PointAwayFromRunner(4f);
            }

            RelicsCollected = 0;
            Ticks = 0;
            _dashEnd = 0;
            _dashReady = 0;
            Outcome = Outcome.Running;
        }

        /// <summary>Advances one decision, which lasts several physics ticks.</summary>
        /// <param name="runnerAction">Movement action of the runner.</param>
        /// <param name="hunterActions">Movement action of every hunter.</param>
        public void Step(int runnerAction, ReadOnlySpan<int> hunterActions)
        {
            Span<Vec2> wishes = stackalloc Vec2[Hunters.Length];
            for (int i = 0; i < wishes.Length; i++)
            {
                wishes[i] = Moves.Direction(hunterActions[i]);
            }

            Vec2 runnerWish = Moves.Direction(runnerAction);
            for (int i = 0; i < Config.TicksPerDecision; i++)
            {
                Tick(runnerWish, wishes);
            }
        }

        /// <summary>Advances one physics tick. The game calls this with the player's stick.</summary>
        /// <param name="runnerWish">Wanted direction of the runner, at most of length one.</param>
        /// <param name="hunterWishes">Wanted direction of every hunter.</param>
        /// <param name="dash">Starts a short dash if it has recharged. Only players use it.</param>
        public void Tick(Vec2 runnerWish, ReadOnlySpan<Vec2> hunterWishes, bool dash = false)
        {
            if (Outcome != Outcome.Running)
            {
                return;
            }

            MoveRunner(runnerWish, dash);
            for (int i = 0; i < Hunters.Length; i++)
            {
                Move(ref Hunters[i], hunterWishes[i], Config.HunterSpeed);
            }

            SeparateHunters();
            CollectRelics();
            Ticks++;
            UpdateOutcome();
        }

        private void MoveRunner(Vec2 wish, bool dash)
        {
            if (dash && Ticks >= _dashReady && wish.Length > 0.1f)
            {
                Runner.Velocity = wish.Normalized() * Config.DashSpeed;
                _dashEnd = Ticks + (int)MathF.Round(Config.DashSeconds / Config.TickSeconds);
                _dashReady = Ticks + (int)MathF.Round(Config.DashPauseSeconds / Config.TickSeconds);
            }

            if (IsDashing)
            {
                Runner.Position = KeepInside(Runner.Position + Runner.Velocity * Config.TickSeconds);
                return;
            }

            Move(ref Runner, wish, Config.RunnerSpeed);
        }

        private void Move(ref Body body, Vec2 wish, float speed)
        {
            float blend = MathF.Min(1f, Config.Responsiveness * Config.TickSeconds);
            Vec2 target = wish.ClampedToUnit() * speed;
            body.Velocity += (target - body.Velocity) * blend;
            body.Position = KeepInside(body.Position + body.Velocity * Config.TickSeconds);
        }

        private Vec2 KeepInside(Vec2 position)
        {
            foreach (Pillar pillar in Pillars)
            {
                float reach = pillar.Radius + Config.BodyRadius;
                Vec2 offset = position - pillar.Center;
                if (offset.Length < reach)
                {
                    position = pillar.Center + offset.Normalized() * reach;
                }
            }

            float r = Config.BodyRadius;
            return new Vec2(
                Math.Clamp(position.X, r, Config.Width - r),
                Math.Clamp(position.Y, r, Config.Height - r));
        }

        private void SeparateHunters()
        {
            float spacing = 2f * Config.BodyRadius;
            for (int i = 0; i < Hunters.Length; i++)
            {
                for (int j = i + 1; j < Hunters.Length; j++)
                {
                    Vec2 offset = Hunters[j].Position - Hunters[i].Position;
                    float overlap = spacing - offset.Length;
                    if (overlap > 0f)
                    {
                        Vec2 push = offset.Normalized() * (0.5f * overlap);
                        Hunters[i].Position = KeepInside(Hunters[i].Position - push);
                        Hunters[j].Position = KeepInside(Hunters[j].Position + push);
                    }
                }
            }
        }

        private void CollectRelics()
        {
            float reach = Config.BodyRadius + Config.RelicRadius;
            for (int i = 0; i < Relics.Length; i++)
            {
                if (Vec2.Distance(Relics[i], Runner.Position) <= reach)
                {
                    RelicsCollected++;
                    Relics[i] = PointAwayFromRunner(6f);
                }
            }
        }

        private void UpdateOutcome()
        {
            foreach (Body hunter in Hunters)
            {
                if (Vec2.Distance(hunter.Position, Runner.Position) <= 2f * Config.BodyRadius)
                {
                    Outcome = Outcome.Caught;
                    return;
                }
            }

            if (RelicsCollected >= Config.RelicsToWin)
            {
                Outcome = Outcome.Escaped;
            }
            else if (Ticks >= Config.MaxDecisions * Config.TicksPerDecision)
            {
                Outcome = Outcome.TimeUp;
            }
        }

        private Vec2 PointAwayFromRunner(float distance)
        {
            Vec2 point = ArenaBuilder.FreePoint(Config, Pillars, _random);
            for (int i = 0; i < 50 && Vec2.Distance(point, Runner.Position) < distance; i++)
            {
                point = ArenaBuilder.FreePoint(Config, Pillars, _random);
            }

            return point;
        }
    }
}
