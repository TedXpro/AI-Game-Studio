using System;

namespace PackHunters.Core
{
    /// <summary>Two-dimensional vector that works in Unity and in the headless trainer.</summary>
    public readonly struct Vec2 : IEquatable<Vec2>
    {
        public readonly float X;
        public readonly float Y;

        public Vec2(float x, float y)
        {
            X = x;
            Y = y;
        }

        public static Vec2 Zero => new Vec2(0f, 0f);

        public float Length => MathF.Sqrt(X * X + Y * Y);

        public static Vec2 operator +(Vec2 a, Vec2 b) => new Vec2(a.X + b.X, a.Y + b.Y);

        public static Vec2 operator -(Vec2 a, Vec2 b) => new Vec2(a.X - b.X, a.Y - b.Y);

        public static Vec2 operator *(Vec2 a, float scale) => new Vec2(a.X * scale, a.Y * scale);

        public static float Dot(Vec2 a, Vec2 b) => a.X * b.X + a.Y * b.Y;

        public static float Distance(Vec2 a, Vec2 b) => (a - b).Length;

        /// <summary>Returns the unit vector for an angle in radians.</summary>
        public static Vec2 FromAngle(float angle) => new Vec2(MathF.Cos(angle), MathF.Sin(angle));

        /// <summary>Returns the same direction with length one, or zero for a zero vector.</summary>
        public Vec2 Normalized()
        {
            float length = Length;
            return length > 1e-6f ? new Vec2(X / length, Y / length) : Zero;
        }

        /// <summary>Shortens the vector if it is longer than one.</summary>
        public Vec2 ClampedToUnit()
        {
            float length = Length;
            return length > 1f ? new Vec2(X / length, Y / length) : this;
        }

        public bool Equals(Vec2 other) => X == other.X && Y == other.Y;

        public override bool Equals(object obj) => obj is Vec2 other && Equals(other);

        public override int GetHashCode() => HashCode.Combine(X, Y);

        public override string ToString() => $"({X:0.00}, {Y:0.00})";
    }
}
