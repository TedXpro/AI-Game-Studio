using System;

namespace PackHunters.Core
{
    /// <summary>Small random generator that gives the same numbers on every platform.</summary>
    public sealed class SeededRandom
    {
        private ulong _state;

        public SeededRandom(ulong seed)
        {
            _state = seed;
        }

        /// <summary>Internal state, stored so interrupted training can continue exactly.</summary>
        public ulong State
        {
            get => _state;
            set => _state = value;
        }

        /// <summary>Returns 64 random bits (SplitMix64).</summary>
        public ulong NextBits()
        {
            _state += 0x9E3779B97F4A7C15UL;
            ulong z = _state;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9UL;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBUL;
            return z ^ (z >> 31);
        }

        /// <summary>Returns a number from 0 up to, but not including, 1.</summary>
        public float NextFloat() => (NextBits() >> 40) * (1f / (1UL << 24));

        /// <summary>Returns a number between two bounds.</summary>
        public float Range(float low, float high) => low + (high - low) * NextFloat();

        /// <summary>Returns a whole number from 0 up to, but not including, the limit.</summary>
        public int NextInt(int limit) => (int)(NextBits() % (ulong)limit);

        /// <summary>Returns a normally distributed number with mean 0 and deviation 1.</summary>
        public float NextGaussian()
        {
            float radius = MathF.Sqrt(-2f * MathF.Log(1f - NextFloat()));
            return radius * MathF.Cos(2f * MathF.PI * NextFloat());
        }
    }
}
