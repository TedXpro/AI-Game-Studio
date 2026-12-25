using UnityEngine;

namespace PackHunters.View
{
    /// <summary>Computes short sounds, so the project needs no audio files.</summary>
    public static class Synth
    {
        private const int SampleRate = 44100;

        /// <summary>Creates a tone that slides from one pitch to another and fades out.</summary>
        /// <param name="name">Name of the clip.</param>
        /// <param name="seconds">Length of the sound.</param>
        /// <param name="from">First frequency in hertz.</param>
        /// <param name="to">Last frequency in hertz.</param>
        /// <param name="noise">Share of noise from 0 to 1.</param>
        public static AudioClip Tone(string name, float seconds, float from, float to, float noise)
        {
            var samples = new float[(int)(seconds * SampleRate)];
            var random = new System.Random(1);
            float phase = 0f;
            for (int i = 0; i < samples.Length; i++)
            {
                float progress = (float)i / samples.Length;
                phase += 2f * Mathf.PI * Mathf.Lerp(from, to, progress) / SampleRate;
                float wave = Mathf.Sin(phase) + 0.3f * Mathf.Sin(2f * phase);
                float hiss = 2f * (float)random.NextDouble() - 1f;
                float attack = Mathf.Clamp01(80f * progress);
                float fade = (1f - progress) * (1f - progress);
                samples[i] = 0.7f * attack * fade * Mathf.Lerp(wave, hiss, noise);
            }

            AudioClip clip = AudioClip.Create(name, samples.Length, 1, SampleRate, false);
            clip.SetData(samples, 0);
            return clip;
        }
    }
}
