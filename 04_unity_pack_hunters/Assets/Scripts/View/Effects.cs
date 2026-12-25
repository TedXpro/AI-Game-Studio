using UnityEngine;

namespace PackHunters.View
{
    /// <summary>Sparks, sounds, camera shake and a short slow motion when a round ends.</summary>
    public sealed class Effects
    {
        private const float SlowMotionSeconds = 0.5f;
        private readonly Transform _camera;
        private readonly ParticleSystem _sparks;
        private readonly AudioSource _speaker;
        private readonly AudioClip _relic;
        private readonly AudioClip _dash;
        private readonly AudioClip _caught;
        private readonly AudioClip _escaped;
        private float _shake;
        private float _slowMotion;

        public Effects(GameObject owner, Transform camera)
        {
            _camera = camera;
            _speaker = owner.AddComponent<AudioSource>();
            _speaker.volume = 0.35f;
            _relic = Synth.Tone("Relic", 0.18f, 660f, 990f, 0f);
            _dash = Synth.Tone("Dash", 0.16f, 420f, 140f, 0.6f);
            _caught = Synth.Tone("Caught", 0.6f, 220f, 55f, 0.35f);
            _escaped = Synth.Tone("Escaped", 0.7f, 440f, 1320f, 0f);
            _sparks = CreateSparks(owner.transform);
        }

        /// <summary>Celebrates a relic; the tone rises with every one collected.</summary>
        public void CollectRelic(Vector3 place, int count)
        {
            Burst(place, Palette.Gold, 26);
            Play(_relic, 1f + 0.05f * count);
        }

        /// <summary>Marks the start of a dash.</summary>
        public void Dash(Vector3 place)
        {
            Burst(place, Palette.Runner, 14);
            Play(_dash, 1f);
        }

        /// <summary>Marks the end of a round.</summary>
        public void EndRound(Vector3 place, bool caught)
        {
            Burst(place, caught ? Palette.Hunter : Palette.Gold, 60);
            Play(caught ? _caught : _escaped, 1f);
            _shake = caught ? 0.7f : 0f;
            _slowMotion = SlowMotionSeconds;
        }

        /// <summary>Fades shaking and slow motion.</summary>
        /// <param name="seconds">Real time since the last frame.</param>
        public void Update(float seconds)
        {
            _shake = Mathf.MoveTowards(_shake, 0f, 1.6f * seconds);
            _camera.localPosition = Random.insideUnitSphere * (_shake * _shake);
            _slowMotion = Mathf.Max(0f, _slowMotion - seconds);
            Time.timeScale = _slowMotion > 0f ? 0.25f : 1f;
        }

        private void Burst(Vector3 place, Color color, int count)
        {
            var settings = new ParticleSystem.EmitParams
            {
                position = place,
                startColor = color,
                applyShapeToPosition = true
            };
            _sparks.Emit(settings, count);
        }

        private void Play(AudioClip clip, float pitch)
        {
            _speaker.pitch = pitch;
            _speaker.PlayOneShot(clip);
        }

        private static ParticleSystem CreateSparks(Transform parent)
        {
            var sparks = new GameObject("Sparks").AddComponent<ParticleSystem>();
            sparks.transform.SetParent(parent, false);
            ParticleSystem.MainModule main = sparks.main;
            main.startLifetime = 0.55f;
            main.startSpeed = 6f;
            main.startSize = 0.18f;
            main.gravityModifier = 1.2f;
            main.simulationSpace = ParticleSystemSimulationSpace.World;
            ParticleSystem.EmissionModule emission = sparks.emission;
            emission.enabled = false;
            ParticleSystem.ShapeModule shape = sparks.shape;
            shape.shapeType = ParticleSystemShapeType.Sphere;
            shape.radius = 0.3f;
            sparks.GetComponent<ParticleSystemRenderer>().material = Palette.Glow();
            return sparks;
        }
    }
}
