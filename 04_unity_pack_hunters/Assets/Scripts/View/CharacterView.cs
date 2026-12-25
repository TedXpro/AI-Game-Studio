using PackHunters.Core;
using UnityEngine;

namespace PackHunters.View
{
    /// <summary>A small figure that turns, leans into its run and leaves a trail.</summary>
    public sealed class CharacterView
    {
        private const float LeanDegreesPerSpeed = 3f;
        private readonly Transform _body;
        private readonly TrailRenderer _trail;
        private Vec2 _before;
        private float _heading;

        public CharacterView(Transform parent, Color color, float radius, bool isHunter)
        {
            Root = new GameObject(isHunter ? "Hunter" : "Runner").transform;
            Root.SetParent(parent, false);
            _body = new GameObject("Body").transform;
            _body.SetParent(Root, false);
            BuildFigure(color, radius, isHunter);
            _trail = Root.gameObject.AddComponent<TrailRenderer>();
            _trail.material = Palette.Glow();
            _trail.time = 0.7f;
            _trail.startWidth = 1.3f * radius;
            _trail.endWidth = 0f;
            _trail.startColor = new Color(color.r, color.g, color.b, 0.4f);
            _trail.endColor = new Color(color.r, color.g, color.b, 0f);
        }

        public Transform Root { get; }

        /// <summary>Stores the position before a physics tick.</summary>
        public void Remember(Body body) => _before = body.Position;

        /// <summary>Jumps to a new place without drawing a trail across the arena.</summary>
        public void Place(Body body)
        {
            Remember(body);
            Root.position = Palette.ToWorld(body.Position, 0.05f);
            _trail.Clear();
        }

        /// <summary>Blends between the previous and the current tick.</summary>
        public void Draw(Body body, float share)
        {
            Vec2 position = _before + (body.Position - _before) * Mathf.Clamp01(share);
            Root.position = Palette.ToWorld(position, 0.05f);
            float speed = body.Velocity.Length;
            if (speed > 0.3f)
            {
                float wanted = Mathf.Atan2(body.Velocity.X, body.Velocity.Y) * Mathf.Rad2Deg;
                _heading = Mathf.LerpAngle(_heading, wanted, 1f - Mathf.Exp(-14f * Time.deltaTime));
            }

            float bounce = 0.08f * Mathf.Abs(Mathf.Sin(9f * Time.time)) * Mathf.Clamp01(speed / 3f);
            _body.localPosition = Vector3.up * bounce;
            _body.localRotation = Quaternion.Euler(LeanDegreesPerSpeed * speed, _heading, 0f);
        }

        private void BuildFigure(Color color, float radius, bool isHunter)
        {
            float size = 2f * radius;
            Material skin = Palette.Solid(color, 0.15f);
            Material white = Palette.Solid(Color.white, 0.3f);
            Palette.Shape(
                PrimitiveType.Capsule, _body, skin, Vector3.up * size,
                new Vector3(size, size, isHunter ? 1.25f * size : size));
            foreach (float side in new[] { -1f, 1f })
            {
                Palette.Shape(
                    PrimitiveType.Sphere, _body, white,
                    new Vector3(0.45f * side * radius, 3f * radius, (isHunter ? 1.1f : 0.8f) * radius),
                    Vector3.one * (0.5f * radius));
                if (isHunter)
                {
                    GameObject ear = Palette.Shape(
                        PrimitiveType.Cube, _body, skin,
                        new Vector3(0.6f * side * radius, 3.9f * radius, 0f),
                        new Vector3(0.35f, 0.9f, 0.35f) * radius);
                    ear.transform.localRotation = Quaternion.Euler(0f, 45f, -18f * side);
                }
            }
        }
    }
}
