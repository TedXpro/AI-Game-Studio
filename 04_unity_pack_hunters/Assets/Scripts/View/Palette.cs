using PackHunters.Core;
using UnityEngine;

namespace PackHunters.View
{
    /// <summary>Colors and small helpers shared by everything visible.</summary>
    public static class Palette
    {
        public static readonly Color Ground = new Color(0.07f, 0.10f, 0.14f);
        public static readonly Color Stone = new Color(0.20f, 0.27f, 0.35f);
        public static readonly Color Runner = new Color(0.35f, 0.72f, 0.94f);
        public static readonly Color Hunter = new Color(0.96f, 0.38f, 0.48f);
        public static readonly Color Gold = new Color(0.95f, 0.72f, 0.29f);

        private static readonly int GlowProperty = Shader.PropertyToID("_Glow");
        private static readonly int GridProperty = Shader.PropertyToID("_Grid");

        /// <summary>Converts a position of the game rules into a point on the ground.</summary>
        public static Vector3 ToWorld(Vec2 point, float height = 0f) =>
            new Vector3(point.X, height, point.Y);

        /// <summary>Creates a basic shape without a collider.</summary>
        public static GameObject Shape(
            PrimitiveType type, Transform parent, Material material, Vector3 position, Vector3 scale)
        {
            GameObject shape = GameObject.CreatePrimitive(type);
            Object.Destroy(shape.GetComponent<Collider>());
            shape.transform.SetParent(parent, false);
            shape.transform.localPosition = position;
            shape.transform.localScale = scale;
            shape.GetComponent<Renderer>().sharedMaterial = material;
            return shape;
        }

        /// <summary>Creates the material of solid objects.</summary>
        /// <param name="color">Main color.</param>
        /// <param name="glow">Share of light the object gives off itself.</param>
        /// <param name="grid">Strength of the lines on the floor.</param>
        public static Material Solid(Color color, float glow = 0f, float grid = 0f)
        {
            var material = new Material(Resources.Load<Shader>("Shaders/Soft")) { color = color };
            material.SetFloat(GlowProperty, glow);
            material.SetFloat(GridProperty, grid);
            return material;
        }

        /// <summary>Creates an unlit material for lines, trails and sparks.</summary>
        public static Material Glow() => new Material(Shader.Find("Sprites/Default"));
    }
}
