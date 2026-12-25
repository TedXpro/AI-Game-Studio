using PackHunters.Core;
using UnityEngine;

namespace PackHunters.View
{
    /// <summary>Builds everything that never changes: camera, lights, ground and walls.</summary>
    public static class Stagecraft
    {
        private const float WallThickness = 0.6f;
        private const float WallHeight = 1.2f;

        /// <summary>Creates the static parts of the scene.</summary>
        /// <param name="parent">Parent of all created objects.</param>
        /// <param name="config">Size of the arena.</param>
        /// <returns>Mount of the camera, which can be shaken.</returns>
        public static Transform Build(Transform parent, ArenaConfig config)
        {
            var center = new Vector3(config.Width / 2f, 0f, config.Height / 2f);
            Palette.Shape(
                PrimitiveType.Cube, parent, Palette.Solid(Palette.Ground, 0f, 0.05f), center + Vector3.down * 0.5f,
                new Vector3(config.Width, 1f, config.Height));
            BuildWalls(parent, config, center);
            BuildLight(parent);
            return BuildCamera(parent, config);
        }

        private static void BuildWalls(Transform parent, ArenaConfig config, Vector3 center)
        {
            Material stone = Palette.Solid(Palette.Stone);
            float x = (config.Width + WallThickness) / 2f;
            float z = (config.Height + WallThickness) / 2f;
            var longWall = new Vector3(config.Width + 2f * WallThickness, WallHeight, WallThickness);
            var shortWall = new Vector3(WallThickness, WallHeight, config.Height);
            foreach (float side in new[] { -1f, 1f })
            {
                Vector3 up = Vector3.up * (WallHeight / 2f);
                Palette.Shape(
                    PrimitiveType.Cube, parent, stone, center + up + Vector3.forward * (side * z),
                    longWall);
                Palette.Shape(
                    PrimitiveType.Cube, parent, stone, center + up + Vector3.right * (side * x),
                    shortWall);
            }
        }

        private static void BuildLight(Transform parent)
        {
            var sun = new GameObject("Sun").AddComponent<Light>();
            sun.transform.SetParent(parent, false);
            sun.transform.rotation = Quaternion.Euler(52f, -35f, 0f);
            sun.type = LightType.Directional;
            sun.intensity = 1.1f;
            sun.color = new Color(1f, 0.95f, 0.88f);
            sun.shadows = LightShadows.Soft;
            QualitySettings.shadowDistance = 120f;
            QualitySettings.antiAliasing = 4;
            RenderSettings.ambientMode = UnityEngine.Rendering.AmbientMode.Flat;
            RenderSettings.ambientLight = new Color(0.32f, 0.38f, 0.48f);
        }

        private static Transform BuildCamera(Transform parent, ArenaConfig config)
        {
            foreach (Camera other in Camera.allCameras)
            {
                other.gameObject.SetActive(false);
            }

            var mount = new GameObject("Camera mount").transform;
            mount.SetParent(parent, false);
            var camera = new GameObject("Camera").AddComponent<Camera>();
            camera.gameObject.AddComponent<AudioListener>();
            camera.transform.SetParent(mount, false);
            camera.clearFlags = CameraClearFlags.SolidColor;
            camera.backgroundColor = new Color(0.03f, 0.05f, 0.07f);
            camera.fieldOfView = 36f;
            mount.gameObject.AddComponent<ArenaCamera>().Follow(camera, config);
            return camera.transform;
        }
    }
}
