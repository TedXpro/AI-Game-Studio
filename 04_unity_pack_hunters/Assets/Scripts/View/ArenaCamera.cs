using PackHunters.Core;
using UnityEngine;

namespace PackHunters.View
{
    /// <summary>Keeps the whole arena in view, whatever the shape of the window.</summary>
    public sealed class ArenaCamera : MonoBehaviour
    {
        private const float Pitch = 62f;
        private const float SideMargin = 0.035f;
        private const float TextMargin = 0.095f;
        private const float FarthestDistance = 150f;
        private Camera _camera;
        private Vector3 _target;
        private Vector3[] _corners;
        private float _aspect;

        /// <summary>Connects the mount with its camera and moves both to the right distance.</summary>
        /// <param name="view">Camera below this mount.</param>
        /// <param name="config">Size of the arena.</param>
        public void Follow(Camera view, ArenaConfig config)
        {
            _camera = view;
            _target = new Vector3(config.Width / 2f, 0f, config.Height / 2f - 0.6f);
            _corners = new[]
            {
                Vector3.zero, new Vector3(config.Width, 0f, 0f), new Vector3(0f, 0f, config.Height),
                new Vector3(config.Width, 0f, config.Height)
            };
            Fit();
        }

        private void LateUpdate()
        {
            if (!Mathf.Approximately(_camera.aspect, _aspect))
            {
                Fit();
            }
        }

        private void Fit()
        {
            _aspect = _camera.aspect;
            transform.rotation = Quaternion.Euler(Pitch, 0f, 0f);
            for (float distance = 15f; distance < FarthestDistance; distance += 0.25f)
            {
                transform.position = _target - transform.forward * distance;
                if (System.Array.TrueForAll(_corners, IsVisible))
                {
                    return;
                }
            }
        }

        private bool IsVisible(Vector3 point)
        {
            Vector3 place = _camera.WorldToViewportPoint(point);
            return place.x > SideMargin && place.x < 1f - SideMargin
                && place.y > TextMargin && place.y < 1f - TextMargin;
        }
    }
}
