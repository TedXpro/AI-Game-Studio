using PackHunters.Core;
using UnityEngine;

namespace PackHunters.View
{
    /// <summary>
    /// Shows a hunter's network at work: one line per direction, longer and brighter the more
    /// probable the network finds that move.
    /// </summary>
    public sealed class ThoughtView
    {
        private const float Reach = 2.6f;
        private readonly LineRenderer[] _lines = new LineRenderer[Moves.Count - 1];

        public ThoughtView(Transform hunter)
        {
            Material material = Palette.Glow();
            for (int i = 0; i < _lines.Length; i++)
            {
                LineRenderer line = new GameObject("Thought").AddComponent<LineRenderer>();
                line.transform.SetParent(hunter, false);
                line.useWorldSpace = false;
                line.sharedMaterial = material;
                line.startWidth = 0.14f;
                line.endWidth = 0.03f;
                line.positionCount = 2;
                line.shadowCastingMode = UnityEngine.Rendering.ShadowCastingMode.Off;
                _lines[i] = line;
            }

            Clear();
        }

        /// <summary>Hides all lines until the next decision.</summary>
        public void Clear()
        {
            foreach (LineRenderer line in _lines)
            {
                line.SetPosition(0, Vector3.zero);
                line.SetPosition(1, Vector3.zero);
            }
        }

        /// <summary>Turns all lines on or off.</summary>
        public void SetVisible(bool visible)
        {
            foreach (LineRenderer line in _lines)
            {
                line.enabled = visible;
            }
        }

        /// <summary>Displays the scores of a decision as probabilities.</summary>
        /// <param name="scores">Network output for all nine moves.</param>
        public void Show(float[] scores)
        {
            float highest = Mathf.Max(scores);
            float total = 0f;
            foreach (float score in scores)
            {
                total += Mathf.Exp(score - highest);
            }

            for (int i = 0; i < _lines.Length; i++)
            {
                float probability = Mathf.Exp(scores[i + 1] - highest) / total;
                Vector3 direction = Palette.ToWorld(Moves.Direction(i + 1));
                _lines[i].SetPosition(0, direction * 0.7f + Vector3.up * 0.1f);
                _lines[i].SetPosition(1, direction * (0.7f + Reach * probability) + Vector3.up * 0.1f);
                var color = new Color(1f, 0.75f, 0.8f, 0.15f + 0.85f * probability);
                _lines[i].startColor = color;
                _lines[i].endColor = color;
            }
        }
    }
}
