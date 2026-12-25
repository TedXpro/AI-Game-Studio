using System.Collections.Generic;
using PackHunters.Core;
using UnityEngine;

namespace PackHunters.View
{
    /// <summary>Shows pillars, relics and characters of the current round.</summary>
    public sealed class ArenaView
    {
        private readonly Transform _root;
        private readonly List<GameObject> _pillars = new List<GameObject>();
        private readonly Material _stone = Palette.Solid(Palette.Stone);
        private readonly Transform[] _relics;
        private readonly CharacterView _runner;
        private readonly CharacterView[] _hunters;
        private readonly ThoughtView[] _thoughts;

        public ArenaView(Transform root, ArenaConfig config)
        {
            _root = root;
            _runner = new CharacterView(root, Palette.Runner, config.BodyRadius, false);
            _hunters = new CharacterView[config.HunterCount];
            _thoughts = new ThoughtView[config.HunterCount];
            for (int i = 0; i < _hunters.Length; i++)
            {
                _hunters[i] = new CharacterView(root, Palette.Hunter, config.BodyRadius, true);
                _thoughts[i] = new ThoughtView(_hunters[i].Root);
            }

            _relics = new Transform[config.RelicCount];
            for (int i = 0; i < _relics.Length; i++)
            {
                _relics[i] = CreateRelic(root, config.RelicRadius);
            }
        }

        /// <summary>Replaces the pillars and puts everybody at the start of a new round.</summary>
        public void Rebuild(ArenaSim sim)
        {
            _pillars.ForEach(Object.Destroy);
            _pillars.Clear();
            foreach (Pillar pillar in sim.Pillars)
            {
                float width = 2f * pillar.Radius;
                _pillars.Add(Palette.Shape(
                    PrimitiveType.Cylinder, _root, _stone, Palette.ToWorld(pillar.Center, 0.9f),
                    new Vector3(width, 0.9f, width)));
            }

            Remember(sim);
            _runner.Place(sim.Runner);
            for (int i = 0; i < _hunters.Length; i++)
            {
                _hunters[i].Place(sim.Hunters[i]);
                _thoughts[i].Clear();
            }
        }

        /// <summary>Stores the positions before a physics tick, so drawing can blend them.</summary>
        public void Remember(ArenaSim sim)
        {
            _runner.Remember(sim.Runner);
            for (int i = 0; i < _hunters.Length; i++)
            {
                _hunters[i].Remember(sim.Hunters[i]);
            }
        }

        /// <summary>Moves all visible objects.</summary>
        /// <param name="sim">Current round.</param>
        /// <param name="share">How much of the current tick has passed.</param>
        /// <param name="showThoughts">Shows what the hunters' networks prefer.</param>
        public void Draw(ArenaSim sim, float share, bool showThoughts)
        {
            _runner.Draw(sim.Runner, share);
            for (int i = 0; i < _hunters.Length; i++)
            {
                _hunters[i].Draw(sim.Hunters[i], share);
                _thoughts[i].SetVisible(showThoughts);
            }

            for (int i = 0; i < _relics.Length; i++)
            {
                float height = 0.8f + 0.12f * Mathf.Sin(3f * Time.time + i);
                _relics[i].position = Palette.ToWorld(sim.Relics[i], height);
                _relics[i].rotation = Quaternion.Euler(35f, 90f * Time.time, 45f);
            }
        }

        /// <summary>Updates the lines around one hunter.</summary>
        public void ShowThoughts(int hunter, float[] scores) => _thoughts[hunter].Show(scores);

        private static Transform CreateRelic(Transform root, float radius)
        {
            GameObject relic = Palette.Shape(
                PrimitiveType.Cube, root, Palette.Solid(Palette.Gold, 0.6f), Vector3.zero, Vector3.one * (1.2f * radius));
            var light = new GameObject("Glow").AddComponent<Light>();
            light.transform.SetParent(relic.transform, false);
            light.type = LightType.Point;
            light.color = Palette.Gold;
            light.range = 5f;
            light.intensity = 2.2f;
            return relic.transform;
        }
    }
}
