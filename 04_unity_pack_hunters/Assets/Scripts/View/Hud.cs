using PackHunters.Core;
using UnityEngine;

namespace PackHunters.View
{
    /// <summary>Text on the screen: score, time, stage, help and the result of a round.</summary>
    public sealed class Hud
    {
        private const float ReferenceHeight = 900f;
        private GUIStyle _large;
        private GUIStyle _normal;
        private GUIStyle _center;
        private GUIStyle _right;
        private GUIStyle _help;

        /// <summary>Draws all texts. Must be called while Unity processes GUI events.</summary>
        public void Draw(HuntGame game)
        {
            _large ??= Style(34, FontStyle.Bold, TextAnchor.UpperLeft);
            _normal ??= Style(20, FontStyle.Normal, TextAnchor.UpperLeft);
            _center ??= Style(40, FontStyle.Bold, TextAnchor.MiddleCenter);
            _right ??= Style(20, FontStyle.Normal, TextAnchor.UpperRight);
            _help ??= new GUIStyle(Style(20, FontStyle.Normal, TextAnchor.LowerLeft)) { wordWrap = true };
            float scale = Screen.height / ReferenceHeight;
            float width = Screen.width / scale;
            GUI.matrix = Matrix4x4.Scale(new Vector3(scale, scale, 1f));
            ArenaSim sim = game.Sim;
            float left = (sim.Config.MaxDecisions * sim.Config.TicksPerDecision - sim.Ticks)
                * sim.Config.TickSeconds;
            GUI.Label(
                new Rect(28f, 20f, 700f, 44f),
                $"{sim.RelicsCollected} of {sim.Config.RelicsToWin} relics", _large);
            GUI.Label(
                new Rect(28f, 64f, 700f, 30f),
                $"{Mathf.CeilToInt(left)} s left   Best: {game.Best[game.Stage]}", _normal);
            GUI.Label(
                new Rect(width - 528f, 24f, 500f, 60f),
                $"Pack {game.Stage + 1}: {HuntGame.StageNames[game.Stage]}"
                + (game.Watching ? "\nThe computer plays the runner" : string.Empty), _right);
            DrawDash(sim);
            GUI.Label(
                new Rect(28f, ReferenceHeight - 78f, width - 56f, 60f),
                "Arrows or WASD: move   Space: dash   1-4: pack   R: new arena   "
                + "Tab: watch the computer play   T: show the hunters' thoughts", _help);
            GUI.Label(new Rect(0f, 330f, width, 120f), Message(game), _center);
        }

        private static string Message(HuntGame game)
        {
            string next = game.Watching ? string.Empty : "\nPress Enter for the next arena";
            switch (game.Sim.Outcome)
            {
                case Outcome.Caught:
                    return $"Caught!{next}";
                case Outcome.Escaped:
                    return $"Escaped with every relic!{next}";
                case Outcome.TimeUp:
                    return $"Survived the full minute{next}";
                default:
                    return game.Waiting && !game.Watching ? "Move to start" : string.Empty;
            }
        }

        private static void DrawDash(ArenaSim sim)
        {
            var bar = new Rect(28f, 100f, 160f, 8f);
            Color before = GUI.color;
            GUI.color = new Color(1f, 1f, 1f, 0.15f);
            GUI.DrawTexture(bar, Texture2D.whiteTexture);
            GUI.color = Palette.Runner;
            bar.width *= sim.DashCharge;
            GUI.DrawTexture(bar, Texture2D.whiteTexture);
            GUI.color = before;
        }

        private static GUIStyle Style(int size, FontStyle weight, TextAnchor anchor)
        {
            var style = new GUIStyle(GUI.skin.label)
            {
                fontSize = size,
                fontStyle = weight,
                alignment = anchor
            };
            style.normal.textColor = Color.white;
            return style;
        }
    }
}
