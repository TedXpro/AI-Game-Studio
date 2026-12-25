using UnityEngine;

namespace PackHunters.View
{
    /// <summary>Starts the game in any scene, so the whole setup stays readable as code.</summary>
    public static class GameBootstrap
    {
        /// <summary>Creates the game object that runs everything else.</summary>
        [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
        public static void Launch()
        {
            new GameObject("Pack Hunters").AddComponent<HuntGame>();
        }
    }
}
