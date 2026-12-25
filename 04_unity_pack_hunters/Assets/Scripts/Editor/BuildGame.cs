using UnityEditor;
using UnityEditor.Build.Reporting;
using UnityEditor.SceneManagement;

namespace PackHunters.Editor
{
    /// <summary>Builds the Windows game from the menu or from the command line.</summary>
    public static class BuildGame
    {
        private const string ScenePath = "Assets/Scenes/Arena.unity";
        private const string Target = "Build/PackHunters.exe";

        /// <summary>Creates the empty start scene if needed and builds the game.</summary>
        [MenuItem("Pack Hunters/Build for Windows")]
        public static void Windows()
        {
            if (!System.IO.File.Exists(ScenePath))
            {
                System.IO.Directory.CreateDirectory("Assets/Scenes");
                EditorSceneManager.SaveScene(
                    EditorSceneManager.NewScene(NewSceneSetup.EmptyScene, NewSceneMode.Single), ScenePath);
            }

            BuildReport report = BuildPipeline.BuildPlayer(
                new[] { ScenePath }, Target, BuildTarget.StandaloneWindows64, BuildOptions.None);
            if (report.summary.result != BuildResult.Succeeded)
            {
                throw new System.InvalidOperationException($"The build failed: {report.summary.result}");
            }
        }
    }
}
