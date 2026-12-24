namespace PackHunters.Core
{
    /// <summary>Sizes, speeds and rules of the arena. Distances are in metres, times in seconds.</summary>
    public sealed class ArenaConfig
    {
        public static readonly ArenaConfig Default = new ArenaConfig();

        public float Width { get; init; } = 38f;
        public float Height { get; init; } = 24f;
        public int HunterCount { get; init; } = 3;
        public int PillarCount { get; init; } = 6;
        public int RelicCount { get; init; } = 2;
        public int RelicsToWin { get; init; } = 10;
        public float BodyRadius { get; init; } = 0.45f;
        public float RelicRadius { get; init; } = 0.5f;
        public float RunnerSpeed { get; init; } = 6f;
        public float HunterSpeed { get; init; } = 4.6f;
        public float DashSpeed { get; init; } = 15f;
        public float DashSeconds { get; init; } = 0.16f;
        public float DashPauseSeconds { get; init; } = 2.5f;
        public float Responsiveness { get; init; } = 9f;
        public float SpawnDistance { get; init; } = 9f;
        public float TickSeconds { get; init; } = 0.02f;
        public int TicksPerDecision { get; init; } = 5;
        public int MaxDecisions { get; init; } = 600;
    }
}
