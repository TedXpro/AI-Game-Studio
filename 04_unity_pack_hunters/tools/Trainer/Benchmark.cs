using PackHunters.Core;

namespace PackHunters.Trainer;

/// <summary>Result of one pairing in the comparison table.</summary>
public sealed record BenchmarkRow(
    string Pack, string Runner, int Rounds, float CatchRate, float Low, float High,
    float CatchSeconds, float Relics, float EscapeRate, float SurroundDegrees);

/// <summary>Lets several packs hunt several runners in the same arenas.</summary>
public static class Benchmark
{
    /// <summary>First arena of the final comparison; no training or check uses these.</summary>
    public const ulong FirstSeed = 9_000_000;

    /// <summary>Plays every pack against every runner and prints the results.</summary>
    /// <param name="packs">Names of hand-written packs or policy files.</param>
    /// <param name="runners">Names of hand-written runners or policy files.</param>
    /// <param name="rounds">Arenas per pairing.</param>
    /// <param name="firstSeed">Seed of the first arena.</param>
    /// <param name="options">Number of threads to use.</param>
    public static List<BenchmarkRow> Run(
        string[] packs, string[] runners, int rounds, ulong firstSeed, ParallelOptions options)
    {
        var rows = new List<BenchmarkRow>();
        foreach (string pack in packs)
        {
            Func<IPackBrain> createPack = PackFactory(pack);
            foreach (string runner in runners)
            {
                MatchReport report = Match.Play(
                    createPack, RunnerFactory(runner), firstSeed, rounds, options);
                (float low, float high) = WilsonInterval(report.CatchRate, rounds);
                rows.Add(new BenchmarkRow(
                    Label(pack), Label(runner), rounds, report.CatchRate, low, high,
                    report.CatchSeconds, report.Relics, report.EscapeRate, report.Surround));
                Console.WriteLine(
                    $"{Label(pack),-14} vs {Label(runner),-14} catches {report.CatchRate,5:P0} "
                    + $"({low:P1} to {high:P1}) in {report.CatchSeconds,4:0.0} s, runner gets "
                    + $"{report.Relics:0.0} relics and escapes {report.EscapeRate:P0}, "
                    + $"surrounded by {report.Surround:0} degrees");
            }
        }

        return rows;
    }

    /// <summary>
    /// Computes the 95 % range of the true rate. Unlike a simple plus-minus margin, it stays
    /// meaningful for rates close to 0 or 1.
    /// </summary>
    public static (float Low, float High) WilsonInterval(float rate, int count)
    {
        const float z = 1.96f;
        float scale = 1f + z * z / count;
        float center = (rate + z * z / (2f * count)) / scale;
        float reach = z / scale * MathF.Sqrt(rate * (1f - rate) / count + z * z / (4f * count * count));
        return (MathF.Max(0f, center - reach), MathF.Min(1f, center + reach));
    }

    /// <summary>Records one round per pack in the same arena.</summary>
    public static List<Route> RecordRoutes(string[] packs, ulong seed) =>
        packs.Select(pack => Routes.Record(Label(pack), PackFactory(pack)(), seed)).ToList();

    private static Func<IPackBrain> PackFactory(string name)
    {
        switch (name)
        {
            case "direct":
                return () => new DirectChasePack();
            case "flanking":
                return () => new FlankingPack();
            default:
                Mlp policy = PolicyFile.Load(File.ReadAllBytes(name), out _);
                return () => new TrainedPack(policy);
        }
    }

    private static Func<IRunnerBrain> RunnerFactory(string name)
    {
        if (name == "careful")
        {
            return () => new CarefulRunner();
        }

        if (name == "planning")
        {
            return () => new PlanningRunner();
        }

        Mlp policy = PolicyFile.Load(File.ReadAllBytes(name), out _);
        return () => new TrainedRunner(policy);
    }

    private static string Label(string name) => Path.GetFileNameWithoutExtension(name);
}
