using System.Text.Json;
using PackHunters.Core;
using PackHunters.Trainer;

int Number(string name, int fallback)
{
    int index = Array.IndexOf(args, name);
    return index >= 0 ? int.Parse(args[index + 1]) : fallback;
}

string Text(string name, string fallback)
{
    int index = Array.IndexOf(args, name);
    return index >= 0 ? args[index + 1] : fallback;
}

void Write(string name, object content) => File.WriteAllText(
    Path.Combine(Text("--out", "training"), name),
    JsonSerializer.Serialize(content, new JsonSerializerOptions { WriteIndented = true }));

var defaults = new TrainSettings();
if (args.Contains("--reference"))
{
    Mlp policy = PolicyFile.Load(File.ReadAllBytes(Text("--reference", "")), out _);
    File.WriteAllText(
        Text("--out", "pack_steps.json"), JsonSerializer.Serialize(ReferenceSteps.Record(policy, 150)));
    return;
}

TrainSettings settings = defaults with
{
    Iterations = Number("--iterations", defaults.Iterations),
    Threads = Number("--threads", defaults.Threads),
    Seed = (ulong)Number("--seed", (int)defaults.Seed),
};
string folder = Text("--out", "training");
if (args.Contains("--packs"))
{
    var options = new ParallelOptions { MaxDegreeOfParallelism = settings.Threads };
    List<BenchmarkRow> rows = Benchmark.Run(
        Text("--packs", "").Split(','), Text("--runners", "careful").Split(','),
        Number("--rounds", 500), (ulong)Number("--first", (int)Benchmark.FirstSeed), options);
    if (args.Contains("--out"))
    {
        Directory.CreateDirectory(folder);
        Write("benchmark.json", rows);
        List<Route> routes = Benchmark.RecordRoutes(
            Text("--packs", "").Split(','), (ulong)Number("--route", (int)Benchmark.FirstSeed));
        File.WriteAllText(Path.Combine(folder, "routes.json"), JsonSerializer.Serialize(routes));
    }

    return;
}

Directory.CreateDirectory(folder);
List<Progress> history = new SelfPlayTrainer(settings, folder).Run();
Write("training_history.json", history);
