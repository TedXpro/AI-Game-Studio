using System.Diagnostics;
using PackHunters.Core;

namespace PackHunters.Trainer;

/// <summary>Size and length of a training run.</summary>
public sealed record TrainSettings(
    int Iterations = 600,
    int Arenas = 256,
    int Steps = 64,
    int Hidden = 64,
    int CheckEvery = 20,
    int CheckRounds = 200,
    int Threads = 4,
    ulong Seed = 7);

/// <summary>Results of one check during training.</summary>
public sealed record Progress(
    int Iteration, double Minutes, long Decisions, float CatchRate, float CatchSeconds,
    float RunnerRelics, float RunnerCaught, float PackEntropy, float RunnerEntropy);

/// <summary>Trains the pack and the runner against each other.</summary>
public sealed class SelfPlayTrainer
{
    private const ulong CheckSeed = 500_000;
    private const float Smoothing = 0.95f;

    private readonly TrainSettings _settings;
    private readonly string _folder;
    private readonly ParallelOptions _options;
    private readonly PpoLearner _pack;
    private readonly PpoLearner _runner;
    private readonly Opponents _opponents = new();
    private readonly TrainingRound[] _rounds;
    private readonly Experience _packData;
    private readonly Experience _runnerData;

    public SelfPlayTrainer(TrainSettings settings, string folder)
    {
        _settings = settings;
        _folder = folder;
        _options = new ParallelOptions { MaxDegreeOfParallelism = settings.Threads };
        ArenaConfig arena = ArenaConfig.Default;
        int packInputs = Senses.HunterSize(arena);
        int runnerInputs = Senses.RunnerSize(arena);
        _pack = new PpoLearner(packInputs, settings.Hidden, new PpoSettings(), settings.Seed);
        _runner = new PpoLearner(runnerInputs, settings.Hidden, new PpoSettings(), settings.Seed + 1);
        _opponents.Remember(_pack.Policy, _runner.Policy);
        _rounds = Enumerable.Range(0, settings.Arenas)
            .Select(i => new TrainingRound(i, _pack, _runner, _opponents, settings.Seed * 1000 + (ulong)i))
            .ToArray();
        _packData = new Experience(settings.Arenas * arena.HunterCount, settings.Steps, packInputs);
        _runnerData = new Experience(settings.Arenas, settings.Steps, runnerInputs);
    }

    /// <summary>Runs the training and saves both policies at every check.</summary>
    public List<Progress> Run()
    {
        var clock = Stopwatch.StartNew();
        var history = new List<Progress> { Check(0, clock, default, default) };
        for (int iteration = 1; iteration <= _settings.Iterations; iteration++)
        {
            Parallel.ForEach(_rounds, _options, round => round.Record(_packData, _runnerData));
            float done = (float)iteration / _settings.Iterations;
            LearningReport pack = Learn(_pack, _packData, done);
            LearningReport runner = Learn(_runner, _runnerData, done);
            if (iteration % _settings.CheckEvery == 0)
            {
                _opponents.Remember(_pack.Policy, _runner.Policy);
                history.Add(Check(iteration, clock, pack, runner));
            }
        }

        return history;
    }

    private LearningReport Learn(PpoLearner learner, Experience data, float done)
    {
        data.ComputeAdvantages(Rewards.Discount, Smoothing);
        return learner.Update(data, done, _options);
    }

    private Progress Check(int iteration, Stopwatch clock, LearningReport pack, LearningReport runner)
    {
        PolicyFile.Save(Path.Combine(_folder, $"pack_{iteration:0000}.bytes"), _pack.Policy, iteration);
        PolicyFile.Save(Path.Combine(_folder, $"runner_{iteration:0000}.bytes"), _runner.Policy, iteration);
        MatchReport hunt = Match.Play(
            () => new TrainedPack(_pack.Policy), () => new CarefulRunner(),
            CheckSeed, _settings.CheckRounds, _options);
        MatchReport escape = Match.Play(
            () => new FlankingPack(), () => new TrainedRunner(_runner.Policy),
            CheckSeed, _settings.CheckRounds, _options);
        long decisions = (long)iteration * _settings.Arenas * _settings.Steps;
        var progress = new Progress(
            iteration, clock.Elapsed.TotalMinutes, decisions, hunt.CatchRate, hunt.CatchSeconds,
            escape.Relics, escape.CatchRate, pack.Entropy, runner.Entropy);
        Console.WriteLine(
            $"{iteration,5} | {progress.Minutes,5:0.0} min | pack catches {hunt.CatchRate,4:P0} in "
            + $"{hunt.CatchSeconds,4:0.0} s | runner {escape.Relics,4:0.0} relics, caught "
            + $"{escape.CatchRate,4:P0} | entropy {pack.Entropy:0.00} {runner.Entropy:0.00}");
        return progress;
    }
}
