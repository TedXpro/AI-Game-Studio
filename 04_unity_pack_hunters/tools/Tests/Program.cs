using PackHunters.Tests;

string root = args.Length > 0 ? args[0] : Directory.GetCurrentDirectory();
var checks = new (string Name, Action Run)[]
{
    ("Standards: file length, no inline comments, no Unity code in the core", () => StandardsChecks.Run(root)),
    ("Arena: the same seed gives the same round", ArenaChecks.SameSeedSameRound),
    ("Arena: nobody leaves the arena or enters a pillar", ArenaChecks.EveryoneStaysInside),
    ("Arena: relics, catches and the time limit end rounds correctly", ArenaChecks.RoundsEndCorrectly),
    ("Arena: the dash is short, fast and has to recharge", ArenaChecks.DashRecharges),
    ("Arena: surrounding is measured correctly", ArenaChecks.SurroundingIsMeasured),
    ("Senses: observations fill their buffers and stay in range", ArenaChecks.ObservationsAreScaled),
    ("Learning: gradients match numerical derivatives", LearningChecks.GradientsAreCorrect),
    ("Learning: advantages match a hand-computed example", LearningChecks.AdvantagesAreCorrect),
    ("Results: confidence intervals match published values", LearningChecks.IntervalsAreCorrect),
    ("Learning: policies survive saving and loading", LearningChecks.PoliciesCanBeStored),
    ("Learning: a short training run improves the pack", LearningChecks.TrainingImprovesThePack),
};

int failures = 0;
foreach ((string name, Action run) in checks)
{
    try
    {
        run();
        Console.WriteLine($" [PASS] {name}");
    }
    catch (Exception error)
    {
        failures++;
        Console.WriteLine($" [FAIL] {name}: {error.Message}");
    }
}

Console.WriteLine(failures == 0 ? "All checks passed" : $"{failures} checks failed");
return failures == 0 ? 0 : 1;
