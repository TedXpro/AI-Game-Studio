using PackHunters.Core;

namespace PackHunters.Trainer;

/// <summary>Who controls a side during one training round.</summary>
public enum Seat
{
    Learner,
    Past,
    ScriptedA,
    ScriptedB
}

/// <summary>Earlier versions of both sides, kept so that old tricks are not forgotten.</summary>
public sealed class Opponents
{
    private const int MaxPast = 20;

    private readonly List<Mlp> _packs = [];
    private readonly List<Mlp> _runners = [];

    /// <summary>Stores a copy of the current policies.</summary>
    public void Remember(Mlp pack, Mlp runner)
    {
        _packs.Add(Copy(pack));
        _runners.Add(Copy(runner));
        if (_packs.Count > MaxPast)
        {
            _packs.RemoveAt(1);
            _runners.RemoveAt(1);
        }
    }

    public Mlp RandomPack(SeededRandom random) => _packs[random.NextInt(_packs.Count)];

    public Mlp RandomRunner(SeededRandom random) => _runners[random.NextInt(_runners.Count)];

    /// <summary>Draws the pairing of the next round; at least one side is always learning.</summary>
    public static (Seat Pack, Seat Runner) DrawPairing(SeededRandom random) =>
        random.NextFloat() switch
        {
            < 0.40f => (Seat.Learner, Seat.Learner),
            < 0.55f => (Seat.Learner, Seat.ScriptedA),
            < 0.70f => (Seat.Learner, Seat.Past),
            < 0.80f => (Seat.Past, Seat.Learner),
            < 0.95f => (Seat.ScriptedA, Seat.Learner),
            _ => (Seat.ScriptedB, Seat.Learner),
        };

    /// <summary>Copies a network.</summary>
    public static Mlp Copy(Mlp network)
    {
        var copy = new Mlp(network.Sizes);
        network.Weights.CopyTo(copy.Weights, 0);
        return copy;
    }
}
