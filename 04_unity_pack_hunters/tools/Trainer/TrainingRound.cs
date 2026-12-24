using PackHunters.Core;

namespace PackHunters.Trainer;

/// <summary>One endlessly restarting arena that records experience for the learning sides.</summary>
public sealed class TrainingRound
{
    private readonly int _lane;
    private readonly PpoLearner _packLearner;
    private readonly PpoLearner _runnerLearner;
    private readonly Opponents _opponents;
    private readonly SeededRandom _random;
    private readonly ArenaSim _sim;
    private readonly float[][] _packBuffers;
    private readonly float[][] _runnerBuffers;
    private readonly float[][] _packValueBuffers;
    private readonly float[][] _runnerValueBuffers;
    private readonly float[] _logs = new float[Moves.Count];
    private readonly int[] _actions;
    private readonly float[] _standings;
    private readonly IRunnerBrain _scriptedRunner = new CarefulRunner();

    private Seat _packSeat;
    private Seat _runnerSeat;
    private Mlp _pack;
    private Mlp _runner;
    private IPackBrain _scriptedPack;

    public TrainingRound(int lane, PpoLearner pack, PpoLearner runner, Opponents opponents, ulong seed)
    {
        _lane = lane;
        _packLearner = pack;
        _runnerLearner = runner;
        _opponents = opponents;
        _random = new SeededRandom(seed);
        _sim = new ArenaSim(ArenaConfig.Default, _random.NextBits());
        _packBuffers = pack.Policy.CreateActivations();
        _runnerBuffers = runner.Policy.CreateActivations();
        _packValueBuffers = pack.Value.CreateActivations();
        _runnerValueBuffers = runner.Value.CreateActivations();
        _actions = new int[_sim.Hunters.Length];
        _standings = new float[_sim.Hunters.Length];
        Restart();
    }

    /// <summary>Plays a fixed number of decisions and fills this arena's lanes.</summary>
    public void Record(Experience packData, Experience runnerData)
    {
        for (int step = 0; step < packData.Steps; step++)
        {
            int runnerIndex = runnerData.Index(_lane, step);
            int runnerAction = ChooseRunnerAction(runnerData, runnerIndex);
            ChoosePackActions(packData, step);
            for (int i = 0; i < _standings.Length; i++)
            {
                _standings[i] = Rewards.HunterStanding(_sim, i);
            }

            float runnerStanding = Rewards.RunnerStanding(_sim);
            int relics = _sim.RelicsCollected;
            _sim.Step(runnerAction, _actions);
            relics = _sim.RelicsCollected - relics;
            bool ended = _sim.Outcome != Outcome.Running;
            float future = _sim.Outcome == Outcome.TimeUp ? Rewards.Discount : 0f;
            runnerData.Ended[runnerIndex] = ended;
            runnerData.Rewards[runnerIndex] = future * RunnerValue()
                + Rewards.ForRunner(_sim, runnerStanding, Rewards.RunnerStanding(_sim), relics);
            for (int i = 0; i < _actions.Length; i++)
            {
                int index = packData.Index(_lane * _actions.Length + i, step);
                packData.Ended[index] = ended;
                packData.Rewards[index] = future * PackValue(i)
                    + Rewards.ForHunter(_sim, _standings[i], Rewards.HunterStanding(_sim, i), relics);
            }

            if (ended)
            {
                Restart();
            }
        }

        runnerData.LastValues[_lane] = RunnerValue();
        for (int i = 0; i < _actions.Length; i++)
        {
            packData.LastValues[_lane * _actions.Length + i] = PackValue(i);
        }
    }

    private void Restart()
    {
        _sim.Reset(_random.NextBits());
        (_packSeat, _runnerSeat) = Opponents.DrawPairing(_random);
        _pack = _packSeat == Seat.Past ? _opponents.RandomPack(_random) : _packLearner.Policy;
        _runner = _runnerSeat == Seat.Past ? _opponents.RandomRunner(_random) : _runnerLearner.Policy;
        _scriptedPack = _packSeat switch
        {
            Seat.ScriptedA => new FlankingPack(),
            Seat.ScriptedB => new DirectChasePack(),
            _ => null,
        };
    }

    private int ChooseRunnerAction(Experience data, int index)
    {
        data.Learnable[index] = _runnerSeat == Seat.Learner;
        if (_runnerSeat == Seat.ScriptedA)
        {
            return _scriptedRunner.Decide(_sim);
        }

        Senses.ObserveAsRunner(_sim, _runnerBuffers[0]);
        return Sample(_runner, _runnerBuffers, _runnerLearner.Value, _runnerValueBuffers, data, index);
    }

    private void ChoosePackActions(Experience data, int step)
    {
        _scriptedPack?.Decide(_sim, _actions);
        for (int i = 0; i < _actions.Length; i++)
        {
            int index = data.Index(_lane * _actions.Length + i, step);
            data.Learnable[index] = _packSeat == Seat.Learner;
            if (_scriptedPack == null)
            {
                Senses.ObserveAsHunter(_sim, i, _packBuffers[0]);
                _actions[i] = Sample(_pack, _packBuffers, _packLearner.Value, _packValueBuffers, data, index);
            }
        }
    }

    private int Sample(
        Mlp policy, float[][] buffers, Mlp value, float[][] valueBuffers, Experience data, int index)
    {
        Probabilities.LogSoftmax(policy.Forward(buffers), _logs);
        int action = Probabilities.Sample(_logs, _random);
        if (data.Learnable[index])
        {
            buffers[0].CopyTo(data.Observations, index * data.Inputs);
            buffers[0].CopyTo(valueBuffers[0], 0);
            data.Values[index] = value.Forward(valueBuffers)[0];
            data.Actions[index] = action;
            data.LogProbabilities[index] = _logs[action];
        }

        return action;
    }

    private float RunnerValue()
    {
        Senses.ObserveAsRunner(_sim, _runnerValueBuffers[0]);
        return _runnerLearner.Value.Forward(_runnerValueBuffers)[0];
    }

    private float PackValue(int hunter)
    {
        Senses.ObserveAsHunter(_sim, hunter, _packValueBuffers[0]);
        return _packLearner.Value.Forward(_packValueBuffers)[0];
    }
}
