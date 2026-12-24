using System;

namespace PackHunters.Core
{
    /// <summary>Chooses the actions of the whole pack.</summary>
    public interface IPackBrain
    {
        void Decide(ArenaSim sim, Span<int> actions);
    }

    /// <summary>Chooses the action of the runner.</summary>
    public interface IRunnerBrain
    {
        int Decide(ArenaSim sim);
    }

    /// <summary>Pack controlled by one trained network that every hunter shares.</summary>
    public sealed class TrainedPack : IPackBrain
    {
        private readonly Mlp _policy;
        private readonly float[][] _activations;

        public TrainedPack(Mlp policy)
        {
            _policy = policy;
            _activations = policy.CreateActivations();
        }

        /// <summary>Lets every hunter pick the action its network scores highest.</summary>
        public void Decide(ArenaSim sim, Span<int> actions)
        {
            for (int i = 0; i < actions.Length; i++)
            {
                actions[i] = Choice.Best(ScoreMoves(sim, i));
            }
        }

        /// <summary>Returns how much one hunter's network likes each of the nine moves.</summary>
        /// <returns>Scores that are overwritten by the next call.</returns>
        public float[] ScoreMoves(ArenaSim sim, int hunter)
        {
            Senses.ObserveAsHunter(sim, hunter, _activations[0]);
            return _policy.Forward(_activations);
        }
    }

    /// <summary>Runner controlled by a trained network.</summary>
    public sealed class TrainedRunner : IRunnerBrain
    {
        private readonly Mlp _policy;
        private readonly float[][] _activations;

        public TrainedRunner(Mlp policy)
        {
            _policy = policy;
            _activations = policy.CreateActivations();
        }

        /// <summary>Picks the action the network scores highest.</summary>
        public int Decide(ArenaSim sim)
        {
            Senses.ObserveAsRunner(sim, _activations[0]);
            return Choice.Best(_policy.Forward(_activations));
        }
    }

    /// <summary>Picks actions from network scores.</summary>
    public static class Choice
    {
        /// <summary>Returns the index of the highest score.</summary>
        public static int Best(float[] scores)
        {
            int best = 0;
            for (int i = 1; i < scores.Length; i++)
            {
                if (scores[i] > scores[best])
                {
                    best = i;
                }
            }

            return best;
        }
    }
}
