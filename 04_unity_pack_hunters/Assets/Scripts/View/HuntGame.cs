using PackHunters.Core;
using UnityEngine;

namespace PackHunters.View
{
    /// <summary>Runs rounds: reads the player, lets the pack decide and moves time forward.</summary>
    public sealed class HuntGame : MonoBehaviour
    {
        public static readonly string[] StageNames =
        {
            "Untrained", "Novice", "Skilled", "Champion"
        };

        private const float SecondsBetweenWatchedRounds = 2.5f;
        private readonly ArenaConfig _config = ArenaConfig.Default;
        private readonly IRunnerBrain _computerRunner = new PlanningRunner();
        private TrainedPack[] _packs;
        private ArenaSim _sim;
        private ArenaView _arena;
        private Hud _hud;
        private Effects _effects;
        private int[] _actions;
        private Vec2[] _wishes;
        private Vec2 _computerWish;
        private bool _dashWanted;
        private ulong _seed;
        private float _secondsSinceEnd;

        /// <summary>Selected capability stage from 0 to 3.</summary>
        public int Stage { get; private set; } = 3;

        /// <summary>True until the player moves for the first time in a round.</summary>
        public bool Waiting { get; private set; }

        /// <summary>True while a hand-written runner replaces the player.</summary>
        public bool Watching { get; private set; }

        /// <summary>True while the lines that show the networks' preferences are visible.</summary>
        public bool ShowsThoughts { get; private set; } = true;

        /// <summary>Most relics collected against each stage since the game was started.</summary>
        public int[] Best { get; } = new int[StageNames.Length];

        public ArenaSim Sim => _sim;

        private void Awake()
        {
            Time.fixedDeltaTime = _config.TickSeconds;
            _packs = new TrainedPack[StageNames.Length];
            for (int i = 0; i < _packs.Length; i++)
            {
                _packs[i] = new TrainedPack(LoadPolicy($"Packs/pack_stage{i + 1}"));
            }

            _actions = new int[_config.HunterCount];
            _wishes = new Vec2[_config.HunterCount];
            _seed = (ulong)System.DateTime.Now.Ticks;
            _sim = new ArenaSim(_config, _seed);
            Transform cameraMount = Stagecraft.Build(transform, _config);
            _arena = new ArenaView(transform, _config);
            _effects = new Effects(gameObject, cameraMount);
            _hud = new Hud();
            StartRound(false);
        }

        private void Update()
        {
            for (int i = 0; i < StageNames.Length; i++)
            {
                if (Input.GetKeyDown(KeyCode.Alpha1 + i))
                {
                    Stage = i;
                    StartRound(false);
                }
            }

            if (Input.GetKeyDown(KeyCode.Tab))
            {
                Watching = !Watching;
                StartRound(false);
            }

            if (Input.GetKeyDown(KeyCode.T))
            {
                ShowsThoughts = !ShowsThoughts;
            }

            bool isOver = _sim.Outcome != Outcome.Running;
            _secondsSinceEnd = isOver ? _secondsSinceEnd + Time.unscaledDeltaTime : 0f;
            if (Input.GetKeyDown(KeyCode.R) || (isOver && Input.GetKeyDown(KeyCode.Return))
                || (Watching && _secondsSinceEnd > SecondsBetweenWatchedRounds))
            {
                StartRound(true);
            }

            _dashWanted |= Input.GetKeyDown(KeyCode.Space);
            _arena.Draw(_sim, (Time.time - Time.fixedTime) / Time.fixedDeltaTime, ShowsThoughts);
            _effects.Update(Time.unscaledDeltaTime);
        }

        private void FixedUpdate()
        {
            Vec2 wish = Watching ? _computerWish : PlayerWish();
            Waiting = Waiting && !Watching && wish.Length < 0.1f;
            if (Waiting || _sim.Outcome != Outcome.Running)
            {
                _dashWanted = false;
                _arena.Remember(_sim);
                return;
            }

            if (_sim.Ticks % _config.TicksPerDecision == 0)
            {
                Decide();
                wish = Watching ? _computerWish : wish;
            }

            int relics = _sim.RelicsCollected;
            bool wasDashing = _sim.IsDashing;
            _arena.Remember(_sim);
            _sim.Tick(wish, _wishes, _dashWanted);
            _dashWanted = false;
            React(relics, wasDashing);
        }

        private void OnGUI()
        {
            _hud.Draw(this);
        }

        private void Decide()
        {
            _packs[Stage].Decide(_sim, _actions);
            for (int i = 0; i < _actions.Length; i++)
            {
                _wishes[i] = Moves.Direction(_actions[i]);
                _arena.ShowThoughts(i, _packs[Stage].ScoreMoves(_sim, i));
            }

            _computerWish = Moves.Direction(_computerRunner.Decide(_sim));
        }

        private void React(int relicsBefore, bool wasDashing)
        {
            Vector3 place = Palette.ToWorld(_sim.Runner.Position, 0.6f);
            if (_sim.RelicsCollected > relicsBefore)
            {
                _effects.CollectRelic(place, _sim.RelicsCollected);
            }

            if (_sim.IsDashing && !wasDashing)
            {
                _effects.Dash(place);
            }

            if (_sim.Outcome == Outcome.Running)
            {
                return;
            }

            _effects.EndRound(place, _sim.Outcome == Outcome.Caught);
            if (!Watching)
            {
                Best[Stage] = Mathf.Max(Best[Stage], _sim.RelicsCollected);
            }
        }

        private void StartRound(bool newArena)
        {
            _seed += newArena ? 1UL : 0UL;
            _sim.Reset(_seed);
            _arena.Rebuild(_sim);
            _computerWish = Vec2.Zero;
            _dashWanted = false;
            _secondsSinceEnd = 0f;
            Waiting = true;
        }

        private static Vec2 PlayerWish() =>
            new Vec2(Input.GetAxisRaw("Horizontal"), Input.GetAxisRaw("Vertical")).ClampedToUnit();

        private static Mlp LoadPolicy(string path)
        {
            var file = Resources.Load<TextAsset>(path);
            if (file == null)
            {
                throw new System.IO.FileNotFoundException($"Missing file Assets/Resources/{path}.bytes");
            }

            return PolicyFile.Load(file.bytes, out _);
        }
    }
}
