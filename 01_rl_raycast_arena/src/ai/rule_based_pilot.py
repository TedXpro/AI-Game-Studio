"""Hand-written if/else pilot used as the non-learning baseline for the DQN agent."""

from __future__ import annotations

from dataclasses import dataclass
import math
import numpy as np
from numpy.typing import NDArray

from src.sim.entities import Action, ArenaConfig


@dataclass(frozen=True)
class PilotTuning:
    """Hand-tuned thresholds controlling how cautiously the rule-based pilot flies."""

    brake_distance: float = 100.0
    escape_distance: float = 60.0
    front_half_angle: float = 0.60
    aim_tolerance: float = 0.12


class RuleBasedPilot:
    """Flies towards the nearest core and steers away from whatever blocks the way.

    The pilot reads exactly the same observation vector as the DQN agent, so any score
    difference comes from decision making and not from extra information.
    """

    def __init__(self, config: ArenaConfig, tuning: PilotTuning | None = None) -> None:
        """Precomputes the body-frame angle of every LiDAR ray.

        Args:
            config: Arena configuration defining ray count and range.
            tuning: Optional threshold overrides.
        """
        self.config = config
        self.tuning = tuning if tuning is not None else PilotTuning()
        angles = np.arange(config.num_rays) * (2.0 * math.pi / config.num_rays)
        self._ray_angles = (angles + math.pi) % (2.0 * math.pi) - math.pi

    def select_action(self, observation: NDArray[np.float32]) -> int:
        """Chooses an action with three rules: escape, avoid, then chase.

        Args:
            observation: Flat egocentric observation produced by the arena.

        Returns:
            Integer action index.
        """
        distances = self._obstacle_distances(observation)
        nearest = int(np.argmin(distances))
        if distances[nearest] < self.tuning.escape_distance:
            return self._steer_away_from(float(self._ray_angles[nearest]))

        in_front = np.abs(self._ray_angles) <= self.tuning.front_half_angle
        if float(np.min(distances[in_front])) < self.tuning.brake_distance:
            return self._turn_to_clearer_side(distances)
        return self._steer_towards_core(observation)

    def _obstacle_distances(self, observation: NDArray[np.float32]) -> NDArray[np.float32]:
        """Recovers the distance in pixels to the nearest wall or mine along every ray."""
        rays = observation[: self.config.num_rays * 3].reshape(self.config.num_rays, 3)
        proximity = np.maximum(rays[:, 0], rays[:, 1])
        return (1.0 - proximity) * self.config.max_ray_range

    def _steer_away_from(self, danger_angle: float) -> int:
        """Accelerates when the danger is behind the drone, otherwise turns away from it."""
        if abs(danger_angle) > math.pi / 2.0:
            return int(Action.THRUST)
        return int(Action.TURN_LEFT if danger_angle >= 0.0 else Action.TURN_RIGHT)

    def _turn_to_clearer_side(self, distances: NDArray[np.float32]) -> int:
        """Turns in place towards the side with more average free space."""
        right = (self._ray_angles > 0.0) & (self._ray_angles < math.pi / 2.0)
        left = (self._ray_angles < 0.0) & (self._ray_angles > -math.pi / 2.0)
        clearer_right = float(np.mean(distances[right])) >= float(np.mean(distances[left]))
        return int(Action.TURN_RIGHT if clearer_right else Action.TURN_LEFT)

    def _steer_towards_core(self, observation: NDArray[np.float32]) -> int:
        """Thrusts towards the nearest core, turning while the nose is off target."""
        cos_bearing, sin_bearing = float(observation[-3]), float(observation[-2])
        bearing = math.atan2(sin_bearing, cos_bearing)
        if abs(bearing) <= self.tuning.aim_tolerance:
            return int(Action.THRUST)
        if abs(bearing) > math.pi / 2.0:
            return int(Action.TURN_RIGHT if bearing > 0.0 else Action.TURN_LEFT)
        return int(Action.THRUST_RIGHT if bearing > 0.0 else Action.THRUST_LEFT)
