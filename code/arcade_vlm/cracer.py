from PIL import Image

from ._cracer.env import Config, CracerEnv


class Cracer:
    actions = (
        "coast", "left", "right", "accelerate", "brake",
        "left accelerate", "right accelerate", "left brake", "right brake",
    )
    instructions = (
        "You are playing Cracer. You control the red car with the white stripe "
        "near the bottom of the screen. The road scrolls toward you. GOAL shows "
        "the distance remaining in this stage. Keep driving through as many "
        "stages as possible. Reaching zero advances you to the next stage. The race ends "
        "if FUEL or LIVES reaches zero.\n\n"

        "You start with three lives. Fuel drains over time. Touching an orange "
        "can with a dark cap restores up to 38 fuel points. Crashing into another "
        "vehicle costs one life and 18 fuel points and slows your car. Black "
        "potholes and brown speed bumps also reduce fuel and speed.\n\n"

        "The car moves forward automatically. Each command replaces the previous "
        "one and lasts one simulation frame. Left and right steer sideways. "
        "Accelerate increases speed. Brake reduces speed. Coast releases all "
        "controls. Without acceleration or braking, speed tends toward the "
        "displayed LIMIT. A two-word command applies both controls together.\n\n"

        "The images show consecutive frames, oldest to newest. The opening "
        "frame is repeated until there is enough history. Choose the action "
        "for the newest frame. Reply with exactly one command from this list: "
        + ", ".join(actions) + "."
    )

    def __init__(self, seed: int):
        self.sim = CracerEnv(seed=seed)

    def frame(self) -> Image.Image:
        pixels = self.sim.render(mode="rgb_array")
        return Image.fromarray(pixels).resize((576, 432), Image.Resampling.LANCZOS)

    def step(self, reply: str) -> bool:
        command = reply.strip().lower()
        valid = command in self.actions
        action = self.actions.index(command) if valid else 0
        self.sim.step(action)
        return valid

    @property
    def outcome(self) -> str | None:
        if self.sim.game_mode == "game_over":
            return "lost"
        return None

    @property
    def stages_cleared(self) -> int:
        # The engine increments stage after the stage-clear animation.
        return self.sim.stage - 1 + int(self.sim.game_mode == "stage_clear")

    def score(self) -> float:
        progress = 1.0 - self.sim.distance_remaining / self.sim._current_stage_distance()
        lives = self.sim.lives / Config.starting_lives
        return progress * (0.65 + 0.35 * lives)
