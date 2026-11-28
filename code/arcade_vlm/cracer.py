from PIL import Image

from ._cracer.env import Config, CracerEnv


class Cracer:
    actions = (
        "coast", "left", "right", "accelerate", "brake",
        "left accelerate", "right accelerate", "left brake", "right brake",
    )
    frames_per_action = 32
    # instructions = (
    #     "Drive the striped red car to the end of this stage. Avoid traffic and road hazards, "
    #     "collect orange fuel, and preserve lives. Each command holds the controls for about "
    #     "half a second. Reply with exactly one command: " + ", ".join(actions) + "."
    # )
    # instructions = (
    #     "Drive the striped red car to the end of this stage. Avoid traffic and road hazards, "
    #     "collect orange fuel, and preserve lives. Each command holds the controls for about "
    #     "half a second. Each command replaces all previous controls. To keep accelerating "
    #     "while steering, choose left accelerate or right accelerate. "
    #     "Reply with exactly one command: " + ", ".join(actions) + "."
    # )
    instructions = (
        "Drive the striped red car to the end of this stage. Avoid traffic and road hazards, "
        "collect orange fuel, and preserve lives. Each command holds the controls for about "
        "half a second. Each command replaces all previous controls. To keep accelerating "
        "while steering, choose left accelerate or right accelerate. "
        "Watch the FUEL bar at the top left. If it reaches zero, the race ends "
        "even if you have lives left. The small orange can with a dark cap refills "
        "your tank when your car touches it. When fuel is low and you see a can "
        "ahead, steer toward it early. Once your car is lined up with the can, "
        "use accelerate to hold that line and drive through it. "
        "Reply with exactly one command: " + ", ".join(actions) + "."
    )

    def __init__(self, seed: int):
        self.sim = CracerEnv(seed=seed)
        # Start once the first traffic is visible. Each group member sees the same opening.
        for _ in range(120):
            self.sim.step(0)
        self.start_distance = self.sim.distance_remaining

    def frame(self) -> Image.Image:
        pixels = self.sim.render(mode="rgb_array")
        return Image.fromarray(pixels).resize((576, 432), Image.Resampling.LANCZOS)

    def step(self, reply: str) -> bool:
        command = reply.strip().lower()
        valid = command in self.actions
        action = self.actions.index(command) if valid else 0
        for _ in range(self.frames_per_action):
            self.sim.step(action)
            if self.outcome:
                break
        return valid

    @property
    def outcome(self) -> str | None:
        if self.sim.game_mode == "game_over":
            return "lost"
        if self.sim.game_mode == "stage_clear":
            return "won"
        return None

    def score(self) -> float:
        progress = 1.0 - self.sim.distance_remaining / self.start_distance
        lives = self.sim.lives / Config.starting_lives
        return progress * (0.65 + 0.35 * lives)
