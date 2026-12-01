import verifiers.v1 as vf
from pydantic import NonPositiveInt, PositiveInt, field_validator
from verifiers.v1.utils.image import image_data_url

from .cracer import Cracer


class ArcadeConfig(vf.TasksetConfig):
    frames_per_command: PositiveInt = 1
    frame_offsets: list[NonPositiveInt] = [-3, -2, -1, 0]

    @field_validator("frame_offsets")
    @classmethod
    def validate_offsets(cls, offsets):
        if not offsets or offsets[-1] != 0 or offsets != sorted(set(offsets)):
            raise ValueError("frame_offsets must be strictly increasing and end at 0")
        return offsets


class RaceData(vf.TaskData):
    seed: int


class RaceTask(vf.Task[RaceData]):
    pass


class ArcadeTaskset(vf.Taskset[RaceTask, ArcadeConfig]):
    def load(self):
        for seed in range(1000, 1020):
            yield RaceTask(
                RaceData(
                    name=f"cracer-stage1-{seed}",
                    seed=seed,
                    system_prompt=Cracer.instructions,
                    prompt=None,  # The environment supplies the opening screenshot.
                ),
                self.config.task,
            )


class ArcadeEnv(vf.SingleAgentEnv):
    async def run(self, task, agents):
        game = Cracer(seed=task.data.seed)
        decisions = 0
        valid_commands = 0
        ticks = 0
        hold = self.taskset.config.frames_per_command
        offsets = self.taskset.config.frame_offsets
        # Decisions are at ticks 0, hold, 2*hold, ... . Render only frames
        # that can appear in a decision's observation.
        capture_phases = {offset % hold for offset in offsets}
        screens = {}
        command = ""

        try:
            async with agents.agent.interaction(task) as interaction:
                while (outcome := game.outcome) is None:
                    phase = ticks % hold
                    screens.pop(ticks + offsets[0] - 1, None)
                    if phase in capture_phases:
                        screens[ticks] = vf.ImageUrlContentPart(
                            image_url=vf.ImageUrlSource(url=image_data_url(game.frame()))
                        )
                    if phase == 0:
                        samples = [ticks + offset for offset in offsets if ticks + offset >= 0]
                        frame_numbers = ", ".join(str(t + 1) for t in samples)
                        message = vf.UserMessage(content=[
                            *(screens[t] for t in samples),
                            vf.TextContentPart(text=(
                                f"Frames shown, oldest first: {frame_numbers}. "
                                f"Choose one command to hold for the next {hold} simulation ticks."
                            )),
                        ])
                        reply = await interaction.turn([message])
                        if reply.terminated:
                            outcome = "agent_stopped"
                            break
                        command = reply.last_reply
                        decisions += 1

                    valid = game.step(command)
                    if phase == 0:
                        valid_commands += int(valid)
                    ticks += 1

            trace = interaction.trace
            trace.info.update(seed=task.data.seed, outcome=outcome)

            if trace.has_error:
                return

            trace.record_reward("stage_clear", float(game.stages_cleared > 0))
            trace.record_metric("stages_cleared", float(game.stages_cleared))
            trace.record_metric("driving_score", game.score())
            trace.record_metric("decisions", float(decisions))
            trace.record_metric("simulation_ticks", float(ticks))
            trace.record_metric(
                "valid_command_rate",
                valid_commands / decisions if decisions else 0.0,
            )
        finally:
            game.sim.close()
