from collections import deque

import verifiers.v1 as vf
from verifiers.v1.utils.image import image_data_url

from .cracer import Cracer


FRAME_STACK_SIZE = 4


class RaceData(vf.TaskData):
    seed: int


class RaceTask(vf.Task[RaceData]):
    pass


class ArcadeTaskset(vf.Taskset[RaceTask, vf.TasksetConfig]):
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

        try:
            async with agents.agent.interaction(task) as interaction:
                frames = deque(maxlen=FRAME_STACK_SIZE)
                while (outcome := game.outcome) is None:
                    screen = vf.ImageUrlContentPart(
                        image_url=vf.ImageUrlSource(url=image_data_url(game.frame()))
                    )
                    if not frames:
                        frames.extend([screen] * (FRAME_STACK_SIZE - 1))
                    frames.append(screen)
                    message = vf.UserMessage(
                        content=[
                            *frames,
                            vf.TextContentPart(text=f"Choose the action for frame {decisions}."),
                        ]
                    )
                    reply = await interaction.turn([message])

                    if reply.terminated:
                        outcome = "agent_stopped"
                        break

                    valid = game.step(reply.last_reply)
                    decisions += 1
                    valid_commands += int(valid)

            trace = interaction.trace
            trace.info.update(seed=task.data.seed, outcome=outcome)

            if trace.has_error:
                return

            trace.record_reward("stage_clear", float(game.stages_cleared > 0))
            trace.record_metric("stages_cleared", float(game.stages_cleared))
            trace.record_metric("driving_score", game.score())
            trace.record_metric("decisions", float(decisions))
            trace.record_metric(
                "valid_command_rate",
                valid_commands / decisions if decisions else 0.0,
            )
        finally:
            game.sim.close()
