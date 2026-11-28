import verifiers.v1 as vf
from verifiers.v1.utils.image import image_data_url

from .cracer import Cracer


MAX_DECISIONS = 40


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
        outcome = "decision_limit"

        try:
            async with agents.agent.interaction(task) as interaction:
                for _ in range(MAX_DECISIONS):
                    screen = vf.ImageUrlContentPart(
                        image_url=vf.ImageUrlSource(
                            url=image_data_url(game.frame())
                        )
                    )
                    message = vf.UserMessage(
                        content=[
                            screen,
                            vf.TextContentPart(text="Choose your next command."),
                        ]
                    )
                    reply = await interaction.turn([message])

                    if reply.terminated:
                        outcome = "agent_stopped"
                        break

                    valid = game.step(reply.last_reply)
                    decisions += 1
                    valid_commands += int(valid)

                    if game.outcome is not None:
                        outcome = game.outcome
                        break

            trace = interaction.trace
            trace.info.update(seed=task.data.seed, outcome=outcome)

            if trace.has_error:
                return

            trace.record_reward("stage_clear", float(outcome == "won"))
            trace.record_metric("driving_score", game.score())
            trace.record_metric("decisions", float(decisions))
            trace.record_metric(
                "valid_command_rate",
                valid_commands / decisions if decisions else 0.0,
            )
        finally:
            game.sim.close()