from verifiers.v1.harnesses.null import NullHarness


class FrameStackHarness(NullHarness):
    """Keep the whole race in the trace and send only the current stack to inference."""

    async def resume(
        self, ctx, trace, runtime, endpoint, secret, mcp_urls, data, messages,
        tool_interception_url=None,
    ):
        return await self.launch(
            ctx, trace, runtime, endpoint, secret, mcp_urls,
            data.model_copy(update={"prompt": messages}),
            tool_interception_url=tool_interception_url,
        )
