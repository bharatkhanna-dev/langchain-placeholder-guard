"""Run the retry middlewares and Turn Window together through ``create_agent``.

Skipped unless the sibling packages are importable.
"""

import pytest
from langchain.agents import create_agent
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import Field

from langchain_placeholder_guard import PlaceholderGuardMiddleware

empty_retry = pytest.importorskip("langchain_empty_response_retry")
turn_window = pytest.importorskip("langchain_turn_window")


class RecordingModel(GenericFakeChatModel):
    seen: list = Field(default_factory=list)

    def _generate(self, messages, *args, **kwargs):
        self.seen.append(list(messages))
        return super()._generate(messages, *args, **kwargs)


def test_retries_never_drop_the_original_question_from_the_window():
    model = RecordingModel(
        messages=iter(
            [
                AIMessage(content="Dear [Client Name], hello"),
                AIMessage(content=""),
                AIMessage(content="Dear Ann, hello"),
            ]
        ),
    )
    agent = create_agent(
        model=model,
        tools=[],
        middleware=[
            empty_retry.EmptyResponseRetryMiddleware(),
            PlaceholderGuardMiddleware(),
            # Innermost, so it sees the retry reminders added by the outer layers.
            turn_window.TurnWindowMiddleware(keep_last_turns=1),
        ],
    )
    out = agent.invoke({"messages": [HumanMessage("write a greeting")]})

    assert out["messages"][-1].content == "Dear Ann, hello"
    assert len(model.seen) == 3
    for call in model.seen:
        assert any(
            isinstance(m, HumanMessage) and m.content == "write a greeting" for m in call
        ), "original user question was dropped from a retry call"
