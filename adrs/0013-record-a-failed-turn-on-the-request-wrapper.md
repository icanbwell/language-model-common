# Record a failed turn on the request wrapper

* Status: proposed
* Deciders: language-model-common maintainers, baileyai maintainers
* Ticket: BAI-696
* Date: 2026-12-31

## Context and Problem Statement

When a model call fails, `LangGraphToOpenAIConverter` writes an error message as
ordinary answer text and ends the stream like a finished turn. The caller of the
library gets no exception and no other sign. In `baileyai` such a turn is counted
as `ok` and stored as a normal answer.

## Decision Drivers

* The service that hosts the library must be able to tell a failed turn from a
  finished one, for both APIs, streamed and not, without parsing the reply text.
* The user must still see the error message the converter wrote.
* No exception text may leave the process: it can carry user or provider data.

## Considered Options

* A: Send `response.failed` in place of `response.completed`. Rejected: a client
  that waits for `response.completed` never sees the turn end.
* B: Add a top-level `error` to the last chunk. Rejected: the OpenAI Python SDK
  raises on it, which hides the message already written for the user.
* C: Set `status: "failed"` and `error` on the response inside
  `response.completed`. Rejected: `langchain-openai` raises when `response.error`
  is set, which hides the message in the same way. It also changes the value of a
  public field, and no known client needs it.
* D: Record the failure on the per-request wrapper only. Chosen.

## Decision Outcome

`ChatRequestWrapper.turn_failure` is a `TurnFailure` (an exception class name) or
`None`. The converter records it wherever it replaces the answer with an error
message. A login prompt (`AuthorizationNeededException`) is not a failure. Nothing
sent to a client changes.

`call_agent_with_input` with `stream=False` does not record a failure, because it
raises an `HTTPException` and the caller already sees that. `Pipeline` builds its
non-streamed reply from the same stream, so there the failure is recorded.

### Consequences

* Good: the hosting service can count and store a failed turn as failed.
* Good: no client sees a different response.
* Bad: a client outside the process still cannot tell a failed turn from a
  finished one. That needs a public contract change with its own design review.

## Confirmation

`tests/converters/test_converter_turn_failure.py`.
