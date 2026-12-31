# Report a failed turn in the final status and on the request wrapper

* Status: proposed
* Deciders: language-model-common maintainers, baileyai maintainers
* Ticket: BAI-696
* Date: 2026-12-31

## Context and Problem Statement

When a model call fails, `LangGraphToOpenAIConverter` writes an error message as
ordinary answer text and ends the stream like a finished turn. For the Responses
API the final event says `status: "completed"`. The caller of the library gets no
exception and no other sign. In `baileyai` such a turn is counted as `ok` and
stored as a normal answer.

## Decision Drivers

* Released clients read the conversation id and close the turn on
  `response.completed`. Public contract changes are additive only.
* The signal must cover both APIs, streamed and not, and must not require
  parsing the reply text.
* No exception text may leave the process: it can carry user or provider data.

## Considered Options

* A: Send `response.failed` in place of `response.completed`. Rejected: a client
  that waits for `response.completed` never sees the turn end.
* B: Add a top-level `error` to the last chunk. Rejected: the OpenAI Python SDK
  raises on it, which hides the message already written for the user.
* C: Keep every event, set the status inside `response.completed`, and record the
  failure on the per-request wrapper. Chosen.

## Decision Outcome

* `ChatRequestWrapper.turn_failure` is a `TurnFailure` (exception class name and
  an OpenAI error code) or `None`. The converter records it wherever it replaces
  the answer with an error message. A login prompt
  (`AuthorizationNeededException`) is not a failure.
* Responses API: `response.status` is `failed` and `response.error` holds the code
  and a fixed message, on `response.completed` and in the non-streamed body.
* Chat Completions: the wire format does not change, because it has no field for
  this. In-process callers read `turn_failure`.

### Consequences

* Good: a caller can tell a failed turn from a finished one without reading text.
* Good: a client that ignores `response.status` behaves as before.
* Bad: the event type `response.completed` carries `status: "failed"`, which
  differs from the OpenAI API, where the event would be `response.failed`.

## Confirmation

`tests/converters/test_converter_turn_failure.py`.
