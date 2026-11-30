# Confirmed Task execution failures

A failure code describes why an execution failed. It does not by itself say
whether the execution's terminal state was durably confirmed.

`TaskNodeRunError` accepts an optional `terminal_status`, restricted to the
`ExecutionStatus.FAILED` and `ExecutionStatus.CANCELLED` enum values. A Task
runner supplies it only after successfully reading an authoritative terminal
result or receiving a confirmed terminal commit result. The default `None`
preserves the existing treatment of uncertain execution/readback outcomes.

The scheduler uses confirmed terminal status to settle a node, even if the
execution failed with a code also used for temporary storage uncertainty or
concurrent settlement. It preserves the original error code and details.
A confirmed cancelled execution settles as cancelled rather than failed.

This evidence exists only in memory. Recovery reconstructs it from the original
execution result, including records created before this parameter existed.
No schema migration or durable format change is required. An unavailable
confirmation read remains unconfirmed and continues through recovery. Task
retry limits and non-replay-safe external-effect recovery are unchanged;
confirming a failed execution does not rerun its body.

## Finding a reported failure

`safe_details` is optional. New `INTERNAL_ERROR` and
`STORAGE_COMMIT_UNKNOWN` exceptions must carry either a nonblank message or
nonempty safe details. Prefer safe details when the information also needs to
reach API clients; an exception message is not part of the public error response.
The rule does not change decoding or storage formats.

Start with the error code and the structured `safe_details`. `phase` (or
`recovery_stage` for session recovery) says where the error arose; `reason`
names the failed condition when the owner knows it. Use an empty mapping for
expected rejections that intentionally disclose no more detail, not as a
substitute for a known cause. Do not infer durable outcomes from a timeout.

For a Web failure, search server logs for the response's `operation_id`.
When a domain already owns that ID, the Web error log also records the
server-generated `correlation_id`; use it to join lower-level SQL failure
logs from the same request. Look for SQL phase and outcome before interpreting
the driver code. An unavailable readback is not proof that the original write
did not commit. A `cause_digest` groups a class of failures; it is not a request
correlation identifier. The logs do not need original SQL, prompts, filesystem
paths or driver messages to identify these failures.
