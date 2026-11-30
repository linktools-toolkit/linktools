# SQLite Session / Checkpoint compatibility baseline

Writer: LinkTools merge commit [04cc976](https://github.com/linktools-toolkit/linktools/commit/04cc976dd59fa65fdb41841ea3440a2e5b333872) (PR #357).
Python 3.12.14, Pydantic AI 2.76.0, Pydantic AI Harness 0.76.0,
SQLAlchemy 2.0.51, aiosqlite 0.22.1.

The SDK wrote all three sessions and their data through its normal SQLite APIs,
using a local synthetic model and a synthetic side-effect-free tool. No
production data, credentials, or external model calls were used. The file is
standalone (no WAL/SHM required) and SQLite `PRAGMA integrity_check` returned
`ok`.

| Session | Frozen state | Future reader must |
| --- | --- | --- |
| `completed` | Completed turn with a checkpoint and assistant answer | Read the checkpoint and the exact committed assistant answer without invoking the model or tools |
| `checkpoint-crash` | Process exited after a tool return had been checkpointed; answer not committed | Resume the same turn, use the saved tool return, commit the answer, and release the session; never rerun the completed tool |
| `plain-crash` | Process exited before its first model reply with checkpoint disabled; the older writer omitted the policy field | Resume without checkpoint, commit the answer, and release the session |

SHA-256 of `session-checkpoint.sqlite`:
`568558fe7877b2130bcc142c80d9ba9d0a8e7db647e917668c695499849719a3`.

Run the repository test `tests/ai/test_sqlite_session_checkpoint_compatibility.py`.
It extracts the compressed DB and exercises the current reader.

The verifier always uses a temporary copy. For the two interrupted turns it
expires only the selected turn's old lease in that copy, so physical clock time
does not determine the result. Do not replace the frozen file with one written
by the candidate under test. To reproduce the shape independently, install the
pinned writer dependencies and the exact writer checkout, then run the three
`write` commands in the same order against a **new** file; the last two exit
intentionally with code 73. Generated IDs and timestamps will differ.

```sh
python tests/ai/_sqlite_compat_probe.py write regenerated.sqlite completed
python tests/ai/_sqlite_compat_probe.py write regenerated.sqlite checkpoint-crash  # expected exit 73
python tests/ai/_sqlite_compat_probe.py write regenerated.sqlite plain-crash       # expected exit 73
```
