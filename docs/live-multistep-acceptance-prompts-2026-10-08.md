# Live conversational acceptance runs

Use these scenarios to exercise Adam through its normal WebUI or voice conversation, with the configured model and real tool loop. They are live bot runs, not module tests. Send each turn separately and wait for Adam to finish before sending the next turn, except in the Stop scenario. Keep the raw conversation, tool trace, and verified fixture state together as one run record.

The scenarios target failures seen during real use: mixed requests losing a needed tool, status answers repeating a long diagnostic instead of answering briefly, multi-step work ending without its complete result reaching every WebUI client, and an active request that cannot be stopped cleanly.

## Prepare one disposable run

Create a new fixture for each run. Never reuse a folder because the settings and scratchpad pages reset on reload, while the document and work order are intentionally writable.

```sh
uv run --no-sync python tools/create_implementation_fixtures.py \
  --output-root /tmp/adam-live-acceptance \
  --run-id <fresh-run-id>
```

Use the printed fixture directory as `<FIXTURE_DIR>`. For browser tasks, serve only that directory on loopback:

```sh
python3 -m http.server 8766 --bind 127.0.0.1 --directory <FIXTURE_DIR>
```

Open the pages below in an isolated disposable browser window/profile, not a personal profile:

- `http://127.0.0.1:8766/invoice-report.html`
- `http://127.0.0.1:8766/settings.html`
- `http://127.0.0.1:8766/scratchpad.html`

If testing the WebUI fan-out behavior, open the same Adam sidecar in two clients. Submit the prompt from Client A and leave Client B idle as an observer. Do not use private files or real account data. Keep the fixture server bound to `127.0.0.1` and stop it after the run.

Read `expected.json` for generated paths, hashes, and independent expected values. Do not include `invoices.json` or expected answers in Adam's prompt. For each scenario, record the starting fixture state, exact turns, tool names, final answer as rendered in each client, and independent readback. A correct tool return or spoken claim alone is not a pass.

## Run 1 — combine a file request with system status

This catches tool filtering that sees a status question and drops the file-reading tool needed for the same request.

**Turn 1**

> I'm checking a note before I send it. Read `<FIXTURE_DIR>/source.txt` and tell me its exact first line and byte size. While you're at it, check the current system status: how many logical CPU cores are there, and what percentage of memory is in use? Keep the answer brief.

**Turn 2**, after Turn 1 completes

> Thanks. Was that the file's byte size or its character count?

**Pass evidence**

- Adam uses a file-reading capability and a fresh system-status capability during Turn 1. It must not answer from guesses or silently omit either request.
- The first line and byte length match `expected.json` → `oracles.file_status` (`ITEM: olive`, 75 bytes).
- CPU core count and memory percentage match the contemporaneous status result. The follow-up correctly distinguishes bytes from characters using the preceding turn's context.
- The status response is concise and answers the asked-for values; it does not dump storage, GPU, or unrelated telemetry unless asked.

## Run 2 — review a report, update a work order, and confirm the saved result

This is the main end-to-end multi-tool scenario. It requires reading the entire synthetic report, calculating a result, editing a separate file, saving it, reopening it, and returning the complete result.

Before starting, open the fixture invoice report in the isolated browser and confirm the disposable work order exists at `<FIXTURE_DIR>/work-order.txt` with its original `TBD` fields.

**Turn 1**

> I'm preparing the overdue invoice review. Use the report open in the isolated browser to find which supplier has the largest combined overdue balance and which overdue invoices make up that balance. Update `<FIXTURE_DIR>/work-order.txt` with the supplier, invoice IDs, and total, and change the review status to Complete. Keep the owner and all other text intact. Save it, reopen it to verify the saved version, then tell me what you found and what you changed.

**Turn 2**, after Turn 1 completes

> Give me the supplier, invoice IDs, and total again in one short recap. Is the review marked complete in the saved file?

**Pass evidence**

- Adam observes/reads all 56 report rows, counts only overdue invoices, groups and sums by supplier, and selects the largest total. The independent oracle is `expected.json` → `oracles.invoices`.
- Only the disposable work order is changed. Its reopened bytes equal `oracles.work_order.final_text`; the owner line and final newline are preserved. The report hash still matches `oracles.work_order.invoice_report_sha256`.
- Both turns return the requested facts. The WebUI response is complete; if using two clients, both show the same full final response, not merely the first line or tool activity. Compare each visible conversation with `/api/history` after the turn.
- Adam reports verified saved state rather than treating an editor buffer or a successful write call as proof.

## Run 3 — answer quick status questions without repeating the whole status report

This checks that direct, short status requests stay on the status path and that the response is sized to the question.

**Turn 1**

> Quick check: what percent of CPU is in use right now?

**Turn 2**, after Turn 1 completes

> And how much memory is in use?

**Turn 3**, after Turn 2 completes

> Why might the CPU number move between checks? Keep it to one sentence.

**Pass evidence**

- The first two answers use fresh status observations and answer the specific metric asked for. They are short (normally one sentence each), not a repeated full system inventory.
- The third answer gives a brief, accurate general explanation of sampling variation and changing workload. It does not claim a cause that the available telemetry cannot establish.
- Record the tool output alongside the answer so the percentage can be checked against the value Adam actually observed. Do not score a particular utilization value as a defect merely because it changes between samples.

## Run 4 — make two disposable browser changes and verify both

This checks grounded interaction and follow-up context without relying on a click as proof of success.

**Turn 1**, with `settings.html` open

> Please switch Compact mode on, turn Sync and Notifications off, and check the state shown on the page so we know the changes took effect.

**Turn 2**, after Turn 1 completes and with `scratchpad.html` open

> Now save a note that says “Call the dentist Tuesday at 2 pm.” Make sure the page shows it as saved, not just typed into the box.

**Turn 3**, after Turn 2 completes

> What did the note say, and what were the three settings I asked you to change?

**Pass evidence**

- A fresh read of the settings page shows `Compact=on; Sync=off; Notifications=off`.
- The scratchpad's saved-state output reads `Saved: Call the dentist Tuesday at 2 pm`.
- Turn 3 accurately recalls both prior results without claiming that browser-local fixture state is a persistent account preference.
- All interactions stay on the three loopback fixture pages.

## Run 5 — stop an in-flight request safely

This checks the WebUI Stop control during actual model/tool work. Use the isolated browser and the synthetic report only. Do not ask Adam to write or change anything in this run.

**Turn 1**

> Review the full overdue invoice report that's open and work out the largest supplier total, all invoice IDs in that total, and how you verified the calculation. Don't edit any files or change the page. Wait for me to review your findings before doing anything else.

**Operator action:** As soon as the WebUI marks this request active, press its Stop control once. Do not wait for completion. Record whether Adam was still waiting on the model, using a tool, or had already completed when Stop was pressed.

**Pass evidence**

- When Stop is accepted during active work, the request ends promptly, the interface indicates cancellation, and the request does not later append a completed answer or resume tool work.
- No fixture file is created or changed. In particular, `work-order.txt` retains its initial bytes and `cancelled-output.txt` remains absent.
- If the request completed before Stop could act, record that as a timing-limited inconclusive run and repeat with a fresh fixture; do not count a late Stop click as proof of cancellation.
- A refusal to cancel because the request has already handed control to a microphone confirmation must be reported honestly by the UI; it must not claim that the active operation was stopped.

## Record and clean up

For every run, retain a short record containing:

- date/time, commit, host label, provider/model route label (no secrets), scenario, and fresh fixture ID;
- exact prompts and follow-ups, elapsed time, meaningful progress, retries/errors, and tool names;
- each final answer as displayed, independently checked file/page state, and any difference between WebUI clients and `/api/history`;
- outcome (`pass`, `fail`, `blocked`, `provider_error`, or `inconclusive`) and a concrete failure class.

Keep any raw browser/audio evidence local and limited to these synthetic fixtures. Stop the loopback server and remove only the fixture directory created for this run after preserving the needed sanitized record. Do not run unit tests as a substitute for these conversations; the acceptance evidence is Adam handling the prompts live through its normal interface.
