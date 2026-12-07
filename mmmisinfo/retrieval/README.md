# Online evidence retrieval

`serper.py` contains the Serper client and query-level disk cache. A cached query
can be replayed without an API key or another API request. Cache records include
the request, timestamp, HTTP status, and full response, but never the API key.

Run one text or image search from the repository root:

```bash
python3 -m mmmisinfo.retrieval.serper_smoke --query "Chrysler Building surpassed in height"
python3 -m mmmisinfo.retrieval.serper_smoke --endpoint images --query "Obama walking outdoors blue tie"
```

Set `SERPER_API_KEY` in the repository's ignored `.env`, in the environment, or
enter it at the prompt on a cache miss.
The default cache is `data/evidence/serper_smoke/`. This is a smoke tool, not a
benchmark-wide collector. It never launches a bulk retrieval run.

Offline tests:

```bash
python3 -m unittest mmmisinfo.retrieval.test_serper -v
```

## Caption-only MMFakeBench pilot

The pilot selects five samples per class with a fixed seed. Labels are used only
for stratification; each query is made from the caption alone. No image search or
model call is made. Inspect the selected queries without spending credits:

```bash
python3 -m mmmisinfo.retrieval.pilot --dry-run
```

Run or resume the pilot (20 queries maximum per invocation):

```bash
python3 -m mmmisinfo.retrieval.pilot --max-new-requests 20
```

Raw responses are cached under `data/evidence/serper_pilot/cache/`; the reusable
evidence manifest is `data/evidence/serper_pilot/evidence.jsonl`. A rerun reads
completed queries from disk and requests only missing ones. Use a smaller
`--max-new-requests` to cap a continuation run.

## Full 1,000-sample collection

Inspect the count before spending credits:

```bash
python3 -m mmmisinfo.retrieval.collect --all --dry-run
```

Collect in capped increments; repeat the same command to resume:

```bash
python3 -m mmmisinfo.retrieval.collect --all --max-new-requests 100
```

The full run reuses the pilot's query cache. Its separate output is
`data/evidence/serper_full/evidence.jsonl`. Each invocation makes at most the
specified number of new search requests, and an API error stops further calls.
The collected responses are raw search leads, not relevance-filtered proof.
