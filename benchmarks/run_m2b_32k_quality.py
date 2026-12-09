#!/usr/bin/env python3
"""WP-0.3 / Gate G2b: 32k RULER + NoLiMa + multi-hop quality screening and 3-rep baselines.

Stdlib only. Deterministic (seed 42). Every prompt, command line, raw stdout/stderr and parsed
result is written under ``runs/m2b-quality/`` (git-ignored) so the report can be regenerated.

Stages (run in this order; every stage is resumable and skips work whose result JSON exists):

  build       generate the three ~32k-token haystacks (A: RULER multi-key, B: NoLiMa, C: multi-hop),
              the 4k cross-check prompt, and manifest.json (token counts, needle token depths,
              snapshot-boundary tokenization check, SHA-256 of every prompt file)
  quality     per suite: prefill the haystack prefix once with tritfabric (--snapshot-save), then
              answer every query from the snapshot (--snapshot-load + appended question)
  decode32k   B=1 decode throughput from each 32k snapshot (64 tokens, --no-stop, 6 threads)
  crosscheck  4k RULER prompt, full prefill + greedy answer on llama.cpp AND tritfabric, text compared
  baseline    3 reps (alternating order) of llama.cpp vs tritfabric at short / ctx4k / ctx8k, n=64
  report      print the markdown tables used in reports/m2b-32k-quality-g2b.md
  compare     WP-3.2: per-item pairing of this --out run against --ref (default: the M2b host run)

WP-3.2 (Gate G5 on the live FPGA 1768): ``--out runs/m5-prefill/quality`` writes a separate result tree
(the prompts / manifest of the M2b build are copied, never regenerated), ``--tf-exe`` picks the binary,
``--tf-extra "--fpga --fpga-images DIR ..."`` is appended to every tritfabric command, ``--tf-threads N``
sets the decode threads (prefill stays 12). ``compare --ref runs/m2b-quality`` prints the paired table.

Pre-registered protocol (fixed before any 32k run):
  * Chat framing = the GGUF's own Jinja template rendered by hand (system turn, user turn,
    assistant turn opened with ``<think>``), reasoning effort ``low``, greedy decoding,
    max 1536 generated tokens, stop at EOG. The model is asked to end with ``ANSWER: ...``.
  * Score = exact (case-insensitive for names) target string inside the LAST ``ANSWER:`` line.
    No ``ANSWER:`` line => FAIL (format), even if the target appears in the thinking text.
  * Gate G2b quality clause PASS iff RULER >= 6/7 items AND NoLiMa >= 2/3 AND multi-hop 1/1
    (both custodian and code), with no incoherent / degenerate output in any suite.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import random
import re
import statistics
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "m2b-quality"
M2B_OUT = OUT           # the M2b build (prompts, manifest, host results)
TF_EXTRA: list[str] = []  # WP-3.2: extra tritfabric arguments (e.g. --fpga --fpga-images DIR)
TF_THREADS = "6"        # decode threads of the quality / decode32k runs
MODEL = ROOT / "models" / "qwen4-ternary" / "AitherZeal-35B-v2-PTQ1_0-MoTE.gguf"
TF_EXE = ROOT / "host" / "build" / "pgo-use" / "tritfabric.exe"
LLAMA_BIN = Path(r"E:\Projects\llama.cpp\build-tf-qsa\bin")
LLAMA_COMMIT = "104431274"
SEED = 42

N_CTX_32K = 36864          # ~32.5k prompt + 1536 generated tokens + slack (multiple of 4)
N_GEN_QUALITY = 1536
EFFORT = "low"
TARGET_HAYSTACK_TOKENS = 32300   # haystack only; the chat wrapper + question add ~60-150 tokens
TARGET_XCHECK_TOKENS = 4000

# ------------------------------------------------------------------------------------------------
# Haystack generator: varied technical prose with unique section ids (no repeated blocks).
# ------------------------------------------------------------------------------------------------

DOMAINS = {
    "storage": {
        "titles": ["Write-ahead log compaction", "Replica placement policy", "Tiered object storage",
                   "Integrity scrubbing schedule", "Erasure coding rollout", "Snapshot retention rules"],
        "comps": ["the compaction worker", "the placement planner", "the scrubber daemon", "the segment index",
                  "the erasure encoder", "the metadata journal", "the cold-tier uploader", "the block allocator"],
        "sents": [
            "During the last review, {comp} sustained {n2} MB/s of sequential writes while keeping p99 latency near {ms} ms.",
            "The team observed that {comp} rewrites roughly {pct}% of segments each night, which inflates write amplification.",
            "To reduce tail latency, {comp} now batches up to {n} fsync calls before acknowledging a client.",
            "A misconfigured quota once let {comp} fill a volume to {pct}% before the alarm fired, so the threshold was lowered.",
            "Operators prefer placing replicas across at least {n} failure domains, even when that costs {pct}% more network traffic.",
            "Version {ver} of {comp} introduced incremental manifests, cutting restart time from {n2} seconds to {n} seconds.",
            "Background verification reads every block once per {n}-day cycle and reports mismatches to {team}.",
            "The cold tier compresses data with a dictionary trained on {n2} sample objects, saving about {pct}% of capacity.",
            "When a disk is drained, {comp} throttles itself to {n} concurrent streams to protect foreground traffic.",
        ]},
    "networking": {
        "titles": ["Congestion control tuning", "Edge proxy migration", "Service mesh retries",
                   "Packet loss investigation", "DNS cache behaviour", "Load balancer health checks"],
        "comps": ["the edge proxy", "the retry budget", "the health checker", "the resolver cache",
                  "the congestion controller", "the connection pool", "the TLS terminator", "the route reflector"],
        "sents": [
            "Measurements showed {comp} adding {ms} ms of median latency under a load of {n2} requests per second.",
            "After the change, {comp} keeps at most {n} idle connections per upstream host.",
            "A retry storm in an earlier quarter pushed {comp} to {pct}% CPU, so retries are now capped at {n} per request.",
            "Packet captures revealed {pct}% of losses occurred on a single uplink that was later replaced.",
            "{team} recommended lowering the health-check interval to {n} seconds and requiring {n} consecutive failures.",
            "The new congestion algorithm improved throughput on long-haul links by roughly {pct}% in version {ver}.",
            "Because {comp} caches negative answers for {n2} seconds, a mistyped record can linger longer than expected.",
            "Rollout proceeded region by region, with {comp} shadowing {pct}% of traffic before each cut-over.",
            "Engineers traced a slow handshake to certificate chains of {n} intermediates and trimmed them.",
        ]},
    "compilers": {
        "titles": ["Register allocation notes", "Loop vectorization study", "Link-time optimization trial",
                   "Profile-guided build pipeline", "Inlining heuristics", "Instruction scheduling review"],
        "comps": ["the register allocator", "the loop vectorizer", "the inliner", "the scheduler",
                  "the linker", "the profile merger", "the dead-code pass", "the alias analysis"],
        "sents": [
            "On the benchmark suite, {comp} reduced spills by {pct}% but increased compile time by {n} seconds.",
            "The vectorizer now handles loops with {n} live-out values, which covers most of the hot kernels.",
            "Enabling cross-module inlining grew the binary by {n2} KB while saving {ms} ms on the critical path.",
            "{team} found that {comp} mis-estimated trip counts for {pct}% of loops when profiles were stale.",
            "A stale profile caused {comp} to place a cold path inline, costing {pct}% throughput until it was regenerated.",
            "Version {ver} of the toolchain changed the default unroll factor from {n} to {n3}.",
            "Static analysis flagged {n2} potential aliasing hazards, nearly all of them false positives.",
            "The scheduler models {n} execution ports and assumes a load latency of {n3} cycles.",
            "Builds are reproducible: identical inputs produced identical objects across {n2} consecutive runs.",
        ]},
    "energy": {
        "titles": ["Battery storage pilot", "Grid frequency response", "Substation maintenance log",
                   "Solar inverter firmware", "Wind farm curtailment", "Demand response trial"],
        "comps": ["the inverter fleet", "the battery controller", "the frequency relay", "the dispatch scheduler",
                  "the transformer monitor", "the curtailment planner", "the metering gateway", "the cooling loop"],
        "sents": [
            "During the pilot, {comp} delivered {n2} kW of fast reserve within {ms} ms of a frequency excursion.",
            "Round-trip efficiency of the battery stack averaged {pct}% over {n} full cycles.",
            "{team} replaced {n} relays after inspections showed contact wear beyond tolerance.",
            "Firmware version {ver} allowed {comp} to ride through voltage dips lasting {n3} cycles.",
            "Curtailment events fell by {pct}% once {comp} began using hourly forecasts.",
            "The cooling loop kept cell temperatures within {n} degrees of the setpoint during peak discharge.",
            "Operators logged {n2} demand-response requests, of which {pct}% were fully honoured.",
            "A firmware rollback was needed when {comp} misreported state of charge by {n} percentage points.",
        ]},
    "biology": {
        "titles": ["Sequencing pipeline audit", "Cell culture protocol", "Protein folding assay",
                   "Microscopy image analysis", "Sample tracking system", "Reagent stability study"],
        "comps": ["the sequencing pipeline", "the alignment stage", "the incubator controller", "the image segmenter",
                  "the sample tracker", "the plate reader", "the variant caller", "the reagent inventory"],
        "sents": [
            "The audit showed {comp} processed {n2} samples per week with a re-run rate of {pct}%.",
            "Cells were passaged every {n} days and kept below {pct}% confluence to avoid differentiation.",
            "{team} recalibrated {comp} after a drift of {ms} units was detected over {n} weeks.",
            "Version {ver} of the variant caller reduced false positives by {pct}% on the validation panel.",
            "Each plate holds {n2} wells, and controls occupy {n} of them in a fixed pattern.",
            "The segmenter now separates touching nuclei in about {pct}% of the difficult images.",
            "Reagents stored at low temperature retained activity for {n} months in the stability test.",
            "Barcodes printed by {comp} are checked twice, once at intake and once before sequencing.",
        ]},
    "transport": {
        "titles": ["Rail signalling upgrade", "Freight scheduling model", "Fleet telematics review",
                   "Bridge inspection summary", "Timetable robustness study", "Depot maintenance planning"],
        "comps": ["the interlocking system", "the freight scheduler", "the telematics unit", "the axle counter",
                  "the timetable optimizer", "the depot planner", "the braking model", "the dispatcher console"],
        "sents": [
            "After the upgrade, {comp} handled {n2} train movements per day with {pct}% fewer manual overrides.",
            "Inspectors measured deflection of {ms} millimetres under a test load of {n2} tonnes.",
            "{team} reported that {comp} drops roughly {pct}% of position updates in deep cuttings.",
            "The scheduler assumes a minimum headway of {n} minutes on the busiest section.",
            "Version {ver} of the braking model shortened predicted stopping distances by {n3}%.",
            "The depot can service {n} vehicles in parallel, and each inspection takes about {n3} hours.",
            "Timetable simulations showed that a {n}-minute delay propagates to {pct}% of later services.",
            "Axle counters were reset {n2} times last year, most often after maintenance work.",
        ]},
    "databases": {
        "titles": ["Query planner regression", "Index maintenance policy", "Replication lag analysis",
                   "Vacuum scheduling", "Connection pooling review", "Schema migration checklist"],
        "comps": ["the query planner", "the index builder", "the replication stream", "the vacuum worker",
                  "the connection pooler", "the migration runner", "the statistics collector", "the lock manager"],
        "sents": [
            "A regression in {comp} chose a nested loop for a join of {n2} rows, inflating latency to {ms} ms.",
            "Statistics are refreshed after {pct}% of a table changes, or every {n} hours at the latest.",
            "{team} limited the pool to {n} connections per service after observing lock contention.",
            "Replication lag stayed below {n} seconds except during bulk loads of {n2} records.",
            "Version {ver} of {comp} added online index builds that block writes for under {ms} ms.",
            "The vacuum worker reclaims about {pct}% of dead tuples per pass on the largest tables.",
            "Each migration is rehearsed on a copy of production containing {n2} sampled tables.",
            "Lock waits longer than {n} seconds are logged together with the blocking statement.",
        ]},
    "materials": {
        "titles": ["Fatigue testing campaign", "Coating adhesion study", "Weld inspection results",
                   "Polymer aging trial", "Corrosion monitoring", "Additive manufacturing qualification"],
        "comps": ["the fatigue rig", "the coating line", "the ultrasonic probe", "the aging chamber",
                  "the corrosion sensor", "the powder bed printer", "the hardness tester", "the tensile frame"],
        "sents": [
            "Specimens survived {n2} thousand cycles at {pct}% of yield stress before the first crack appeared.",
            "Adhesion improved by {pct}% when surfaces were cleaned within {n} hours of coating.",
            "{team} flagged {n} welds whose ultrasonic echoes exceeded the acceptance threshold.",
            "The aging chamber cycles between humid and dry phases every {n3} hours.",
            "Version {ver} of the inspection procedure added a second probe angle of {n} degrees.",
            "Printed coupons showed porosity near {ms} percent, comparable to wrought reference parts.",
            "Corrosion rates were logged every {n} days and stayed below the design allowance.",
            "The tensile frame was recalibrated after drifting by {ms} newtons over {n} months.",
        ]},
    "astronomy": {
        "titles": ["Survey scheduling notes", "Detector cooling review", "Data reduction pipeline",
                   "Mirror alignment procedure", "Transient alert handling", "Archive indexing plan"],
        "comps": ["the survey scheduler", "the detector cryostat", "the reduction pipeline", "the alignment camera",
                  "the alert broker", "the archive indexer", "the guiding system", "the dome controller"],
        "sents": [
            "On clear nights, {comp} schedules about {n2} exposures and revisits each field every {n} nights.",
            "The cryostat holds the detector within {ms} kelvin of its setpoint during long exposures.",
            "{team} reduced pipeline latency so that alerts leave the site within {n} minutes.",
            "Version {ver} of {comp} corrected a flat-field error affecting {pct}% of the frames.",
            "Mirror segments are realigned whenever the measured wavefront error exceeds {n2} nanometres.",
            "The alert broker filters out roughly {pct}% of candidates as known artefacts.",
            "Guiding errors stayed under {ms} arcseconds for most of the season.",
            "The archive index covers {n2} thousand frames and answers cone searches in {n} seconds.",
        ]},
    "policy": {
        "titles": ["Access review procedure", "Incident postmortem", "Change management update",
                   "On-call handbook revision", "Data retention guideline", "Vendor assessment summary"],
        "comps": ["the access review", "the change board", "the on-call rotation", "the retention policy",
                  "the vendor questionnaire", "the escalation path", "the audit trail", "the approval workflow"],
        "sents": [
            "The postmortem concluded that {comp} lacked a clear owner, which delayed mitigation by {n} minutes.",
            "Under the revised policy, {comp} must be completed every {n} weeks for privileged roles.",
            "{team} reviewed {n2} change requests last quarter and rejected about {pct}% of them.",
            "Version {ver} of the handbook shortened the paging escalation window to {n} minutes.",
            "Logs are retained for {n2} days, after which only aggregated metrics are kept.",
            "Each vendor answers {n2} questions, and scores below {pct} trigger a follow-up interview.",
            "The audit trail records who approved each change and stores it for {n} years.",
            "Engineers new to {comp} shadow an experienced colleague for {n} shifts before acting alone.",
        ]},
}
TEAMS = ["the platform group", "the reliability team", "the infrastructure guild", "the review panel",
         "the operations desk", "the field engineering crew", "the architecture council", "the test lab",
         "the data quality team", "the systems working group", "the commissioning crew", "the audit office"]
CONNECTORS = ["In practice, ", "Notably, ", "As a follow-up, ", "For context, ", "In addition, ",
              "By comparison, ", "Later that month, ", "In the interim, ", "", "", "", ""]
DOC_KINDS = ["Design note", "Incident report", "Meeting minutes", "Change log", "Field report",
             "Technical memo", "Review summary", "Runbook excerpt"]
RESERVED_NUMBERS = {409, 2841, 2941, 5882, 9041, 3188, 6520, 1479}
# Words that must never occur in filler (they would create lexical overlap or alternate answers).
FORBIDDEN = ["rome", "roman", "italy", "colosseum", "november", "october", "gold", "golden", "au",
             "vault", "custodian", "checksum", "orbit", "quartz", "copper", "basalt", "kestrel",
             "falcon", "osprey", "heron", "telescope", "canister", "canisters", "studio", "cabinet"]


GENERIC = [
    "Nobody disputed that {comp} needed attention; the debate was about whether to fix it in place or replace it.",
    "The original design of {comp} assumed {n} operators on shift, an assumption that no longer holds.",
    "{team} asked for a written rollback plan before {comp} could be touched again.",
    "Most of the regression was explained by a default that changed silently between versions {ver} and {ver2}.",
    "An informal survey found that {pct}% of engineers had never read the documentation for {comp}.",
    "Several reviewers pointed out that the dashboards for {comp} hid the slowest {n} percent of samples.",
    "Two competing proposals were tabled, and {team} will compare them using a shared test plan.",
    "The cost estimate for the change was {n2} engineering hours, spread over {n} sprints.",
    "Alerts for {comp} were rewritten so that each one names a runbook step instead of a raw metric.",
    "A tabletop exercise showed that recovery took {n} minutes longer than the target when {comp} was unavailable.",
    "Historical data going back {n} years was re-examined, and the trend turned out to be seasonal.",
    "The pilot was intentionally small, covering only {pct}% of the fleet, to keep the blast radius contained.",
    "Measurements were repeated on {n} separate days because the first set looked suspiciously clean.",
    "One open question is whether {comp} should be owned by {team} or split between two groups.",
    "The vendor patch fixed the crash but introduced a {ms} ms pause at startup, which is still being investigated.",
    "Training material for {comp} is being rewritten with worked examples instead of reference tables.",
    "A follow-up review is scheduled once {n2} additional hours of operating data have been collected.",
    "Documentation for {comp} was found to describe behaviour from version {ver}, not the deployed release.",
    "{team} noted that the simplest explanation fit the evidence, and no exotic failure mode was needed.",
    "Because the workload is bursty, averages understated the peak demand on {comp} by roughly {pct}%.",
    "Spare capacity was kept at {pct}% so that a single failure would not cascade into an outage.",
    "The decision record lists {n} alternatives that were considered and the reasons each was rejected.",
    "Field staff reported that the new procedure for {comp} saves about {n} minutes per visit.",
    "A dry run on staging uncovered {n} configuration differences between the two environments.",
    "Error budgets for {comp} were exhausted twice this quarter, both times during planned maintenance.",
    "The group agreed to revisit the threshold after {n} weeks rather than tuning it continuously.",
    "Raw logs from the incident amounted to {n2} MB and were archived alongside the summary.",
    "It took {n} iterations to find a setting for {comp} that satisfied both latency and cost targets.",
    "Independent verification by {team} reproduced the headline number within {pct}% of the original.",
    "Questions about {comp} should be routed to the shared channel rather than to individual engineers.",
]


class Gen:
    def __init__(self, rng: random.Random, suite: str):
        self.rng = rng
        self.suite = suite
        self.section = 0

    def _num(self, lo, hi):
        while True:
            v = self.rng.randint(lo, hi)
            if v not in RESERVED_NUMBERS:
                return v

    def _fill(self, tpl: str, comps: list[str]) -> str:
        r = self.rng
        s = tpl.format(comp=r.choice(comps), n=self._num(2, 48), n2=self._num(60, 9800), n3=self._num(2, 12),
                       pct=self._num(3, 97), ms=f"{r.uniform(0.2, 95.0):.1f}",
                       ver=f"{r.randint(1, 9)}.{r.randint(0, 24)}", ver2=f"{r.randint(1, 9)}.{r.randint(0, 24)}",
                       team=r.choice(TEAMS))
        conn = r.choice(CONNECTORS)
        if conn:
            s = conn + s[0].lower() + s[1:]
        return s[0].upper() + s[1:]

    def section_text(self) -> str:
        """Templates are drawn WITHOUT replacement from the section's primary domain + 3 from a secondary
        domain + 8 generic ones, so no sentence pattern repeats inside a section."""
        r = self.rng
        self.section += 1
        dom, dom2 = r.sample(list(DOMAINS), 2)
        comps = DOMAINS[dom]["comps"]
        deck = [(t, comps) for t in DOMAINS[dom]["sents"]]
        deck += [(t, DOMAINS[dom2]["comps"]) for t in r.sample(DOMAINS[dom2]["sents"], 3)]
        deck += [(t, comps) for t in r.sample(GENERIC, 8)]
        r.shuffle(deck)
        title = r.choice(DOMAINS[dom]["titles"])
        kind = r.choice(DOC_KINDS)
        sid = f"{self.suite}-{self.section:03d}-{self._num(1000, 9999):04d}"
        parts = [f"## Section {sid}: {kind}, {title}"]
        for pi in range(r.randint(2, 3)):
            k = r.randint(3, 5)
            parts.append(" ".join(self._fill(t, c) for t, c in deck[:k]))
            deck = deck[k:]
            if pi == 0 and r.random() < 0.35:
                if r.random() < 0.6:  # small parameter list
                    items = [f"- {c}: {self._num(2, 900)} {r.choice(['units', 'ms', 'MB', 'items', 'steps', 'kW'])}"
                             for c in r.sample(comps, 3)]
                    parts.append("Key parameters recorded in this section:\n" + "\n".join(items))
                else:  # config-like snippet
                    keys = r.sample(["max_inflight", "retry_limit", "window_ms", "batch_size", "shard_count",
                                     "timeout_s", "sample_rate", "queue_depth", "flush_interval"], 3)
                    parts.append("Configuration excerpt:\n" + "\n".join(f"  {k} = {self._num(2, 4096)}" for k in keys))
        return "\n\n".join(parts)


# ------------------------------------------------------------------------------------------------
# Suites: needles (pre-registered depths), distractors, queries, scoring targets.
# ------------------------------------------------------------------------------------------------

SUITES = {
    "A": {
        "name": "ruler32k", "label": "RULER multi-key NIAH / KV retrieval",
        "needles": [
            (0.15, "Registry note: the access key ORBIT-77 maps to the record code VAL-9041-KESTREL."),
            (0.38, "Registry note: the access key QUARTZ-42 maps to the record code VAL-3188-FALCON."),
            (0.62, "Registry note: the access key COPPER-19 maps to the record code VAL-6520-OSPREY."),
            (0.82, "Registry note: the access key BASALT-83 maps to the record code VAL-1479-HERON."),
        ],
        "distractors": [
            "Registry note: the access key ORBIT-71 maps to the record code VAL-2210-PLOVER.",
            "Registry note: the access key QUARTZ-24 maps to the record code VAL-7735-TERN.",
            "Registry note: the access key COPPER-91 maps to the record code VAL-4402-WREN.",
            "Registry note: the access key BASALT-38 maps to the record code VAL-8817-EGRET.",
            "Registry note: the access key CEDAR-55 maps to the record code VAL-5063-IBIS.",
            "Registry note: the access key ONYX-12 maps to the record code VAL-3970-SWIFT.",
            "Registry note: the access key MAPLE-66 maps to the record code VAL-6158-LARK.",
            "Registry note: the access key FLINT-30 maps to the record code VAL-2649-ROBIN.",
        ],
        "queries": [
            {"id": "A-Q1", "kind": "multi-needle (4 keys)",
             "q": "The archive contains registry notes that map access keys to record codes. Give the record code "
                  "for each of these four access keys: ORBIT-77, QUARTZ-42, COPPER-19, BASALT-83.",
             "fmt": "ANSWER: ORBIT-77=<code>; QUARTZ-42=<code>; COPPER-19=<code>; BASALT-83=<code>",
             "multi": {"ORBIT-77": "VAL-9041-KESTREL", "QUARTZ-42": "VAL-3188-FALCON",
                       "COPPER-19": "VAL-6520-OSPREY", "BASALT-83": "VAL-1479-HERON"}},
            {"id": "A-Q2", "kind": "targeted, 15% depth", "q": "What record code does the access key ORBIT-77 map to?",
             "fmt": "ANSWER: <record code>", "targets": ["VAL-9041-KESTREL"]},
            {"id": "A-Q3", "kind": "targeted, 38% depth", "q": "What record code does the access key QUARTZ-42 map to?",
             "fmt": "ANSWER: <record code>", "targets": ["VAL-3188-FALCON"]},
            {"id": "A-Q4", "kind": "targeted, 82% depth", "q": "What record code does the access key BASALT-83 map to?",
             "fmt": "ANSWER: <record code>", "targets": ["VAL-1479-HERON"]},
        ],
    },
    "B": {
        "name": "nolima32k", "label": "NoLiMa-style latent association (no lexical overlap)",
        "needles": [
            (0.20, "Elena Rossi recently moved her studio to the city that is home to the Colosseum."),
            (0.50, "The backup helium canisters are locked inside cabinet Au-409 by Marcus Lind."),
            (0.78, "Nadia Okafor scheduled the telescope calibration for the month immediately following October."),
        ],
        # Same surface templates, different latent answers: the model must resolve the world-knowledge hop.
        "distractors": [
            "Jonas Berg recently moved his studio to the city that is home to the Little Mermaid statue.",
            "Clara Moreau recently moved her studio to the city that is home to the Sagrada Familia.",
            "The spare argon canisters are locked inside cabinet Ag-118 by Sofia Brandt.",
            "The calibration gas canisters are locked inside cabinet Fe-212 by Lukas Weber.",
            "Ines Duarte scheduled the telescope calibration for the month immediately following March.",
            "Tariq Haddad scheduled the telescope calibration for the month immediately following June.",
        ],
        "queries": [
            {"id": "B-Q1", "kind": "Colosseum -> Rome (20% depth)", "q": "Which person in the archive now works in Rome?",
             "fmt": "ANSWER: <full name>", "targets": ["Elena Rossi"]},
            {"id": "B-Q2", "kind": "Au -> gold (50% depth)",
             "q": "Who locked the backup canisters inside the cabinet named after the chemical symbol for gold?",
             "fmt": "ANSWER: <full name>", "targets": ["Marcus Lind"]},
            {"id": "B-Q3", "kind": "after October -> November (78% depth)",
             "q": "Which engineer booked a calibration in November?",
             "fmt": "ANSWER: <full name>", "targets": ["Nadia Okafor"]},
        ],
    },
    "C": {
        "name": "multihop32k", "label": "Variable tracking / 3-hop state update",
        "needles": [
            (0.20, "Initial vault custodian: Henrik Holm; initial checksum code: 2841."),
            (0.50, "Transfer notice: Henrik Holm handed custody of the vault to Priya Nair, who incremented the "
                   "checksum code by 100."),
            (0.80, "Audit update: Priya Nair handed custody of the vault to Tomasz Zielinski, who doubled the previous "
                   "checksum code."),
        ],
        "distractors": [
            "Initial storage cage keeper: Mateo Ruiz; initial cage tag number: 7310.",
            "Cage notice: Mateo Ruiz handed the storage cage to Aiko Tanaka, who reset the cage tag number to 1200.",
        ],
        "queries": [
            {"id": "C-Q1", "kind": "3-hop chain 20/50/80% depth",
             "q": "Who is the current vault custodian and what is the current checksum code?",
             "fmt": "ANSWER: <custodian full name>, <checksum code>", "targets": ["Tomasz Zielinski", "5882"]},
        ],
    },
}

XCHECK = {
    "name": "xcheck4k",
    "needles": [(0.30, "Registry note: the access key GRANITE-58 maps to the record code VAL-7302-CONDOR."),
                (0.70, "Registry note: the access key SLATE-26 maps to the record code VAL-4815-PELICAN.")],
    "distractors": ["Registry note: the access key GRANITE-85 maps to the record code VAL-1196-GANNET."],
    "query": {"id": "X-Q1", "q": "What record code does the access key GRANITE-58 map to?",
              "fmt": "ANSWER: <record code>", "targets": ["VAL-7302-CONDOR"]},
}

SYSTEM = f"<|im_start|>system\nReasoning effort is set to {EFFORT}.<|im_end|>\n"
USER_OPEN = "<|im_start|>user\nBelow is an archive of technical documents.\n\n<archive>\n"
USER_CLOSE_DOC = "\n</archive>\n\n"


def question_suffix(q: dict) -> str:
    return (f"Question: {q['q']}\n\nAnswer using only the archive. Think briefly, then end your reply with one "
            f"final line in exactly this form:\n{q['fmt']}<|im_end|>\n<|im_start|>assistant\n<think>")


# ------------------------------------------------------------------------------------------------
# helpers
# ------------------------------------------------------------------------------------------------

def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p: Path, s: str) -> Path:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(s.encode("utf-8"))
    return p


def tokenize(text: str) -> list[int]:
    tmp = OUT / "_tok.txt"
    write(tmp, text)
    r = subprocess.run([str(LLAMA_BIN / "llama-tokenize.exe"), "-m", str(MODEL), "-f", str(tmp), "--ids",
                        "--log-disable"], capture_output=True, text=True, check=True)
    line = [ln for ln in r.stdout.splitlines() if ln.startswith("[")][-1]
    return json.loads(line)


class _PMC(ctypes.Structure):
    _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
        (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QPPPU", "QPPU", "QPNPPU", "QNPPU",
                                       "PagefileUsage", "PeakPagefileUsage")]


def read_log(p: Path) -> str:
    # The Windows CRT writes text-mode stdout with CRLF; normalize so parsers see "\n" only.
    return p.read_bytes().decode("utf-8", "replace").replace("\r\n", "\n")


def run_logged(cmd: list[str], log_stem: Path) -> dict:
    """Run cmd; save stdout/stderr; return wall time and peak working set (GetProcessMemoryInfo)."""
    log_stem.parent.mkdir(parents=True, exist_ok=True)
    print(f"  $ {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    with open(f"{log_stem}.out", "wb") as fo, open(f"{log_stem}.err", "wb") as fe:
        p = subprocess.Popen(cmd, stdout=fo, stderr=fe, cwd=str(ROOT))
        p.wait()
    wall = time.perf_counter() - t0
    pmc = _PMC()
    pmc.cb = ctypes.sizeof(pmc)
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(wintypes.HANDLE(int(p._handle)), ctypes.byref(pmc), pmc.cb)
    res = {"cmd": cmd, "rc": p.returncode, "wall_s": round(wall, 2),
           "peak_ws_mib": round(pmc.PeakWorkingSetSize / 2**20) if ok else None,
           "stdout": read_log(Path(f"{log_stem}.out")), "stderr": read_log(Path(f"{log_stem}.err"))}
    if p.returncode != 0:
        print(res["stderr"][-2000:], file=sys.stderr)
        raise RuntimeError(f"command failed rc={p.returncode}: {cmd}")
    return res


def tf_cmd(*args: str) -> list[str]:
    return [str(TF_EXE), "--model", str(MODEL), "--priority", "high", *args, *TF_EXTRA]


def ensure_prompts(sdir: Path, spec: dict) -> None:
    """WP-3.2: a separate --out tree reuses the M2b prompt files byte for byte (never re-tokenized)."""
    src = M2B_OUT / spec["name"]
    if sdir == src:
        return
    sdir.mkdir(parents=True, exist_ok=True)
    names = ["prefix.txt"] + [f"{q['id']}{ext}" for q in spec["queries"] for ext in (".txt", ".full.txt")]
    for n in names:
        if not (sdir / n).exists():
            (sdir / n).write_bytes((src / n).read_bytes())
    if not (OUT / "manifest.json").exists() and (M2B_OUT / "manifest.json").exists():
        (OUT / "manifest.json").write_bytes((M2B_OUT / "manifest.json").read_bytes())


def parse_tf(out: str) -> dict:
    d: dict = {}
    m = re.search(r"\[tritfabric\] prefill: (\d+) tokens in ([\d.]+) ms = ([\d.]+) tok/s", out)
    if m:
        d.update(prefill_tokens=int(m[1]), prefill_ms=float(m[2]), prefill_tps=float(m[3]))
    m = re.search(r"prefill incl\. ADR 0007 phase switches: (\d+) tokens in ([\d.]+) ms = ([\d.]+) tok/s "
                  r"\(switch in ([\d.]+) ms \+ out ([\d.]+) ms\), peak RSS (\d+) MiB", out)
    if m:
        d.update(prefill_incl_switch_ms=float(m[2]), prefill_incl_switch_tps=float(m[3]), switch_in_ms=float(m[4]),
                 switch_out_ms=float(m[5]), prefill_peak_rss_mib=int(m[6]))
    m = re.search(r"\[fpga\] die temperature over the run: start ([\d.]+) C, min ([\d.]+) C, peak ([\d.]+) C", out)
    if m:
        d.update(temp_start_c=float(m[1]), temp_peak_c=float(m[3]))
    m = re.search(r"snapshot saved: \S+, (\d+) tokens, ([\d.]+) MB in ([\d.]+) ms", out)
    if m:
        d.update(snap_tokens=int(m[1]), snap_mb=float(m[2]), snap_save_ms=float(m[3]))
    m = re.search(r"snapshot loaded: \S+, (\d+) tokens, ([\d.]+) MB in ([\d.]+) ms", out)
    if m:
        d.update(snap_tokens=int(m[1]), snap_mb=float(m[2]), snap_load_ms=float(m[3]))
    # WP-3.1b+ CLI: "GB/token on the host"; WP-3.2: [fpga] prefill telemetry lines precede the generated text
    m = re.search(r"\n\n\[tritfabric\] decode: (\d+) tokens in ([\d.]+) ms = ([\d.]+) tok/s, ([\d.]+) GB/token(?: on the host)?, "
                  r"peak RSS (\d+) MiB( \(stopped at EOG\))?", out)
    if m:
        d.update(gen_tokens=int(m[1]), decode_ms=float(m[2]), decode_tps=float(m[3]), gb_per_tok=float(m[4]),
                 tf_peak_rss_mib=int(m[5]), stopped_eog=bool(m[6]))
        head = out[:m.start()]
        last = max(head.rfind("[tritfabric] prefill:"), head.rfind("[tritfabric] snapshot"),
                   head.rfind("[tritfabric] model"), head.rfind("\n[fpga]"), head.rfind("\n[tritfabric]"))
        nl = head.find("\n", last + 1)
        d["text"] = head[nl + 2:] if nl >= 0 else ""   # CLI prints "\n" before the first generated piece
    return d


def parse_llama(err: str, out: str) -> dict:
    d: dict = {}
    m = re.search(r"prompt eval time =\s+([\d.]+) ms /\s+(\d+) tokens.*?([\d.]+) tokens per second", err)
    if m:
        d.update(prefill_ms=float(m[1]), prefill_tokens=int(m[2]), prefill_tps=float(m[3]))
    m = re.search(r"\beval time =\s+([\d.]+) ms /\s+(\d+) runs.*?([\d.]+) ms per token,\s+([\d.]+) tokens per second",
                  err)
    if m:
        d.update(decode_ms=float(m[1]), decode_runs=int(m[2]), ms_per_tok=float(m[3]), decode_tps=float(m[4]))
    d["text"] = out.replace(" [end of text]", "").rstrip("\n")
    return d


def final_answer(text: str) -> str | None:
    text = re.sub(r"<\|[a-z_]+\|>|</?think>", "", text)  # llama.cpp -sp prints control tokens
    lines = [ln.strip() for ln in text.splitlines() if ln.strip().upper().startswith("ANSWER:")]
    return lines[-1][len("ANSWER:"):].strip() if lines else None


def score(q: dict, text: str) -> dict:
    ans = final_answer(text)
    if ans is None:
        any_hit = [t for t in (q.get("targets") or list(q.get("multi", {}).values())) if t.lower() in text.lower()]
        return {"answer": None, "correct": 0, "total": len(q.get("multi", {})) or 1, "pass": False,
                "note": f"no ANSWER line (targets in raw text: {any_hit})"}
    if "multi" in q:
        segs = re.split(r"[;\n]", ans)
        hits = {}
        for key, val in q["multi"].items():
            seg = next((s for s in segs if key in s), "")
            hits[key] = val in seg
        c = sum(hits.values())
        return {"answer": ans, "correct": c, "total": len(hits), "pass": c == len(hits), "per_key": hits}
    norm = lambda s: s.lower().replace("ń", "n")
    ok = all(norm(t) in norm(ans) for t in q["targets"])
    return {"answer": ans, "correct": int(ok), "total": 1, "pass": ok}


# ------------------------------------------------------------------------------------------------
# stage: build
# ------------------------------------------------------------------------------------------------

def build_haystack(suite_key: str, spec: dict, target_tokens: int, rng: random.Random) -> dict:
    gen = Gen(rng, suite_key)
    sections = [gen.section_text() for _ in range(int(target_tokens / 120) + 60)]
    lowered = "\n".join(sections).lower()
    for w in FORBIDDEN:
        if re.search(rf"\b{re.escape(w)}\b", lowered):
            raise RuntimeError(f"forbidden word {w!r} in suite {suite_key} filler")
    # calibrate the number of sections to the token target (tokenizer = llama.cpp @ pin)
    n_tok_all = len(tokenize("\n\n".join(sections)))
    per_sec = n_tok_all / len(sections)
    n = int(target_tokens / per_sec)
    for _ in range(4):
        n_tok = len(tokenize("\n\n".join(sections[:n])))
        if abs(n_tok - target_tokens) < 150:
            break
        n = max(10, n + int((target_tokens - n_tok) / per_sec))
    body = sections[:n]
    # insert needles/distractors as standalone paragraphs between sections (depth by section index)
    inserts: list[tuple[int, str, str]] = []
    for depth, text in spec["needles"]:
        inserts.append((round(depth * len(body)), "needle", text))
    used = {i for i, _, _ in inserts}
    d_pos = []
    for _ in spec["distractors"]:
        while True:
            i = rng.randint(int(0.05 * len(body)), int(0.95 * len(body)))
            if all(abs(i - u) >= 3 for u in used):
                break
        used.add(i)
        d_pos.append(i)
    # distractors keep their listed order, so a distractor chain (the storage cage) stays causal
    for i, text in zip(sorted(d_pos), spec["distractors"]):
        inserts.append((i, "distractor", text))
    pieces = list(body)
    for i, kind, text in sorted(inserts, key=lambda x: -x[0]):
        pieces.insert(i, text)
    sents = [x for sec in body for x in re.split(r"(?<=\.) ", sec) if len(x) > 30]
    words = " ".join(body).split()
    grams = [tuple(words[i:i + 8]) for i in range(len(words) - 8)]
    diversity = {"sentences": len(sents), "unique_sentence_ratio": round(len(set(sents)) / len(sents), 4),
                 "distinct_8gram_ratio": round(len(set(grams)) / len(grams), 4),
                 "unique_sections": len(set(body)) == len(body)}
    return {"doc": "\n\n".join(pieces), "inserts": inserts, "n_sections": len(body), "diversity": diversity}


def stage_build(args) -> None:
    master = random.Random(SEED)
    manifest = {"seed": SEED, "effort": EFFORT, "n_ctx": N_CTX_32K, "n_gen": N_GEN_QUALITY, "suites": {}}
    for key in ("A", "B", "C", "X"):
        spec = XCHECK if key == "X" else SUITES[key]
        rng = random.Random(master.randint(0, 2**31))
        target = TARGET_XCHECK_TOKENS if key == "X" else TARGET_HAYSTACK_TOKENS
        hs = build_haystack(key, spec, target, rng)
        prefix = SYSTEM + USER_OPEN + hs["doc"] + USER_CLOSE_DOC
        name = spec["name"]
        sdir = OUT / name
        write(sdir / "prefix.txt", prefix)
        queries = [spec["query"]] if key == "X" else spec["queries"]
        q_entries = []
        prefix_ids = tokenize(prefix)
        for q in queries:
            suf = question_suffix(q)
            write(sdir / f"{q['id']}.txt", suf)
            write(sdir / f"{q['id']}.full.txt", prefix + suf)
            suf_ids = tokenize(suf)
            full_ids = tokenize(prefix + suf)
            q_entries.append({"id": q["id"], "suffix_tokens": len(suf_ids), "full_tokens": len(full_ids),
                              "split_tokenization_identical": prefix_ids + suf_ids == full_ids,
                              "sha256_full": sha256(sdir / f"{q['id']}.full.txt")})
        needles = []
        for depth, text in spec["needles"]:
            pos = len(tokenize(prefix[:prefix.index(text)]))
            needles.append({"text": text, "planned_depth": depth, "token_pos": pos,
                            "depth_frac": round(pos / len(prefix_ids), 4),
                            "tokens_before_end_of_prefix": len(prefix_ids) - pos})
        manifest["suites"][key] = {"name": name, "prefix_tokens": len(prefix_ids), "n_sections": hs["n_sections"],
                                   "diversity": hs["diversity"], "prefix_chars": len(prefix), "sha256_prefix": sha256(sdir / "prefix.txt"),
                                   "needles": needles, "queries": q_entries,
                                   "distractors": [t for _, k, t in hs["inserts"] if k == "distractor"]}
        print(f"[build] suite {key} ({name}): prefix {len(prefix_ids)} tok, needles at "
              f"{[n['token_pos'] for n in needles]}", flush=True)
    write(OUT / "manifest.json", json.dumps(manifest, indent=2))


# ------------------------------------------------------------------------------------------------
# stage: quality
# ------------------------------------------------------------------------------------------------

def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def stage_quality(args) -> None:
    for key in args.suites:
        spec = SUITES[key]
        sdir = OUT / spec["name"]
        snap = sdir / f"{spec['name']}.tfss"
        res_p = sdir / "prefill.json"
        ensure_prompts(sdir, spec)
        if not load_json(res_p) or not snap.exists():
            print(f"[quality] {key}: prefill + snapshot save", flush=True)
            r = run_logged(tf_cmd("--prompt-file", str(sdir / "prefix.txt"), "--special", "--n-ctx", str(N_CTX_32K),
                                  "--n-gen", "0", "--threads", TF_THREADS, "--threads-prefill", "12",
                                  "--snapshot-save", str(snap)), sdir / "prefill")
            r.update(parse_tf(r["stdout"]))
            write(res_p, json.dumps(r, indent=2))
        for q in spec["queries"]:
            qp = sdir / f"{q['id']}.json"
            if load_json(qp):
                continue
            print(f"[quality] {key}: {q['id']}", flush=True)
            r = run_logged(tf_cmd("--snapshot-load", str(snap), "--prompt-file", str(sdir / f"{q['id']}.txt"),
                                  "--special", "--n-ctx", str(N_CTX_32K), "--n-gen", str(N_GEN_QUALITY),
                                  "--threads", TF_THREADS, "--threads-prefill", "12"), sdir / q["id"])
            r.update(parse_tf(r["stdout"]))
            r["score"] = score(q, r.get("text", ""))
            write(qp, json.dumps(r, indent=2))
            print(f"    -> {r['score']}", flush=True)


def stage_decode32k(args) -> None:
    for key in args.suites:
        spec = SUITES[key]
        sdir = OUT / spec["name"]
        p = sdir / "decode64.json"
        if load_json(p):
            continue
        r = run_logged(tf_cmd("--snapshot-load", str(sdir / f"{spec['name']}.tfss"), "--n-ctx", str(N_CTX_32K),
                              "--n-gen", "64", "--no-stop", "--quiet", "--threads", TF_THREADS), sdir / "decode64")
        r.update(parse_tf(r["stdout"]))
        write(p, json.dumps(r, indent=2))
        print(f"[decode32k] {key}: {r.get('decode_tps')} tok/s", flush=True)


# ------------------------------------------------------------------------------------------------
# stage: crosscheck (4k, both engines, full prompt, greedy)
# ------------------------------------------------------------------------------------------------

def llama_cmd(prompt: Path, n_ctx: int, n: int, ignore_eos: bool, special_out: bool = False) -> list[str]:
    c = [str(LLAMA_BIN / "llama-completion.exe"), "-m", str(MODEL), "-f", str(prompt), "-c", str(n_ctx),
         "-n", str(n), "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on", "-t", "6", "-tb", "8", "--temp", "0",
         "--seed", str(SEED), "-no-cnv", "--no-display-prompt", "--prio", "2"]
    if ignore_eos:
        c.append("--ignore-eos")
    if special_out:
        c.append("-sp")
    return c


def stage_crosscheck(args) -> None:
    sdir = OUT / XCHECK["name"]
    q = XCHECK["query"]
    full = sdir / f"{q['id']}.full.txt"
    out = {}
    for eng in ("llama", "tf"):
        p = sdir / f"xcheck-{eng}.json"
        r = load_json(p)
        if not r:
            if eng == "llama":
                r = run_logged(llama_cmd(full, 8192, N_GEN_QUALITY, False, special_out=True), sdir / "xcheck-llama")
                r.update(parse_llama(r["stderr"], r["stdout"]))
            else:
                r = run_logged(tf_cmd("--prompt-file", str(full), "--special", "--n-ctx", "8192", "--n-gen",
                                      str(N_GEN_QUALITY), "--threads", "6", "--threads-prefill", "12"),
                               sdir / "xcheck-tf")
                r.update(parse_tf(r["stdout"]))
            r["score"] = score(q, r.get("text", ""))
            write(p, json.dumps(r, indent=2))
        out[eng] = r
    # tritfabric's CLI does not print control tokens; strip them (and the EOG marker) from llama's -sp text
    lt = re.sub(r"<\|im_end\|>|<\|endoftext\|>|</?think>", "", out["llama"]["text"]).strip()
    tt = out["tf"]["text"].strip()
    summary = {"identical_text": lt == tt, "llama_prompt_tokens": out["llama"].get("prefill_tokens"),
               "tf_prompt_tokens": out["tf"].get("prefill_tokens"), "llama_score": out["llama"]["score"],
               "tf_score": out["tf"]["score"], "llama_chars": len(lt), "tf_chars": len(tt)}
    if not summary["identical_text"]:
        i = next((k for k in range(min(len(lt), len(tt))) if lt[k] != tt[k]), min(len(lt), len(tt)))
        summary["first_diff_char"] = i
    write(sdir / "xcheck-summary.json", json.dumps(summary, indent=2))
    print(f"[crosscheck] {summary}", flush=True)


# ------------------------------------------------------------------------------------------------
# stage: baseline (3 reps, alternating engine order)
# ------------------------------------------------------------------------------------------------

BASE_PROMPTS = {"short": (ROOT / "runs" / "m2b-prompts" / "short.txt", 2048),
                "ctx4k": (ROOT / "runs" / "m2b-prompts" / "ctx4k.txt", 8192),
                "ctx8k": (ROOT / "runs" / "m2b-prompts" / "ctx8k.txt", 16384)}


def base_prompt(name: str) -> Path:
    """The baseline prompt file; rewritten from the oracle manifest's prompt text when it is missing."""
    prompt, _ = BASE_PROMPTS[name]
    if not prompt.exists():
        manifest = ROOT / "runs" / "oracle" / name / "manifest.json"
        if not manifest.exists():
            raise SystemExit(f"{prompt} is missing and {manifest} does not exist (run oracle_dumper first)")
        prompt.parent.mkdir(parents=True, exist_ok=True)
        prompt.write_bytes(json.loads(manifest.read_text(encoding="utf-8"))["prompt"].encode("utf-8"))
        print(f"[baseline] rewrote {prompt} from {manifest}", flush=True)
    return prompt


def stage_baseline(args) -> None:
    bdir = OUT / "baseline"
    for name in args.contexts:
        prompt, n_ctx = base_prompt(name), BASE_PROMPTS[name][1]
        for rep in range(1, args.reps + 1):
            order = ("llama", "tf") if rep % 2 == 1 else ("tf", "llama")
            for eng in order:
                p = bdir / f"{name}-{eng}-r{rep}.json"
                if load_json(p):
                    continue
                print(f"[baseline] {name} rep {rep} {eng}", flush=True)
                if eng == "llama":
                    r = run_logged(llama_cmd(prompt, n_ctx, 64, True), bdir / f"{name}-{eng}-r{rep}")
                    r.update(parse_llama(r["stderr"], r["stdout"]))
                else:
                    r = run_logged(tf_cmd("--prompt-file", str(prompt), "--n-ctx", str(n_ctx), "--n-gen", "64",
                                          "--no-stop", "--threads", "6", "--threads-prefill", "12"),
                                   bdir / f"{name}-{eng}-r{rep}")
                    r.update(parse_tf(r["stdout"]))
                write(p, json.dumps(r, indent=2))
                print(f"    -> prefill {r.get('prefill_tps')} tok/s, decode {r.get('decode_tps')} tok/s, "
                      f"peak WS {r.get('peak_ws_mib')} MiB", flush=True)


# ------------------------------------------------------------------------------------------------
# stage: report (markdown fragments)
# ------------------------------------------------------------------------------------------------

def stage_diagnose(args) -> None:
    """POST-HOC (added after C-Q1 failed; NOT part of the pre-registered gate): isolate whether the C-Q1
    error is caused by the 32k context / QSA sparse attention or by the model's arithmetic composition.
    The same chain + distractor facts and the identical question are posed WITHOUT the 32k haystack
    (short context, dense attention regime), on tritfabric and llama.cpp, at reasoning effort low (as
    pre-registered) and high. Greedy, so every cell is deterministic (n=1 by construction)."""
    spec = SUITES["C"]
    q = spec["queries"][0]
    ddir = OUT / "diagnose"
    facts = [t for _, t in spec["needles"]]
    facts = [spec["distractors"][0], facts[0], spec["distractors"][1], facts[1], facts[2]]  # haystack order
    for effort in ("low", "high"):
        system = f"<|im_start|>system\nReasoning effort is set to {effort}.<|im_end|>\n"
        prompt = system + USER_OPEN + "\n\n".join(facts) + USER_CLOSE_DOC + question_suffix(q)
        pf = write(ddir / f"C-short-{effort}.txt", prompt)
        for eng in ("tf", "llama"):
            stem = ddir / f"C-short-{effort}-{eng}"
            jp = Path(f"{stem}.json")
            if load_json(jp):
                continue
            if eng == "tf":
                r = run_logged(tf_cmd("--prompt-file", str(pf), "--special", "--n-ctx", "4096", "--n-gen",
                                      str(N_GEN_QUALITY), "--threads", "6", "--threads-prefill", "12"), stem)
                r.update(parse_tf(r["stdout"]))
            else:
                r = run_logged(llama_cmd(pf, 4096, N_GEN_QUALITY, False, special_out=True), stem)
                r.update(parse_llama(r["stderr"], r["stdout"]))
            r["score"] = score(q, r.get("text", ""))
            write(jp, json.dumps(r, indent=2))
            print(f"[diagnose] C-short effort={effort} {eng}: {r['score']}", flush=True)


def stage_rescore(args) -> None:
    """Re-parse every result JSON from its raw .out/.err logs (parsers/scoring only; nothing is re-run)."""
    for key, spec in SUITES.items():
        sdir = OUT / spec["name"]
        for stem, q in [("prefill", None), ("decode64", None)] + [(q["id"], q) for q in spec["queries"]]:
            jp = sdir / f"{stem}.json"
            r = load_json(jp)
            if not r or not (sdir / f"{stem}.out").exists():
                continue
            r["stdout"] = read_log(sdir / f"{stem}.out")
            r["stderr"] = read_log(sdir / f"{stem}.err")
            r.update(parse_tf(r["stdout"]))
            if q:
                r["score"] = score(q, r.get("text", ""))
                print(f"[rescore] {q['id']}: {r['score']}")
            write(jp, json.dumps(r, indent=2))
    bdir = OUT / "baseline"
    for jp in sorted(bdir.glob("*.json")) if bdir.exists() else []:
        r = load_json(jp)
        stem = jp.with_suffix("")
        r["stdout"], r["stderr"] = read_log(Path(f"{stem}.out")), read_log(Path(f"{stem}.err"))
        r.update(parse_llama(r["stderr"], r["stdout"]) if "-llama-" in jp.name else parse_tf(r["stdout"]))
        write(jp, json.dumps(r, indent=2))
    xdir = OUT / XCHECK["name"]
    for eng in ("llama", "tf"):
        jp = xdir / f"xcheck-{eng}.json"
        r = load_json(jp)
        if not r:
            continue
        r["stdout"], r["stderr"] = read_log(xdir / f"xcheck-{eng}.out"), read_log(xdir / f"xcheck-{eng}.err")
        r.update(parse_llama(r["stderr"], r["stdout"]) if eng == "llama" else parse_tf(r["stdout"]))
        r["score"] = score(XCHECK["query"], r.get("text", ""))
        write(jp, json.dumps(r, indent=2))
    if (xdir / "xcheck-llama.json").exists() and (xdir / "xcheck-tf.json").exists():
        stage_crosscheck(args)


def med(xs):
    xs = [x for x in xs if x is not None]
    return statistics.median(xs) if xs else None


def stage_report(args) -> None:
    man = load_json(OUT / "manifest.json")
    print("## Quality\n")
    print("| Task | Kind | Needle token pos / depth | Score | Final answer (verbatim) | Gen tok | EOG |")
    print("|---|---|---|---|---|---:|---|")
    for key, spec in SUITES.items():
        for q in spec["queries"]:
            r = load_json(OUT / spec["name"] / f"{q['id']}.json")
            if not r:
                continue
            s = r["score"]
            print(f"| {q['id']} | {q['kind']} | | {s['correct']}/{s['total']} {'PASS' if s['pass'] else 'FAIL'} | "
                  f"`{s['answer']}` | {r.get('gen_tokens')} | {r.get('stopped_eog')} |")
    print("\n## Prefill / decode at 32k (tritfabric)\n")
    for key, spec in SUITES.items():
        pf = load_json(OUT / spec["name"] / "prefill.json") or {}
        dc = load_json(OUT / spec["name"] / "decode64.json") or {}
        print(f"{key}: prefill {pf.get('prefill_tokens')} tok {pf.get('prefill_tps')} tok/s ({pf.get('prefill_ms')} ms), "
              f"peak WS {pf.get('peak_ws_mib')} MiB; snapshot {pf.get('snap_mb')} MB; decode {dc.get('decode_tps')} "
              f"tok/s {dc.get('gb_per_tok')} GB/tok peak WS {dc.get('peak_ws_mib')} tf-RSS {dc.get('tf_peak_rss_mib')}")
    print("\n## Baseline medians\n")
    for name in BASE_PROMPTS:
        for eng in ("llama", "tf"):
            rs = [load_json(OUT / "baseline" / f"{name}-{eng}-r{i}.json") for i in range(1, 4)]
            rs = [r for r in rs if r]
            if not rs:
                continue
            print(f"{name} {eng}: n={len(rs)} prefill_tok={rs[0].get('prefill_tokens')} "
                  f"prefill_tps={[r.get('prefill_tps') for r in rs]} -> {med([r.get('prefill_tps') for r in rs])}; "
                  f"decode_tps={[r.get('decode_tps') for r in rs]} -> {med([r.get('decode_tps') for r in rs])}; "
                  f"GB/tok={med([r.get('gb_per_tok') for r in rs])}; peakWS={[r.get('peak_ws_mib') for r in rs]}")
    if man:
        print("\n## Manifest\n")
        print(json.dumps(man, indent=1)[:6000])


def stage_compare(args) -> None:
    """WP-3.2: per-item pairing of this run (--out) with a reference run (--ref, default the M2b host run)."""
    ref = Path(args.ref) if args.ref else M2B_OUT
    print(f"## Paired quality: {OUT.relative_to(ROOT)} vs {ref.relative_to(ROOT) if ref.is_relative_to(ROOT) else ref}\n")
    print("| Item | Kind | Reference | This run | Same verdict | This run's final answer | gen tok | decode tok/s |")
    print("|---|---|---|---|---|---|---:|---:|")
    tot = {"ref": 0, "run": 0, "n": 0}
    for key in args.suites:
        spec = SUITES[key]
        for q in spec["queries"]:
            a = load_json(ref / spec["name"] / f"{q['id']}.json")
            b = load_json(OUT / spec["name"] / f"{q['id']}.json")
            if not a or not b:
                continue
            sa, sb = a["score"], b["score"]
            tot["ref"] += sa["correct"]
            tot["run"] += sb["correct"]
            tot["n"] += sb["total"]
            print(f"| {q['id']} | {q['kind']} | {sa['correct']}/{sa['total']} | {sb['correct']}/{sb['total']} | "
                  f"{'yes' if sa['pass'] == sb['pass'] else 'NO'} | `{sb['answer']}` | {b.get('gen_tokens')} | {b.get('decode_tps')} |")
    print(f"\nitems correct: reference {tot['ref']}/{tot['n']}, this run {tot['run']}/{tot['n']}")
    for key in args.suites:
        spec = SUITES[key]
        pf = load_json(OUT / spec["name"] / "prefill.json") or {}
        print(f"{key} prefill: {pf.get('prefill_tokens')} tok in {pf.get('prefill_ms')} ms = {pf.get('prefill_tps')} tok/s; "
              f"incl. ADR 0007 switches {pf.get('prefill_incl_switch_ms')} ms (in {pf.get('switch_in_ms')} + out "
              f"{pf.get('switch_out_ms')} ms); peak RSS {pf.get('prefill_peak_rss_mib')} MiB, peak WS {pf.get('peak_ws_mib')} MiB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["build", "quality", "decode32k", "crosscheck", "baseline", "rescore", "diagnose", "report",
                                      "compare", "all"])
    ap.add_argument("--suites", nargs="+", default=["A", "B", "C"], choices=["A", "B", "C"])
    ap.add_argument("--contexts", nargs="+", default=list(BASE_PROMPTS), choices=list(BASE_PROMPTS))
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out", default=None, help="WP-3.2: result tree (default runs/m2b-quality)")
    ap.add_argument("--tf-exe", default=None, help="WP-3.2: tritfabric.exe to run (default host/build/pgo-use)")
    ap.add_argument("--tf-extra", default="", help="WP-3.2: extra tritfabric arguments, e.g. \"--fpga --fpga-images DIR\"")
    ap.add_argument("--tf-threads", default="6", help="WP-3.2: decode threads of the quality runs (prefill stays 12)")
    ap.add_argument("--ref", default=None, help="WP-3.2 compare: reference result tree (default runs/m2b-quality)")
    args = ap.parse_args()
    global OUT, TF_EXE, TF_EXTRA, TF_THREADS
    if args.out:
        OUT = (ROOT / args.out) if not Path(args.out).is_absolute() else Path(args.out)
    if args.tf_exe:
        TF_EXE = (ROOT / args.tf_exe) if not Path(args.tf_exe).is_absolute() else Path(args.tf_exe)
    TF_EXTRA = args.tf_extra.split()
    TF_THREADS = str(args.tf_threads)
    OUT.mkdir(parents=True, exist_ok=True)
    stages = ["build", "quality", "decode32k", "crosscheck", "baseline", "report"] if args.stage == "all" else [args.stage]
    for st in stages:
        globals()[f"stage_{st}"](args)


if __name__ == "__main__":
    main()
