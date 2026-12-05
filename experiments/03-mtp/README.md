# 03 — MTP and GDN rollback

**Question:** What is the real MTP acceptance at 64k/128k, and can GDN rollback
be implemented without per-step snapshots?

## Protocol

1. Draft lengths 2/3/4; min-p 0.1; record per-position acceptance over ≥1k tokens
   on document, code, and prose.
2. Implement replay rollback: verify against committed state; apply accepted
   prefix; discard the rest.
3. ABCCBA test: state after A→B→C→C→B→A must match the reference.
4. Compare MTP on/off token distribution (KL) and quality.
5. Add prompt n-gram lookup; measure acceptance on copy-heavy tasks.

## Gate

- ≥1.7 token/step at 64k.
- No state pollution; ABCCBA passes.
- KL(MTP, target) below the pre-registered threshold.

## Status

- [ ] Acceptance measured
- [ ] Replay implemented
- [ ] ABCCBA passes
- [ ] n-gram measured
- [ ] Decision
