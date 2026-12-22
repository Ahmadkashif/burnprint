# Burnprint

Flags a burner that sounds wrong, the way the best test technician hears it.

P2 of a 20-build voice AI portfolio: **Feature Factory**. Written with Claude Code; `CLAUDE.md` holds the rules the agent follows.

**Customer:** End-of-line test technicians at commercial foodservice equipment makers (Middleby-scale plants).

**The problem, in their words** (paraphrased from research notes): "Our test technician knows by the sound of a burner that a unit isn't right, even inside limits, and nobody else can."

**Status:** Not started.

## Run it

From this folder, once it is built:

```
./vl -m p02_features demo
./vl -m pytest p02_features -q
```

`./vl` runs the shared environment of the study-track workspace on 8 of the 16 cores at low priority. Outside that workspace, use any Python 3.12 environment with numpy, scipy, torch (CPU) and the packages in `requirements-extra.txt`.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p02.html`
- `CLAUDE.md`: the rules the building agent follows.

## Licence

Code and docs: MIT (see `LICENSE`). Third-party data and anything derived from it keep their own licences, listed in `NOTICE.md`.
