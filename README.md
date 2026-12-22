# Burnprint

Flags a burner that sounds wrong, the way the best test technician hears it.

P2 of the voice AI study track: **Feature Factory**. Private repo.

**Customer:** End-of-line test technicians at commercial foodservice equipment makers (Middleby-scale plants).

**Their pain:** "Our test technician knows by the sound of a burner that a unit isn't right, even inside limits, and nobody else can."

**Status:** Not started.

## Run it

From this folder, once it is built:

```
./vl -m p02_features demo
./vl -m pytest p02_features -q
```

`./vl` runs the shared voicelab environment on 8 of the 16 cores at low priority.

## Read more

- `docs/BRIEF.md`: the customer brief: what changes, the demo, the number, what not to claim.
- `docs/SPEC.md`: the full project spec from the roadmap.
- Deck: `../../study-track/tours/p02.html`
- `CLAUDE.md`: the rules the building agent follows.
