# Customer brief: P2 Feature Factory (Burnprint)

Written 22 Dec 2026. The customer problem was picked from a research vault of real-world problems; this brief aims the build at it.

**Scope:** Small add-on

**Customer:** End-of-line test technicians at commercial foodservice equipment makers (Middleby-scale plants)

**The problem, as the customer would put it** (a paraphrase from research notes, not a quote from a real person): "Our test technician knows by the sound of a burner that a unit isn't right, even inside limits, and nobody else can."

**Evidence:** Sourced industry · fit inferred, has estimates. Research vault entry `problems/commercial-equipment-manufacturers/worker-life-2.md`.

## What changes in the build

- The FSDD parity work stays as specced.
- Add a machine-sound task: reuse the 78-d embedding and cosine distance, build a good-unit centroid, and score each new unit by its distance from it. Set the threshold on good units only.
- No burner recordings exist here. Use a public machine-fault sound set (MIMII or ToyADMOS; check the licence and download size against the 5 GB cap). If neither fits, use a synthetic burner proxy, labelled as synthetic: broadband roar plus an injected flutter.

## The demo you show

Play a good unit and a faulty one, show both on the PCA plot, then print the distance and the verdict.

## The number that answers the pain

Detection rate at a fixed false-alarm rate on held-out machines, plus ROC AUC.

## Interview line

> Distance to a good-unit centroid in MFCC space is the simplest anomaly detector there is, and every fancier one has to beat it.

## Limits and guardrails

- The 6% rework figure is the vault's estimate. The Middleby 10-K doesn't say technicians listen to burners.
- Results on a public pump or fan set, or on a synthetic proxy, say nothing yet about real burners.
